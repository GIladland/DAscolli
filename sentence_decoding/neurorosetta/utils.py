"""
Utility functions for the brain-to-text decoder.
"""

from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn


@torch.no_grad()
def extract_word_embeddings(
    model,  # LlamaForCausalLM or similar
    tokenizer,
    words: List[str],
    layer: int = 20,
    context_template: str = "{word}",
    average_subwords: bool = True,
) -> torch.Tensor:
    """
    Extract Llama hidden state embeddings for ground truth words.

    This feeds each word through Llama with minimal context and extracts
    the hidden state from a specified layer. These embeddings can be used
    as targets for contrastive loss with brain embeddings.

    Args:
        model: LlamaForCausalLM or similar HuggingFace model.
        tokenizer: Tokenizer for the model.
        words: List of words to extract embeddings for.
        layer: Which transformer layer to extract from (0-31, default 20).
        context_template: Template for word context. Must contain {word}.
        average_subwords: If True, average over subword tokens for multi-token words.

    Returns:
        Word embeddings tensor. Shape: (n_words, hidden_dim)
    """
    model.eval()
    device = next(model.parameters()).device

    embeddings = []

    for word in words:
        # Create context
        context = context_template.format(word=word)

        # Tokenize
        encoding = tokenizer(
            context,
            return_tensors="pt",
            add_special_tokens=True,
        )
        input_ids = encoding["input_ids"].to(device)

        # Find which tokens correspond to the word
        # Tokenize just the word to know how many tokens it uses
        word_encoding = tokenizer(
            word,
            add_special_tokens=False,
            return_tensors="pt",
        )
        num_word_tokens = word_encoding["input_ids"].size(1)

        # The word tokens should be at the end (before any trailing tokens)
        word_start_idx = input_ids.size(1) - num_word_tokens

        # Forward pass with hidden states output
        outputs = model(
            input_ids=input_ids,
            output_hidden_states=True,
        )

        # Get hidden states from target layer
        # outputs.hidden_states is tuple of (embedding + 32 layers)
        # Index 0 is embeddings, index 1 is layer 0, etc.
        hidden_states = outputs.hidden_states[layer + 1]  # +1 to skip embedding layer

        # Extract hidden states for word tokens
        # Shape: (1, seq_len, hidden_dim) -> (num_word_tokens, hidden_dim)
        word_hidden = hidden_states[0, word_start_idx:, :]

        if average_subwords and num_word_tokens > 1:
            # Average over subword tokens
            word_embedding = word_hidden.mean(dim=0)
        else:
            # Use last subword token
            word_embedding = word_hidden[-1]

        embeddings.append(word_embedding)

    # Stack into tensor
    embeddings_tensor = torch.stack(embeddings, dim=0)

    return embeddings_tensor


def get_vocabulary_embeddings(model) -> torch.Tensor:
    """
    Get the full vocabulary embedding matrix from the model.

    Args:
        model: BrainToTextLlama model.

    Returns:
        Vocabulary embeddings. Shape: (vocab_size, hidden_dim)
    """
    # Get embedding layer
    if hasattr(model.base_model, "model"):
        embed_layer = model.base_model.model.embed_tokens
    else:
        embed_layer = model.base_model.embed_tokens

    # Handle PEFT wrapping
    if hasattr(embed_layer, "model"):
        embed_layer = embed_layer.model.embed_tokens

    return embed_layer.weight.detach().clone()


def get_lm_head_weights(model) -> torch.Tensor:
    """
    Get the language model head weights.

    Args:
        model: BrainToTextLlama model.

    Returns:
        LM head weights. Shape: (vocab_size, hidden_dim)
    """
    return model.base_model.lm_head.weight.detach().clone()


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count trainable and total parameters in a model.

    Args:
        model: PyTorch model.

    Returns:
        Dictionary with parameter counts.
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    return {
        "trainable": trainable,
        "frozen": total - trainable,
        "total": total,
        "trainable_percent": 100 * trainable / total if total > 0 else 0,
    }


def get_parameter_groups(model: nn.Module) -> Dict[str, List[str]]:
    """
    Group parameters by their type (cross-attention, LoRA, etc.).

    Args:
        model: BrainToTextLlama model.

    Returns:
        Dictionary mapping group names to parameter names.
    """
    groups = {
        "cross_attention": [],
        "lora": [],
        "layer_norm": [],
        "gate": [],
        "other_trainable": [],
        "frozen": [],
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            groups["frozen"].append(name)
        elif "cross_attention" in name:
            groups["cross_attention"].append(name)
        elif "lora" in name:
            groups["lora"].append(name)
        elif "layer_norm" in name or "layernorm" in name.lower():
            groups["layer_norm"].append(name)
        elif "gate" in name:
            groups["gate"].append(name)
        else:
            groups["other_trainable"].append(name)

    return groups


def print_trainable_parameters(model: nn.Module, verbose: bool = False):
    """
    Print information about trainable parameters.

    Args:
        model: PyTorch model.
        verbose: If True, print all parameter names.
    """
    counts = count_parameters(model)
    groups = get_parameter_groups(model)

    print("=" * 60)
    print("Parameter Summary")
    print("=" * 60)
    print(f"Total parameters:     {counts['total']:,}")
    print(f"Trainable parameters: {counts['trainable']:,} ({counts['trainable_percent']:.2f}%)")
    print(f"Frozen parameters:    {counts['frozen']:,}")
    print()

    print("Trainable parameter groups:")
    for group_name, params in groups.items():
        if group_name != "frozen" and params:
            group_size = sum(
                p.numel() for n, p in model.named_parameters()
                if n in params and p.requires_grad
            )
            print(f"  {group_name}: {len(params)} params, {group_size:,} values")

            if verbose:
                for name in params[:5]:  # Show first 5
                    print(f"    - {name}")
                if len(params) > 5:
                    print(f"    ... and {len(params) - 5} more")

    print("=" * 60)


def verify_gradient_flow(model: nn.Module) -> Dict[str, List[str]]:
    """
    Check which parameters have gradients after a backward pass.

    Call this after loss.backward() to verify gradient flow.

    Args:
        model: PyTorch model.

    Returns:
        Dictionary with 'has_grad' and 'no_grad' parameter lists.
    """
    has_grad = []
    no_grad = []

    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_grad.append(name)
            else:
                no_grad.append(name)

    return {
        "has_grad": has_grad,
        "no_grad": no_grad,
    }
