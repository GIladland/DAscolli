"""
Generation utilities for brain-to-text decoding.
"""

from typing import Dict, List, Optional, Union

import torch
import torch.nn.functional as F

from .config import GenerationConfig


class BrainTextGenerator:
    """
    Handles autoregressive text generation conditioned on brain embeddings.

    The brain embeddings remain fixed throughout generation - each new token
    attends to the full brain sequence via cross-attention.
    """

    def __init__(
        self,
        model,  # BrainToTextLlama
        tokenizer=None,
        config: Optional[GenerationConfig] = None,
    ):
        """
        Args:
            model: BrainToTextLlama model.
            tokenizer: HuggingFace tokenizer (uses model's tokenizer if None).
            config: Generation configuration.
        """
        self.model = model
        self.tokenizer = tokenizer or model.tokenizer
        self.config = config or GenerationConfig()

    @torch.no_grad()
    def generate(
        self,
        brain_embeddings: torch.Tensor,
        prompt: str = "Transcribe the neural recording:",
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        do_sample: Optional[bool] = None,
        repetition_penalty: Optional[float] = None,
        brain_attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ) -> Union[str, Dict]:
        """
        Generate text conditioned on brain embeddings.

        Args:
            brain_embeddings: Brain encoder outputs. Shape: (1, brain_seq, brain_dim)
            prompt: Initial prompt text.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (1.0 = neutral).
            top_p: Nucleus sampling probability threshold.
            top_k: Top-k sampling limit.
            do_sample: Whether to sample (vs greedy decoding).
            repetition_penalty: Penalty for repeating tokens.
            brain_attention_mask: Mask for brain sequence. Shape: (1, brain_seq)
            return_dict: If True, return dict with text and metadata.

        Returns:
            Generated text string, or dict with text and generation metadata.
        """
        # Use config defaults if not specified
        max_new_tokens = max_new_tokens or self.config.max_new_tokens
        temperature = temperature if temperature is not None else self.config.temperature
        top_p = top_p if top_p is not None else self.config.top_p
        top_k = top_k if top_k is not None else self.config.top_k
        do_sample = do_sample if do_sample is not None else self.config.do_sample
        repetition_penalty = repetition_penalty or self.config.repetition_penalty

        self.model.eval()
        device = self.model.device

        # Ensure brain embeddings have batch dimension
        if brain_embeddings.dim() == 2:
            brain_embeddings = brain_embeddings.unsqueeze(0)

        brain_embeddings = brain_embeddings.to(device)

        # Create brain attention mask if not provided
        if brain_attention_mask is None:
            brain_attention_mask = torch.ones(
                brain_embeddings.shape[:2],
                device=device,
            )
        else:
            brain_attention_mask = brain_attention_mask.to(device)

        # Tokenize prompt
        prompt_encoding = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=True,
        )
        generated_ids = prompt_encoding["input_ids"].to(device)
        prompt_length = generated_ids.size(1)

        # Track generated tokens for repetition penalty
        generated_token_ids = []

        # Generation loop
        for step in range(max_new_tokens):
            # Forward pass
            outputs = self.model(
                input_ids=generated_ids,
                brain_embeddings=brain_embeddings,
                brain_attention_mask=brain_attention_mask,
            )

            # Get logits for last position
            logits = outputs.logits[:, -1, :]  # (1, vocab_size)

            # Apply repetition penalty
            if repetition_penalty != 1.0 and generated_token_ids:
                for token_id in set(generated_token_ids):
                    if logits[0, token_id] > 0:
                        logits[0, token_id] /= repetition_penalty
                    else:
                        logits[0, token_id] *= repetition_penalty

            # Apply temperature
            if temperature != 1.0:
                logits = logits / temperature

            # Sample or greedy decode
            if do_sample:
                next_token = self._sample(logits, top_p=top_p, top_k=top_k)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            # Append to sequence
            generated_ids = torch.cat([generated_ids, next_token], dim=-1)
            generated_token_ids.append(next_token.item())

            # Stop if EOS token
            if next_token.item() == self.tokenizer.eos_token_id:
                break

        # Decode generated text
        full_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)

        # Extract just the generated part (after prompt)
        generated_text = self.tokenizer.decode(
            generated_ids[0, prompt_length:],
            skip_special_tokens=True,
        ).strip()

        if return_dict:
            return {
                "generated_text": generated_text,
                "full_text": full_text,
                "prompt": prompt,
                "num_tokens_generated": len(generated_token_ids),
                "generated_ids": generated_ids[0].tolist(),
            }

        return generated_text

    def _sample(
        self,
        logits: torch.Tensor,
        top_p: float = 0.9,
        top_k: int = 50,
    ) -> torch.Tensor:
        """
        Sample from logits using top-p (nucleus) and top-k filtering.

        Args:
            logits: Logits tensor. Shape: (1, vocab_size)
            top_p: Cumulative probability threshold for nucleus sampling.
            top_k: Number of top tokens to consider.

        Returns:
            Sampled token ID. Shape: (1, 1)
        """
        # Apply top-k filtering
        if top_k > 0:
            top_k = min(top_k, logits.size(-1))
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits = logits.masked_fill(indices_to_remove, float("-inf"))

        # Apply top-p (nucleus) filtering
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

            # Remove tokens with cumulative probability above threshold
            sorted_indices_to_remove = cumulative_probs > top_p

            # Shift to keep at least one token
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False

            # Scatter back to original indexing
            indices_to_remove = sorted_indices_to_remove.scatter(
                dim=-1,
                index=sorted_indices,
                src=sorted_indices_to_remove,
            )
            logits = logits.masked_fill(indices_to_remove, float("-inf"))

        # Sample from filtered distribution
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        return next_token

    @torch.no_grad()
    def generate_batch(
        self,
        brain_embeddings_batch: torch.Tensor,
        prompt: str = "Transcribe the neural recording:",
        max_new_tokens: Optional[int] = None,
        **kwargs,
    ) -> List[str]:
        """
        Generate text for a batch of brain embeddings.

        Note: For simplicity, this processes each sample sequentially.
        For true batched generation, more complex padding/masking is needed.

        Args:
            brain_embeddings_batch: Batch of brain embeddings. Shape: (batch, brain_seq, brain_dim)
            prompt: Initial prompt text (same for all samples).
            max_new_tokens: Maximum tokens to generate.
            **kwargs: Additional generation arguments.

        Returns:
            List of generated text strings.
        """
        batch_size = brain_embeddings_batch.size(0)
        results = []

        for i in range(batch_size):
            brain_emb = brain_embeddings_batch[i:i+1]  # Keep batch dimension
            text = self.generate(
                brain_embeddings=brain_emb,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                **kwargs,
            )
            results.append(text)

        return results


def generate(
    model,
    brain_embeddings: torch.Tensor,
    prompt: str = "Transcribe the neural recording:",
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_p: float = 0.9,
    do_sample: bool = True,
    **kwargs,
) -> str:
    """
    Convenience function for generation.

    Args:
        model: BrainToTextLlama model.
        brain_embeddings: Brain encoder outputs. Shape: (1, brain_seq, brain_dim)
        prompt: Initial prompt text.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.
        top_p: Nucleus sampling threshold.
        do_sample: Whether to sample (vs greedy).
        **kwargs: Additional arguments passed to generator.

    Returns:
        Generated text string.
    """
    generator = BrainTextGenerator(model)
    return generator.generate(
        brain_embeddings=brain_embeddings,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=do_sample,
        **kwargs,
    )
