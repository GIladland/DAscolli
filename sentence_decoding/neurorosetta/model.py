"""
Main model class: Llama with Flamingo-style cross-attention for brain-to-text decoding.
"""

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast

from .config import ModelConfig
from .cross_attention import BrainCrossAttention


class CrossAttentionLayers(nn.Module):
    """
    Container for cross-attention modules applied after specific transformer layers.

    These are stored separately from the base model layers to avoid compatibility
    issues with HuggingFace transformers API.
    """

    def __init__(
        self,
        num_layers: int = 32,
        cross_attention_interval: int = 4,
        text_dim: int = 4096,
        brain_dim: int = 1024,
        num_heads: int = 32,
        head_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.cross_attention_interval = cross_attention_interval
        self.cross_attention_layer_indices = [
            i for i in range(num_layers) if i % cross_attention_interval == 0
        ]

        # Create cross-attention modules for selected layers
        self.cross_attentions = nn.ModuleDict()
        self.cross_attn_layer_norms = nn.ModuleDict()

        for idx in self.cross_attention_layer_indices:
            self.cross_attn_layer_norms[str(idx)] = nn.LayerNorm(text_dim)
            self.cross_attentions[str(idx)] = BrainCrossAttention(
                text_dim=text_dim,
                brain_dim=brain_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                dropout=dropout,
            )

    def has_cross_attention(self, layer_idx: int) -> bool:
        """Check if a layer has cross-attention."""
        return str(layer_idx) in self.cross_attentions

    def apply_cross_attention(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        brain_embeddings: torch.Tensor,
        brain_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply cross-attention for a specific layer."""
        idx_str = str(layer_idx)
        if idx_str not in self.cross_attentions:
            return hidden_states

        # Apply LayerNorm before cross-attention
        cross_attn_input = self.cross_attn_layer_norms[idx_str](hidden_states)

        # Apply cross-attention
        cross_attn_output = self.cross_attentions[idx_str](
            text_hidden_states=cross_attn_input,
            brain_embeddings=brain_embeddings,
            brain_attention_mask=brain_attention_mask,
        )

        # Residual connection
        return hidden_states + cross_attn_output

    def get_gate_values(self) -> Dict[int, float]:
        """Get the current tanh gate values for each cross-attention layer."""
        gates = {}
        for idx_str, cross_attn in self.cross_attentions.items():
            gates[int(idx_str)] = cross_attn.get_gate_value()
        return gates


class BrainToTextLlama(nn.Module):
    """
    Llama-3.1-8B with Flamingo-style cross-attention for brain-to-text decoding.

    Architecture:
        - Base Llama-3.1-8B (frozen)
        - Cross-attention layers inserted every 4th transformer layer
        - LoRA adapters on self-attention Q/K/V/O projections

    Trainable parameters:
        - Cross-attention Q/K/V/O projections
        - Cross-attention gating scalars (tanh gates)
        - LayerNorms (brain + cross-attention)
        - LoRA adapters
    """

    def __init__(
        self,
        config: Optional[ModelConfig] = None,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        device_map: str = "auto",
    ):
        super().__init__()

        if config is None:
            config = ModelConfig()

        self.config = config

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base Llama model
        model_kwargs = {
            "torch_dtype": torch.bfloat16,
            "device_map": device_map,
            "attn_implementation": "eager",  # Required for custom forward
        }
        if load_in_8bit:
            model_kwargs["load_in_8bit"] = True
        elif load_in_4bit:
            model_kwargs["load_in_4bit"] = True

        self.base_model = AutoModelForCausalLM.from_pretrained(
            config.base_model_name,
            **model_kwargs,
        )

        # Store model config
        self.hidden_size = self.base_model.config.hidden_size  # 4096
        self.num_layers = self.base_model.config.num_hidden_layers  # 32
        self.vocab_size = self.base_model.config.vocab_size

        # Freeze base model parameters
        if config.freeze_base_model:
            for param in self.base_model.parameters():
                param.requires_grad = False

        # Create cross-attention layers (stored separately, not wrapping base layers)
        self.cross_attention_layers = CrossAttentionLayers(
            num_layers=self.num_layers,
            cross_attention_interval=config.cross_attention_interval,
            text_dim=config.text_dim,
            brain_dim=config.brain_dim,
            num_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            dropout=config.cross_attention_dropout,
        )

        # Move cross-attention to same device/dtype as base model
        layer_device = next(self.base_model.parameters()).device
        layer_dtype = next(self.base_model.parameters()).dtype
        self.cross_attention_layers = self.cross_attention_layers.to(
            device=layer_device, dtype=layer_dtype
        )

        # Track cross-attention layer indices
        self.cross_attention_layer_indices = self.cross_attention_layers.cross_attention_layer_indices

    def apply_lora(self) -> "BrainToTextLlama":
        """
        Apply LoRA adapters to self-attention projections.

        Returns self for method chaining.
        """
        config = self.config

        # Configure LoRA to target self-attention projections
        lora_config = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            # Target self-attention projections in base model
            target_modules=config.lora_target_modules,  # ["q_proj", "k_proj", "v_proj", "o_proj"]
        )

        # Apply LoRA
        self.base_model = get_peft_model(self.base_model, lora_config)

        return self

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        brain_embeddings: Optional[torch.Tensor] = None,
        brain_attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor]]] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ) -> Union[CausalLMOutputWithPast, Tuple]:
        """
        Forward pass with brain embeddings for cross-attention.

        Args:
            input_ids: Input token IDs. Shape: (batch, seq_len)
            attention_mask: Attention mask for padding. Shape: (batch, seq_len)
            brain_embeddings: Brain encoder outputs. Shape: (batch, brain_seq, brain_dim)
            brain_attention_mask: Mask for brain sequence. Shape: (batch, brain_seq)
            labels: Labels for language modeling loss. Shape: (batch, seq_len)
            position_ids: Position IDs for RoPE. Shape: (batch, seq_len)
            past_key_values: Cached key-values for generation.
            use_cache: Whether to return key-values for caching.
            output_attentions: Whether to return attention weights.
            output_hidden_states: Whether to return hidden states.
            return_dict: Whether to return a dataclass or tuple.

        Returns:
            CausalLMOutputWithPast with loss (if labels provided), logits, etc.
        """
        # Get model dtype for casting
        model_dtype = next(self.base_model.parameters()).dtype

        # Cast brain embeddings to model dtype and move to correct device
        if brain_embeddings is not None:
            brain_embeddings = brain_embeddings.to(
                device=self.device,
                dtype=model_dtype,
            )
        if brain_attention_mask is not None:
            brain_attention_mask = brain_attention_mask.to(device=self.device)

        # Use custom forward that properly handles brain embeddings
        outputs = self._forward_with_brain(
            input_ids=input_ids,
            attention_mask=attention_mask,
            brain_embeddings=brain_embeddings,
            brain_attention_mask=brain_attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        hidden_states = outputs[0]

        # Apply LM head
        logits = self.base_model.lm_head(hidden_states)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, self.vocab_size).float(),
                shift_labels.view(-1),
            )

        if return_dict:
            return CausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                past_key_values=outputs[1] if use_cache else None,
            )
        else:
            output = (logits,)
            if use_cache:
                output += (outputs[1],)
            if loss is not None:
                output = (loss,) + output
            return output

    def _forward_with_brain(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        brain_embeddings: Optional[torch.Tensor] = None,
        brain_attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Tuple:
        """
        Custom forward that passes brain_embeddings to each layer.
        """
        from transformers.cache_utils import DynamicCache
        from transformers.masking_utils import create_causal_mask

        # Get the underlying model (handle PEFT wrapper)
        if hasattr(self.base_model, "model"):
            model = self.base_model.model
        else:
            model = self.base_model

        # Handle PEFT's additional wrapping
        if hasattr(model, "model"):
            model = model.model

        device = input_ids.device

        # Get embeddings
        inputs_embeds = model.embed_tokens(input_ids)

        # Initialize cache if needed
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        # Compute cache_position
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen_tokens,
            past_seen_tokens + inputs_embeds.shape[1],
            device=device,
        )

        # Compute position_ids
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        # Create causal mask using transformers utility
        causal_mask = create_causal_mask(
            config=model.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
        )

        # Compute rotary embeddings
        position_embeddings = model.rotary_emb(inputs_embeds, position_ids)

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None

        # Forward through layers
        for idx, layer in enumerate(model.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            # Call the original layer (self-attention + MLP)
            # Note: In newer transformers, LlamaDecoderLayer returns hidden_states directly (not a tuple)
            hidden_states = layer(
                hidden_states=hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,  # Cache is updated in-place
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

            # Apply cross-attention after this layer if applicable
            if brain_embeddings is not None and self.cross_attention_layers.has_cross_attention(idx):
                hidden_states = self.cross_attention_layers.apply_cross_attention(
                    layer_idx=idx,
                    hidden_states=hidden_states,
                    brain_embeddings=brain_embeddings,
                    brain_attention_mask=brain_attention_mask,
                )

        # Final layer norm
        hidden_states = model.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return (hidden_states, past_key_values if use_cache else None, all_hidden_states, None)

    def _prepare_causal_mask(
        self,
        attention_mask: torch.Tensor,
        input_shape: Tuple[int, int],
        dtype: torch.dtype,
        device: torch.device,
        past_seen_tokens: int = 0,
    ) -> torch.Tensor:
        """Prepare 4D causal attention mask."""
        batch_size, seq_len = input_shape

        # Create causal mask
        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype),
            diagonal=1,
        )

        # Adjust for past tokens
        if past_seen_tokens > 0:
            # During generation, we only have 1 new token but need to attend to past
            full_mask = torch.zeros(
                (seq_len, past_seen_tokens + seq_len),
                device=device,
                dtype=dtype,
            )
            full_mask[:, past_seen_tokens:] = mask
            mask = full_mask

        # Expand for batch and heads: (batch, 1, seq, total_seq)
        mask = mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1, -1)

        # Apply padding mask
        if attention_mask is not None:
            # Expand attention_mask: (batch, seq) -> (batch, 1, 1, seq)
            expanded_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            expanded_mask = expanded_mask.to(dtype=dtype)
            inverted_mask = (1.0 - expanded_mask) * float("-inf")

            # Combine with causal mask
            if past_seen_tokens > 0:
                # Pad the attention mask for past tokens
                past_mask = torch.zeros(
                    (batch_size, 1, 1, past_seen_tokens),
                    device=device,
                    dtype=dtype,
                )
                inverted_mask = torch.cat([past_mask, inverted_mask], dim=-1)

            mask = mask + inverted_mask

        return mask

    def compute_auxiliary_loss(
        self,
        brain_embeddings: Optional[torch.Tensor] = None,
        target_word_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Placeholder for auxiliary contrastive loss.

        This will be used to constrain the brain encoder to produce embeddings
        aligned with Llama's word embeddings.

        Args:
            brain_embeddings: Brain encoder outputs. Shape: (batch, brain_seq, brain_dim)
            target_word_embeddings: Target Llama embeddings. Shape: (batch, n_words, text_dim)

        Returns:
            Auxiliary loss tensor (currently returns 0).
        """
        # Placeholder - returns 0
        device = next(self.parameters()).device
        return torch.tensor(0.0, device=device, requires_grad=False)

    def get_trainable_parameters(self) -> Dict[str, int]:
        """Get count of trainable vs frozen parameters."""
        trainable = 0
        frozen = 0

        for name, param in self.named_parameters():
            if param.requires_grad:
                trainable += param.numel()
            else:
                frozen += param.numel()

        return {
            "trainable": trainable,
            "frozen": frozen,
            "total": trainable + frozen,
            "trainable_percent": 100 * trainable / (trainable + frozen),
        }

    def get_cross_attention_gate_values(self) -> Dict[int, float]:
        """Get the current tanh gate values for each cross-attention layer."""
        return self.cross_attention_layers.get_gate_values()

    @property
    def device(self) -> torch.device:
        """Get the device the model is on."""
        return next(self.parameters()).device


def load_model(
    config: Optional[ModelConfig] = None,
    apply_lora: bool = True,
    load_in_8bit: bool = False,
    load_in_4bit: bool = False,
) -> BrainToTextLlama:
    """
    Convenience function to load the model with all configurations.

    Args:
        config: Model configuration. Uses defaults if None.
        apply_lora: Whether to apply LoRA adapters.
        load_in_8bit: Load base model in 8-bit precision.
        load_in_4bit: Load base model in 4-bit precision.

    Returns:
        Configured BrainToTextLlama model.
    """
    model = BrainToTextLlama(
        config=config,
        load_in_8bit=load_in_8bit,
        load_in_4bit=load_in_4bit,
    )

    if apply_lora:
        model.apply_lora()

    return model
