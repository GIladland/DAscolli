"""
Flamingo-style cross-attention module for brain-to-text decoding.

The cross-attention allows text hidden states to attend to brain embeddings,
with tanh gating initialized to zero for stable training.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BrainCrossAttention(nn.Module):
    """
    Cross-attention module that attends from text hidden states to brain embeddings.

    Key features:
    - Q projection from text hidden states (dim 4096)
    - K, V projections from brain embeddings (dim 1024 -> 4096)
    - LayerNorm on brain embeddings before projection
    - Flamingo-style tanh gating initialized to zero
    - No causal masking (each text token attends to all brain positions)
    """

    def __init__(
        self,
        text_dim: int = 4096,
        brain_dim: int = 1024,
        num_heads: int = 32,
        head_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.text_dim = text_dim
        self.brain_dim = brain_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim  # 4096
        self.scale = head_dim ** -0.5

        # LayerNorm on brain embeddings BEFORE projection
        self.brain_layer_norm = nn.LayerNorm(brain_dim)

        # Q projection from text hidden states
        self.q_proj = nn.Linear(text_dim, self.inner_dim, bias=False)

        # K, V projections from brain embeddings
        self.k_proj = nn.Linear(brain_dim, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(brain_dim, self.inner_dim, bias=False)

        # Output projection
        self.o_proj = nn.Linear(self.inner_dim, text_dim, bias=False)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Tanh gating - initialized to 0.5 so tanh(0.5) ≈ 0.46
        # This allows the model to use brain signal from the start
        self.gate = nn.Parameter(torch.tensor([0.5]))

        # Initialize projections
        self._init_weights()

    def _init_weights(self):
        """Initialize projection weights with small values for stability."""
        # Standard initialization for attention projections
        std = 0.02
        nn.init.normal_(self.q_proj.weight, mean=0.0, std=std)
        nn.init.normal_(self.k_proj.weight, mean=0.0, std=std)
        nn.init.normal_(self.v_proj.weight, mean=0.0, std=std)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=std)

    def forward(
        self,
        text_hidden_states: torch.Tensor,
        brain_embeddings: torch.Tensor,
        brain_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass for cross-attention.

        Args:
            text_hidden_states: Text hidden states from the transformer.
                Shape: (batch_size, text_seq_len, text_dim)
            brain_embeddings: Brain encoder output embeddings.
                Shape: (batch_size, brain_seq_len, brain_dim)
            brain_attention_mask: Optional mask for brain sequence padding.
                Shape: (batch_size, brain_seq_len), 1 for valid, 0 for padding.

        Returns:
            Gated cross-attention output. Shape: (batch_size, text_seq_len, text_dim)
        """
        batch_size, text_seq_len, _ = text_hidden_states.shape
        _, brain_seq_len, _ = brain_embeddings.shape

        # Apply LayerNorm to brain embeddings
        brain_normed = self.brain_layer_norm(brain_embeddings)

        # Project Q from text, K/V from brain
        q = self.q_proj(text_hidden_states)  # (batch, text_seq, inner_dim)
        k = self.k_proj(brain_normed)        # (batch, brain_seq, inner_dim)
        v = self.v_proj(brain_normed)        # (batch, brain_seq, inner_dim)

        # Reshape for multi-head attention
        # (batch, seq, num_heads, head_dim) -> (batch, num_heads, seq, head_dim)
        q = q.view(batch_size, text_seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, brain_seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, brain_seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores (NO causal mask)
        # (batch, heads, text_seq, head_dim) @ (batch, heads, head_dim, brain_seq)
        # -> (batch, heads, text_seq, brain_seq)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply brain padding mask if provided
        if brain_attention_mask is not None:
            # Expand mask: (batch, brain_seq) -> (batch, 1, 1, brain_seq)
            mask = brain_attention_mask.unsqueeze(1).unsqueeze(2)
            attn_weights = attn_weights.masked_fill(mask == 0, float("-inf"))

        # Softmax in fp32 for stability, then cast back
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        # (batch, heads, text_seq, brain_seq) @ (batch, heads, brain_seq, head_dim)
        # -> (batch, heads, text_seq, head_dim)
        attn_output = torch.matmul(attn_weights, v)

        # Reshape back to (batch, text_seq, inner_dim)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, text_seq_len, self.inner_dim)

        # Output projection
        attn_output = self.o_proj(attn_output)

        # Apply tanh gating
        gated_output = torch.tanh(self.gate) * attn_output

        return gated_output

    def get_gate_value(self) -> float:
        """Return the current effective gate value (tanh of learned parameter)."""
        return torch.tanh(self.gate).item()


class CachedBrainCrossAttention(BrainCrossAttention):
    """
    Cross-attention with K/V caching for efficient autoregressive generation.

    Since brain embeddings are fixed during generation, we can compute K and V
    once and reuse them for each generated token.
    """

    def forward(
        self,
        text_hidden_states: torch.Tensor,
        brain_embeddings: torch.Tensor,
        brain_attention_mask: Optional[torch.Tensor] = None,
        cached_brain_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass with optional K/V caching.

        Args:
            text_hidden_states: Text hidden states. Shape: (batch, text_seq, text_dim)
            brain_embeddings: Brain embeddings. Shape: (batch, brain_seq, brain_dim)
            brain_attention_mask: Optional padding mask. Shape: (batch, brain_seq)
            cached_brain_kv: Optional cached (K, V) tuple from previous forward pass.
            use_cache: Whether to return K/V for caching.

        Returns:
            Tuple of:
                - Gated output. Shape: (batch, text_seq, text_dim)
                - Optional (K, V) cache tuple if use_cache=True
        """
        batch_size, text_seq_len, _ = text_hidden_states.shape

        # Compute or use cached brain K/V
        if cached_brain_kv is not None:
            k, v = cached_brain_kv
            brain_seq_len = k.size(2)
        else:
            _, brain_seq_len, _ = brain_embeddings.shape

            # Apply LayerNorm and project K/V from brain
            brain_normed = self.brain_layer_norm(brain_embeddings)
            k = self.k_proj(brain_normed)
            v = self.v_proj(brain_normed)

            # Reshape for multi-head attention
            k = k.view(batch_size, brain_seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(batch_size, brain_seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Q always computed fresh from current text hidden states
        q = self.q_proj(text_hidden_states)
        q = q.view(batch_size, text_seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if brain_attention_mask is not None:
            mask = brain_attention_mask.unsqueeze(1).unsqueeze(2)
            attn_weights = attn_weights.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, text_seq_len, self.inner_dim)
        attn_output = self.o_proj(attn_output)

        # Apply tanh gating
        gated_output = torch.tanh(self.gate) * attn_output

        # Return cache if requested
        new_cache = (k, v) if use_cache else None

        return gated_output, new_cache
