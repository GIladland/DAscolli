# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Mapper network: A trainable transformer encoder that maps brain-predicted
word embeddings to a format suitable for T5 decoder input.
"""

import math
import typing as tp

import torch
from torch import nn
from x_transformers import Encoder  # type: ignore


class SinusoidalPositionalEmbedding(nn.Module):
    """
    Sinusoidal positional embeddings as described in "Attention Is All You Need".
    """

    def __init__(self, dim: int, max_len: int = 5000):
        super().__init__()
        self.dim = dim
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, dim)
        Returns:
            Tensor of shape (batch_size, seq_len, dim) with positional embeddings added
        """
        seq_len = x.size(1)
        return x + self.pe[:seq_len].unsqueeze(0)


class Mapper(nn.Module):
    """
    Mapper network: A transformer encoder that takes brain-predicted
    word embeddings and maps them to T5 decoder-compatible representations.
    
    Uses x_transformers Encoder for the transformer layers.
    
    Architecture:
    1. Optional input projection (if input_dim != dim)
    2. x_transformers Encoder
    3. Sinusoidal positional embeddings added to output
    """

    def __init__(
        self,
        input_dim: int = 1024,
        dim: int = 1024,
        num_layers: int = 4,
        num_heads: int = 16,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        max_seq_len: int = 512,
        use_scalenorm: bool = True,
        rotary_pos_emb: bool = False,  # We add sinusoidal after, so disable rotary
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.dim = dim
        self.num_layers = num_layers
        
        # Input projection if dimensions don't match
        if input_dim != dim:
            self.input_proj = nn.Linear(input_dim, dim)
        else:
            self.input_proj = nn.Identity()
        
        # Transformer encoder using x_transformers
        self.transformer = Encoder(
            dim=dim,
            depth=num_layers,
            heads=num_heads,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            use_scalenorm=use_scalenorm,
            rotary_pos_emb=rotary_pos_emb,
        )
        
        # Sinusoidal positional embeddings (added to output)
        self.pos_embed = SinusoidalPositionalEmbedding(dim, max_len=max_seq_len)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Brain-predicted word embeddings of shape (batch_size, seq_len, input_dim)
            mask: Optional padding mask of shape (batch_size, seq_len)
                  True = valid token, False = padding (x_transformers convention)
        
        Returns:
            Mapped embeddings with positional info of shape (batch_size, seq_len, dim)
        """
        # Project input if needed
        x = self.input_proj(x)
        
        # Pass through transformer
        # x_transformers expects mask where True = valid token
        if mask is not None:
            # Invert if our mask has True = padding
            x = self.transformer(x, mask=~mask)
        else:
            x = self.transformer(x)
        
        # Add sinusoidal positional embeddings
        x = self.pos_embed(x)
        
        return x


class MapperConfig(tp.TypedDict, total=False):
    """Configuration for the Mapper network."""
    input_dim: int
    dim: int
    num_layers: int
    num_heads: int
    attn_dropout: float
    ff_dropout: float
    max_seq_len: int
    use_scalenorm: bool
    rotary_pos_emb: bool


def build_mapper(config: MapperConfig) -> Mapper:
    """Build a Mapper from config."""
    return Mapper(**config)
