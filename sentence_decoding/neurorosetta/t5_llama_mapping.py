"""
T5-to-Llama embedding mapping layer.

Maps T5-aligned brain embeddings to Llama embedding space using soft vocabulary lookup.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class T5ToLlamaMapping(nn.Module):
    """
    Maps brain embeddings (trained against T5) to Llama embedding space.

    Algorithm:
    1. Compute cosine similarity between brain embedding and all T5 vocab embeddings
    2. Select top-K most similar words
    3. Softmax normalize the K similarities
    4. Compute weighted sum of corresponding Llama embeddings

    This creates a soft vocabulary lookup that translates the brain's
    T5-aligned representations into Llama's representation space.
    """

    def __init__(
        self,
        t5_vocab_embeddings: torch.Tensor,
        llama_vocab_embeddings: torch.Tensor,
        top_k: int = 32,
        temperature: float = 1.0,
        trainable_temperature: bool = False,
    ):
        """
        Initialize the T5-to-Llama mapping layer.

        Args:
            t5_vocab_embeddings: T5 embeddings for vocabulary words.
                Shape: (vocab_size, t5_dim) where t5_dim is typically 1024.
            llama_vocab_embeddings: Llama layer-20 embeddings for vocabulary words.
                Shape: (vocab_size, llama_dim) where llama_dim is typically 4096.
            top_k: Number of nearest neighbors to retrieve.
            temperature: Temperature for softmax normalization.
            trainable_temperature: Whether temperature should be learnable.
        """
        super().__init__()

        self.top_k = top_k
        self.vocab_size = t5_vocab_embeddings.shape[0]

        # Store vocabulary embeddings as buffers (not parameters - they're frozen)
        # L2-normalize T5 embeddings for cosine similarity
        t5_normalized = F.normalize(t5_vocab_embeddings.float(), p=2, dim=1)
        self.register_buffer("t5_vocab_embeddings", t5_normalized)
        self.register_buffer("llama_vocab_embeddings", llama_vocab_embeddings.float())

        # Temperature for softmax (optionally learnable)
        if trainable_temperature:
            self.temperature = nn.Parameter(torch.tensor(temperature))
        else:
            self.register_buffer("temperature", torch.tensor(temperature))

        # Output dimension
        self._output_dim = llama_vocab_embeddings.shape[1]

    @property
    def output_dim(self) -> int:
        """Get the output embedding dimension."""
        return self._output_dim

    def forward(
        self,
        brain_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Map brain embeddings to Llama space via soft vocabulary lookup.

        Args:
            brain_embeddings: L2-normalized brain embeddings from FrozenBrainEncoder.
                Shape: (batch, seq_len, brain_dim) for sentences or (batch, brain_dim) for words.

        Returns:
            Llama-aligned embeddings.
                Shape: (batch, seq_len, llama_dim) or (batch, llama_dim).
        """
        # Handle both 2D and 3D inputs
        if brain_embeddings.dim() == 2:
            brain_embeddings = brain_embeddings.unsqueeze(1)
            squeeze_output = True
        else:
            squeeze_output = False

        batch_size, seq_len, brain_dim = brain_embeddings.shape

        # Flatten for batch processing
        brain_flat = brain_embeddings.view(-1, brain_dim)

        # L2-normalize brain embeddings (should already be normalized, but ensure)
        brain_normalized = F.normalize(brain_flat.float(), p=2, dim=1)

        # Compute cosine similarity with all T5 vocab embeddings
        # (batch*seq, brain_dim) @ (brain_dim, vocab_size) -> (batch*seq, vocab_size)
        similarities = torch.mm(brain_normalized, self.t5_vocab_embeddings.t())

        # Get top-K most similar words
        top_k_values, top_k_indices = torch.topk(similarities, self.top_k, dim=1)

        # Softmax normalize the top-K similarities
        top_k_weights = F.softmax(top_k_values / self.temperature, dim=1)

        # Gather the corresponding Llama embeddings
        # llama_vocab_embeddings: (vocab_size, llama_dim)
        # top_k_indices: (batch*seq, top_k)
        # Result: (batch*seq, top_k, llama_dim)
        top_k_llama = self.llama_vocab_embeddings[top_k_indices]

        # Weighted sum of Llama embeddings
        # (batch*seq, top_k, 1) * (batch*seq, top_k, llama_dim) -> sum -> (batch*seq, llama_dim)
        output = (top_k_weights.unsqueeze(-1) * top_k_llama).sum(dim=1)

        # Reshape back to original dimensions
        output = output.view(batch_size, seq_len, self._output_dim)

        if squeeze_output:
            output = output.squeeze(1)

        return output

    def get_nearest_words(
        self,
        brain_embeddings: torch.Tensor,
        word_list: List[str],
        n_words: int = 5,
    ) -> List[List[Tuple[str, float]]]:
        """
        Get the nearest vocabulary words for each brain embedding (for debugging).

        Args:
            brain_embeddings: Brain embeddings. Shape: (batch, brain_dim)
            word_list: List of vocabulary words matching t5_vocab_embeddings order.
            n_words: Number of nearest words to return.

        Returns:
            List of lists of (word, similarity) tuples for each embedding.
        """
        brain_normalized = F.normalize(brain_embeddings.float(), p=2, dim=1)
        similarities = torch.mm(brain_normalized, self.t5_vocab_embeddings.t())

        results = []
        for i in range(brain_embeddings.shape[0]):
            top_k_values, top_k_indices = torch.topk(similarities[i], n_words)
            words_and_sims = [
                (word_list[idx.item()], val.item())
                for idx, val in zip(top_k_indices, top_k_values)
            ]
            results.append(words_and_sims)

        return results

    def get_top_k_info(
        self,
        brain_embeddings: torch.Tensor,
        word_list: List[str],
    ) -> Tuple[List[List[str]], torch.Tensor]:
        """
        Get the top-K words and their weights for each brain embedding.

        Useful for understanding what the mapping is doing.

        Args:
            brain_embeddings: Brain embeddings. Shape: (batch, brain_dim)
            word_list: List of vocabulary words.

        Returns:
            Tuple of:
            - List of lists of top-K words for each embedding
            - Tensor of weights. Shape: (batch, top_k)
        """
        brain_normalized = F.normalize(brain_embeddings.float(), p=2, dim=1)
        similarities = torch.mm(brain_normalized, self.t5_vocab_embeddings.t())

        top_k_values, top_k_indices = torch.topk(similarities, self.top_k, dim=1)
        top_k_weights = F.softmax(top_k_values / self.temperature, dim=1)

        words_lists = []
        for i in range(brain_embeddings.shape[0]):
            words = [word_list[idx.item()] for idx in top_k_indices[i]]
            words_lists.append(words)

        return words_lists, top_k_weights
