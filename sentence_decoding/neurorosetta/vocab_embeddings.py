"""
Vocabulary embedding cache for T5-to-Llama mapping.

Pre-computes and caches T5 and Llama embeddings for all unique words in the dataset.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


class VocabularyEmbeddingCache:
    """
    Pre-computes and caches T5-large and Llama (layer 20) embeddings
    for all unique words in the dataset vocabulary.

    The T5 embeddings match the training targets of the brain encoder,
    while the Llama embeddings are used for the soft vocabulary lookup
    that maps brain embeddings to Llama space.
    """

    def __init__(
        self,
        cache_dir: str,
        t5_model_name: str = "t5-large",
        llama_model_name: str = "meta-llama/Llama-3.1-8B",
        t5_layer: float = 0.5,
        llama_layer: int = 20,
        device: str = "cuda",
    ):
        """
        Initialize the vocabulary embedding cache.

        Args:
            cache_dir: Directory to store cached embeddings.
            t5_model_name: T5 model for computing target embeddings.
            llama_model_name: Llama model for layer-20 embeddings.
            t5_layer: Layer fraction for T5 (0.5 = layer 12 for T5-large).
            llama_layer: Layer index for Llama embeddings.
            device: Device for computation.
        """
        self.cache_dir = Path(cache_dir)
        self.t5_model_name = t5_model_name
        self.llama_model_name = llama_model_name
        self.t5_layer = t5_layer
        self.llama_layer = llama_layer
        self.device = device

        # Will be populated
        self.vocabulary: List[str] = []
        self.word_to_idx: Dict[str, int] = {}
        self.t5_embeddings: Optional[torch.Tensor] = None
        self.llama_embeddings: Optional[torch.Tensor] = None

    def build_vocabulary(self, events_df) -> Set[str]:
        """
        Extract unique words from train/val/test data.

        Args:
            events_df: DataFrame with 'text' column containing words.

        Returns:
            Set of unique lowercase words.
        """
        words = set()
        for text in events_df["text"].dropna():
            if isinstance(text, str) and text.strip():
                words.add(text.lower().strip())
        return words

    def compute_t5_embeddings(self, words: List[str]) -> torch.Tensor:
        """
        Compute T5 embeddings matching the brain encoder training targets.

        Uses the same layer selection and token aggregation as HuggingFaceText.

        Args:
            words: List of vocabulary words.

        Returns:
            Tensor of shape (vocab_size, embedding_dim).
        """
        from transformers import AutoModelForTextEncoding, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            self.t5_model_name, truncation_side="left"
        )
        model = AutoModelForTextEncoding.from_pretrained(self.t5_model_name)
        model = model.to(self.device)
        model.eval()

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        embeddings = []
        batch_size = 32

        for i in tqdm(range(0, len(words), batch_size), desc="Computing T5 embeddings"):
            batch_words = words[i : i + batch_size]

            inputs = tokenizer(
                batch_words,
                return_tensors="pt",
                padding=True,
                truncation=True,
                add_special_tokens=False,
            ).to(self.device)

            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True)
                hidden_states = torch.stack(outputs.hidden_states)

                # Select layer (same as HuggingFaceText.aggregate_layers)
                n_layers = hidden_states.shape[0]
                layer_idx = int(self.t5_layer * n_layers - 1e-6)
                layer_hidden = hidden_states[layer_idx]

                # Average over non-padding tokens (mean aggregation)
                attention_mask = inputs["attention_mask"]
                masked_hidden = layer_hidden * attention_mask.unsqueeze(-1)
                word_embs = masked_hidden.sum(dim=1) / attention_mask.sum(
                    dim=1, keepdim=True
                ).clamp(min=1)

                embeddings.append(word_embs.cpu())

        # Clear GPU memory
        del model
        torch.cuda.empty_cache()

        return torch.cat(embeddings, dim=0)

    def compute_llama_embeddings(self, words: List[str]) -> torch.Tensor:
        """
        Compute Llama layer-20 embeddings for vocabulary words.

        For multi-token words, averages the token embeddings.

        Args:
            words: List of vocabulary words.

        Returns:
            Tensor of shape (vocab_size, 4096).
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.llama_model_name)
        model = AutoModelForCausalLM.from_pretrained(
            self.llama_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        model.eval()

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        embeddings = []
        batch_size = 16

        for i in tqdm(
            range(0, len(words), batch_size), desc="Computing Llama embeddings"
        ):
            batch_words = words[i : i + batch_size]

            inputs = tokenizer(
                batch_words,
                return_tensors="pt",
                padding=True,
                truncation=True,
                add_special_tokens=False,
            ).to(model.device)

            with torch.no_grad():
                outputs = model(
                    **inputs,
                    output_hidden_states=True,
                )
                # hidden_states[0] is embedding layer, [1] is layer 0, etc.
                # Layer 20 is at index 21
                layer_hidden = outputs.hidden_states[self.llama_layer + 1]

                # Average over non-padding tokens
                attention_mask = inputs["attention_mask"]
                masked_hidden = layer_hidden * attention_mask.unsqueeze(-1)
                word_embs = masked_hidden.sum(dim=1) / attention_mask.sum(
                    dim=1, keepdim=True
                ).clamp(min=1)

                # Convert to float32 for storage
                embeddings.append(word_embs.float().cpu())

        # Clear GPU memory
        del model
        torch.cuda.empty_cache()

        return torch.cat(embeddings, dim=0)

    def save(self) -> None:
        """Save embeddings and vocabulary to disk."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Save vocabulary mapping
        with open(self.cache_dir / "vocabulary.json", "w") as f:
            json.dump(
                {
                    "words": self.vocabulary,
                    "t5_model": self.t5_model_name,
                    "llama_model": self.llama_model_name,
                    "t5_layer": self.t5_layer,
                    "llama_layer": self.llama_layer,
                },
                f,
            )

        # Save embeddings as numpy for efficient loading
        np.save(self.cache_dir / "t5_embeddings.npy", self.t5_embeddings.numpy())
        np.save(self.cache_dir / "llama_embeddings.npy", self.llama_embeddings.numpy())

    def load(self) -> bool:
        """
        Load cached embeddings if they exist.

        Returns:
            True if cache was loaded, False if cache doesn't exist.
        """
        vocab_path = self.cache_dir / "vocabulary.json"
        t5_path = self.cache_dir / "t5_embeddings.npy"
        llama_path = self.cache_dir / "llama_embeddings.npy"

        if not all(p.exists() for p in [vocab_path, t5_path, llama_path]):
            return False

        with open(vocab_path) as f:
            meta = json.load(f)

        # Verify cache matches configuration
        if meta["t5_model"] != self.t5_model_name:
            print(
                f"Cache T5 model mismatch: {meta['t5_model']} vs {self.t5_model_name}"
            )
            return False
        if meta["llama_model"] != self.llama_model_name:
            print(
                f"Cache Llama model mismatch: {meta['llama_model']} vs {self.llama_model_name}"
            )
            return False
        if meta["llama_layer"] != self.llama_layer:
            print(
                f"Cache Llama layer mismatch: {meta['llama_layer']} vs {self.llama_layer}"
            )
            return False

        self.vocabulary = meta["words"]
        self.word_to_idx = {w: i for i, w in enumerate(self.vocabulary)}
        self.t5_embeddings = torch.from_numpy(np.load(t5_path))
        self.llama_embeddings = torch.from_numpy(np.load(llama_path))

        return True

    def prepare(self, events_df) -> None:
        """
        Build or load vocabulary embeddings.

        Args:
            events_df: DataFrame with 'text' column containing words.
        """
        if self.load():
            print(f"Loaded cached vocabulary embeddings: {len(self.vocabulary)} words")
            return

        # Build vocabulary
        vocab_set = self.build_vocabulary(events_df)
        self.vocabulary = sorted(list(vocab_set))
        self.word_to_idx = {w: i for i, w in enumerate(self.vocabulary)}

        print(f"Built vocabulary with {len(self.vocabulary)} unique words")

        # Compute embeddings
        self.t5_embeddings = self.compute_t5_embeddings(self.vocabulary)
        self.llama_embeddings = self.compute_llama_embeddings(self.vocabulary)

        # Save cache
        self.save()
        print(f"Saved vocabulary embeddings to {self.cache_dir}")

    def get_normalized_t5_embeddings(self) -> torch.Tensor:
        """Get L2-normalized T5 embeddings for cosine similarity."""
        return F.normalize(self.t5_embeddings, p=2, dim=1)
