"""
Data utilities: Placeholder brain encoder, dataset, and collate function.
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from .config import DataConfig


class PlaceholderBrainEncoder(nn.Module):
    """
    Placeholder brain encoder that returns random embeddings.

    This will be replaced with a real brain encoder (e.g., d'Ascoli's encoder)
    that processes actual neural recordings.
    """

    def __init__(self, output_dim: int = 1024):
        super().__init__()
        self.output_dim = output_dim

        # Dummy parameter so the module shows up in model
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(
        self,
        batch_size: int,
        seq_len: int,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """
        Generate random brain embeddings for testing.

        Args:
            batch_size: Number of samples in batch.
            seq_len: Number of brain embedding positions (e.g., n_words).
            device: Device to create tensor on.

        Returns:
            Random embeddings. Shape: (batch_size, seq_len, output_dim)
        """
        if device is None:
            device = self.dummy.device

        # Generate random embeddings
        embeddings = torch.randn(batch_size, seq_len, self.output_dim, device=device)

        # Normalize for stability (similar to what a real encoder might do)
        embeddings = F.normalize(embeddings, dim=-1)

        return embeddings


class PlaceholderBrainDataset(Dataset):
    """
    Placeholder dataset that generates random brain-text pairs.

    Each sample contains:
    - brain_embeddings: Random tensor of shape (brain_seq_len, brain_dim)
    - target_text: A dummy sentence
    - prompt: The fixed prompt template

    This will be replaced with a real dataset loading actual brain recordings
    and their corresponding transcriptions.
    """

    def __init__(
        self,
        tokenizer,
        config: Optional[DataConfig] = None,
        num_samples: int = 1000,
        brain_dim: int = 1024,
        brain_seq_len_range: tuple = (5, 50),
        split: str = "train",
    ):
        """
        Args:
            tokenizer: HuggingFace tokenizer.
            config: Data configuration.
            num_samples: Number of samples in dataset.
            brain_dim: Dimension of brain embeddings.
            brain_seq_len_range: (min, max) range for brain sequence length.
            split: Dataset split ("train", "val", "test").
        """
        self.tokenizer = tokenizer
        self.config = config or DataConfig()
        self.num_samples = num_samples
        self.brain_dim = brain_dim
        self.brain_seq_len_range = brain_seq_len_range
        self.split = split

        # Generate dummy target texts
        self.texts = self._generate_dummy_texts()
        self.prompt = self.config.prompt_template

    def _generate_dummy_texts(self) -> List[str]:
        """Generate placeholder target sentences."""
        templates = [
            "The quick brown fox jumps over the lazy dog.",
            "I walked to the store to buy some groceries.",
            "The weather today is sunny and warm.",
            "She played the piano beautifully at the concert.",
            "He cooked dinner for the whole family last night.",
            "The cat sat on the windowsill watching birds.",
            "They went hiking in the mountains last weekend.",
            "The book on the table belongs to my sister.",
            "We celebrated her birthday with a surprise party.",
            "The train arrived at the station on time.",
        ]

        texts = []
        for i in range(self.num_samples):
            template = templates[i % len(templates)]
            # Add some variation
            texts.append(f"{template} Sample {i}.")

        return texts

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.

        Returns:
            Dictionary containing:
            - input_ids: Tokenized prompt + target (for teacher forcing)
            - brain_embeddings: Random brain embeddings
            - prompt_length: Length of the prompt tokens (for loss masking)
            - brain_seq_len: Length of brain sequence
        """
        # Random brain sequence length within range
        brain_seq_len = torch.randint(
            self.brain_seq_len_range[0],
            self.brain_seq_len_range[1] + 1,
            (1,),
        ).item()

        # Random brain embeddings
        brain_embeddings = torch.randn(brain_seq_len, self.brain_dim)
        brain_embeddings = F.normalize(brain_embeddings, dim=-1)

        # Get target text
        target_text = self.texts[idx]

        # Tokenize prompt + target together
        full_text = self.prompt + " " + target_text
        encoding = self.tokenizer(
            full_text,
            max_length=self.config.max_text_length,
            truncation=True,
            padding=False,
            return_tensors="pt",
        )

        # Tokenize just the prompt to get its length
        prompt_encoding = self.tokenizer(
            self.prompt + " ",
            add_special_tokens=True,
            return_tensors="pt",
        )
        prompt_length = prompt_encoding["input_ids"].size(1)

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "brain_embeddings": brain_embeddings,
            "prompt_length": prompt_length,
            "brain_seq_len": brain_seq_len,
            "target_text": target_text,
        }


def collate_brain_batch(
    batch: List[Dict[str, torch.Tensor]],
    pad_token_id: int,
) -> Dict[str, torch.Tensor]:
    """
    Collate function for batching brain-text samples.

    Handles variable-length sequences by padding:
    - Text sequences padded to max length in batch
    - Brain sequences padded to max length in batch

    Args:
        batch: List of samples from dataset.
        pad_token_id: Token ID for padding text sequences.

    Returns:
        Batched dictionary with:
        - input_ids: (batch, max_text_len)
        - attention_mask: (batch, max_text_len)
        - brain_embeddings: (batch, max_brain_len, brain_dim)
        - brain_attention_mask: (batch, max_brain_len)
        - prompt_lengths: (batch,)
        - labels: (batch, max_text_len) - same as input_ids for LM loss
    """
    # Separate components
    input_ids_list = [item["input_ids"] for item in batch]
    brain_list = [item["brain_embeddings"] for item in batch]
    prompt_lengths = torch.tensor([item["prompt_length"] for item in batch])

    # Pad text sequences
    input_ids = pad_sequence(
        input_ids_list,
        batch_first=True,
        padding_value=pad_token_id,
    )
    attention_mask = (input_ids != pad_token_id).long()

    # Pad brain sequences
    max_brain_len = max(b.size(0) for b in brain_list)
    brain_dim = brain_list[0].size(1)

    brain_embeddings = torch.zeros(len(batch), max_brain_len, brain_dim)
    brain_attention_mask = torch.zeros(len(batch), max_brain_len)

    for i, brain in enumerate(brain_list):
        seq_len = brain.size(0)
        brain_embeddings[i, :seq_len] = brain
        brain_attention_mask[i, :seq_len] = 1.0

    # Labels are same as input_ids (shifted internally during loss computation)
    labels = input_ids.clone()
    # Mask out padding in labels
    labels[labels == pad_token_id] = -100

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "brain_embeddings": brain_embeddings,
        "brain_attention_mask": brain_attention_mask,
        "prompt_lengths": prompt_lengths,
        "labels": labels,
    }


def create_dataloader(
    tokenizer,
    config: Optional[DataConfig] = None,
    batch_size: int = 4,
    split: str = "train",
    num_workers: int = 0,
) -> DataLoader:
    """
    Create a DataLoader for training or validation.

    Args:
        tokenizer: HuggingFace tokenizer.
        config: Data configuration.
        batch_size: Batch size.
        split: Dataset split ("train" or "val").
        num_workers: Number of data loading workers.

    Returns:
        DataLoader instance.
    """
    config = config or DataConfig()

    num_samples = config.num_train_samples if split == "train" else config.num_val_samples

    dataset = PlaceholderBrainDataset(
        tokenizer=tokenizer,
        config=config,
        num_samples=num_samples,
        split=split,
    )

    # Get pad token id from tokenizer
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        collate_fn=lambda batch: collate_brain_batch(batch, pad_token_id),
        pin_memory=config.pin_memory,
    )

    return dataloader
