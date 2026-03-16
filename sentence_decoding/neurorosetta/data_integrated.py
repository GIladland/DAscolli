"""
Integrated dataset that connects neuralset data pipeline with NeuroRosetta LLM training.

This module provides dataset and collator classes that:
1. Use neuralset's data pipeline for loading neural recordings
2. Group data by sentences for cross-attention
3. Run the frozen brain encoder to extract embeddings
4. Tokenize target text for LLM training
"""

import os
from collections import defaultdict
from typing import Dict, List, Optional, Any

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

import neuralset as ns
from neuralset.segments import Segment


class NeuroRosettaDataset(Dataset):
    """
    Dataset for brain-to-text training that integrates neuralset with NeuroRosetta.

    This dataset:
    1. Groups neural segments by sentence (using timeline + sequence_id)
    2. Returns all word-level neural data for each sentence
    3. Associates each sentence with its transcription

    The actual brain encoding happens in the collator to allow batching
    before running the encoder (more efficient GPU usage).
    """

    def __init__(
        self,
        segments: List[Segment],
        features: Dict[str, Any],
        prompt_template: str = "Transcribe the neural recording:",
        max_text_length: int = 256,
    ):
        """
        Initialize the dataset.

        Args:
            segments: List of neuralset Segments (word-level).
            features: Dictionary of feature extractors (neuro, feature, subject_id, etc.).
            prompt_template: Prompt template for the LLM.
            max_text_length: Maximum text length in tokens.
        """
        self.segments = segments
        self.features = features
        self.prompt_template = prompt_template
        self.max_text_length = max_text_length

        # Group segments by sentence
        self.sentence_groups = self._group_segments_by_sentence()
        self.sentence_keys = list(self.sentence_groups.keys())

    def _group_segments_by_sentence(self) -> Dict[str, List[Segment]]:
        """
        Group segments by sentence using (timeline, sequence_id).

        Returns:
            Dictionary mapping sentence key to list of segments.
        """
        grouped = defaultdict(list)

        for segment in self.segments:
            trigger = segment._trigger
            # Create unique key for each sentence
            timeline = trigger.get("timeline", "")
            sequence_id = trigger.get("sequence_id", "")
            key = f"{timeline}_{sequence_id}"
            grouped[key].append(segment)

        # Sort words within each sentence by their position
        for key in grouped:
            grouped[key].sort(
                key=lambda s: (
                    s._trigger.get("wordidx", 0)
                    if "wordidx" in s._trigger
                    else s.start
                )
            )

        return dict(grouped)

    def __len__(self) -> int:
        return len(self.sentence_keys)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single sentence with all its word-level neural data.

        Returns:
            Dictionary containing:
            - neuro_list: List of neural data tensors, one per word
            - subject_ids: Subject IDs for each word
            - channel_positions: Channel position information
            - sentence_text: The full sentence transcription
            - word_texts: List of individual word texts
            - n_words: Number of words in the sentence
        """
        sentence_key = self.sentence_keys[idx]
        word_segments = self.sentence_groups[sentence_key]

        neuro_list = []
        subject_ids = []
        word_texts = []

        for segment in word_segments:
            # Extract neural data for this word
            segment_data = ns.SegmentDataset(
                self.features,
                [segment],
                remove_incomplete_segments=False,
            )

            if len(segment_data) == 0:
                continue

            # Get the data for this segment
            data = segment_data[0]

            # SegmentDataset adds a batch dimension, so squeeze it out
            neuro = data.data["neuro"]
            if neuro.dim() == 3 and neuro.shape[0] == 1:
                neuro = neuro.squeeze(0)  # Remove batch dim: (1, C, T) -> (C, T)
            neuro_list.append(neuro)
            
            if "subject_id" in data.data:
                subject_ids.append(data.data["subject_id"])

            # Get word text from trigger
            word_text = segment._trigger.get("text", "")
            word_texts.append(word_text)

        # Build sentence text from words
        sentence_text = " ".join(word_texts)

        # Get channel positions (same for all words in sentence)
        channel_positions = None
        if neuro_list and "channel_positions" in self.features:
            # Channel positions are typically the same for all segments
            segment_data = ns.SegmentDataset(
                self.features,
                [word_segments[0]],
                remove_incomplete_segments=False,
            )
            if len(segment_data) > 0:
                data = segment_data[0]
                if "channel_positions" in data.data:
                    channel_positions = data.data["channel_positions"]
                    # SegmentDataset adds a batch dimension, squeeze it out
                    if channel_positions.dim() == 3 and channel_positions.shape[0] == 1:
                        channel_positions = channel_positions.squeeze(0)  # (1, C, D) -> (C, D)

        return {
            "neuro_list": neuro_list,
            "subject_ids": torch.tensor(subject_ids) if subject_ids else None,
            "channel_positions": channel_positions,
            "sentence_text": sentence_text,
            "word_texts": word_texts,
            "n_words": len(neuro_list),
        }


class NeuroRosettaCollator:
    """
    Collate function that:
    1. Collects raw neural data (no CUDA operations!)
    2. Tokenizes and pads text sequences
    3. Creates attention masks for text

    The brain encoding is deferred to the Lightning module to avoid
    CUDA multiprocessing issues with DataLoader workers.
    """

    def __init__(
        self,
        tokenizer,
        prompt_template: str = "Transcribe the neural recording ({n_words} words):",
        max_text_length: int = 256,
    ):
        """
        Initialize the collator.

        Args:
            tokenizer: HuggingFace tokenizer for the LLM.
            prompt_template: Prompt template prepended to each target.
            max_text_length: Maximum text length in tokens.
        """
        self.tokenizer = tokenizer
        self.prompt_template = prompt_template
        self.max_text_length = max_text_length

        # Get pad token id
        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = tokenizer.eos_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Collate a batch of sentences.

        Args:
            batch: List of samples from NeuroRosettaDataset.

        Returns:
            Batched dictionary with:
            - neuro_list: List of lists of neural tensors (one list per sentence)
            - subject_ids: List of subject ID tensors
            - channel_positions: List of channel position data
            - input_ids: (batch, max_text_len)
            - attention_mask: (batch, max_text_len)
            - prompt_lengths: (batch,)
        """
        neuro_list = []
        subject_ids_list = []
        channel_positions_list = []
        input_ids_list = []
        prompt_lengths = []
        target_texts = []
        word_lists = []

        for item in batch:
            # Skip empty sentences
            if item["n_words"] == 0:
                continue

            # Collect raw neural data (no CUDA operations here!)
            neuro_list.append(item["neuro_list"])
            subject_ids_list.append(item["subject_ids"])
            channel_positions_list.append(item["channel_positions"])
            word_lists.append(item["word_texts"])

            # Tokenize text
            target_text = item["sentence_text"]
            target_texts.append(target_text)

            # Format prompt with word count if placeholder is present
            n_words = item["n_words"]
            prompt = self.prompt_template.format(n_words=n_words) if "{n_words}" in self.prompt_template else self.prompt_template
            full_text = prompt + " " + target_text

            encoding = self.tokenizer(
                full_text,
                max_length=self.max_text_length,
                truncation=True,
                padding=False,
                return_tensors="pt",
            )
            input_ids_list.append(encoding["input_ids"].squeeze(0))

            # Get prompt length
            prompt_encoding = self.tokenizer(
                prompt + " ",
                add_special_tokens=True,
                return_tensors="pt",
            )
            prompt_lengths.append(prompt_encoding["input_ids"].size(1))

        # Handle empty batch
        if not neuro_list:
            raise ValueError("Empty batch after filtering")

        # Pad text sequences
        input_ids = pad_sequence(
            input_ids_list,
            batch_first=True,
            padding_value=self.pad_token_id,
        )
        attention_mask = (input_ids != self.pad_token_id).long()

        prompt_lengths = torch.tensor(prompt_lengths)

        return {
            "neuro_list": neuro_list,
            "subject_ids": subject_ids_list,
            "channel_positions": channel_positions_list,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "prompt_lengths": prompt_lengths,
            "target_texts": target_texts,
            "word_lists": word_lists,
        }


def create_integrated_dataloaders(
    data_config: Dict[str, Any],
    tokenizer,
    batch_size: int = 4,
    num_workers: int = 4,
    prompt_template: str = "Transcribe the neural recording:",
) -> Dict[str, DataLoader]:
    """
    Create train/val/test dataloaders using neuralset's data pipeline.

    Args:
        data_config: Data configuration dict (from sentence_decoding defaults).
        tokenizer: HuggingFace tokenizer for the LLM.
        batch_size: Training batch size.
        num_workers: Number of data loading workers.
        prompt_template: Prompt template for the LLM.

    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders.
    """
    # Import here to avoid circular imports
    from sentence_decoding.main import Data

    # Create Data object from config
    data = Data(**data_config)

    # Get events and loaders
    events = data.get_events()
    ns_loaders = data.get_loaders(events)

    # Extract features from the first loader
    train_loader = ns_loaders["train"]
    features = train_loader.dataset.features

    # Create collator (no CUDA operations - just tokenization)
    collator = NeuroRosettaCollator(
        tokenizer=tokenizer,
        prompt_template=prompt_template,
    )

    dataloaders = {}

    for split in ["train", "val", "test"]:
        ns_loader = ns_loaders[split]

        # Handle multiple datasets in val/test
        if isinstance(ns_loader, list):
            ns_loader = ns_loader[0]  # Use first dataset

        # Get segments from neuralset loader
        segments = ns_loader.dataset.segments

        # Create our dataset
        dataset = NeuroRosettaDataset(
            segments=segments,
            features=features,
            prompt_template=prompt_template,
        )

        # Debug: print dataset statistics
        print(f"\n[{split}] Dataset statistics:")
        print(f"  Raw segments (words): {len(segments)}")
        print(f"  Grouped sentences: {len(dataset)}")
        if segments:
            sample_trigger = segments[0]._trigger
            print(f"  Sample trigger keys: {list(sample_trigger.keys()) if isinstance(sample_trigger, dict) else type(sample_trigger)}")
            if isinstance(sample_trigger, dict):
                print(f"  Sample trigger: { {k: sample_trigger.get(k) for k in ['timeline', 'sequence_id', 'text', 'type']} }")
        # Show sentence size distribution
        sentence_sizes = [len(v) for v in dataset.sentence_groups.values()]
        if sentence_sizes:
            print(f"  Words per sentence: min={min(sentence_sizes)}, max={max(sentence_sizes)}, avg={sum(sentence_sizes)/len(sentence_sizes):.1f}")

        # Create dataloader
        dataloaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=True,
        )

    return dataloaders


def create_dataloaders_from_experiment(
    experiment_folder: str,
    tokenizer,
    batch_size: int = 4,
    num_workers: int = 4,
    prompt_template: str = "Transcribe the neural recording:",
) -> Dict[str, DataLoader]:
    """
    Create dataloaders using config from an existing experiment folder.

    This is useful when you want to use the same data configuration that
    was used to train the brain encoder.

    Args:
        experiment_folder: Path to experiment folder containing config.yaml.
        tokenizer: HuggingFace tokenizer for the LLM.
        batch_size: Training batch size.
        num_workers: Number of data loading workers.
        prompt_template: Prompt template for the LLM.

    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders.
    """
    import yaml
    from pathlib import Path

    config_path = Path(experiment_folder) / "config.yaml"
    with open(config_path) as f:
        config = yaml.unsafe_load(f)

    data_config = config["data"]

    return create_integrated_dataloaders(
        data_config=data_config,
        tokenizer=tokenizer,
        batch_size=batch_size,
        num_workers=num_workers,
        prompt_template=prompt_template,
    )
