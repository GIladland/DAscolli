# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Data loading and processing for T5 Mapping.

This module provides:
1. Functions to encode MEG data with the brain encoder
2. Dataset class for training the mapper
3. Collate functions for batching
"""

import typing as tp
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import T5Tokenizer

import neuralset as ns
from neuralset.dataloader import SegmentData


class BrainEncoderWrapper:
    """
    Wraps brain encoder and optional transformer to produce word embeddings
    from MEG data.
    """

    def __init__(
        self,
        brain_model: nn.Module,
        transformer: nn.Module | None = None,
        device: str = "cuda",
    ):
        self.brain_model = brain_model
        self.transformer = transformer
        self.device = device

    @torch.no_grad()
    def encode_batch(
        self,
        batch: SegmentData,
    ) -> torch.Tensor:
        """
        Encode a batch of MEG segments to word embeddings.
        
        Args:
            batch: SegmentData containing neuro data and subject info
        
        Returns:
            Word embeddings tensor of shape (batch_size, embed_dim)
        """
        x = batch.data["neuro"].to(self.device)
        subject_ids = batch.data.get("subject_id")
        if subject_ids is not None:
            subject_ids = subject_ids.to(self.device)
        channel_positions = batch.data.get("channel_positions")
        if channel_positions is not None:
            channel_positions = channel_positions.to(self.device)

        # Forward through brain model
        model_name = self.brain_model.__class__.__name__
        if "SimpleConv" in model_name:
            y_pred = self.brain_model(x, subject_ids, channel_positions)
        elif model_name == "EEGNet":
            y_pred = self.brain_model(x)
        elif model_name in ["LinearModel"]:
            y_pred = self.brain_model(x, subject_ids)
        else:
            raise ValueError(f"Unknown model {model_name}")

        # Handle 3D output
        if len(y_pred.shape) == 3:
            y_pred = y_pred.reshape(y_pred.shape[0], -1)

        # Normalize
        y_pred = y_pred / y_pred.norm(dim=1, keepdim=True)

        return y_pred

    @torch.no_grad()
    def encode_sentence(
        self,
        word_embeddings: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Apply transformer to word embeddings within a sentence (if transformer exists).
        
        Args:
            word_embeddings: Word embeddings of shape (batch, seq_len, embed_dim)
            mask: Padding mask of shape (batch, seq_len)
        
        Returns:
            Contextualized word embeddings of same shape
        """
        if self.transformer is None:
            return word_embeddings

        # Transformer expects (batch, seq_len, dim)
        out = self.transformer(word_embeddings, mask=mask)
        
        # Normalize output
        out = out / out.norm(dim=-1, keepdim=True)
        
        return out


def group_segments_by_sentence(
    segments: list,
) -> dict[str, list]:
    """
    Group segments by their sentence/sequence ID.
    
    Returns:
        Dictionary mapping sentence_uid to list of (segment, index) tuples
    """
    sentence_dict = defaultdict(list)
    for idx, segment in enumerate(segments):
        trigger = segment._trigger
        sentence_uid = f"{trigger['sequence_id']}_{trigger['timeline']}"
        sentence_dict[sentence_uid].append((segment, idx))
    return dict(sentence_dict)


class T5MappingDataset(Dataset):
    """
    Dataset for T5 Mapping training.
    
    Each item contains:
    - brain_embeddings: Word embeddings from brain encoder for a sentence
    - brain_mask: Padding mask for brain embeddings
    - labels: Target token IDs
    - target_text: Original target sentence text
    """

    def __init__(
        self,
        brain_embeddings: list[torch.Tensor],
        target_sentences: list[str],
        t5_tokenizer: T5Tokenizer,
        max_target_length: int = 128,
    ):
        """
        Args:
            brain_embeddings: List of tensors, each of shape (seq_len, embed_dim)
            target_sentences: List of target sentence strings
            t5_tokenizer: T5 tokenizer for encoding target sentences
            max_target_length: Maximum length for target tokenization
        """
        assert len(brain_embeddings) == len(target_sentences)
        
        self.brain_embeddings = brain_embeddings
        self.target_sentences = target_sentences
        self.t5_tokenizer = t5_tokenizer
        self.max_target_length = max_target_length

    def __len__(self) -> int:
        return len(self.brain_embeddings)

    def __getitem__(self, idx: int) -> dict[str, tp.Any]:
        brain_emb = self.brain_embeddings[idx]
        target_text = self.target_sentences[idx]
        
        # Tokenize target
        target_encoding = self.t5_tokenizer(
            target_text,
            max_length=self.max_target_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        return {
            "brain_embeddings": brain_emb,
            "labels": target_encoding["input_ids"].squeeze(0),
            "decoder_attention_mask": target_encoding["attention_mask"].squeeze(0),
            "target_text": target_text,
        }


def collate_t5_mapping(
    batch: list[dict[str, tp.Any]],
) -> dict[str, torch.Tensor | list[str]]:
    """
    Collate function for T5MappingDataset.
    
    Pads brain embeddings to same length within batch.
    """
    # Get max sequence length for brain embeddings
    max_brain_len = max(item["brain_embeddings"].shape[0] for item in batch)
    embed_dim = batch[0]["brain_embeddings"].shape[1]
    
    batch_size = len(batch)
    
    # Prepare tensors
    brain_embeddings = torch.zeros(batch_size, max_brain_len, embed_dim)
    brain_mask = torch.ones(batch_size, max_brain_len, dtype=torch.bool)  # True = padding
    labels = torch.stack([item["labels"] for item in batch])
    decoder_attention_mask = torch.stack([item["decoder_attention_mask"] for item in batch])
    target_texts = [item["target_text"] for item in batch]
    
    # Fill in brain embeddings and mask
    for i, item in enumerate(batch):
        seq_len = item["brain_embeddings"].shape[0]
        brain_embeddings[i, :seq_len] = item["brain_embeddings"]
        brain_mask[i, :seq_len] = False  # Valid tokens
    
    return {
        "brain_embeddings": brain_embeddings,
        "brain_mask": brain_mask,
        "labels": labels,
        "decoder_attention_mask": decoder_attention_mask,
        "target_texts": target_texts,
    }


@torch.no_grad()
def precompute_brain_embeddings(
    brain_encoder: BrainEncoderWrapper,
    data_loader: DataLoader,
    use_transformer: bool = True,
    device: str = "cuda",
) -> tuple[list[torch.Tensor], list[str]]:
    """
    Precompute brain embeddings for all sentences in a data loader.
    
    Args:
        brain_encoder: BrainEncoderWrapper instance
        data_loader: DataLoader with neuralset SegmentDataset
        use_transformer: Whether to apply transformer for contextualization
        device: Device for computation
    
    Returns:
        Tuple of:
        - List of brain embedding tensors, each of shape (seq_len, embed_dim)
        - List of target sentence strings
    """
    all_embeddings = []
    all_word_embeddings = []
    all_sentence_uids = []
    all_sentences = []
    
    print("Encoding MEG data with brain encoder...")
    
    for batch in data_loader:
        # Get word embeddings for each word in the batch
        word_embeddings = brain_encoder.encode_batch(batch)  # (batch_size, embed_dim)
        
        # Get sentence UIDs and text for each segment
        for i, segment in enumerate(batch.segments):
            trigger = segment._trigger
            sentence_uid = f"{trigger['sequence_id']}_{trigger['timeline']}"
            sentence_text = trigger.get("sentence", "")
            
            all_word_embeddings.append(word_embeddings[i].cpu())
            all_sentence_uids.append(sentence_uid)
            all_sentences.append(sentence_text)
    
    # Group by sentence
    sentence_groups = defaultdict(list)
    sentence_texts = {}
    
    for i, uid in enumerate(all_sentence_uids):
        sentence_groups[uid].append(all_word_embeddings[i])
        if uid not in sentence_texts:
            sentence_texts[uid] = all_sentences[i]
    
    # Stack word embeddings per sentence
    print(f"Grouping {len(all_word_embeddings)} words into {len(sentence_groups)} sentences...")
    
    for uid in sentence_groups:
        word_embs = torch.stack(sentence_groups[uid])  # (seq_len, embed_dim)
        
        # Apply transformer if available
        if use_transformer and brain_encoder.transformer is not None:
            word_embs = word_embs.unsqueeze(0).to(device)  # (1, seq_len, embed_dim)
            word_embs = brain_encoder.encode_sentence(word_embs)
            word_embs = word_embs.squeeze(0).cpu()  # (seq_len, embed_dim)
        
        all_embeddings.append(word_embs)
    
    # Get corresponding sentence texts
    target_sentences = [sentence_texts[uid] for uid in sentence_groups]
    
    print(f"Precomputed embeddings for {len(all_embeddings)} sentences")
    
    return all_embeddings, target_sentences


def create_t5_mapping_dataloaders(
    brain_encoder: BrainEncoderWrapper,
    train_loader: DataLoader,
    val_loader: DataLoader,
    t5_tokenizer: T5Tokenizer,
    batch_size: int = 32,
    num_workers: int = 4,
    max_target_length: int = 128,
    device: str = "cuda",
) -> tuple[DataLoader, DataLoader]:
    """
    Create T5 mapping dataloaders from neuralset dataloaders.
    
    Args:
        brain_encoder: BrainEncoderWrapper instance
        train_loader: Training dataloader from neuralset
        val_loader: Validation dataloader from neuralset  
        t5_tokenizer: T5 tokenizer
        batch_size: Batch size for T5 mapping training
        num_workers: Number of dataloader workers
        max_target_length: Max target sequence length
        device: Device for brain encoding
    
    Returns:
        Tuple of (train_dataloader, val_dataloader)
    """
    # Precompute brain embeddings for train and val
    train_embeddings, train_sentences = precompute_brain_embeddings(
        brain_encoder, train_loader, device=device
    )
    val_embeddings, val_sentences = precompute_brain_embeddings(
        brain_encoder, val_loader, device=device
    )
    
    # Create datasets
    train_dataset = T5MappingDataset(
        train_embeddings, train_sentences, t5_tokenizer, max_target_length
    )
    val_dataset = T5MappingDataset(
        val_embeddings, val_sentences, t5_tokenizer, max_target_length
    )
    
    # Create dataloaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_t5_mapping,
        pin_memory=True,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_t5_mapping,
        pin_memory=True,
    )
    
    return train_dataloader, val_dataloader
