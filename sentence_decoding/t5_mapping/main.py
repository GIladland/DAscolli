# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Main experiment file for T5 Mapping training.

This module provides the Experiment class that:
1. Loads a pre-trained brain encoder from checkpoint
2. Prepares MEG data and encodes it with the brain encoder
3. Trains a Mapper network to decode brain embeddings to text via T5
"""

import os
import typing as tp
from pathlib import Path

import lightning.pytorch as pl
import pydantic
import torch
torch.set_float32_matmul_precision('medium')
import wandb
import yaml
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader
from transformers import T5Tokenizer

import neuralset as ns
from neuralset.infra.task import TaskInfra

from sentence_decoding.main import Data
from sentence_decoding.utils import ShuffledSegmentDataset, ShuffleSentences

from .data import (
    BrainEncoderWrapper,
    create_t5_mapping_dataloaders,
)
from .mapper import Mapper, MapperConfig
from .pl_module import T5MappingModule, load_brain_encoder_from_checkpoint


class MapperModelConfig(pydantic.BaseModel):
    """Configuration for the Mapper network."""
    
    model_config = pydantic.ConfigDict(extra="forbid")
    
    input_dim: int = 1024  # T5-large hidden size
    dim: int = 1024
    num_layers: int = 4
    num_heads: int = 16
    attn_dropout: float = 0.1
    ff_dropout: float = 0.1
    max_seq_len: int = 512
    use_scalenorm: bool = True
    rotary_pos_emb: bool = False  # We add sinusoidal after, so disable rotary
    
    def build(self) -> Mapper:
        return Mapper(
            input_dim=self.input_dim,
            dim=self.dim,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            attn_dropout=self.attn_dropout,
            ff_dropout=self.ff_dropout,
            max_seq_len=self.max_seq_len,
            use_scalenorm=self.use_scalenorm,
            rotary_pos_emb=self.rotary_pos_emb,
        )


class TrainerConfig(pydantic.BaseModel):
    """Training configuration."""
    
    model_config = pydantic.ConfigDict(extra="forbid")
    
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    n_epochs: int = 100
    patience: int = 10
    monitor: str = "val_loss"
    batch_size: int = 32
    gradient_clip_val: float = 1.0
    fast_dev_run: bool = False
    
    # Generation config
    val_generate_samples: int = 5
    max_generation_length: int = 128
    generation_num_beams: int = 4


class T5MappingExperiment(pydantic.BaseModel):
    """
    Main experiment class for T5 Mapping training.
    """

    model_config = pydantic.ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    # Brain encoder checkpoint
    brain_encoder_dir: str
    
    # T5 model
    t5_model_name: str = "t5-large"
    
    # Data configuration (reuse from sentence_decoding)
    data: Data
    
    # Mapper configuration
    mapper_config: MapperModelConfig = MapperModelConfig()
    
    # Training configuration
    trainer_config: TrainerConfig = TrainerConfig()
    
    # Logging
    use_wandb: bool = True
    save_checkpoints: bool = True
    project: str = "t5_mapping"
    seed: int = 0
    
    # Infrastructure
    infra: TaskInfra = TaskInfra(version="1")
    
    # Internal
    _trainer: pl.Trainer | None = None
    _logger: WandbLogger | None = None
    _brain_encoder: BrainEncoderWrapper | None = None
    _t5_tokenizer: T5Tokenizer | None = None

    def load_brain_encoder(self, device: str = "cuda") -> BrainEncoderWrapper:
        """Load the frozen brain encoder from checkpoint."""
        if self._brain_encoder is None:
            brain_model, transformer, config = load_brain_encoder_from_checkpoint(
                self.brain_encoder_dir, device=device
            )
            self._brain_encoder = BrainEncoderWrapper(
                brain_model=brain_model,
                transformer=transformer,
                device=device,
            )
            print(f"Loaded brain encoder from {self.brain_encoder_dir}")
        return self._brain_encoder

    def load_t5_tokenizer(self) -> T5Tokenizer:
        """Load T5 tokenizer."""
        if self._t5_tokenizer is None:
            self._t5_tokenizer = T5Tokenizer.from_pretrained(self.t5_model_name)
        return self._t5_tokenizer

    def get_source_dataloaders(self) -> tuple[DataLoader, DataLoader]:
        """
        Get the source dataloaders from neuralset (MEG data only).
        
        Unlike the original sentence_decoding Data.prepare(), this skips
        loading the HuggingFaceText embeddings since we don't need them
        for T5 mapping - we only need MEG data and raw sentence text.
        """
        # Get events (this is cached)
        events = self.data.get_events()
        
        # Prepare only neuro features, NOT the text embeddings
        neuro_type = self.data.neuro.event_type.__name__
        self.data.neuro.prepare(events)
        
        subject_id = ns.features.LabelEncoder(
            event_types=neuro_type, event_field="subject"
        )
        subject_id.prepare(events)
        subject_id.__class__.event_type = getattr(ns.events, neuro_type)
        
        if neuro_type in ["Meg", "Eeg"]:
            channel_positions = ns.features.ChannelPositions(meg=self.data.neuro)
            events = channel_positions.prepare(events)
            extra_neuro_features = dict(channel_positions=channel_positions)
        else:
            extra_neuro_features = dict()
        
        # Features dict - NO "feature" key since we don't need embeddings
        features = {
            "neuro": self.data.neuro,
            "subject_id": subject_id,
            **extra_neuro_features,
        }
        
        is_trigger = events.type == self.data.event_type
        
        # Prepare dataloaders
        loaders = dict()
        for split in ["train", "val"]:
            if split == "train":
                batch_size = self.data.batch_size
            else:
                batch_size = self.data.batch_size_eval or self.data.batch_size
            
            kwargs = dict(
                batch_size=batch_size,
                shuffle=False,
                num_workers=self.data.num_workers,
            )
            
            if split == "train":
                segments = events.ns.list_segments(
                    is_trigger & (events.split == split),
                    start=self.data.start,
                    duration=self.data.duration,
                )
                dataset = ShuffledSegmentDataset(
                    features,
                    segments,
                    remove_incomplete_segments=True,
                )
                loaders[split] = DataLoader(
                    dataset, collate_fn=dataset.collate_fn, **kwargs
                )
            else:
                datasets = []
                for dataset_name in self.data.dataset:
                    segments = events.ns.list_segments(
                        is_trigger
                        & (events.split == split)
                        & (events.study == dataset_name),
                        start=self.data.start,
                        duration=self.data.duration,
                    )
                    dataset = ns.SegmentDataset(
                        features,
                        segments,
                        remove_incomplete_segments=True,
                    )
                    datasets.append(dataset)
                loaders[split] = [
                    DataLoader(dataset, collate_fn=dataset.collate_fn, **kwargs)
                    for dataset in datasets
                ]
        
        train_loader = loaders["train"]
        val_loader = loaders["val"]
        if isinstance(val_loader, list):
            val_loader = val_loader[0]
        
        return train_loader, val_loader

    def prepare_dataloaders(
        self,
        device: str = "cuda",
    ) -> tuple[DataLoader, DataLoader]:
        """
        Prepare T5 mapping dataloaders.
        
        This involves:
        1. Loading MEG data from neuralset
        2. Encoding all MEG data with the brain encoder
        3. Creating T5 mapping datasets and dataloaders
        """
        # Load brain encoder
        brain_encoder = self.load_brain_encoder(device)
        
        # Load T5 tokenizer
        t5_tokenizer = self.load_t5_tokenizer()
        
        # Get source dataloaders
        train_loader, val_loader = self.get_source_dataloaders()
        
        # Create T5 mapping dataloaders
        train_dataloader, val_dataloader = create_t5_mapping_dataloaders(
            brain_encoder=brain_encoder,
            train_loader=train_loader,
            val_loader=val_loader,
            t5_tokenizer=t5_tokenizer,
            batch_size=self.trainer_config.batch_size,
            num_workers=self.data.num_workers,
            device=device,
        )
        
        return train_dataloader, val_dataloader

    def build_model(self) -> T5MappingModule:
        """Build the T5 mapping module."""
        mapper = self.mapper_config.build()
        
        module = T5MappingModule(
            mapper=mapper,
            t5_model_name=self.t5_model_name,
            lr=self.trainer_config.lr,
            weight_decay=self.trainer_config.weight_decay,
            warmup_steps=self.trainer_config.warmup_steps,
            max_epochs=self.trainer_config.n_epochs,
            val_generate_samples=self.trainer_config.val_generate_samples,
            max_generation_length=self.trainer_config.max_generation_length,
            generation_num_beams=self.trainer_config.generation_num_beams,
        )
        
        return module

    def setup_run(self) -> tuple[DataLoader, DataLoader]:
        """Setup the experiment run."""
        # Create output directory
        os.makedirs(self.infra.folder, exist_ok=True)
        
        # Save config
        config_path = Path(self.infra.folder) / "config.yaml"
        if not config_path.exists():
            with open(config_path, "w") as f:
                yaml.dump(self.model_dump(), f, indent=4, default_flow_style=False)
        
        # Prepare dataloaders
        device = "cuda" if torch.cuda.is_available() else "cpu"
        train_loader, val_loader = self.prepare_dataloaders(device=device)
        
        return train_loader, val_loader

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> T5MappingModule:
        """Train the mapper."""
        # Build model
        module = self.build_model()
        
        # Setup logging
        if self.use_wandb:
            wandb.login()
            exp_group, exp_name = self.infra.folder.split("/")[-2:]
            self._logger = WandbLogger(
                save_dir=self.infra.folder,
                project=self.project,
                group=exp_group,
                name=exp_name,
                config=self.model_dump(),
                resume=True,
            )
        else:
            self._logger = None
        
        # Setup callbacks
        callbacks = [
            LearningRateMonitor(logging_interval="step"),
            EarlyStopping(
                monitor=self.trainer_config.monitor,
                patience=self.trainer_config.patience,
                mode="min",
                verbose=True,
            ),
        ]
        
        if self.save_checkpoints:
            callbacks.append(
                ModelCheckpoint(
                    save_last=True,
                    dirpath=self.infra.folder,
                    filename="best",
                    monitor=self.trainer_config.monitor,
                    mode="min",
                    save_on_train_epoch_end=False,
                )
            )
        
        # Create trainer
        self._trainer = pl.Trainer(
            gradient_clip_val=self.trainer_config.gradient_clip_val,
            devices=self.infra.gpus_per_node,
            max_epochs=self.trainer_config.n_epochs,
            enable_progress_bar=True,
            log_every_n_steps=10,
            fast_dev_run=self.trainer_config.fast_dev_run,
            logger=self._logger,
            callbacks=callbacks,
        )
        
        # Set seed
        pl.seed_everything(self.seed)
        
        # Train
        self._trainer.fit(
            model=module,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
        )
        
        return module

    def run(self) -> T5MappingModule:
        """Run the full experiment."""
        train_loader, val_loader = self.setup_run()
        module = self.fit(train_loader, val_loader)
        return module
