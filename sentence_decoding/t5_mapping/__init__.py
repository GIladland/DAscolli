# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""T5 Mapping module for decoding brain embeddings to text via T5."""

from .mapper import Mapper, MapperConfig, SinusoidalPositionalEmbedding
from .pl_module import T5MappingModule, load_brain_encoder_from_checkpoint
from .data import (
    BrainEncoderWrapper,
    T5MappingDataset,
    create_t5_mapping_dataloaders,
    precompute_brain_embeddings,
)
from .main import T5MappingExperiment, MapperModelConfig, TrainerConfig

__all__ = [
    "Mapper",
    "MapperConfig",
    "SinusoidalPositionalEmbedding",
    "T5MappingModule",
    "load_brain_encoder_from_checkpoint",
    "BrainEncoderWrapper",
    "T5MappingDataset",
    "create_t5_mapping_dataloaders",
    "precompute_brain_embeddings",
    "T5MappingExperiment",
    "MapperModelConfig",
    "TrainerConfig",
]
