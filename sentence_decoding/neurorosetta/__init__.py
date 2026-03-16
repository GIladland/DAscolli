"""
NeuroRosetta: Flamingo-style cross-attention LLM for brain-to-text decoding.

This package provides a brain-to-text decoder that uses cross-attention to
condition a language model on brain embeddings extracted from neural recordings.
"""

from .config import (
    ModelConfig,
    TrainingConfig,
    DataConfig,
    GenerationConfig,
    IntegratedTrainingConfig,
)
from .model import BrainToTextLlama, load_model
from .brain_encoder import FrozenBrainEncoder
from .generate import BrainTextGenerator, generate

__all__ = [
    # Config
    "ModelConfig",
    "TrainingConfig",
    "DataConfig",
    "GenerationConfig",
    "IntegratedTrainingConfig",
    # Model
    "BrainToTextLlama",
    "load_model",
    # Brain encoder
    "FrozenBrainEncoder",
    # Generation
    "BrainTextGenerator",
    "generate",
]
