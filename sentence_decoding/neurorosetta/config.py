"""
Configuration dataclasses for NeuroRosetta brain-to-text decoding.

This module contains all configuration classes used throughout the neurorosetta package.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ModelConfig:
    """Configuration for BrainToTextLlama model."""

    # Base model
    base_model_name: str = "meta-llama/Llama-3.1-8B"
    freeze_base_model: bool = True

    # Dimensions
    brain_dim: int = 1024
    text_dim: int = 4096
    num_attention_heads: int = 32
    head_dim: int = 128

    # Cross-attention
    cross_attention_interval: int = 4
    cross_attention_dropout: float = 0.0

    # LoRA configuration
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )


@dataclass
class TrainingConfig:
    """Configuration for training loop."""

    # Batch and accumulation
    batch_size: int = 4
    gradient_accumulation_steps: int = 4

    # Learning rate
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.95)

    # Training duration
    num_epochs: int = 10
    warmup_steps: int = 100
    max_steps: Optional[int] = None

    # Gradient clipping
    max_grad_norm: float = 1.0

    # Mixed precision
    use_bf16: bool = True

    # Auxiliary loss
    lambda_aux: float = 0.0

    # Logging and saving
    logging_steps: int = 10
    save_steps: int = 500
    output_dir: str = "./outputs"

    # Scheduler
    scheduler_type: str = "cosine"


@dataclass
class DataConfig:
    """Configuration for data loading."""

    # Text processing
    max_text_length: int = 256
    prompt_template: str = "Transcribe the neural recording:"

    # Dataset sizes
    num_train_samples: int = 10000
    num_val_samples: int = 1000

    # DataLoader settings
    pin_memory: bool = True


@dataclass
class GenerationConfig:
    """Configuration for text generation."""

    # Generation length
    max_new_tokens: int = 100

    # Sampling parameters
    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int = 50
    do_sample: bool = True

    # Penalties
    repetition_penalty: float = 1.0


@dataclass
class IntegratedTrainingConfig:
    """Configuration for integrated training with frozen brain encoder."""

    # Brain encoder
    brain_checkpoint: str = ""
    brain_experiment: str = ""

    # Dataset
    dataset: str = "ParkerJones2025"
    data_path: str = ""
    cache_path: str = ""
    n_timelines: int = 10000
    train_subsample_ratio: float = 1.0

    # LLM
    base_model: str = "meta-llama/Llama-3.1-8B"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    apply_lora: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32

    # Training
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    num_epochs: int = 10
    warmup_steps: int = 100
    max_steps: Optional[int] = None
    max_grad_norm: float = 1.0

    # Mixed precision
    use_bf16: bool = True

    # Auxiliary loss
    lambda_aux: float = 0.0

    # Prompt
    prompt_template: str = "Transcribe the neural recording:"

    # Output
    output_dir: str = "./outputs"
    logging_steps: int = 10
    save_every_n_epochs: int = 1
    use_wandb: bool = True
    project_name: str = "neurorosetta"

    # Data loading
    num_workers: int = 4

    # T5-to-Llama mapping
    use_t5_llama_mapping: bool = True
    t5_llama_top_k: int = 32
    t5_llama_temperature: float = 1.0
    vocab_cache_dir: str = ""  # Defaults to cache_path/vocab_embeddings
