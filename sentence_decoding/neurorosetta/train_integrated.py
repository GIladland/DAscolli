"""
Training script for NeuroRosetta with frozen sentence decoder using PyTorch Lightning.

This script integrates a trained sentence decoding checkpoint with the
NeuroRosetta cross-attention LLM for brain-to-text generation training.

The sentence decoder remains frozen while the LLM's cross-attention layers
and LoRA adapters are trained.

Usage:
    python -m sentence_decoding.neurorosetta.train_integrated \
        --brain-checkpoint /path/to/best.ckpt \
        --dataset ParkerJones2025 \
        --output-dir /path/to/output

    Or with experiment folder:
    python -m sentence_decoding.neurorosetta.train_integrated \
        --brain-experiment /path/to/experiment/folder \
        --output-dir /path/to/output

    Or with random encoder for testing (no checkpoint needed):
    python -m sentence_decoding.neurorosetta.train_integrated \
        --random-encoder \
        --dataset ParkerJones2025 \
        --output-dir /path/to/output
"""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import lightning.pytorch as pl
import torch
torch.set_float32_matmul_precision('high')
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger

from .brain_encoder import FrozenBrainEncoder
from .model import BrainToTextLlama, load_model
from .pl_module import NeuroRosettaModule


@dataclass
class IntegratedConfig:
    """Configuration for integrated training."""

    # Brain encoder
    brain_checkpoint: str = ""
    brain_experiment: str = ""  # Alternative: load from experiment folder

    # Dataset
    dataset: str = "ParkerJones2025"
    data_path: str = "/data/engs-pnpl/datasets"  # Will use DATAPATH env var if empty
    cache_path: str = "/data/engs-pnpl/lina4368/projects/brainai/saved"  # Will use SAVEPATH/cache if empty
    n_timelines: int = 91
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
    num_epochs: int = 500
    warmup_steps: int = 100
    max_steps: Optional[int] = None
    max_grad_norm: float = 1.0

    # Mixed precision
    use_bf16: bool = True

    # Auxiliary loss
    lambda_aux: float = 0.0

    # Prompt (use {n_words} placeholder for word count, e.g., "Transcribe ({n_words} words):")
    prompt_template: str = "Transcribe the neural recording ({n_words} words):"

    # Output
    output_dir: str = "./outputs_rosetta"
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


def load_config(config_path: str) -> IntegratedConfig:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        config_dict = yaml.unsafe_load(f)
    return IntegratedConfig(**config_dict)


def save_config(config: IntegratedConfig, output_dir: str):
    """Save configuration to YAML file."""
    os.makedirs(output_dir, exist_ok=True)
    config_path = os.path.join(output_dir, "config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(vars(config), f, default_flow_style=False)


def get_data_config(config: IntegratedConfig) -> Dict:
    """Build data configuration dict for neuralset."""
    import copy
    from sentence_decoding.grids.defaults import default_config, CACHEDIR, DATADIR

    # Deep copy to avoid modifying the original
    data_config = copy.deepcopy(default_config["data"])

    # Override with our config
    data_config["n_timelines"] = config.n_timelines
    data_config["train_subsample_ratio"] = config.train_subsample_ratio
    print(f"[DEBUG] Using n_timelines={config.n_timelines}")

    # Determine cache path (with fallback to output_dir/cache)
    cache_path = config.cache_path if config.cache_path else CACHEDIR
    if not cache_path:
        cache_path = os.path.join(config.output_dir, "cache")

    data_path = config.data_path if config.data_path else DATADIR
    if not data_path:
        raise ValueError(
            "No data path specified. Set DATAPATH environment variable or use --data-path"
        )

    # Ensure cache directory exists
    os.makedirs(cache_path, exist_ok=True)

    # Update all paths
    data_config["cache"] = cache_path
    data_config["data_path"] = data_path

    # Update nested infra folders
    if "neuro" in data_config and "infra" in data_config["neuro"]:
        data_config["neuro"]["infra"]["folder"] = cache_path
    if "feature" in data_config and "infra" in data_config["feature"]:
        data_config["feature"]["infra"]["folder"] = cache_path

    return data_config


def print_trainable_summary(model: BrainToTextLlama, brain_encoder: FrozenBrainEncoder):
    """Print summary of trainable vs frozen parameters."""
    print("\n" + "=" * 60)
    print("Parameter Summary")
    print("=" * 60)

    # Brain encoder (frozen) - handle uninitialized parameters
    brain_params = 0
    for p in brain_encoder.parameters():
        if not isinstance(p, torch.nn.parameter.UninitializedParameter):
            brain_params += p.numel()
    print(f"Brain Encoder (FROZEN): {brain_params:,} parameters")

    # LLM
    llm_info = model.get_trainable_parameters()
    print(f"LLM Total: {llm_info['total']:,} parameters")
    print(f"  - Trainable: {llm_info['trainable']:,} ({llm_info['trainable_percent']:.2f}%)")
    print(f"  - Frozen: {llm_info['frozen']:,}")

    # Gate values
    gate_values = model.get_cross_attention_gate_values()
    print(f"\nCross-attention gate values (tanh): {gate_values}")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Train NeuroRosetta with frozen sentence decoder"
    )

    # Config file
    parser.add_argument("--config", type=str, help="Path to config YAML")

    # Brain encoder
    parser.add_argument(
        "--brain-checkpoint", type=str, help="Path to brain encoder checkpoint"
    )
    parser.add_argument(
        "--brain-experiment",
        type=str,
        help="Path to brain encoder experiment folder",
    )

    # Dataset
    parser.add_argument(
        "--dataset", type=str, default="ParkerJones2025", help="Dataset name"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="/data/engs-pnpl/datasets",
        help="Path to data directory (or set DATAPATH env var)",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default="/data/engs-pnpl/lina4368/projects/brainai/saved",
        help="Path to cache directory (or set SAVEPATH env var)",
    )
    parser.add_argument(
        "--n-timelines", type=int, default=10000, help="Number of timelines"
    )
    parser.add_argument(
        "--train-subsample-ratio",
        type=float,
        default=1.0,
        help="Training data subsample ratio",
    )

    # LLM
    parser.add_argument(
        "--base-model",
        type=str,
        default="meta-llama/Llama-3.1-8B",
        help="Base LLM model",
    )
    parser.add_argument(
        "--load-in-4bit", action="store_true", help="Use 4-bit quantization"
    )
    parser.add_argument(
        "--load-in-8bit", action="store_true", help="Use 8-bit quantization"
    )
    parser.add_argument("--no-lora", action="store_true", help="Disable LoRA")
    parser.add_argument("--lora-rank", type=int, default=16, help="LoRA rank")

    # Training
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps",
    )
    parser.add_argument(
        "--learning-rate", type=float, default=2e-5, help="Learning rate"
    )
    parser.add_argument("--num-epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Warmup steps")
    parser.add_argument("--max-steps", type=int, default=None, help="Max training steps")

    # Output
    parser.add_argument(
        "--output-dir", type=str, default="./outputs", help="Output directory"
    )
    parser.add_argument("--no-wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument(
        "--project-name", type=str, default="neurorosetta", help="Wandb project name"
    )

    # Other
    parser.add_argument(
        "--num-workers", type=int, default=4, help="Data loading workers"
    )
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device (cuda or cpu)"
    )

    # Testing / Debug
    parser.add_argument(
        "--random-encoder",
        action="store_true",
        help="Use randomly initialized brain encoder (for testing without checkpoint)",
    )
    parser.add_argument(
        "--n-in-channels",
        type=int,
        default=306,
        help="Number of input channels for random encoder (default: 306 for MEG)",
    )

    # T5-to-Llama mapping
    parser.add_argument(
        "--no-t5-llama-mapping",
        action="store_true",
        help="Disable T5-to-Llama embedding mapping (use raw brain embeddings)",
    )
    parser.add_argument(
        "--t5-llama-top-k",
        type=int,
        default=32,
        help="Number of nearest neighbors for T5-to-Llama mapping",
    )
    parser.add_argument(
        "--t5-llama-temperature",
        type=float,
        default=1.0,
        help="Temperature for T5-to-Llama softmax",
    )

    args = parser.parse_args()

    # Build config
    if args.config:
        config = load_config(args.config)
    else:
        config = IntegratedConfig(
            brain_checkpoint=args.brain_checkpoint or "",
            brain_experiment=args.brain_experiment or "",
            dataset=args.dataset,
            data_path=args.data_path,
            cache_path=args.cache_path,
            n_timelines=args.n_timelines,
            train_subsample_ratio=args.train_subsample_ratio,
            base_model=args.base_model,
            load_in_4bit=args.load_in_4bit,
            load_in_8bit=args.load_in_8bit,
            apply_lora=not args.no_lora,
            lora_rank=args.lora_rank,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
            num_epochs=args.num_epochs,
            warmup_steps=args.warmup_steps,
            max_steps=args.max_steps,
            output_dir=args.output_dir,
            use_wandb=not args.no_wandb,
            project_name=args.project_name,
            num_workers=args.num_workers,
            use_t5_llama_mapping=not args.no_t5_llama_mapping,
            t5_llama_top_k=args.t5_llama_top_k,
            t5_llama_temperature=args.t5_llama_temperature,
        )

    # Validate config
    use_random_encoder = getattr(args, 'random_encoder', False)
    if not config.brain_checkpoint and not config.brain_experiment and not use_random_encoder:
        parser.error("Must specify --brain-checkpoint, --brain-experiment, or --random-encoder")

    # Setup output directory
    os.makedirs(config.output_dir, exist_ok=True)
    save_config(config, config.output_dir)

    device = args.device

    # Load frozen brain encoder
    print("Loading frozen brain encoder...")
    if use_random_encoder:
        brain_encoder = FrozenBrainEncoder.create_random(
            n_in_channels=args.n_in_channels,
            device=device,
        )
    elif config.brain_experiment:
        brain_encoder = FrozenBrainEncoder.from_experiment_folder(
            config.brain_experiment, device=device
        )
    else:
        brain_encoder = FrozenBrainEncoder.from_checkpoint(
            config.brain_checkpoint, device=device
        )

    # Initialize T5-to-Llama mapping if enabled
    brain_dim = 1024  # Default brain encoder output dimension
    if config.use_t5_llama_mapping:
        print("Initializing T5-to-Llama embedding mapping...")
        from .vocab_embeddings import VocabularyEmbeddingCache
        from .t5_llama_mapping import T5ToLlamaMapping

        # Get data configuration to load events for vocabulary
        data_config = get_data_config(config)
        data_config["dataset"] = config.dataset

        # Load events to build vocabulary
        from sentence_decoding.main import Data
        data = Data(**data_config)
        events = data.get_events()

        # Determine vocab cache directory
        vocab_cache_dir = config.vocab_cache_dir
        if not vocab_cache_dir:
            vocab_cache_dir = os.path.join(config.cache_path, "vocab_embeddings")

        # Initialize vocabulary embedding cache
        vocab_cache = VocabularyEmbeddingCache(
            cache_dir=vocab_cache_dir,
            t5_model_name="t5-large",
            llama_model_name=config.base_model,
            device=device,
        )
        vocab_cache.prepare(events)

        # Create T5-to-Llama mapping layer
        t5_llama_mapping = T5ToLlamaMapping(
            t5_vocab_embeddings=vocab_cache.t5_embeddings,
            llama_vocab_embeddings=vocab_cache.llama_embeddings,
            top_k=config.t5_llama_top_k,
            temperature=config.t5_llama_temperature,
        )

        # Attach mapping to brain encoder
        brain_encoder.set_t5_llama_mapping(t5_llama_mapping)
        brain_dim = t5_llama_mapping.output_dim
        print(f"T5-to-Llama mapping enabled: {len(vocab_cache.vocabulary)} vocab words, "
              f"top-{config.t5_llama_top_k}, output dim={brain_dim}")

    # Load BrainToTextLlama
    print("Loading BrainToTextLlama...")
    from .config import ModelConfig

    model_config = ModelConfig(
        base_model_name=config.base_model,
        brain_dim=brain_dim,
        lora_rank=config.lora_rank,
        lora_alpha=config.lora_alpha,
    )

    model = load_model(
        config=model_config,
        apply_lora=config.apply_lora,
        load_in_4bit=config.load_in_4bit,
        load_in_8bit=config.load_in_8bit,
    )

    # Print parameter summary
    print_trainable_summary(model, brain_encoder)

    # Create dataloaders
    print("Creating dataloaders...")
    from .data_integrated import create_dataloaders_from_experiment, create_integrated_dataloaders

    if config.brain_experiment:
        dataloaders = create_dataloaders_from_experiment(
            experiment_folder=config.brain_experiment,
            tokenizer=model.tokenizer,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            prompt_template=config.prompt_template,
        )
    else:
        data_config = get_data_config(config)
        data_config["dataset"] = config.dataset
        dataloaders = create_integrated_dataloaders(
            data_config=data_config,
            tokenizer=model.tokenizer,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            prompt_template=config.prompt_template,
        )

    train_dataloader = dataloaders["train"]
    val_dataloader = dataloaders["val"]

    # Calculate training steps
    steps_per_epoch = len(train_dataloader) // config.gradient_accumulation_steps
    total_steps = steps_per_epoch * config.num_epochs
    if config.max_steps:
        total_steps = min(total_steps, config.max_steps)

    print(f"Total training steps: {total_steps}")
    print(f"Steps per epoch: {steps_per_epoch}")

    # Build retrieval set for brain encoder sanity check (top-50 most frequent words)
    print("Building retrieval set for brain encoder sanity check...")
    retrieval_t5_embeddings = None
    retrieval_words = None

    # Get events if not already loaded
    if 'events' not in dir() or events is None:
        data_config_for_events = get_data_config(config)
        data_config_for_events["dataset"] = config.dataset
        from sentence_decoding.main import Data
        data = Data(**data_config_for_events)
        events = data.get_events()

    # Count word frequencies
    from collections import Counter
    word_counts = Counter()
    for text in events["text"].dropna():
        if isinstance(text, str) and text.strip():
            word_counts[text.lower().strip()] += 1

    # Get top-50 most frequent words
    top_50_words = [word for word, _ in word_counts.most_common(50)]
    print(f"Top-50 retrieval words: {top_50_words[:10]}... (showing first 10)")

    # Get T5 embeddings for these words
    if config.use_t5_llama_mapping and 'vocab_cache' in dir() and vocab_cache is not None:
        # Use cached embeddings
        retrieval_indices = [
            vocab_cache.word_to_idx[w]
            for w in top_50_words
            if w in vocab_cache.word_to_idx
        ]
        retrieval_words = [
            w for w in top_50_words if w in vocab_cache.word_to_idx
        ]
        if retrieval_indices:
            retrieval_t5_embeddings = vocab_cache.t5_embeddings[retrieval_indices]
            print(f"Loaded {len(retrieval_words)} retrieval embeddings from vocab cache")
    else:
        # Compute T5 embeddings for retrieval set
        from .vocab_embeddings import VocabularyEmbeddingCache
        temp_cache = VocabularyEmbeddingCache(
            cache_dir=os.path.join(config.cache_path, "retrieval_embeddings"),
            t5_model_name="t5-large",
            llama_model_name=config.base_model,
            device=device,
        )
        retrieval_t5_embeddings = temp_cache.compute_t5_embeddings(top_50_words)
        retrieval_words = top_50_words
        print(f"Computed T5 embeddings for {len(retrieval_words)} retrieval words")

    # Create Lightning module
    pl_module = NeuroRosettaModule(
        model=model,
        brain_encoder=brain_encoder,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_steps=config.warmup_steps,
        total_steps=total_steps,
        lambda_aux=config.lambda_aux,
        retrieval_t5_embeddings=retrieval_t5_embeddings,
        retrieval_words=retrieval_words,
    )

    # Setup callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath=config.output_dir,
            filename="checkpoint-{epoch:02d}-{val/loss:.4f}",
            save_top_k=1,
            monitor="val/loss",
            mode="min",
            save_last=True,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    # Setup logger
    logger = None
    if config.use_wandb:
        try:
            logger = WandbLogger(
                project=config.project_name,
                name=Path(config.output_dir).name,
                save_dir=config.output_dir,
                config=vars(config),
            )
        except Exception as e:
            print(f"Warning: Could not initialize wandb: {e}")
            logger = None

    # Create trainer
    trainer = pl.Trainer(
        max_epochs=config.num_epochs,
        max_steps=config.max_steps or -1,
        accelerator="gpu" if device == "cuda" else "cpu",
        devices=1,
        precision="bf16-mixed" if config.use_bf16 else "32-true",
        accumulate_grad_batches=config.gradient_accumulation_steps,
        gradient_clip_val=config.max_grad_norm,
        log_every_n_steps=config.logging_steps,
        callbacks=callbacks,
        logger=logger,
        default_root_dir=config.output_dir,
        enable_progress_bar=True,
    )

    # Train
    print("\nStarting training...")
    trainer.fit(
        pl_module,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )

    print("\nTraining complete!")

    # Final gate values
    gate_values = model.get_cross_attention_gate_values()
    print(f"Final gate values: {gate_values}")

    return model


if __name__ == "__main__":
    main()
