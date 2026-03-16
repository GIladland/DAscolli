"""
Training script for NeuroRosetta with frozen sentence decoder.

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
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, List

import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from .brain_encoder import FrozenBrainEncoder
from .model import BrainToTextLlama, load_model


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
    output_dir: str = "./outputs_rosetta"
    logging_steps: int = 10
    save_every_n_epochs: int = 1
    use_wandb: bool = True
    project_name: str = "neurorosetta"

    # Data loading
    num_workers: int = 4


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


def compute_loss_with_masking(
    model: BrainToTextLlama,
    batch: Dict[str, torch.Tensor],
    lambda_aux: float = 0.0,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute cross-entropy loss only on target tokens (not prompt).

    Args:
        model: The brain-to-text model.
        batch: Batch dictionary from dataloader.
        lambda_aux: Weight for auxiliary loss.

    Returns:
        Tuple of (total_loss, metrics_dict).
    """
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    brain_embeddings = batch["brain_embeddings"]
    brain_attention_mask = batch["brain_attention_mask"]
    prompt_lengths = batch["prompt_lengths"]

    device = model.device
    batch_size, seq_len = input_ids.shape

    # Move to device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    brain_embeddings = brain_embeddings.to(device)
    brain_attention_mask = brain_attention_mask.to(device)
    prompt_lengths = prompt_lengths.to(device)

    # Forward pass
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        brain_embeddings=brain_embeddings,
        brain_attention_mask=brain_attention_mask,
    )
    logits = outputs.logits

    # Shift for language modeling
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = input_ids[..., 1:].clone()

    # Mask out prompt tokens
    for i in range(batch_size):
        prompt_len = prompt_lengths[i].item()
        if prompt_len > 0:
            shift_labels[i, : prompt_len - 1] = -100

    # Mask out padding tokens
    padding_mask = attention_mask[..., 1:] == 0
    shift_labels[padding_mask] = -100

    # Count valid tokens
    num_tokens = (shift_labels != -100).sum().float()

    # Compute cross-entropy loss
    loss_fct = nn.CrossEntropyLoss(reduction="mean", ignore_index=-100)
    ce_loss = loss_fct(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
    )

    # Compute auxiliary loss
    aux_loss = model.compute_auxiliary_loss(brain_embeddings=brain_embeddings)

    # Total loss
    total_loss = ce_loss + lambda_aux * aux_loss

    metrics = {
        "ce_loss": ce_loss.item(),
        "aux_loss": aux_loss.item() if isinstance(aux_loss, torch.Tensor) else aux_loss,
        "total_loss": total_loss.item(),
        "num_tokens": num_tokens.item(),
    }

    return total_loss, metrics


def train_epoch(
    model: BrainToTextLlama,
    dataloader: DataLoader,
    optimizer: AdamW,
    scheduler,
    scaler: GradScaler,
    config: IntegratedConfig,
    epoch: int,
    global_step: int,
    wandb_run=None,
) -> tuple[float, int, Dict[str, float]]:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    accumulated_metrics = {
        "ce_loss": 0.0,
        "aux_loss": 0.0,
        "total_loss": 0.0,
        "num_tokens": 0.0,
    }

    optimizer.zero_grad()

    progress_bar = tqdm(
        dataloader,
        desc=f"Epoch {epoch}",
        leave=True,
    )

    for step, batch in enumerate(progress_bar):
        # Mixed precision forward pass
        with autocast(dtype=torch.bfloat16, enabled=config.use_bf16):
            loss, metrics = compute_loss_with_masking(
                model, batch, config.lambda_aux
            )
            scaled_loss = loss / config.gradient_accumulation_steps

        # Backward pass
        scaler.scale(scaled_loss).backward()

        # Accumulate metrics
        for key in accumulated_metrics:
            accumulated_metrics[key] += metrics.get(key, 0.0)
        num_batches += 1

        # Gradient accumulation step
        if (step + 1) % config.gradient_accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                config.max_grad_norm,
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

        # Update progress bar
        total_loss += metrics["total_loss"]
        avg_loss = total_loss / num_batches
        progress_bar.set_postfix(
            {"loss": f"{avg_loss:.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"}
        )

        # Logging
        if wandb_run and global_step % config.logging_steps == 0:
            wandb_run.log(
                {
                    "train/loss": metrics["total_loss"],
                    "train/ce_loss": metrics["ce_loss"],
                    "train/lr": scheduler.get_last_lr()[0],
                    "train/step": global_step,
                }
            )

        # Check max steps
        if config.max_steps and global_step >= config.max_steps:
            break

    # Average metrics
    for key in accumulated_metrics:
        accumulated_metrics[key] /= max(num_batches, 1)

    return avg_loss, global_step, accumulated_metrics


def evaluate(
    model: BrainToTextLlama,
    dataloader: DataLoader,
    config: IntegratedConfig,
) -> Dict[str, float]:
    """Evaluate the model on validation data."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            with autocast(dtype=torch.bfloat16, enabled=config.use_bf16):
                loss, metrics = compute_loss_with_masking(
                    model, batch, config.lambda_aux
                )

            total_loss += metrics["ce_loss"] * metrics["num_tokens"]
            total_tokens += metrics["num_tokens"]
            num_batches += 1

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")

    return {
        "val_loss": avg_loss,
        "val_perplexity": perplexity,
    }


def save_checkpoint(
    model: BrainToTextLlama,
    optimizer: AdamW,
    scheduler,
    epoch: int,
    global_step: int,
    config: IntegratedConfig,
    metrics: Dict[str, float],
    filename: str = "checkpoint",
):
    """Save a training checkpoint."""
    os.makedirs(config.output_dir, exist_ok=True)
    checkpoint_path = os.path.join(config.output_dir, f"{filename}.pt")

    # Save trainable parameters
    trainable_state_dict = {
        name: param.cpu()
        for name, param in model.state_dict().items()
        if param.requires_grad
        or "cross_attention" in name
        or "lora" in name.lower()
    }

    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": trainable_state_dict,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "metrics": metrics,
            "config": vars(config),
        },
        checkpoint_path,
    )

    print(f"Saved checkpoint to {checkpoint_path}")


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
        )

    # Validate config
    use_random_encoder = getattr(args, 'random_encoder', False)
    if not config.brain_checkpoint and not config.brain_experiment and not use_random_encoder:
        parser.error("Must specify --brain-checkpoint, --brain-experiment, or --random-encoder")

    # Setup output directory
    os.makedirs(config.output_dir, exist_ok=True)
    save_config(config, config.output_dir)

    # Setup wandb
    wandb_run = None
    if config.use_wandb:
        try:
            import wandb

            wandb.login()
            wandb_run = wandb.init(
                project=config.project_name,
                config=vars(config),
                name=Path(config.output_dir).name,
            )
        except Exception as e:
            print(f"Warning: Could not initialize wandb: {e}")
            wandb_run = None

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

    # Load BrainToTextLlama
    print("Loading BrainToTextLlama...")
    from .config import ModelConfig

    model_config = ModelConfig(
        base_model_name=config.base_model,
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
            brain_encoder=brain_encoder,
            experiment_folder=config.brain_experiment,
            tokenizer=model.tokenizer,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            prompt_template=config.prompt_template,
            device=device,
        )
    else:
        data_config = get_data_config(config)
        data_config["dataset"] = config.dataset
        dataloaders = create_integrated_dataloaders(
            brain_encoder=brain_encoder,
            data_config=data_config,
            tokenizer=model.tokenizer,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            prompt_template=config.prompt_template,
            device=device,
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

    # Create optimizer (only for LLM parameters)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    # Create scheduler
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=config.warmup_steps,
    )
    main_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - config.warmup_steps,
        eta_min=config.learning_rate * 0.1,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[config.warmup_steps],
    )

    # Gradient scaler
    scaler = GradScaler(enabled=config.use_bf16)

    # Training loop
    global_step = 0
    best_val_loss = float("inf")

    for epoch in range(config.num_epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{config.num_epochs}")
        print(f"{'='*60}")

        # Train
        avg_loss, global_step, train_metrics = train_epoch(
            model=model,
            dataloader=train_dataloader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            config=config,
            epoch=epoch,
            global_step=global_step,
            wandb_run=wandb_run,
        )

        print(f"Train loss: {avg_loss:.4f}")

        # Print gate values
        gate_values = model.get_cross_attention_gate_values()
        print(f"Gate values: {gate_values}")

        # Evaluate
        val_metrics = evaluate(model, val_dataloader, config)
        print(
            f"Val loss: {val_metrics['val_loss']:.4f}, "
            f"Perplexity: {val_metrics['val_perplexity']:.2f}"
        )

        # Log to wandb
        if wandb_run:
            wandb_run.log(
                {
                    "epoch": epoch,
                    "train/epoch_loss": avg_loss,
                    "val/loss": val_metrics["val_loss"],
                    "val/perplexity": val_metrics["val_perplexity"],
                    **{f"gates/layer_{k}": v for k, v in gate_values.items()},
                }
            )

        # Save checkpoint
        if (epoch + 1) % config.save_every_n_epochs == 0:
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                global_step=global_step,
                config=config,
                metrics={**train_metrics, **val_metrics},
                filename=f"checkpoint-epoch{epoch+1}",
            )

        # Save best model
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                global_step=global_step,
                config=config,
                metrics={**train_metrics, **val_metrics},
                filename="best",
            )
            print("New best model saved!")

        # Check max steps
        if config.max_steps and global_step >= config.max_steps:
            print(f"Reached max steps ({config.max_steps})")
            break

    print("\nTraining complete!")

    if wandb_run:
        wandb_run.finish()

    return model


if __name__ == "__main__":
    main()
