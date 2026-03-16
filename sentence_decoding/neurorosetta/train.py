"""
Training loop for the brain-to-text decoder.
"""

import os
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import TrainingConfig, DataConfig
from .model import BrainToTextLlama
from .data import create_dataloader


def compute_loss_with_masking(
    model: BrainToTextLlama,
    batch: Dict[str, torch.Tensor],
    config: TrainingConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute cross-entropy loss only on target tokens (not prompt).

    Args:
        model: The brain-to-text model.
        batch: Batch dictionary from dataloader.
        config: Training configuration.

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
    logits = outputs.logits  # (batch, seq_len, vocab_size)

    # Shift for language modeling
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = input_ids[..., 1:].clone()

    # Create labels with -100 for positions we don't want to compute loss on
    # This lets CrossEntropyLoss handle masking properly (it ignores -100)
    for i in range(batch_size):
        # Mask out prompt tokens (only compute loss on target)
        prompt_len = prompt_lengths[i].item()
        if prompt_len > 0:
            # After shifting, prompt ends at prompt_len - 1
            shift_labels[i, :prompt_len - 1] = -100

    # Mask out padding tokens
    padding_mask = attention_mask[..., 1:] == 0
    shift_labels[padding_mask] = -100

    # Count valid tokens for metrics
    num_tokens = (shift_labels != -100).sum().float()

    # Compute cross-entropy loss in float32 for numerical stability
    # (bfloat16 can cause NaN in softmax/log operations)
    loss_fct = nn.CrossEntropyLoss(reduction="mean", ignore_index=-100)
    ce_loss = loss_fct(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
    )

    # Compute auxiliary loss
    aux_loss = model.compute_auxiliary_loss(
        brain_embeddings=brain_embeddings,
    )

    # Total loss
    total_loss = ce_loss + config.lambda_aux * aux_loss

    metrics = {
        "ce_loss": ce_loss.item(),
        "aux_loss": aux_loss.item() if isinstance(aux_loss, torch.Tensor) else aux_loss,
        "total_loss": total_loss.item(),
        "num_tokens": num_tokens.item(),
    }

    return total_loss, metrics


def create_optimizer(
    model: BrainToTextLlama,
    config: TrainingConfig,
) -> AdamW:
    """
    Create AdamW optimizer for trainable parameters only.

    Args:
        model: The brain-to-text model.
        config: Training configuration.

    Returns:
        AdamW optimizer.
    """
    # Get trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = AdamW(
        trainable_params,
        lr=config.learning_rate,
        betas=config.betas,
        weight_decay=config.weight_decay,
    )

    return optimizer


def create_scheduler(
    optimizer: AdamW,
    config: TrainingConfig,
    num_training_steps: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Create learning rate scheduler with warmup.

    Args:
        optimizer: The optimizer.
        config: Training configuration.
        num_training_steps: Total number of training steps.

    Returns:
        Learning rate scheduler.
    """
    # Warmup scheduler
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=config.warmup_steps,
    )

    # Main scheduler (after warmup)
    main_steps = num_training_steps - config.warmup_steps

    if config.scheduler_type == "cosine":
        main_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=main_steps,
            eta_min=config.learning_rate * 0.1,  # 10% of initial LR
        )
    else:  # linear
        main_scheduler = LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=0.0,
            total_iters=main_steps,
        )

    # Combine warmup and main scheduler
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[config.warmup_steps],
    )

    return scheduler


def train_epoch(
    model: BrainToTextLlama,
    dataloader: DataLoader,
    optimizer: AdamW,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: GradScaler,
    config: TrainingConfig,
    epoch: int,
    global_step: int,
) -> Tuple[float, int, Dict[str, float]]:
    """
    Train for one epoch.

    Args:
        model: The brain-to-text model.
        dataloader: Training dataloader.
        optimizer: Optimizer.
        scheduler: Learning rate scheduler.
        scaler: Gradient scaler for mixed precision.
        config: Training configuration.
        epoch: Current epoch number.
        global_step: Current global step.

    Returns:
        Tuple of (avg_loss, new_global_step, metrics).
    """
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
            loss, metrics = compute_loss_with_masking(model, batch, config)

            # Scale for gradient accumulation
            scaled_loss = loss / config.gradient_accumulation_steps

        # Backward pass with gradient scaling
        scaler.scale(scaled_loss).backward()

        # Accumulate metrics
        for key in accumulated_metrics:
            accumulated_metrics[key] += metrics.get(key, 0.0)
        num_batches += 1

        # Gradient accumulation step
        if (step + 1) % config.gradient_accumulation_steps == 0:
            # Unscale gradients for clipping
            scaler.unscale_(optimizer)

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                config.max_grad_norm,
            )

            # Optimizer step
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

            global_step += 1

        # Update progress bar
        total_loss += metrics["total_loss"]
        avg_loss = total_loss / num_batches

        progress_bar.set_postfix({
            "loss": f"{avg_loss:.4f}",
            "lr": f"{scheduler.get_last_lr()[0]:.2e}",
        })

        # Logging
        if global_step % config.logging_steps == 0:
            pass  # Add wandb/tensorboard logging here if desired

        # Check max steps
        if config.max_steps and global_step >= config.max_steps:
            break

    # Average metrics
    for key in accumulated_metrics:
        accumulated_metrics[key] /= num_batches

    return avg_loss, global_step, accumulated_metrics


def evaluate(
    model: BrainToTextLlama,
    dataloader: DataLoader,
    config: TrainingConfig,
) -> Dict[str, float]:
    """
    Evaluate the model on validation data.

    Args:
        model: The brain-to-text model.
        dataloader: Validation dataloader.
        config: Training configuration.

    Returns:
        Dictionary of evaluation metrics.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            with autocast(dtype=torch.bfloat16, enabled=config.use_bf16):
                loss, metrics = compute_loss_with_masking(model, batch, config)

            total_loss += metrics["ce_loss"] * metrics["num_tokens"]
            total_tokens += metrics["num_tokens"]
            num_batches += 1

    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
    perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")

    return {
        "val_loss": avg_loss,
        "val_perplexity": perplexity,
    }


def save_checkpoint(
    model: BrainToTextLlama,
    optimizer: AdamW,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    global_step: int,
    config: TrainingConfig,
    metrics: Dict[str, float],
):
    """Save a training checkpoint."""
    os.makedirs(config.output_dir, exist_ok=True)

    checkpoint_path = os.path.join(
        config.output_dir,
        f"checkpoint-{global_step}.pt",
    )

    # Save only trainable parameters to save space
    trainable_state_dict = {
        name: param for name, param in model.state_dict().items()
        if any(name.startswith(prefix) for prefix in [
            "base_model.model.layers",  # Cross-attention layers
        ])
    }

    torch.save({
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": trainable_state_dict,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "metrics": metrics,
        "config": {
            "model": model.config.__dict__,
            "training": config.__dict__,
        },
    }, checkpoint_path)

    print(f"Saved checkpoint to {checkpoint_path}")


def train(
    model: BrainToTextLlama,
    train_config: Optional[TrainingConfig] = None,
    data_config: Optional[DataConfig] = None,
    resume_from: Optional[str] = None,
):
    """
    Main training function.

    Args:
        model: The brain-to-text model.
        train_config: Training configuration.
        data_config: Data configuration.
        resume_from: Path to checkpoint to resume from.
    """
    train_config = train_config or TrainingConfig()
    data_config = data_config or DataConfig()

    # Create dataloaders
    train_dataloader = create_dataloader(
        tokenizer=model.tokenizer,
        config=data_config,
        batch_size=train_config.batch_size,
        split="train",
    )

    val_dataloader = create_dataloader(
        tokenizer=model.tokenizer,
        config=data_config,
        batch_size=train_config.batch_size,
        split="val",
    )

    # Calculate total training steps
    steps_per_epoch = len(train_dataloader) // train_config.gradient_accumulation_steps
    total_steps = steps_per_epoch * train_config.num_epochs

    if train_config.max_steps:
        total_steps = min(total_steps, train_config.max_steps)

    print(f"Total training steps: {total_steps}")
    print(f"Steps per epoch: {steps_per_epoch}")

    # Create optimizer and scheduler
    optimizer = create_optimizer(model, train_config)
    scheduler = create_scheduler(optimizer, train_config, total_steps)

    # Gradient scaler for mixed precision
    scaler = GradScaler(enabled=train_config.use_bf16)

    # Resume from checkpoint if provided
    global_step = 0
    start_epoch = 0

    if resume_from and os.path.exists(resume_from):
        checkpoint = torch.load(resume_from, map_location=model.device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        global_step = checkpoint["global_step"]
        print(f"Resumed from {resume_from} at epoch {start_epoch}, step {global_step}")

    # Print trainable parameters
    param_info = model.get_trainable_parameters()
    print(f"Trainable parameters: {param_info['trainable']:,} ({param_info['trainable_percent']:.2f}%)")
    print(f"Frozen parameters: {param_info['frozen']:,}")

    # Training loop
    best_val_loss = float("inf")

    for epoch in range(start_epoch, train_config.num_epochs):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch + 1}/{train_config.num_epochs}")
        print(f"{'='*50}")

        # Train
        avg_loss, global_step, train_metrics = train_epoch(
            model=model,
            dataloader=train_dataloader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            config=train_config,
            epoch=epoch,
            global_step=global_step,
        )

        print(f"Train loss: {avg_loss:.4f}")

        # Print gate values
        gate_values = model.get_cross_attention_gate_values()
        print(f"Gate values: {gate_values}")

        # Evaluate
        val_metrics = evaluate(model, val_dataloader, train_config)
        print(f"Val loss: {val_metrics['val_loss']:.4f}, Perplexity: {val_metrics['val_perplexity']:.2f}")

        # Save checkpoint
        if (epoch + 1) % 1 == 0:  # Save every epoch
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                global_step=global_step,
                config=train_config,
                metrics={**train_metrics, **val_metrics},
            )

        # Save best model
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            best_path = os.path.join(train_config.output_dir, "best_model.pt")
            torch.save(model.state_dict(), best_path)
            print(f"New best model saved to {best_path}")

        # Check max steps
        if train_config.max_steps and global_step >= train_config.max_steps:
            print(f"Reached max steps ({train_config.max_steps})")
            break

    print("\nTraining complete!")
    return model


if __name__ == "__main__":
    from .model import load_model

    # Load model
    model = load_model(apply_lora=True)

    # Train
    train(model)
