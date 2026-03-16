# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
PyTorch Lightning module for T5 Mapping training.

This module:
1. Loads a frozen brain encoder from a checkpoint
2. Uses the brain encoder to produce word embeddings from MEG
3. Feeds embeddings through a trainable Mapper network
4. Injects mapped embeddings into T5 decoder via encoder_outputs
5. Trains with teacher forcing, validates with generation
"""

import typing as tp
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
import yaml
from torch import nn, optim
from transformers import T5ForConditionalGeneration, T5Tokenizer
from transformers.modeling_outputs import BaseModelOutput

from .mapper import Mapper


def compute_wer(predictions: list[str], references: list[str]) -> float:
    """Compute Word Error Rate between predictions and references."""
    try:
        from jiwer import wer
        return wer(references, predictions)
    except ImportError:
        # Fallback: simple implementation
        total_errors = 0
        total_words = 0
        for pred, ref in zip(predictions, references):
            pred_words = pred.lower().split()
            ref_words = ref.lower().split()
            # Simple Levenshtein at word level
            m, n = len(ref_words), len(pred_words)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            for i in range(m + 1):
                dp[i][0] = i
            for j in range(n + 1):
                dp[0][j] = j
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if ref_words[i-1] == pred_words[j-1]:
                        dp[i][j] = dp[i-1][j-1]
                    else:
                        dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
            total_errors += dp[m][n]
            total_words += m
        return total_errors / max(total_words, 1)


def compute_bertscore(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute BERTScore between predictions and references."""
    try:
        from bert_score import score as bert_score
        P, R, F1 = bert_score(predictions, references, lang="en", verbose=False)
        return {
            "bertscore_precision": P.mean().item(),
            "bertscore_recall": R.mean().item(),
            "bertscore_f1": F1.mean().item(),
        }
    except ImportError:
        return {
            "bertscore_precision": 0.0,
            "bertscore_recall": 0.0,
            "bertscore_f1": 0.0,
        }


class T5MappingModule(pl.LightningModule):
    """
    PyTorch Lightning module for training the Mapper network to decode
    brain embeddings to text via T5.
    """

    def __init__(
        self,
        mapper: Mapper,
        t5_model_name: str = "t5-large",
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        warmup_steps: int = 1000,
        max_epochs: int = 100,
        val_generate_samples: int = 50,
        max_generation_length: int = 128,
        generation_num_beams: int = 4,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["mapper"])
        
        # Trainable mapper
        self.mapper = mapper
        
        # T5 model and tokenizer (frozen)
        self.t5_model_name = t5_model_name
        self._t5_model: T5ForConditionalGeneration | None = None
        self._t5_tokenizer: T5Tokenizer | None = None
        
        # Training config
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_epochs = max_epochs
        
        # Validation generation config
        self.val_generate_samples = val_generate_samples
        self.max_generation_length = max_generation_length
        self.generation_num_beams = generation_num_beams
        
        # Store generated sentences for logging (accumulated during validation)
        self._val_generated_sentences: list[dict[str, str]] = []
        self._val_generation_count: int = 0

    @property
    def t5_model(self) -> T5ForConditionalGeneration:
        """Lazy load T5 model."""
        if self._t5_model is None:
            self._t5_model = T5ForConditionalGeneration.from_pretrained(
                self.t5_model_name
            )
            # Freeze T5 model
            for param in self._t5_model.parameters():
                param.requires_grad = False
            self._t5_model.eval()
        return self._t5_model

    @property
    def t5_tokenizer(self) -> T5Tokenizer:
        """Lazy load T5 tokenizer."""
        if self._t5_tokenizer is None:
            self._t5_tokenizer = T5Tokenizer.from_pretrained(self.t5_model_name)
        return self._t5_tokenizer

    def setup(self, stage: str) -> None:
        """Called at the beginning of fit, validate, test, or predict."""
        # Ensure T5 model is loaded and on correct device
        _ = self.t5_model
        _ = self.t5_tokenizer

    def forward(
        self,
        brain_embeddings: torch.Tensor,
        brain_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        decoder_attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass through mapper and T5 decoder.

        Args:
            brain_embeddings: Word embeddings from brain encoder (B, seq_len, embed_dim)
            brain_mask: Padding mask for brain embeddings (B, seq_len), True = padding
            labels: Target token IDs for teacher forcing (B, target_len)
            decoder_attention_mask: Attention mask for labels (B, target_len)

        Returns:
            Dictionary with 'loss' and 'logits'
        """
        # Map brain embeddings to T5-compatible representation
        mapped_embeddings = self.mapper(brain_embeddings, mask=brain_mask)

        # Create encoder outputs for T5 decoder
        # T5 expects (batch, seq_len, hidden_size) where hidden_size = 1024 for t5-large
        encoder_outputs = BaseModelOutput(
            last_hidden_state=mapped_embeddings,
        )

        # Prepare attention mask for encoder outputs (invert padding mask)
        if brain_mask is not None:
            attention_mask = ~brain_mask  # True = valid token
        else:
            attention_mask = torch.ones(
                mapped_embeddings.shape[:2],
                dtype=torch.long,
                device=mapped_embeddings.device,
            )

        # Forward through T5 decoder
        outputs = self.t5_model(
            encoder_outputs=encoder_outputs,
            attention_mask=attention_mask,
            labels=labels,
            decoder_attention_mask=decoder_attention_mask,
        )

        return {"loss": outputs.loss, "logits": outputs.logits}

    def generate(
        self,
        brain_embeddings: torch.Tensor,
        brain_mask: torch.Tensor | None = None,
        max_length: int | None = None,
        num_beams: int | None = None,
    ) -> list[str]:
        """
        Generate text from brain embeddings (no teacher forcing).

        Args:
            brain_embeddings: Word embeddings from brain encoder (B, seq_len, embed_dim)
            brain_mask: Padding mask for brain embeddings (B, seq_len), True = padding
            max_length: Maximum generation length
            num_beams: Number of beams for beam search

        Returns:
            List of generated sentences
        """
        max_length = max_length or self.max_generation_length
        num_beams = num_beams or self.generation_num_beams

        # Map brain embeddings
        mapped_embeddings = self.mapper(brain_embeddings, mask=brain_mask)

        # Create encoder outputs
        encoder_outputs = BaseModelOutput(
            last_hidden_state=mapped_embeddings,
        )

        # Prepare attention mask
        if brain_mask is not None:
            attention_mask = ~brain_mask
        else:
            attention_mask = torch.ones(
                mapped_embeddings.shape[:2],
                dtype=torch.long,
                device=mapped_embeddings.device,
            )

        # Generate using T5
        with torch.no_grad():
            generated_ids = self.t5_model.generate(
                encoder_outputs=encoder_outputs,
                attention_mask=attention_mask,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True,
                repetition_penalty=2.0,
                length_penalty=1.5,
                pad_token_id=self.t5_tokenizer.pad_token_id,
            )

        # Decode to text
        generated_texts = self.t5_tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )

        return generated_texts

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Training step with teacher forcing."""
        outputs = self.forward(
            brain_embeddings=batch["brain_embeddings"],
            brain_mask=batch.get("brain_mask"),
            labels=batch["labels"],
            decoder_attention_mask=batch.get("decoder_attention_mask"),
        )
        
        loss = outputs["loss"]
        
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        
        return loss

    def on_validation_epoch_start(self) -> None:
        """Reset generation tracking at start of validation."""
        self._val_generated_sentences = []
        self._val_generation_count = 0

    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Validation step with loss computation and optional generation."""
        # Compute loss with teacher forcing
        outputs = self.forward(
            brain_embeddings=batch["brain_embeddings"],
            brain_mask=batch.get("brain_mask"),
            labels=batch["labels"],
            decoder_attention_mask=batch.get("decoder_attention_mask"),
        )
        
        loss = outputs["loss"]
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        
        # Generate sentences until we have enough samples
        if self._val_generation_count < self.val_generate_samples:
            n_remaining = self.val_generate_samples - self._val_generation_count
            n_samples = min(n_remaining, len(batch["brain_embeddings"]))
            
            # Generate
            generated_texts = self.generate(
                brain_embeddings=batch["brain_embeddings"][:n_samples],
                brain_mask=batch.get("brain_mask", None)[:n_samples] if batch.get("brain_mask") is not None else None,
            )
            
            # Decode target sentences
            target_texts = self.t5_tokenizer.batch_decode(
                batch["labels"][:n_samples], skip_special_tokens=True
            )
            
            # Store for logging
            for tgt, gen in zip(target_texts, generated_texts):
                self._val_generated_sentences.append({
                    "target": tgt,
                    "generated": gen,
                })
            
            self._val_generation_count += n_samples
        
        return loss

    def on_validation_epoch_end(self) -> None:
        """Compute metrics and log generated sentences at end of validation epoch."""
        if not self._val_generated_sentences:
            return
        
        # Extract targets and predictions
        targets = [s["target"] for s in self._val_generated_sentences]
        predictions = [s["generated"] for s in self._val_generated_sentences]
        
        # Compute WER
        wer_score = compute_wer(predictions, targets)
        self.log("val_wer", wer_score, prog_bar=True)
        
        # Compute BERTScore
        bertscore_results = compute_bertscore(predictions, targets)
        for metric_name, value in bertscore_results.items():
            self.log(f"val_{metric_name}", value)
        
        # Print examples
        print("\n" + "=" * 80)
        print(f"VALIDATION GENERATION EXAMPLES (n={len(self._val_generated_sentences)})")
        print(f"WER: {wer_score:.4f} | BERTScore F1: {bertscore_results['bertscore_f1']:.4f}")
        print("=" * 80)
        for i, sample in enumerate(self._val_generated_sentences[:10]):  # Print first 10
            print(f"\nExample {i + 1}:")
            print(f"  Target:    {sample['target']}")
            print(f"  Generated: {sample['generated']}")
        if len(self._val_generated_sentences) > 10:
            print(f"\n... and {len(self._val_generated_sentences) - 10} more examples")
        print("=" * 80 + "\n")
        
        # Log to wandb
        if self.logger:
            try:
                import wandb
                # Create a table for wandb
                table_data = [
                    [i, sample["target"], sample["generated"]]
                    for i, sample in enumerate(self._val_generated_sentences)
                ]
                table = wandb.Table(
                    columns=["idx", "target", "generated"],
                    data=table_data,
                )
                self.logger.experiment.log({
                    "val_generation_table": table,
                    "global_step": self.global_step,
                })
            except (ImportError, AttributeError):
                # Fallback: log as text
                for i, sample in enumerate(self._val_generated_sentences):
                    if hasattr(self.logger.experiment, "add_text"):
                        self.logger.experiment.add_text(
                            f"val_generation/{i}",
                            f"Target: {sample['target']}\nGenerated: {sample['generated']}",
                            self.current_epoch,
                        )
        
        # Reset for next epoch
        self._val_generated_sentences = []
        self._val_generation_count = 0

    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        # Only optimize mapper parameters
        optimizer = optim.AdamW(
            self.mapper.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        
        # Linear warmup then cosine decay
        def lr_lambda(step: int) -> float:
            if step < self.warmup_steps:
                return step / max(1, self.warmup_steps)
            progress = (step - self.warmup_steps) / max(
                1, self.trainer.estimated_stepping_batches - self.warmup_steps
            )
            return 0.5 * (1.0 + np.cos(np.pi * progress))
        
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }


def load_brain_encoder_from_checkpoint(
    experiment_dir: str | Path,
    device: str = "cuda",
) -> tuple[nn.Module, nn.Module | None, dict]:
    """
    Load a brain encoder model and optional transformer from a checkpoint.
    
    Args:
        experiment_dir: Path to experiment directory containing:
            - config.yaml: Experiment configuration
            - best.ckpt or last.ckpt: Model checkpoint
        device: Device to load model on
    
    Returns:
        Tuple of (brain_model, transformer, config_dict)
        Both models are in eval mode with frozen parameters.
    """
    experiment_dir = Path(experiment_dir)
    
    # Load config
    config_path = experiment_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found at {config_path}")
    
    with open(config_path) as f:
        config = yaml.unsafe_load(f)
    
    # Find checkpoint
    best_ckpt = experiment_dir / "best.ckpt"
    last_ckpt = experiment_dir / "last.ckpt"
    
    if best_ckpt.exists():
        ckpt_path = best_ckpt
    elif last_ckpt.exists():
        ckpt_path = last_ckpt
    else:
        raise FileNotFoundError(
            f"No checkpoint found in {experiment_dir}. "
            f"Expected best.ckpt or last.ckpt"
        )
    
    print(f"Loading checkpoint from {ckpt_path}")
    
    # Load checkpoint
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = checkpoint["state_dict"]
    
    # Build model architecture from config using pydantic TypeAdapter
    import pydantic
    from neuraltrain.models import ModelConfig
    
    brain_model_config = pydantic.TypeAdapter(ModelConfig).validate_python(
        config["brain_model_config"]
    )
    
    # Get dimensions from checkpoint
    # Find the first weight to determine input channels
    encoder_weight_key = None
    for key in state_dict:
        if "model.encoder.sequence.0" in key and "weight" in key:
            encoder_weight_key = key
            break
    
    if encoder_weight_key is None:
        # Try merger weight
        for key in state_dict:
            if "model.merger" in key and "weight" in key:
                encoder_weight_key = key
                break
    
    # Get output dimension from the last linear layer or transformer
    output_dim = config["data"]["feature"].get("layers", 0.5)
    # T5-large hidden size is 1024
    n_outputs = 1024
    
    # For input channels, use the merger channels or infer from config
    n_in_channels = config["brain_model_config"].get("merger_channels", 270)
    
    # Build brain model
    brain_model = brain_model_config.build(
        n_in_channels=n_in_channels,
        n_outputs=n_outputs,
    )
    
    # Load brain model weights
    brain_model_state = {
        k.replace("model.", "", 1): v 
        for k, v in state_dict.items() 
        if k.startswith("model.")
    }
    brain_model.load_state_dict(brain_model_state, strict=False)
    brain_model.to(device)
    brain_model.eval()
    
    # Freeze brain model
    for param in brain_model.parameters():
        param.requires_grad = False
    
    # Build transformer if used
    transformer = None
    if config.get("use_transformer", False):
        transformer_config = pydantic.TypeAdapter(ModelConfig).validate_python(
            config["transformer_config"]
        )
        transformer = transformer_config.build(dim=n_outputs)
        
        # Load transformer weights
        transformer_state = {
            k.replace("transformer.", "", 1): v
            for k, v in state_dict.items()
            if k.startswith("transformer.")
        }
        transformer.load_state_dict(transformer_state, strict=False)
        transformer.to(device)
        transformer.eval()
        
        # Freeze transformer
        for param in transformer.parameters():
            param.requires_grad = False
    
    return brain_model, transformer, config
