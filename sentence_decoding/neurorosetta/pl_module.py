"""
PyTorch Lightning module for NeuroRosetta training.

This module wraps the BrainToTextLlama model for training with Lightning,
handling the frozen brain encoder, loss computation, and metrics logging.
"""

import math
from collections import Counter
from typing import Any, Dict, List, Optional

import evaluate
import lightning.pytorch as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from jiwer import wer
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .brain_encoder import FrozenBrainEncoder
from .generate import BrainTextGenerator
from .model import BrainToTextLlama


class NeuroRosettaModule(pl.LightningModule):
    """
    Lightning module for brain-to-text LLM training.

    This module:
    1. Wraps a BrainToTextLlama model
    2. Uses a frozen brain encoder to extract embeddings
    3. Computes cross-entropy loss on target tokens (not prompt)
    4. Supports auxiliary losses for regularization
    """

    def __init__(
        self,
        model: BrainToTextLlama,
        brain_encoder: FrozenBrainEncoder,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        warmup_steps: int = 100,
        total_steps: int = 10000,
        lambda_aux: float = 0.0,
        retrieval_t5_embeddings: Optional[torch.Tensor] = None,
        retrieval_words: Optional[List[str]] = None,
    ):
        """
        Initialize the Lightning module.

        Args:
            model: The BrainToTextLlama model to train.
            brain_encoder: Frozen brain encoder for embedding extraction.
            learning_rate: Learning rate for AdamW.
            weight_decay: Weight decay for AdamW.
            warmup_steps: Number of warmup steps.
            total_steps: Total training steps for scheduler.
            lambda_aux: Weight for auxiliary loss.
            retrieval_t5_embeddings: T5 embeddings for retrieval set (top-50 words).
                Shape: (50, 1024). Used for sanity check accuracy.
            retrieval_words: List of words corresponding to retrieval embeddings.
        """
        super().__init__()
        self.model = model
        self.brain_encoder = brain_encoder
        self.brain_encoder.eval()  # Ensure frozen encoder is in eval mode

        # Training hyperparameters
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.lambda_aux = lambda_aux

        # Loss function
        self.loss_fct = nn.CrossEntropyLoss(reduction="mean", ignore_index=-100)

        # Metrics
        self.bertscore = evaluate.load("bertscore")

        # Generator for validation
        self.generator = BrainTextGenerator(model)

        # Validation outputs for WER/BERTScore computation
        self.validation_outputs: List[Dict[str, str]] = []

        # Retrieval accuracy setup (sanity check for frozen brain encoder)
        self.retrieval_words = retrieval_words
        if retrieval_t5_embeddings is not None:
            # L2 normalize and register as buffer
            normalized = F.normalize(retrieval_t5_embeddings.float(), p=2, dim=1)
            self.register_buffer("retrieval_t5_embeddings", normalized)
            self.retrieval_word_to_idx = {w: i for i, w in enumerate(retrieval_words)}
        else:
            self.retrieval_t5_embeddings = None
            self.retrieval_word_to_idx = {}

        # Accumulate retrieval predictions during validation
        self.retrieval_predictions: List[Dict[str, Any]] = []

        # Save hyperparameters (excluding large objects)
        self.save_hyperparameters(ignore=["model", "brain_encoder", "retrieval_t5_embeddings", "retrieval_words"])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        brain_embeddings: torch.Tensor,
        brain_attention_mask: torch.Tensor,
    ):
        """Forward pass through the model."""
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            brain_embeddings=brain_embeddings,
            brain_attention_mask=brain_attention_mask,
        )

    def encode_brain_data(self, batch: Dict[str, Any]) -> torch.Tensor:
        """
        Run the frozen brain encoder on the neural data.

        This is called in the training/validation step to ensure
        encoding happens on the correct device.
        """
        with torch.no_grad():
            neuro_list = batch["neuro_list"]
            subject_ids = batch.get("subject_ids")
            channel_positions = batch.get("channel_positions")

            # Process each sentence in the batch
            brain_embeddings_list = []
            for i in range(len(neuro_list)):
                # Move neural data to device
                sentence_neuro = [n.to(self.device) for n in neuro_list[i]]

                # Get subject_ids for this sentence if available
                sent_subject_ids = None
                if subject_ids is not None and subject_ids[i] is not None:
                    sent_subject_ids = subject_ids[i].to(self.device)

                # Get channel positions for this sentence if available
                sent_channel_pos = None
                if channel_positions is not None and channel_positions[i] is not None:
                    sent_channel_pos = channel_positions[i]

                emb = self.brain_encoder.forward_sentence(
                    neuro_list=sentence_neuro,
                    subject_ids=sent_subject_ids,
                    channel_positions=sent_channel_pos,
                )
                brain_embeddings_list.append(emb)

            # Pad brain embeddings
            max_brain_len = max(b.size(0) for b in brain_embeddings_list)
            brain_dim = brain_embeddings_list[0].size(1)
            batch_size = len(brain_embeddings_list)

            brain_embeddings = torch.zeros(
                batch_size, max_brain_len, brain_dim, device=self.device
            )
            brain_attention_mask = torch.zeros(
                batch_size, max_brain_len, device=self.device
            )

            for i, brain in enumerate(brain_embeddings_list):
                seq_len = brain.size(0)
                brain_embeddings[i, :seq_len] = brain
                brain_attention_mask[i, :seq_len] = 1.0

            return brain_embeddings, brain_attention_mask

    def compute_loss(
        self,
        batch: Dict[str, Any],
        brain_embeddings: torch.Tensor,
        brain_attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute cross-entropy loss only on target tokens (not prompt).

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        prompt_lengths = batch["prompt_lengths"].to(self.device)

        batch_size, seq_len = input_ids.shape

        # Forward pass
        outputs = self.model(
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
        ce_loss = self.loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1),
        )

        # Compute auxiliary loss
        aux_loss = self.model.compute_auxiliary_loss(brain_embeddings=brain_embeddings)

        # Total loss
        total_loss = ce_loss + self.lambda_aux * aux_loss

        metrics = {
            "ce_loss": ce_loss.item(),
            "aux_loss": aux_loss.item() if isinstance(aux_loss, torch.Tensor) else aux_loss,
            "total_loss": total_loss.item(),
            "num_tokens": num_tokens.item(),
        }

        return total_loss, metrics

    @torch.no_grad()
    def generate_text(
        self,
        brain_embeddings: torch.Tensor,
        brain_attention_mask: torch.Tensor,
        max_new_tokens: int = 64,
    ) -> List[str]:
        """
        Generate text from brain embeddings.

        Args:
            brain_embeddings: Brain embeddings. Shape: (batch, seq, dim)
            brain_attention_mask: Attention mask. Shape: (batch, seq)
            max_new_tokens: Maximum tokens to generate.

        Returns:
            List of generated strings.
        """
        return self.generator.generate_batch(
            brain_embeddings_batch=brain_embeddings,
            prompt="Transcribe the neural recording:",
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        """Training step."""
        # Encode brain data on the correct device
        brain_embeddings, brain_attention_mask = self.encode_brain_data(batch)

        # Compute loss
        loss, metrics = self.compute_loss(batch, brain_embeddings, brain_attention_mask)

        # Get actual batch size
        batch_size = len(batch["neuro_list"])

        # Log metrics
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("train/ce_loss", metrics["ce_loss"], on_step=True, on_epoch=False, batch_size=batch_size)
        self.log("train/aux_loss", metrics["aux_loss"], on_step=True, on_epoch=False, batch_size=batch_size)

        # Log gate values periodically
        if batch_idx % 100 == 0:
            gate_values = self.model.get_cross_attention_gate_values()
            for layer, value in gate_values.items():
                self.log(f"gates/layer_{layer}", value, on_step=True, on_epoch=False)

        return loss

    def on_validation_epoch_start(self) -> None:
        """Clear validation outputs at start of epoch."""
        self.validation_outputs.clear()
        self.retrieval_predictions.clear()

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, float]:
        """Validation step."""
        # Encode brain data on the correct device
        brain_embeddings, brain_attention_mask = self.encode_brain_data(batch)

        # Compute loss
        loss, metrics = self.compute_loss(batch, brain_embeddings, brain_attention_mask)

        # Get actual batch size
        batch_size = len(batch["neuro_list"])

        # Log metrics
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch_size)
        self.log("val/ce_loss", metrics["ce_loss"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)

        # Compute retrieval accuracy (sanity check for frozen brain encoder)
        if self.retrieval_t5_embeddings is not None:
            self._accumulate_retrieval_predictions(batch)

        # Only generate text for first N batches (generation is slow)
        max_gen_batches = 10
        if batch_idx < max_gen_batches:
            generated_texts = self.generate_text(brain_embeddings, brain_attention_mask)
            target_texts = batch["target_texts"]

            for gen, tgt in zip(generated_texts, target_texts):
                self.validation_outputs.append({"generated": gen, "target": tgt})

        return metrics

    @torch.no_grad()
    def _accumulate_retrieval_predictions(self, batch: Dict[str, Any]) -> None:
        """
        Accumulate retrieval predictions for computing balanced top-10 accuracy.

        For each word in the batch that's in the retrieval set (top-50 words),
        check if it's correctly retrieved in the top-10 by cosine similarity.
        """
        neuro_list = batch["neuro_list"]
        word_lists = batch.get("word_lists", None)

        if word_lists is None:
            return

        for i in range(len(neuro_list)):
            sentence_neuro = [n.to(self.device) for n in neuro_list[i]]
            words = word_lists[i]

            # Get subject_ids for this sentence if available
            subject_ids = batch.get("subject_ids")
            sent_subject_ids = None
            if subject_ids is not None and subject_ids[i] is not None:
                sent_subject_ids = subject_ids[i].to(self.device)

            # Get channel positions
            channel_positions = batch.get("channel_positions")
            sent_channel_pos = None
            if channel_positions is not None and channel_positions[i] is not None:
                sent_channel_pos = channel_positions[i]

            # Get raw T5-aligned embeddings (without T5-to-Llama mapping)
            raw_embeddings = self.brain_encoder.forward_sentence_raw(
                neuro_list=sentence_neuro,
                subject_ids=sent_subject_ids,
                channel_positions=sent_channel_pos,
            )

            # Compute cosine similarity with retrieval set
            # raw_embeddings: (n_words, 1024), retrieval_t5_embeddings: (50, 1024)
            similarities = torch.mm(raw_embeddings, self.retrieval_t5_embeddings.t())

            # Get top-10 predictions for each word
            top10_indices = torch.topk(similarities, k=10, dim=1).indices

            # Check which words are in retrieval set and if prediction is correct
            for j, word in enumerate(words):
                word_lower = word.lower().strip()
                if word_lower in self.retrieval_word_to_idx:
                    true_idx = self.retrieval_word_to_idx[word_lower]
                    predicted_top10 = top10_indices[j].cpu().tolist()
                    is_correct = true_idx in predicted_top10

                    self.retrieval_predictions.append({
                        "word": word_lower,
                        "true_idx": true_idx,
                        "is_correct": is_correct,
                    })

    def _compute_balanced_retrieval_accuracy(self) -> float:
        """
        Compute balanced (macro-averaged) top-10 retrieval accuracy.

        Balanced accuracy = mean of per-class accuracies, where each class
        is one of the 50 retrieval words.

        Returns:
            Balanced accuracy as a float between 0 and 1.
        """
        if not self.retrieval_predictions:
            return 0.0

        # Group predictions by word class
        per_word_correct = Counter()
        per_word_total = Counter()

        for pred in self.retrieval_predictions:
            word = pred["word"]
            per_word_total[word] += 1
            if pred["is_correct"]:
                per_word_correct[word] += 1

        # Compute per-class accuracy and average
        accuracies = []
        for word in per_word_total:
            acc = per_word_correct[word] / per_word_total[word]
            accuracies.append(acc)

        if not accuracies:
            return 0.0

        return sum(accuracies) / len(accuracies)

    def on_validation_epoch_end(self) -> None:
        """Compute and log perplexity, WER, BERTScore, retrieval accuracy at end of validation epoch."""
        val_loss = self.trainer.callback_metrics.get("val/loss", None)
        if val_loss is not None:
            perplexity = math.exp(val_loss) if val_loss < 20 else float("inf")
            self.log("val/perplexity", perplexity, prog_bar=True)

        # Compute balanced top-10 retrieval accuracy (sanity check for frozen brain encoder)
        if self.retrieval_predictions:
            balanced_acc = self._compute_balanced_retrieval_accuracy()
            self.log("val/brain_retrieval_top10_balanced_acc", balanced_acc, prog_bar=True)
            print(f"\n[Brain Encoder Sanity Check] Top-10 Balanced Accuracy: {balanced_acc:.4f}")

        # Compute WER and BERTScore if we have outputs
        if self.validation_outputs:
            generated = [o["generated"] for o in self.validation_outputs]
            targets = [o["target"] for o in self.validation_outputs]

            # Filter out empty strings to avoid WER errors
            valid_pairs = [
                (g, t) for g, t in zip(generated, targets) if g.strip() and t.strip()
            ]

            if valid_pairs:
                valid_generated, valid_targets = zip(*valid_pairs)

                # Compute WER
                word_error_rate = wer(list(valid_targets), list(valid_generated))
                self.log("val/wer", word_error_rate, prog_bar=True)

                # Compute BERTScore
                bert_results = self.bertscore.compute(
                    predictions=list(valid_generated),
                    references=list(valid_targets),
                    lang="en",
                    device=self.device,
                )
                avg_precision = sum(bert_results["precision"]) / len(bert_results["precision"])
                avg_recall = sum(bert_results["recall"]) / len(bert_results["recall"])
                avg_f1 = sum(bert_results["f1"]) / len(bert_results["f1"])

                self.log("val/bertscore_precision", avg_precision)
                self.log("val/bertscore_recall", avg_recall)
                self.log("val/bertscore_f1", avg_f1, prog_bar=True)

            # Print and log 5 example outputs
            print("\n" + "=" * 60)
            print("Example Validation Outputs")
            print("=" * 60)

            examples_to_show = min(5, len(self.validation_outputs))
            example_table = []

            for i in range(examples_to_show):
                target = self.validation_outputs[i]["target"]
                generated = self.validation_outputs[i]["generated"]
                print(f"\n[Example {i + 1}]")
                print(f"  Target:    {target}")
                print(f"  Generated: {generated}")
                example_table.append({"target": target, "generated": generated})

            print("=" * 60 + "\n")

            # Log to wandb if available
            if self.logger and hasattr(self.logger, "experiment"):
                try:
                    import wandb
                    table = wandb.Table(columns=["target", "generated"])
                    for ex in example_table:
                        table.add_data(ex["target"], ex["generated"])
                    self.logger.experiment.log({"val/examples": table})
                except Exception:
                    pass  # wandb logging failed, but that's okay

            # Clear validation outputs for next epoch
            self.validation_outputs.clear()

    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        # Only optimize trainable parameters
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        optimizer = AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        # Warmup + cosine annealing
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=self.warmup_steps,
        )
        main_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.total_steps - self.warmup_steps),
            eta_min=self.learning_rate * 0.1,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[self.warmup_steps],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def get_trainable_summary(self) -> Dict[str, Any]:
        """Get summary of trainable vs frozen parameters."""
        llm_info = self.model.get_trainable_parameters()

        brain_params = 0
        for p in self.brain_encoder.parameters():
            if not isinstance(p, torch.nn.parameter.UninitializedParameter):
                brain_params += p.numel()

        return {
            "brain_encoder_params": brain_params,
            "llm_total": llm_info["total"],
            "llm_trainable": llm_info["trainable"],
            "llm_trainable_percent": llm_info["trainable_percent"],
        }
