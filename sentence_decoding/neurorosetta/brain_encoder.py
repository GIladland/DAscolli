"""
Frozen brain encoder wrapper for loading sentence decoding checkpoints.

This module provides a wrapper class that loads a trained sentence decoding
checkpoint and provides a frozen interface for extracting brain embeddings.
"""

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pydantic
import torch
import torch.nn as nn
import yaml

from neuraltrain.models import ModelConfig

from .t5_llama_mapping import T5ToLlamaMapping


def parse_model_config(config_dict: dict):
    """Parse a config dict into the appropriate ModelConfig subclass."""
    adapter = pydantic.TypeAdapter(ModelConfig)
    return adapter.validate_python(config_dict)


class FrozenBrainEncoder(nn.Module):
    """
    Wrapper for loading and using frozen sentence decoder checkpoints.

    This class loads a trained BrainModule checkpoint (from sentence_decoding training)
    and provides a frozen interface for extracting brain embeddings to be used as
    input to the NeuroRosetta cross-attention LLM.

    The encoder consists of:
    - A CNN backbone (SimpleConvTimeAgg) that processes neural data
    - An optional TransformerEncoder that contextualizes word embeddings within sentences

    All parameters are frozen - this encoder is used only for inference.
    """

    def __init__(
        self,
        model: nn.Module,
        transformer: Optional[nn.Module] = None,
        device: str = "cuda",
        t5_llama_mapping: Optional[T5ToLlamaMapping] = None,
    ):
        """
        Initialize the frozen brain encoder.

        Args:
            model: The brain model (e.g., SimpleConvTimeAgg).
            transformer: Optional transformer for sentence-level contextualization.
            device: Device to run inference on.
            t5_llama_mapping: Optional T5-to-Llama mapping layer for converting
                brain embeddings to Llama embedding space.
        """
        super().__init__()
        self.model = model
        self.transformer = transformer
        self._device = device
        self.t5_llama_mapping = t5_llama_mapping

        # Freeze all parameters
        self._freeze()

    def _freeze(self):
        """Freeze all parameters and set to eval mode."""
        self.eval()
        for param in self.parameters():
            param.requires_grad = False

    def set_t5_llama_mapping(self, mapping: T5ToLlamaMapping) -> None:
        """
        Attach a T5-to-Llama mapping layer.

        Args:
            mapping: The T5ToLlamaMapping module to attach.
        """
        self.t5_llama_mapping = mapping.to(self._device)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        config_path: Optional[str] = None,
        device: str = "cuda",
    ) -> "FrozenBrainEncoder":
        """
        Load a frozen brain encoder from a checkpoint.

        Args:
            checkpoint_path: Path to the checkpoint file (best.ckpt or last.ckpt).
            config_path: Path to config.yaml. If None, looks in same directory as checkpoint.
            device: Device to load the model on.

        Returns:
            FrozenBrainEncoder instance with loaded weights.
        """
        checkpoint_path = Path(checkpoint_path)

        # Find config file
        if config_path is None:
            config_path = checkpoint_path.parent / "config.yaml"
        else:
            config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        # Load config
        with open(config_path) as f:
            config = yaml.unsafe_load(f)

        # Build model architecture
        brain_model_config = parse_model_config(config["brain_model_config"])

        # Get input dimensions from config
        # These are determined at runtime, so we need to get them from the checkpoint
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        # Infer dimensions from checkpoint state dict
        state_dict = checkpoint["state_dict"]

        # Find n_in_channels
        n_in_channels = None
        
        # Check if merger is used (input dimension independent)
        # We can detect this from config
        is_merger = getattr(brain_model_config, "merger", False)
        
        if is_merger:
            # If merger is used, input channels are handled dynamically by attention
            # The model definition doesn't depend on n_in_channels
            n_in_channels = 1 
        else:
            # Iterate keys to find input channels
            for key, value in state_dict.items():
                if "model.encoder.0.conv.weight" in key:
                    n_in_channels = value.shape[1]
                    break
                if "model.encoder.sequence.0.0.weight" in key: # SimpleConv
                    n_in_channels = value.shape[1]
                    break
                if "model.initial_linear.weight" in key:
                    n_in_channels = value.shape[1]
                    break
                if "model.block1.2.weight" in key: # EEGNet depthwise conv
                    # EEGNet depthwise: (D*F1, 1, Ch, 1) -> shape[2] is in_channels
                    # Actually check if it matches expectation
                    if value.ndim == 4:
                        n_in_channels = value.shape[2]
                        break

        # Find n_outputs
        n_outputs = None
        
        # 1. Check for temporal aggregation attention (SimpleConvTimeAgg)
        if "model.time_agg_out.Wa.weight" in state_dict:
             # BahdanauAttention: Wa is (hidden, input). We want input.
             # LazyLinear might have simple 'weight' key for Wa
             n_outputs = state_dict["model.time_agg_out.Wa.weight"].shape[1]

        # 2. Check for explicit final layers
        elif "model.final_linear.weight" in state_dict:
            n_outputs = state_dict["model.final_linear.weight"].shape[0]
            
        elif "model.classifier.weight" in state_dict: # EEGNet
            n_outputs = state_dict["model.classifier.weight"].shape[0]
            
        elif "model.final.weight" in state_dict: # SimpleConv with final layer
            w = state_dict["model.final.weight"]
            # ConvTranspose1d: (in, out, k) -> we want out (dim 1)
            # Linear: (out, in) -> we want out (dim 0)
            if w.ndim == 3 and w.shape[1] > w.shape[0]: # Heuristic for ConvTranspose1d
                n_outputs = w.shape[1]
            else:
                n_outputs = w.shape[0]

        # 3. Fallback: Check last layer of encoder sequence (SimpleConv without final)
        if n_outputs is None:
             max_idx = -1
             for key in state_dict.keys():
                 if key.startswith("model.encoder.sequence."):
                     try:
                         parts = key.split(".")
                         idx = int(parts[3])
                         if idx > max_idx:
                             max_idx = idx
                     except (IndexError, ValueError):
                         pass
             
             if max_idx >= 0:
                 # Usually Conv1d at index 0 of the block
                 last_layer_key = f"model.encoder.sequence.{max_idx}.0.weight"
                 if last_layer_key in state_dict:
                     # Conv1d weight: (out, in, k). We want out.
                     n_outputs = state_dict[last_layer_key].shape[0]

        if n_in_channels is None or n_outputs is None:
            print(f"Failed to infer dimensions. keys sample: {list(state_dict.keys())[:50]}")
            raise ValueError("Could not infer model dimensions from checkpoint")

        # Build the brain model
        brain_model = brain_model_config.build(
            n_in_channels=n_in_channels,
            n_outputs=n_outputs,
        )

        # Build transformer if used
        transformer = None
        if config.get("use_transformer", False):
            transformer_config = parse_model_config(config["transformer_config"])
            transformer = transformer_config.build(dim=n_outputs)

        # Load state dict (extracting just the model parts)
        model_state_dict = {}
        transformer_state_dict = {}

        for key, value in state_dict.items():
            if key.startswith("model."):
                new_key = key[len("model."):]
                model_state_dict[new_key] = value
            elif key.startswith("transformer."):
                new_key = key[len("transformer."):]
                transformer_state_dict[new_key] = value

        brain_model.load_state_dict(model_state_dict, strict=False)
        if transformer is not None and transformer_state_dict:
            transformer.load_state_dict(transformer_state_dict, strict=False)

        # Move to device
        brain_model = brain_model.to(device)
        if transformer is not None:
            transformer = transformer.to(device)

        return cls(model=brain_model, transformer=transformer, device=device)

    @classmethod
    def from_experiment_folder(
        cls,
        folder: str,
        checkpoint: str = "best.ckpt",
        device: str = "cuda",
    ) -> "FrozenBrainEncoder":
        """
        Load from an experiment folder containing checkpoint and config.

        Args:
            folder: Path to experiment folder.
            checkpoint: Checkpoint filename (default: "best.ckpt").
            device: Device to load the model on.

        Returns:
            FrozenBrainEncoder instance.
        """
        folder = Path(folder)
        checkpoint_path = folder / checkpoint
        config_path = folder / "config.yaml"

        return cls.from_checkpoint(
            checkpoint_path=str(checkpoint_path),
            config_path=str(config_path),
            device=device,
        )

    @classmethod
    def create_random(
        cls,
        n_in_channels: int = 306,
        n_outputs: int = 1024,
        n_timesteps: int = 150,
        use_transformer: bool = True,
        device: str = "cuda",
    ) -> "FrozenBrainEncoder":
        """
        Create a randomly initialized brain encoder for testing.

        This is useful for testing the training pipeline without a pre-trained checkpoint.

        Args:
            n_in_channels: Number of input channels (default: 306 for MEG).
            n_outputs: Output embedding dimension (default: 1024).
            n_timesteps: Number of timesteps for initialization (default: 150 = 3s @ 50Hz).
            use_transformer: Whether to include the transformer.
            device: Device to create the model on.

        Returns:
            FrozenBrainEncoder instance with random weights.
        """
        from sentence_decoding.grids.defaults import default_config

        # Build brain model from default config
        brain_model_config = parse_model_config(default_config["brain_model_config"])
        brain_model = brain_model_config.build(
            n_in_channels=n_in_channels,
            n_outputs=n_outputs,
        )

        # Build transformer if requested
        transformer = None
        if use_transformer:
            transformer_config = parse_model_config(default_config["transformer_config"])
            transformer = transformer_config.build(dim=n_outputs)

        # Move to device
        brain_model = brain_model.to(device)
        if transformer is not None:
            transformer = transformer.to(device)

        # Initialize lazy parameters by running a dummy forward pass
        print("Initializing model parameters with dummy forward pass...")
        with torch.no_grad():
            dummy_input = torch.randn(2, n_in_channels, n_timesteps, device=device)
            dummy_subject_ids = torch.zeros(2, dtype=torch.long, device=device)
            try:
                _ = brain_model(dummy_input, dummy_subject_ids, None)
            except Exception as e:
                # Try without subject_ids if that fails
                try:
                    _ = brain_model(dummy_input)
                except Exception:
                    print(f"Warning: Could not initialize model: {e}")

        print(f"Created random brain encoder with {n_in_channels} input channels, "
              f"{n_outputs} output dim, transformer={use_transformer}")

        return cls(model=brain_model, transformer=transformer, device=device)

    def forward(
        self,
        neuro: torch.Tensor,
        subject_ids: Optional[torch.Tensor] = None,
        channel_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Extract brain embeddings from neural data.

        Args:
            neuro: Neural data tensor. Shape: (batch, channels, time)
            subject_ids: Optional subject IDs for subject-specific processing.
            channel_positions: Optional channel position information.

        Returns:
            L2-normalized embeddings. Shape: (batch, 1024)
        """
        with torch.no_grad():
            # Run through brain model
            model_name = self.model.__class__.__name__
            if "SimpleConv" in model_name:
                y_pred = self.model(neuro, subject_ids, channel_positions)
            elif model_name == "EEGNet":
                y_pred = self.model(neuro)
            elif model_name in ["LinearModel"]:
                y_pred = self.model(neuro, subject_ids)
            else:
                raise ValueError(f"Unknown model {model_name}")

            # Handle multi-dimensional outputs
            if len(y_pred.shape) == 3:
                y_pred = y_pred.reshape(y_pred.shape[0], -1)

            # L2 normalize
            y_pred = y_pred / y_pred.norm(dim=1, keepdim=True)

            # Apply T5-to-Llama mapping if available
            if self.t5_llama_mapping is not None:
                y_pred = self.t5_llama_mapping(y_pred)

        return y_pred

    def forward_sentence(
        self,
        neuro_list: List[torch.Tensor],
        subject_ids: Optional[torch.Tensor] = None,
        channel_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Extract embeddings for a full sentence with transformer contextualization.

        This method processes all words in a sentence and optionally applies
        the transformer to contextualize the embeddings within the sentence.

        Args:
            neuro_list: List of neural data tensors, one per word.
                        Each tensor has shape (channels, time).
            subject_ids: Optional subject ID (single value for the sentence).
            channel_positions: Optional channel positions.

        Returns:
            Contextualized embeddings. Shape: (n_words, 1024)
        """
        with torch.no_grad():
            # Stack all words into a batch
            neuro = torch.stack(neuro_list, dim=0)  # (n_words, channels, time)
            neuro = neuro.to(self._device)
            n_words = neuro.shape[0]

            # Prepare subject_ids if provided
            if subject_ids is not None:
                if subject_ids.dim() == 0:
                    subject_ids = subject_ids.expand(n_words)
                subject_ids = subject_ids.to(self._device)

            # Prepare channel_positions if provided
            # channel_positions should be (channels, pos_dim) and needs to be
            # expanded to (n_words, channels, pos_dim) for the batch
            if channel_positions is not None:
                channel_positions = channel_positions.to(self._device)
                if channel_positions.dim() == 2:
                    # Expand to match batch size
                    channel_positions = channel_positions.unsqueeze(0).expand(n_words, -1, -1)

            # Get CNN embeddings for all words
            y_pred = self.forward(neuro, subject_ids, channel_positions)

            # Apply transformer if available
            if self.transformer is not None:
                y_pred = self._apply_transformer(y_pred)

        return y_pred

    def _apply_transformer(self, y_pred: torch.Tensor) -> torch.Tensor:
        """
        Apply transformer to contextualize embeddings within a sentence.

        Args:
            y_pred: Word embeddings. Shape: (n_words, hidden_dim)

        Returns:
            Contextualized embeddings. Shape: (n_words, hidden_dim) or
            (n_words, llama_dim) if T5-to-Llama mapping is enabled.
        """
        # Add batch dimension for transformer
        transformer_input = y_pred.unsqueeze(0)  # (1, n_words, hidden_dim)
        mask = torch.ones(1, y_pred.shape[0], device=y_pred.device)

        # Forward through transformer
        transformer_output = self.transformer(transformer_input, mask=mask.bool())

        # Remove batch dimension
        out = transformer_output.squeeze(0)  # (n_words, hidden_dim)

        # L2 normalize
        out = out / out.norm(dim=1, keepdim=True)

        # Apply T5-to-Llama mapping if available
        if self.t5_llama_mapping is not None:
            out = self.t5_llama_mapping(out)

        return out

    def forward_batch_sentences(
        self,
        batch_neuro_lists: List[List[torch.Tensor]],
        subject_ids: Optional[List[torch.Tensor]] = None,
        channel_positions: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extract embeddings for a batch of sentences.

        Args:
            batch_neuro_lists: List of sentences, where each sentence is a list
                               of neural data tensors (one per word).
            subject_ids: Optional list of subject IDs, one per sentence.
            channel_positions: Optional channel positions.

        Returns:
            Tuple of:
            - Padded embeddings. Shape: (batch, max_words, 1024)
            - Attention mask. Shape: (batch, max_words)
        """
        embeddings_list = []
        lengths = []

        for i, neuro_list in enumerate(batch_neuro_lists):
            subj_ids = subject_ids[i] if subject_ids else None
            emb = self.forward_sentence(neuro_list, subj_ids, channel_positions)
            embeddings_list.append(emb)
            lengths.append(emb.shape[0])

        # Pad to max length
        max_len = max(lengths)
        batch_size = len(embeddings_list)
        hidden_dim = embeddings_list[0].shape[1]

        padded_embeddings = torch.zeros(batch_size, max_len, hidden_dim, device=self._device)
        attention_mask = torch.zeros(batch_size, max_len, device=self._device)

        for i, emb in enumerate(embeddings_list):
            seq_len = emb.shape[0]
            padded_embeddings[i, :seq_len] = emb
            attention_mask[i, :seq_len] = 1.0

        return padded_embeddings, attention_mask

    def forward_sentence_raw(
        self,
        neuro_list: List[torch.Tensor],
        subject_ids: Optional[torch.Tensor] = None,
        channel_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Extract raw T5-aligned embeddings without T5-to-Llama mapping.

        This is useful for computing retrieval accuracy against T5 vocabulary.

        Args:
            neuro_list: List of neural data tensors, one per word.
            subject_ids: Optional subject ID.
            channel_positions: Optional channel positions.

        Returns:
            Raw T5-aligned embeddings. Shape: (n_words, 1024)
        """
        with torch.no_grad():
            # Stack all words into a batch
            neuro = torch.stack(neuro_list, dim=0)
            neuro = neuro.to(self._device)
            n_words = neuro.shape[0]

            # Prepare subject_ids if provided
            if subject_ids is not None:
                if subject_ids.dim() == 0:
                    subject_ids = subject_ids.expand(n_words)
                subject_ids = subject_ids.to(self._device)

            # Prepare channel_positions if provided
            if channel_positions is not None:
                channel_positions = channel_positions.to(self._device)
                if channel_positions.dim() == 2:
                    channel_positions = channel_positions.unsqueeze(0).expand(n_words, -1, -1)

            # Run through brain model (same as forward)
            model_name = self.model.__class__.__name__
            if "SimpleConv" in model_name:
                y_pred = self.model(neuro, subject_ids, channel_positions)
            elif model_name == "EEGNet":
                y_pred = self.model(neuro)
            elif model_name in ["LinearModel"]:
                y_pred = self.model(neuro, subject_ids)
            else:
                raise ValueError(f"Unknown model {model_name}")

            # Handle multi-dimensional outputs
            if len(y_pred.shape) == 3:
                y_pred = y_pred.reshape(y_pred.shape[0], -1)

            # L2 normalize
            y_pred = y_pred / y_pred.norm(dim=1, keepdim=True)

            # Apply transformer if available (but NOT the T5-to-Llama mapping)
            if self.transformer is not None:
                transformer_input = y_pred.unsqueeze(0)
                mask = torch.ones(1, y_pred.shape[0], device=y_pred.device)
                transformer_output = self.transformer(transformer_input, mask=mask.bool())
                y_pred = transformer_output.squeeze(0)
                y_pred = y_pred / y_pred.norm(dim=1, keepdim=True)

        return y_pred

    @property
    def output_dim(self) -> int:
        """Get the output dimension of the encoder."""
        # If T5-to-Llama mapping is enabled, output is Llama dimension
        if self.t5_llama_mapping is not None:
            return self.t5_llama_mapping.output_dim
        # Try to infer from model
        if hasattr(self.model, "final_linear"):
            return self.model.final_linear.out_features
        if hasattr(self.model, "final"):
            return self.model.final.out_features
        # Default for sentence decoding models
        return 1024
