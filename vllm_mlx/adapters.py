# SPDX-License-Identifier: Apache-2.0
"""
Adapter system for vllm-mlx.

Supports loading LoRA-style adapters and ScalarLM Tokenformer adapters
for fine-tuned models.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np

logger = logging.getLogger(__name__)


class AdapterWeights:
    """Container for adapter weights in MLX format."""

    def __init__(self, weights: Dict[str, Any], adapter_id: str):
        """
        Initialize adapter weights.

        Args:
            weights: Dictionary mapping parameter names to MLX arrays
            adapter_id: Unique identifier for this adapter
        """
        self.weights = weights
        self.adapter_id = adapter_id

    @classmethod
    def from_pytorch_checkpoint(
        cls,
        checkpoint_path: str,
        adapter_id: str,
        filter_keys: Optional[List[str]] = None
    ) -> "AdapterWeights":
        """
        Load adapter from PyTorch checkpoint file.

        Args:
            checkpoint_path: Path to .pt checkpoint file
            adapter_id: Unique identifier
            filter_keys: Optional list of key substrings to filter

        Returns:
            AdapterWeights instance
        """
        import mlx.core as mx
        import torch

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        logger.info(f"Loading PyTorch checkpoint from {checkpoint_path}")

        # Load PyTorch checkpoint
        try:
            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except Exception:
            state_dict = torch.load(checkpoint_path, map_location="cpu")

        # Handle nested structures
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        elif "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        logger.info(f"Checkpoint contains {len(state_dict)} parameters")

        # Convert to MLX
        mlx_weights = {}
        for key, value in state_dict.items():
            # Filter if requested
            if filter_keys is not None:
                if not any(filter_key in key for filter_key in filter_keys):
                    continue

            # Convert PyTorch → numpy → MLX
            try:
                numpy_array = value.detach().cpu().numpy()
                mlx_weights[key] = mx.array(numpy_array)
                logger.debug(f"Converted {key}: shape={mlx_weights[key].shape}")
            except Exception as e:
                logger.warning(f"Failed to convert {key}: {e}")
                continue

        logger.info(f"Converted {len(mlx_weights)} parameters to MLX")

        return cls(mlx_weights, adapter_id)


class ModelAdapter:
    """Applies adapter weights to MLX models."""

    def __init__(self, model: Any):
        """
        Initialize adapter for an MLX model.

        Args:
            model: The base MLX model
        """
        self.model = model
        self.original_weights = {}
        self._save_original_weights()

    def _save_original_weights(self):
        """Save original model weights (especially lm_head)."""
        import mlx.core as mx

        # Save lm_head weights if present
        if hasattr(self.model, "lm_head"):
            lm_head = self.model.lm_head
            if hasattr(lm_head, "weight"):
                self.original_weights["lm_head.weight"] = lm_head.weight
            if hasattr(lm_head, "bias") and lm_head.bias is not None:
                self.original_weights["lm_head.bias"] = lm_head.bias

        logger.info(f"Saved {len(self.original_weights)} original weights")

    def apply_adapter(self, adapter: AdapterWeights) -> bool:
        """
        Apply adapter weights to the model.

        Args:
            adapter: Adapter weights to apply

        Returns:
            True if successful
        """
        import mlx.core as mx

        logger.info(f"Applying adapter {adapter.adapter_id} with {len(adapter.weights)} weights")

        success_count = 0
        failed_keys = []

        for key, value in adapter.weights.items():
            try:
                # Navigate to the parameter
                parts = key.split(".")
                obj = self.model

                for part in parts[:-1]:
                    if hasattr(obj, part):
                        obj = getattr(obj, part)
                    else:
                        failed_keys.append(key)
                        break

                # Set the parameter
                param_name = parts[-1]
                if hasattr(obj, param_name):
                    setattr(obj, param_name, value)
                    success_count += 1
                else:
                    failed_keys.append(key)

            except Exception as e:
                logger.error(f"Failed to apply {key}: {e}")
                failed_keys.append(key)

        if failed_keys:
            logger.warning(f"Failed to apply {len(failed_keys)} weights")

        logger.info(f"Successfully applied {success_count} weights")
        return success_count > 0

    def restore_original(self) -> bool:
        """
        Restore original model weights.

        Returns:
            True if successful
        """
        logger.info("Restoring original weights")

        for key, value in self.original_weights.items():
            try:
                parts = key.split(".")
                obj = self.model

                for part in parts[:-1]:
                    if hasattr(obj, part):
                        obj = getattr(obj, part)

                param_name = parts[-1]
                if hasattr(obj, param_name):
                    setattr(obj, param_name, value)

            except Exception as e:
                logger.error(f"Failed to restore {key}: {e}")

        logger.info("Original weights restored")
        return True


class AdapterManager:
    """Manages multiple adapters with LRU caching."""

    def __init__(self, model: Any, capacity: int = 4):
        """
        Initialize adapter manager.

        Args:
            model: The base MLX model
            capacity: Maximum number of cached adapters
        """
        self.model = model
        self.capacity = capacity
        self.adapter = ModelAdapter(model)

        self._adapters: Dict[str, AdapterWeights] = {}
        self._active_adapter: Optional[str] = None
        self._lru_order: List[str] = []

        logger.info(f"Initialized AdapterManager with capacity {capacity}")

    def register_adapter(
        self,
        adapter_id: str,
        checkpoint_path: str,
        filter_keys: Optional[List[str]] = None
    ) -> bool:
        """
        Register a new adapter from checkpoint.

        Args:
            adapter_id: Unique identifier
            checkpoint_path: Path to .pt checkpoint
            filter_keys: Optional filter for weights

        Returns:
            True if successful
        """
        try:
            logger.info(f"Registering adapter {adapter_id}")

            # Load adapter
            adapter_weights = AdapterWeights.from_pytorch_checkpoint(
                checkpoint_path,
                adapter_id,
                filter_keys or ["tokenformer", "lm_head"]
            )

            # Evict if needed
            if len(self._adapters) >= self.capacity:
                self._evict_lru()

            self._adapters[adapter_id] = adapter_weights
            self._update_lru(adapter_id)

            logger.info(f"Adapter {adapter_id} registered")
            return True

        except Exception as e:
            logger.error(f"Failed to register adapter {adapter_id}: {e}")
            return False

    def activate_adapter(self, adapter_id: str) -> bool:
        """
        Activate an adapter.

        Args:
            adapter_id: Adapter to activate

        Returns:
            True if successful
        """
        if adapter_id not in self._adapters:
            logger.error(f"Adapter {adapter_id} not registered")
            return False

        # Already active?
        if self._active_adapter == adapter_id:
            logger.debug(f"Adapter {adapter_id} already active")
            self._update_lru(adapter_id)
            return True

        # Deactivate current
        if self._active_adapter is not None:
            logger.info(f"Deactivating adapter {self._active_adapter}")
            self.adapter.restore_original()

        # Activate new
        logger.info(f"Activating adapter {adapter_id}")
        adapter_weights = self._adapters[adapter_id]
        success = self.adapter.apply_adapter(adapter_weights)

        if success:
            self._active_adapter = adapter_id
            self._update_lru(adapter_id)

        return success

    def deactivate_adapter(self) -> bool:
        """Deactivate current adapter."""
        if self._active_adapter is None:
            return True

        logger.info(f"Deactivating adapter {self._active_adapter}")
        success = self.adapter.restore_original()

        if success:
            self._active_adapter = None

        return success

    def get_active_adapter(self) -> Optional[str]:
        """Get currently active adapter ID."""
        return self._active_adapter

    def list_adapters(self) -> List[str]:
        """List all registered adapters."""
        return list(self._adapters.keys())

    def _update_lru(self, adapter_id: str):
        """Update LRU order."""
        if adapter_id in self._lru_order:
            self._lru_order.remove(adapter_id)
        self._lru_order.append(adapter_id)

    def _evict_lru(self):
        """Evict least recently used adapter."""
        if not self._lru_order:
            return

        lru_id = self._lru_order[0]

        # Don't evict active
        if lru_id == self._active_adapter:
            if len(self._lru_order) > 1:
                lru_id = self._lru_order[1]
            else:
                logger.warning("Cannot evict active adapter")
                return

        logger.info(f"Evicting LRU adapter {lru_id}")
        del self._adapters[lru_id]
        self._lru_order.remove(lru_id)
