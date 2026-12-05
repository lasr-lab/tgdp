"""LightningCallback for saving and restoring the random generator states with checkpoints."""

from __future__ import annotations

import random
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch


class RNGStateCallback(pl.Callback):
    """Save the Python, NumPy, PyTorch and CUDA generator states in checkpoints and restore them on resume.

    The states are stored in the checkpoint's callback states and restored when training resumes from the checkpoint
    (``Trainer.fit(ckpt_path=...)``). Loading only the weights of a checkpoint does not restore them.
    """

    def state_dict(self) -> dict[str, Any]:
        """Return the current generator states.

        Returns:
            dict[str, Any]: The states, made of tensors, ints, floats and tuples only.

        """
        _, keys, pos, has_gauss, cached_gaussian = np.random.get_state(legacy=True)
        return {
            "python": random.getstate(),
            "numpy": {
                "keys": torch.from_numpy(np.asarray(keys, dtype=np.int64)),
                "pos": int(pos),
                "has_gauss": int(has_gauss),
                "cached_gaussian": float(cached_gaussian),
            },
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the generator states.

        Args:
            state_dict (dict[str, Any]): States returned by ``state_dict``.

        """
        random.setstate(state_dict["python"])
        numpy_state = state_dict["numpy"]
        np.random.set_state(
            (
                "MT19937",
                numpy_state["keys"].numpy().astype(np.uint32),
                numpy_state["pos"],
                numpy_state["has_gauss"],
                numpy_state["cached_gaussian"],
            )
        )
        torch.set_rng_state(state_dict["torch"])
        if state_dict["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state_dict["cuda"])
