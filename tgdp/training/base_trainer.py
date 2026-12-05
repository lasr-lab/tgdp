"""Base class for trainers."""

from __future__ import annotations

from abc import ABC
from typing import Any

import lightning.pytorch as pl
import torch

from ..agent import BaseAgent
from ..datasets import BaseDataset


class BaseTrainer(pl.Trainer, ABC):
    """Base class for trainers."""

    agent: BaseAgent
    dataset: BaseDataset
    device: torch.device

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the BaseTrainer."""
        super(BaseTrainer, self).__init__(*args, **kwargs)

    def train(self) -> None:
        """Train the model."""
        raise NotImplementedError("The train method must be implemented by the subclass.")

    def rollout_episodes(
        self,
        n_episodes: int = 1,
    ) -> list[dict[str, Any]]:
        """Roll out episodes in the environment.

        Args:
            n_episodes (int): The number of episodes to roll out.

        Returns:
            list[dict[str, Any]]: List of dictionaries containing episode data.

        """
        raise NotImplementedError("The rollout_episodes method must be implemented by the subclass.")
