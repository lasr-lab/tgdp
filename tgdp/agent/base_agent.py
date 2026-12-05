"""Base class for agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import lightning.pytorch as pl
import numpy as np
import torch
from tensordict import TensorDict


class BaseAgent(pl.LightningModule, ABC):
    """Base class for agents."""

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """Alias for act() method.

        Computes the action to take in the given observation.

        Args:
            observation (torch.Tensor): The current observation. (batch_size, observation_dim)

        Returns:
            torch.Tensor: The action to take for each observation. (batch_size, action_dim)

        """
        return self.act(observation)

    def act(self, observation: torch.Tensor) -> torch.Tensor:
        """Compute the action to take in the given observation.

        Args:
            observation (torch.Tensor): The current observation. (batch_size, observation_dim)

        Returns:
            torch.Tensor: The action to take for each observation. (batch_size, action_dim)

        """
        raise NotImplementedError("The act method must be implemented by the subclass.")

    @abstractmethod
    def training_step(self, batch: TensorDict, batch_idx: int) -> torch.Tensor:
        """Perform a single training step.

        Args:
            batch (TensorDict): A batch of data containing observations, actions, and rewards.
            batch_idx (int): The index of the batch in the current epoch.

        Returns:
            torch.Tensor: The computed loss for the training step.

        """
        raise NotImplementedError("The training_step method must be implemented by the subclass.")

    @abstractmethod
    def configure_optimizers(self) -> list[torch.optim.Optimizer] | list[dict]:
        """Configure the optimizers and learning rate schedulers for the agent."""
        raise NotImplementedError("The configure_optimizers method must be implemented by the subclass.")

    @abstractmethod
    def delete_episode(self, idx: None | int | Sequence[int] | np.ndarray = None) -> None:
        """Delete existing plans of the agent.

        Delete existing plans of the agent. This is used when we run a fixed number of episodes in parallel and delete
        the plans of the episodes that have been completed.

        Args:
            idx (None | int | Sequence[int] | np.ndarray): The index of the batch to delete the plan for.
                If None, deletes plans for all batches.

        """
        raise NotImplementedError("The delete_episode method must be implemented by the subclass.")

    @abstractmethod
    def stash_episodes(self) -> None:
        """Stash the current episodes of the agent.

        This method is used to save the current planning state while running evaluation rollouts.

        """
        raise NotImplementedError("The stash_episodes method must be implemented by the subclass.")

    @abstractmethod
    def restore_episodes(self) -> None:
        """Restore the stashed episodes of the agent.

        This method is used to restore the stashed planning state after evaluation rollouts.

        """
        raise NotImplementedError("The restore_episodes method must be implemented by the subclass.")
