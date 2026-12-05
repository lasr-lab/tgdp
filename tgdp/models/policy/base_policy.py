"""Base class for policies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from tensordict import TensorDict


class BasePolicy(torch.nn.Module, ABC):
    """Base class for policy models.

    This abstract class defines the interface for policy models, including methods
    for computing actions and losses. Subclasses should implement the compute_action
    and loss methods.
    """

    def forward(self, observation: torch.Tensor, plan: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        """Alias for compute_action."""
        return self.compute_action(observation, plan, t_idx)

    @abstractmethod
    def compute_action(self, observation: torch.Tensor, plan: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        """Compute an action based on the given plan.

        This method should be overridden by subclasses.

        Args:
            observation (torch.Tensor): The current observation to compute the action at. (batch, observation_dim)
            plan (torch.Tensor): The plan to compute the action on. (batch, horizon, sample_dimensions)
            t_idx (torch.Tensor): The time index of each plan to compute the action at. (batch,)

        Returns:
            torch.Tensor: The computed action. (batch, action_dim)

        """
        raise NotImplementedError("This method should be overridden by subclasses")

    @abstractmethod
    def loss(
        self,
        batch: TensorDict | None = None,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the loss for the given batch.

        This method should be overridden by subclasses.

        Args:
            batch (TensorDict | None): The batch to compute the loss on.

        Returns:
            tuple[torch.Tensor, TensorDict]: The loss and a TensorDict with the loss infos.

        """
        raise NotImplementedError("This method should be overridden by subclasses")
