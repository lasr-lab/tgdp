"""Base class for planners."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from tensordict import TensorDict


class BasePlanner(torch.nn.Module, ABC):
    """Base class for planners."""

    def __init__(
        self,
        horizon: int,
        plan_observations: bool = True,
        plan_actions: bool = True,
    ) -> None:
        """Initialize the BasePlanner."""
        super().__init__()
        self.horizon = horizon
        self.plan_observations = plan_observations
        self.plan_actions = plan_actions

    @abstractmethod
    def plan(self, observation: torch.Tensor) -> torch.Tensor:
        """Compute a plan for the given observation.

        This method generates an ensemble of candidate plans based on the provided observation. It then selects the
        best plan from the ensemble according to a specified reduction method.

        Args:
            observation (torch.Tensor): The current observation. (batch_size, observation_dim)

        Returns:
            torch.Tensor: The plan for each observation. (batch_size, horizon, sample_dimensions)

        """

    @abstractmethod
    def loss(self, batch: TensorDict) -> tuple[torch.Tensor, TensorDict]:
        """Calculate the loss for the planner.

        Args:
            batch (TensorDict): Batch of data to calculate the loss on.

        Returns:
            tuple[torch.Tensor, TensorDict]: The loss and a TensorDict with the loss infos.

        """
        raise NotImplementedError("Loss method must be implemented by subclasses.")
