"""SelectActionPolicy class for selecting actions from a plan that already features actions."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from .base_policy import BasePolicy


class SelectActionPolicy(BasePolicy):
    """A policy that selects the action at the given timestep.

    This assumes, that the action is the first part of the plan steps.
    """

    def __init__(
        self,
        action_dim: int,
    ) -> None:
        """Initialize the SelectActionPolicy.

        Args:
            action_dim (int): The number of dimensions of the action space.

        """
        super().__init__()
        self.action_dim = action_dim

    def compute_action(self, observation: torch.Tensor, plan: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        """Select the action of the plan.

        Args:
            observation (torch.Tensor): The current observation. Unused. (batch, observation_dim)
            plan (torch.Tensor): The plan to compute the action on. (batch, horizon, sample_dimensions)
            t_idx (torch.Tensor): The time index of each plan to compute the action at. (batch,)

        Returns:
            action (torch.Tensor): The first action_dim features of the plan step at t_idx. (batch, action_dim)

        """
        assert torch.all(plan.shape[1] > t_idx), "Time index is out of bounds."
        return plan[torch.arange(plan.size(0)), t_idx, : self.action_dim]

    def loss(
        self,
        batch: TensorDict | None = None,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the loss for the given batch.

        The SelectActionPolicy is not trained, so this method should not be called.

        Args:
            batch (TensorDict | None): The batch to compute the loss on.

        Returns:
            tuple[torch.Tensor, TensorDict]: The loss and a TensorDict with the loss infos.

        """
        raise NotImplementedError("The SelectActionPolicy is not trained and has no loss.")
