"""Inverse dynamics policy for predicting actions based on current and next observations."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from tgdp.models.diffusion_process.base_diffusion_process import BaseDiffusionProcess

from ...networks.mlp.base_mlp_net import BaseMLPNet
from ..losses import PolicyL2, PolicyLoss
from .base_policy import BasePolicy


class InverseDynamicsPolicy(BasePolicy):
    """A policy that predicts the action given the current and next observation.

    This policy uses a feed-forward network to predict the action from the observed current observation and the next
    planned observation.
    """

    def __init__(
        self,
        network: BaseMLPNet,
        observation_dim: int,
        action_dim: int,
        loss_fn: PolicyLoss = PolicyL2(),
    ) -> None:
        """Initialize the InverseDynamicsPolicy.

        Args:
            network (BaseMLPNet): The network to use for the policy.
            observation_dim (int): The dimension of the observation space.
            action_dim (int): The dimension of the action space.
            loss_fn (PolicyLoss): The loss function to use for the policy.

        """
        super().__init__()
        self.action_dim = action_dim
        self.observation_dim = observation_dim
        self.network = network
        self.loss_fn = loss_fn

    def compute_action(self, observation: torch.Tensor, plan: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        """Compute the action given the current and next observation.

        Args:
            observation (torch.Tensor): The current observation to compute the action at. (batch, observation_dim)
            plan (torch.Tensor): The plan to compute the action on. (batch, horizon, sample_dimensions)
            t_idx (torch.Tensor): The time index of each plan to compute the action at. (batch,)

        Returns:
            action (torch.Tensor): The computed action. (batch, action_dim)

        """
        assert (plan.shape[1] > t_idx + 1).all(), (
            "Time index is out of bounds. For the inverse dynamics policy, the planning horizon has to be at least the "
            "replan_frequency+1."
        )
        obs_t_plus_1 = plan[torch.arange(plan.size(0)), t_idx + 1, -self.observation_dim :]
        act_t = self.network(torch.concat([observation, obs_t_plus_1], dim=-1))
        return act_t

    def loss(
        self,
        batch: TensorDict | None = None,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the loss for the given batch.

        Args:
            batch (TensorDict | None): The batch to compute the loss on.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - loss: Loss value. ()
                - info: TensorDict containing additional information.

        """
        assert batch is not None, "Batch must be provided for the loss computation."

        # Prepare the sample, from the policy transitions if the batch has them.
        if "policy/observations" in batch.keys():
            observations_t = batch["policy/observations"]
            observations_tp1 = batch["policy/next_observations"]
            target_actions = batch["policy/actions"]
        else:
            observations_t = batch["observations"][:, 0, -self.observation_dim :]
            observations_tp1 = batch["observations"][:, 1, -self.observation_dim :]
            target_actions = batch["actions"][:, 0, :]

        # Compute the predicted actions.
        predicted_actions = self.network(torch.concat([observations_t, observations_tp1], dim=-1))

        # Compute the loss.
        loss, info = self.loss_fn(predicted_actions, target_actions)

        return loss, TensorDict.from_dict({"losses": {"policy": loss}, "losses_info": info})


class DiffusionInverseDynamicsPolicy(BasePolicy):
    """A policy that predicts the action given the current and next observation using a diffusion model.

    This policy uses a diffusion model to predict the action from the observed current observation and the next
    planned observation.
    """

    def __init__(
        self,
        diffusion_process: BaseDiffusionProcess,
        observation_dim: int,
        action_dim: int,
    ) -> None:
        """Initialize the DiffusionInverseDynamicsPolicy.

        Args:
            diffusion_process (BaseDiffusionProcess): The diffusion process to use for the policy.
            observation_dim (int): The dimension of the observation space.
            action_dim (int): The dimension of the action space.

        """
        super().__init__()

        self.diffusion_process = diffusion_process

        # Policy components
        self.observation_dim = observation_dim
        self.action_dim = action_dim

    def compute_action(self, observation: torch.Tensor, plan: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        """Compute the action given the current and next observation.

        Args:
            observation (torch.Tensor): The current observation to compute the action at. (batch, observation_dim)
            plan (torch.Tensor): The plan to compute the action on. (batch, horizon, sample_dimensions)
            t_idx (torch.Tensor): The time index of each plan to compute the action at. (batch,)

        Returns:
            action (torch.Tensor): The computed action. (batch, action_dim)

        """
        assert (plan.shape[1] > t_idx + 1).all(), (
            "Time index is out of bounds. For the inverse dynamics policy, the planning horizon has to be at least "
            "the replan_frequency+1."
        )
        # Prepare observation condition.
        obs_t = observation
        obs_t_plus_1 = plan[torch.arange(plan.size(0)), t_idx + 1, -self.observation_dim :]
        extra_inputs = TensorDict.from_dict(
            {
                "global_condition": TensorDict({"obs_t": obs_t, "obs_t_plus_1": obs_t_plus_1}),
            }
        )

        # Feed-forward diffusion uses a singleton time axis (same layout as trajectory diffusion).
        sample_shape = (observation.shape[0], 1, self.action_dim)
        action, _ = self.diffusion_process.sample(
            sample_shape=sample_shape,
            device=observation.device,
            dtype=observation.dtype,
            conditions=None,
            extra_inputs=extra_inputs,
            return_steps=False,
        )
        return action.squeeze(1)

    def loss(self, batch: TensorDict) -> tuple[torch.Tensor, TensorDict]:
        """Calculate the loss for the policy.

        Args:
            batch (TensorDict): Batch of data to calculate the loss on.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - loss: Loss value. ()
                - info: TensorDict containing additional information.

        """
        # Prepare the sample, from the policy transitions if the batch has them.
        if "policy/observations" in batch.keys():
            observations_t = batch["policy/observations"]
            observations_tp1 = batch["policy/next_observations"]
            target_actions = batch["policy/actions"]
        else:
            observations_t = batch["observations"][:, 0, -self.observation_dim :]
            observations_tp1 = batch["observations"][:, 1, -self.observation_dim :]
            target_actions = batch["actions"][:, 0, :]

        # Prepare extra inputs.
        obs_t = observations_t
        obs_t_plus_1 = observations_tp1
        extra_inputs = TensorDict({})
        extra_inputs["global_condition"] = TensorDict(
            {
                "obs_t": obs_t,
                "obs_t_plus_1": obs_t_plus_1,
            }
        )

        # Call loss of the diffusion process (sample includes time=1 for MLP diffusion).
        loss, loss_info = self.diffusion_process.loss(
            sample=target_actions.unsqueeze(1),
            conditions=None,
            extra_inputs=extra_inputs,
            batch=batch,
        )
        return loss, loss_info
