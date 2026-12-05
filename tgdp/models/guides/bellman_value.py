"""Bellman Value Guidance Model.

This module implements a Value guide that is trained using the Bellman equation.
"""

from __future__ import annotations

from copy import deepcopy

import torch
from tensordict import TensorDict

from tgdp.networks.ema_wrapper import EMANetworkWrapper
from tgdp.utils.extra_inputs import concat_extra_inputs

from ...networks.guides.base_guide_net import BaseGuideNet
from ..losses import BaseLoss
from .base_guide import BaseGuide


class BellmanValueGuide(BaseGuide):
    """Bellman Value Guidance Model.

    BellmanValueGuide predicts the value of every state of a trajectory with a network trained by temporal difference
    updates on the Bellman equation, and aggregates them to a trajectory value. It supports both classifier guidance
    (CG) and classifier-free guidance (CFG) modes.
    """

    def __init__(
        self,
        noise_conditional: bool,
        network: BaseGuideNet | None = None,
        loss_fn: BaseLoss | None = None,
        cfg_target_value: float | None = None,
        discount: float = 0.997,
        target_network_decay: float = 0.995,
    ) -> None:
        """Initialize the Bellman value guidance model.

        Args:
            noise_conditional (bool): Whether the guide network is noise-conditional (see BaseGuide).
            network (BaseGuideNet | None): The value network. Required.
            loss_fn (BaseLoss | None): The loss function of the value network.
            cfg_target_value (float | None): The target value to condition on if classifier-free guidance is enabled.
            discount (float): Discount factor for future rewards in the Bellman equation.
            target_network_decay (float): The decay factor for the target network ema update.

        """
        super().__init__(noise_conditional, network, loss_fn, cfg_target_value)
        assert self.network is not None, "Bellman Value guides need a network."
        self.network: BaseGuideNet

        # Target and trained network.
        if isinstance(self.network, EMANetworkWrapper):
            self.target_network = deepcopy(self.network._original).requires_grad_(False)
        else:
            self.target_network = deepcopy(self.network).requires_grad_(False)

        # Discount factor and target network decay used in the loss function.
        self.target_network_decay = target_network_decay
        self.discount = discount

    def _predict_value(
        self,
        noisy_or_clean_sample: torch.Tensor,
        c_noise_or_none: torch.Tensor | None,
        extra_inputs: TensorDict | None,
    ) -> torch.Tensor:
        """Predict value for the guidance model.

        Args:
            noisy_or_clean_sample (torch.Tensor): The input to the network. If we use noise-conditional networks, this
                is the noisy sample. If not, this is the original sample. (batch, [time], *features)
            c_noise_or_none (torch.Tensor | None): Noise conditioning (1/b, 1, 1). None for noise-free.
            extra_inputs (TensorDict | None): Additional inputs for the model.

        Returns:
            torch.Tensor: The predicted value. (batch, 1)

        """
        # Compute the target values.
        out = self.network(noisy_or_clean_sample, c_noise_or_none, concat_extra_inputs(extra_inputs))
        return self._aggregate_values(out)

    def _training_value(
        self,
        sample: torch.Tensor,
        c_noise_or_none: torch.Tensor | None,
        extra_inputs: TensorDict | None,
        batch: TensorDict,
    ) -> torch.Tensor:
        """Compute the value of the given sample during training.

        Args:
            sample (torch.Tensor): The input to the network. (batch, [time], *features)
            c_noise_or_none (torch.Tensor | None): Noise conditioning (1/b, 1, 1). None for noise-free.
            extra_inputs (TensorDict | None): Additional inputs for the model.
            batch (TensorDict): TensorDict containing the current mini-batch.

        Returns:
            torch.Tensor: The value of the given sample during training. (batch, 1)

        """
        # Compute the target values. We predict the value of all states and aggregate them.
        out = self.network(sample, c_noise_or_none, concat_extra_inputs(extra_inputs))
        return self._aggregate_values(out)

    def _aggregate_values(self, values: torch.Tensor) -> torch.Tensor:
        """Aggregate the per-timestep values of a trajectory to their sum, as DV does (this double-counts values).

        Args:
            values (torch.Tensor): The per-timestep values. (batch, time, 1)

        Returns:
            torch.Tensor: The trajectory value. (batch, 1)

        """
        return values.sum(dim=1)  # (batch, 1)

    def _loss(
        self,
        noisy_or_clean_sample: torch.Tensor,
        c_noise_or_none: torch.Tensor | None,
        extra_inputs: TensorDict | None,
        batch: TensorDict,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the loss of the given sample.

        Args:
            noisy_or_clean_sample (torch.Tensor): The input to the network. If we use noise-conditional networks, this
                is the noisy sample. If not, this is the original sample. (batch, [time], *features)
            c_noise_or_none (torch.Tensor | None): Noise level when conditioning; None for noise-free. (1/b, 1, 1).
            extra_inputs (TensorDict | None): Additional inputs for the model.
            batch (TensorDict): Batch data as a TensorDict.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - loss: Loss value. ()
                - info: TensorDict containing additional information.

        """
        assert self.loss_fn is not None, "You are trying to call loss on a guide without a loss function."

        # Extract values from batch.
        # The transition t -> t + 1 has reward r_t and ends the episode if step t terminates. It is valid if step t is
        # data and step t + 1 is data or step t terminates, in which case the padded next step is not bootstrapped.
        padding = batch["padding"].float().unsqueeze(-1)
        rewards = batch["rewards"][:, :-1].unsqueeze(-1)
        terminals = batch["terminations"][:, :-1].float().unsqueeze(-1)
        not_padding = (1 - padding[:, :-1]) * (1 - padding[:, 1:] * (1 - terminals))
        obs_t = noisy_or_clean_sample[:, :-1]
        obs_tp1 = noisy_or_clean_sample[:, 1:]

        # Compute the target value using the Bellman equation and the target network.
        next_values = self.target_network(obs_tp1, c_noise_or_none, concat_extra_inputs(extra_inputs))
        target_values = rewards + self.discount * next_values * (1 - terminals)
        target_values = (target_values * not_padding).detach()

        # Predict the values using the trained network.
        current_values = self.network(obs_t, c_noise_or_none, concat_extra_inputs(extra_inputs))
        current_values = current_values * not_padding

        # Compute the loss
        loss, info = self.loss_fn(pred=current_values, targ=target_values)

        # Update the target_network.
        for param, target_param in zip(self.network.parameters(), self.target_network.parameters()):
            target_param.data.copy_(
                target_param.data * self.target_network_decay + param.data * (1 - self.target_network_decay)
            )

        return loss, info
