"""Monte Carlo Return Guidance Model.

This module implements the Monte Carlo Return Guidance model, which is used to guide the diffusion process
by predicting the normalized discounted return starting at the current step. It can operate in two modes:
1. Classifier Guidance (CG): Uses a noise-conditional network to predict the value for each noise level.
2. Classifier-Free Guidance (CFG): Uses the Monte Carlo returns of the batch as values. An optional network that is
   not noise-conditional predicts the values of clean samples, e.g. for plan selection.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from ...networks.guides.base_guide_net import BaseGuideNet
from ..losses import BaseLoss
from .base_guide import BaseGuide


class MonteCarloReturnGuide(BaseGuide):
    """Monte Carlo Return Guidance Model.

    MonteCarloReturnGuide provides guidance for the diffusion process by predicting the normalized discounted return
    starting at the current step, supporting both classifier guidance (CG) and classifier-free guidance (CFG) modes.
    """

    def __init__(
        self,
        noise_conditional: bool,
        # Needed for Classifier Guidance
        network: BaseGuideNet | None = None,
        loss_fn: BaseLoss | None = None,
        # Needed for Classifier-Free Guidance
        cfg_target_value: float | None = None,
    ) -> None:
        """Initialize the Monte Carlo return guidance model.

        Args:
            noise_conditional (bool): Whether the guide network is noise-conditional (see BaseGuide).
            network (BaseGuideNet | None): The guide network, which predicts the Monte Carlo return.
            loss_fn (BaseLoss | None): The loss function of the guide network.
            cfg_target_value (float | None): The target value to condition on if classifier-free guidance is enabled.

        """
        super().__init__(noise_conditional, network, loss_fn, cfg_target_value)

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
            c_noise_or_none (torch.Tensor | None): The noise conditioning. Optional; unused for Monte Carlo return.
            extra_inputs (TensorDict | None): Additional inputs for the model.
            batch (TensorDict): TensorDict containing the current mini-batch.

        Returns:
            torch.Tensor: The value of the given sample during training. (batch, 1)

        """
        # Compute the target values. We try to predict the discounted return starting at the current step.
        return batch["mc_returns"][:, 0].unsqueeze(1)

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

        # Compute the target value
        target_value = self._training_value(noisy_or_clean_sample, c_noise_or_none, extra_inputs, batch)

        # Predict the value.
        predicted_value = self._predict_value(noisy_or_clean_sample, c_noise_or_none, extra_inputs)  # (batch_size, 1)

        # Compute the loss
        loss, info = self.loss_fn(pred=predicted_value, targ=target_value)

        return loss, info
