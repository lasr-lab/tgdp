"""Base Classifier Network."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from tensordict import TensorDict


class BaseGuideNet(torch.nn.Module, ABC):
    """Abstract base class for (noise-conditional) classifier networks.

    These provide the same interface as diffusion models and are meant to be used as classifiers in diffusion models,
    for example as a guide in classifier-guidance.
    """

    @abstractmethod
    def forward(
        self,
        noisy_sample: torch.Tensor,
        c_noise_or_none: torch.Tensor | None,
        extra_inputs: TensorDict | None = None,
    ) -> torch.Tensor:
        """Forward pass of the model.

        Args:
            noisy_sample (torch.Tensor): Noised sample as input to the model. (batch_size, horizon, features)
            c_noise_or_none (torch.Tensor | None): Noise conditioning. (1/b, 1, 1). None for noise-free.
            extra_inputs (TensorDict | None): TensorDict with key "global_condition" that holds a tensor
                (batch_size, global_condition_size).

        Returns:
            torch.Tensor: Model output. (batch, 1), or (batch, horizon, 1) for networks with one value per timestep.

        """
        raise NotImplementedError
