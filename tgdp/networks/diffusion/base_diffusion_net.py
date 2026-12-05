"""Base class for diffusion networks."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from tensordict import TensorDict


class BaseDiffusionNet(torch.nn.Module, ABC):
    """Base class for diffusion networks.

    This abstract class defines the interface for diffusion network models,
    requiring implementation of the forward method.
    """

    @abstractmethod
    def forward(
        self, noisy_sample: torch.Tensor, c_noise: torch.Tensor, extra_inputs: TensorDict | None = None
    ) -> torch.Tensor:
        """Perform a forward pass of the diffusion network.

        Args:
            noisy_sample (torch.Tensor): The input tensor containing the noisy sample. (batch, horizon, features)
            c_noise (torch.Tensor): Noise conditioning from guidance. (1/b, 1, 1).
            extra_inputs (TensorDict | None): Additional inputs for the network, the concatenated extra inputs with
                "global_condition" (batch, global_condition_dim), None if empty.

        Returns:
            torch.Tensor: The output tensor after processing. (batch, horizon, features)

        """
        raise NotImplementedError
