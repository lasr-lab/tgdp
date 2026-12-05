"""MLP Network for Guide Models."""

from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import torch
import torch.nn as nn
from tensordict import TensorDict

from ...utils.extra_inputs import get_condition
from .base_guide_net import BaseGuideNet


class GuideMLPNet(BaseGuideNet):
    """MLP Network for Guide Models that are not noise-conditional, with layer normalization of the hidden layers."""

    def __init__(
        self,
        input_size: int,
        fully_connected_sizes: Sequence[int] = (64, 128, 64),
        activation: nn.Module = nn.Mish(),
    ) -> None:
        """Initialize the MLP.

        Args:
            input_size (int): Total input size for the network.
            fully_connected_sizes (Sequence[int]): Sizes of fully connected layers.
            activation (nn.Module): Activation function to use.

        """
        super().__init__()
        layers = []
        all_dims = [input_size] + list(fully_connected_sizes) + [1]
        for i in range(len(all_dims) - 1):
            layers.append(nn.Linear(all_dims[i], all_dims[i + 1]))
            # The last layer does not have a norm or an activation function.
            if i < len(all_dims) - 2:
                layers.append(nn.LayerNorm(all_dims[i + 1]))
                layers.append(deepcopy(activation))
        self.network = nn.Sequential(*layers)

    def forward(
        self, noisy_sample: torch.Tensor, c_noise_or_none: torch.Tensor | None, extra_inputs: TensorDict
    ) -> torch.Tensor:
        """Forward pass of the guide MLP network.

        Args:
            noisy_sample (torch.Tensor): The input sample. (batch, [time], features)
            c_noise_or_none (torch.Tensor | None): Noise conditioning; must be None, since the network is not
                noise-conditional.
            extra_inputs (TensorDict): Extra inputs for the network; must hold no global condition.

        Returns:
            torch.Tensor: Output of the model, one value per timestep if the input has a time axis. (batch, [time], 1)

        """
        if c_noise_or_none is not None:
            raise ValueError("GuideMLPNet received a noise conditioning but is not noise-conditional.")
        get_condition(extra_inputs, "global_condition", False, "GuideMLPNet")
        return self.network(noisy_sample)
