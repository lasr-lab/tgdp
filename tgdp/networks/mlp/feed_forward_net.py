"""Basic feed-forward neural network for inverse dynamics models."""

from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import torch
from torch import nn

from .base_mlp_net import BaseMLPNet


class FeedForwardNet(BaseMLPNet):
    """A feed-forward inverse dynamics policy network."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        fully_connected_sizes: Sequence[int] = (64, 128, 64),
        activation: nn.Module = nn.Mish(),
        out_activation: nn.Module | None = nn.Identity(),
    ) -> None:
        """Initialize the feed-forward inverse dynamics policy network.

        Args:
            input_size (int): The dimension of the input space.
            output_size (int): The dimension of the output space.
            fully_connected_sizes (Sequence[int]): The dimensions of the hidden fully connected layers.
            activation (nn.Module): The activation function of the hidden layers.
            out_activation (nn.Module | None): The activation function of the final layer. None for no activation.

        """
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

        # Create the network.
        layers = []
        all_dims = [input_size] + list(fully_connected_sizes) + [output_size]
        for i in range(len(all_dims) - 1):
            layers.append(nn.Linear(all_dims[i], all_dims[i + 1]))
            # The last layer does not have an activation function.
            if i < len(all_dims) - 2:
                layers.append(deepcopy(activation))
        if out_activation is not None:
            layers.append(out_activation)
        self.network = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the output given the input.

        Args:
            x (torch.Tensor): The input tensor. (batch, input_size)

        Returns:
            torch.Tensor: The predicted output. (batch, output_size)

        """
        return self.network(x)
