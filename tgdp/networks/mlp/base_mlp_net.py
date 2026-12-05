"""Base-Class for MLP Networks."""

import torch
import torch.nn as nn


class BaseMLPNet(nn.Module):
    """Base class for Multi-Layer Perceptron (MLP) networks.

    This class serves as a template for MLP architectures. These are intended as simple networks that are not noise-
    conditional.

    """

    def __init__(self) -> None:
        """Initialize the BaseMLPNet."""
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the MLP network.

        Args:
            x (torch.Tensor): The input tensor. (batch, input_size)

        Returns:
            torch.Tensor: The output tensor after processing. (batch, output_size)

        """
        raise NotImplementedError("Forward pass not implemented.")
