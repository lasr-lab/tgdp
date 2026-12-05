"""MLP Network for Diffusion Models."""

from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import torch
import torch.nn as nn
from tensordict import TensorDict

from tgdp.utils.extra_inputs import get_condition
from tgdp.utils.tensor_utils import global_c_noise

from ..embeddings import BaseEmbedding
from .base_diffusion_net import BaseDiffusionNet


class DiffusionMLPNet(BaseDiffusionNet):
    """MLP for feed-forward diffusion: samples are always ``(batch, time=1, features)``.

    This class implements a simple mlp neural network for inverse dynamics prediction in diffusion models.
    This is not intended to be used with temporal data but with data of shape (batch, time=1, features).
    """

    def __init__(
        self,
        input_size: int,
        sigma_embedding: BaseEmbedding,
        condition_embedding: BaseEmbedding | None = None,
        fully_connected_sizes: Sequence[int] = (64, 128, 64),
        activation: nn.Module = nn.Mish(),
    ) -> None:
        """Initialize the DiffusionMLP.

        Args:
            input_size (int): Total input size for the network.
            sigma_embedding (BaseEmbedding): Embedding for the sigma (noise level).
            condition_embedding (BaseEmbedding | None): Optional embedding for conditioning information.
            fully_connected_sizes (Sequence[int]): Sizes of fully connected layers.
            activation (nn.Module): Activation function to use.

        """
        super().__init__()

        # Sigma embedding.
        self.sigma_embedding = sigma_embedding
        in_dim = sigma_embedding.embedding_size

        # Condition embedding.
        self.condition_embedding = condition_embedding
        if condition_embedding is not None:
            in_dim += condition_embedding.embedding_size

        # The noisy sample.
        in_dim += input_size

        # Create the network.
        layers = []
        all_dims = [in_dim] + list(fully_connected_sizes) + [input_size]
        for i in range(len(all_dims) - 1):
            layers.append(nn.Linear(all_dims[i], all_dims[i + 1]))
            # The last layer does not have an activation function.
            if i < len(all_dims) - 2:
                layers.append(deepcopy(activation))
        self.network = nn.Sequential(*layers)

    def forward(self, noisy_sample: torch.Tensor, c_noise: torch.Tensor, extra_inputs: TensorDict) -> torch.Tensor:
        """Forward pass of the diffusion MLP network.

        Args:
            noisy_sample (torch.Tensor): The input sample. (batch, 1, features)
            c_noise (torch.Tensor): Noise conditioning from guidance. (1/b, 1, 1).
            extra_inputs (TensorDict): Extra inputs for the network.

        Returns:
            torch.Tensor: The denoised sample. (batch, 1, features)

        """
        assert noisy_sample.ndim == 3 and noisy_sample.shape[1] == 1, (
            "Input sample must be of shape (batch, 1, features)."
        )

        # Drop time dimension.
        noisy_sample = noisy_sample.squeeze(1)
        c_noise = global_c_noise(c_noise, "DiffusionMLPNet")  # (1/b, 1)

        # Embeddings.
        network_inputs = []
        if c_noise.shape[0] == 1 and noisy_sample.shape[0] > 1:
            c_noise = c_noise.repeat(noisy_sample.shape[0], 1)  # (batch, 1)
        network_inputs.append(self.sigma_embedding(c_noise))
        global_condition = get_condition(
            extra_inputs, "global_condition", self.condition_embedding is not None, "DiffusionMLPNet"
        )
        if global_condition is not None:
            network_inputs.append(self.condition_embedding(global_condition))  # type: ignore[misc]
        network_inputs.append(noisy_sample)

        # Concatenate all embeddings.
        x = torch.cat(network_inputs, dim=-1)

        # Pass through the network, add time dimension back.
        denoised_sample = self.network(x)
        return denoised_sample.unsqueeze(1)  # (batch, 1, features)
