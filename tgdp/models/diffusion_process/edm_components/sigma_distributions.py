"""Sigma distributions for sampling noise levels in diffusion model training."""

# Adapted from Scheikl et al. - Movement Primitive Diffusion
# https://github.com/ScheiklP/movement-primitive-diffusion/blob/main/movement_primitive_diffusion/distributions.py

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch


class BaseSigmaDistribution(ABC):
    """Abstract base class for sigma distributions used in diffusion model training."""

    def __init__(self) -> None:
        """Initialize the base sigma distribution."""
        super().__init__()

    @abstractmethod
    def sample(self, shape: Sequence[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Sample noise levels (sigmas) according to the distribution.

        Args:
            shape (Sequence[int]): The shape of the tensor to sample.
            device (torch.device): The device to allocate the tensor on.
            dtype (torch.dtype): The data type of the tensor.

        Returns:
            torch.Tensor: A tensor of sampled sigma values.

        """
        raise NotImplementedError


class RandLogLogistic(BaseSigmaDistribution):
    """A log-logistic distribution with location `loc` and scale `scale`, as in k-diffusion."""

    def __init__(
        self, loc: float = 1.0, scale: float = 1.0, min_value: float = 0.0, max_value: float = float("inf")
    ) -> None:
        """Initialize a log-logistic distribution with location, scale, min, and max values.

        Args:
            loc (float): The location parameter of the distribution.
            scale (float): The scale parameter of the distribution.
            min_value (float): The minimum value for truncation.
            max_value (float): The maximum value for truncation.

        """
        super().__init__()
        self.loc = loc
        self.scale = scale
        self.min_value = min_value
        self.max_value = max_value

    def sample(self, shape: Sequence[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Draws samples from an optionally truncated log-logistic distribution.

        Args:
            shape (Sequence[int]): The shape of the tensor to sample, e.g. (batch, 1, 1) in the EDM loss.
            device (torch.device): The device to allocate the tensor on.
            dtype (torch.dtype): The data type of the tensor.

        Returns:
            torch.Tensor: The sampled sigma values in [min_value, max_value]. (*shape)

        """
        min_value = torch.as_tensor(self.min_value, device=device, dtype=torch.float64)
        max_value = torch.as_tensor(self.max_value, device=device, dtype=torch.float64)
        min_cdf = min_value.log().sub(self.loc).div(self.scale).sigmoid()
        max_cdf = max_value.log().sub(self.loc).div(self.scale).sigmoid()
        u = torch.rand(*shape, device=device, dtype=torch.float64) * (max_cdf - min_cdf) + min_cdf
        return u.logit().mul(self.scale).add(self.loc).exp().to(dtype)
