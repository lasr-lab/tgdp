"""Noise schedulers for EDM diffusion models."""

# Adapted from Scheikl et al. - Movement Primitive Diffusion
# https://github.com/ScheiklP/movement-primitive-diffusion/blob/main/movement_primitive_diffusion/noise_schedulers.py

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch


def append_zero_to_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Append a zero to the end of the given tensor.

    Args:
        tensor (torch.Tensor): The input tensor.

    Returns:
        torch.Tensor: The tensor with a zero appended at the end.

    """
    return torch.cat([tensor, tensor.new_zeros([1])])


def schedule_to_sample_rank(sigmas: torch.Tensor) -> torch.Tensor:
    """Reshape a 1D sigma schedule to ``(S, 1, 1, 1)``, so that each sigma broadcasts over (batch, time, features)."""
    return sigmas.view(-1, 1, 1, 1)


class BaseEDMNoiseScheduler(ABC):
    """Base class for noise schedulers."""

    sigma_min: float
    sigma_max: float

    def __init__(self) -> None:
        """Initialize the BaseEDMNoiseScheduler."""
        super().__init__()

    @abstractmethod
    def get_sigmas(
        self,
        n: int,
        append_zero: bool = True,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Return the noise schedule sigmas for n steps.

        Args:
            n (int): Number of steps.
            append_zero (bool): Whether to append a zero at the end of the sigmas. Defaults to True.
            device (torch.device): Device on which to create the sigmas. Defaults to torch.device("cpu").
            dtype (torch.dtype, optional): Data type for the sigmas. Defaults to torch.float32.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            torch.Tensor: The noise schedule sigmas. (n + 1, 1, 1, 1) if append_zero, else (n, 1, 1, 1)

        """
        raise NotImplementedError

    def get_sigma_max(
        self,
        sample_shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return the scale of the initial Gaussian noise before the first solver step.

        Args:
            sample_shape (tuple[int, ...]): The shape of the sample. Unused. (batch, [time], *features)
            device (torch.device): Device of the returned tensor.
            dtype (torch.dtype): Data type of the returned tensor.

        Returns:
            torch.Tensor: The maximum noise level sigma_max. (1, 1, 1)

        """
        return torch.tensor(self.sigma_max, device=device, dtype=dtype).view(1, 1, 1)


class KarrasNoiseScheduler(BaseEDMNoiseScheduler):
    """EDM noise scheduler implementing the Karras et al. (2022) schedule.

    This scheduler generates a noise schedule using a parameterized formula
    with parameters sigma_min, sigma_max, and rho, as described in Karras et al. (2022).
    """

    def __init__(self, sigma_min: float = 0.002, sigma_max: float = 80.0, rho: float = 7.0) -> None:
        """Initialize the KarrasNoiseScheduler.

        Args:
            sigma_min (float): The minimum noise level. Defaults to 0.002.
            sigma_max (float): The maximum noise level. Defaults to 80.0.
            rho (float): The parameter controlling the noise schedule shape. Defaults to 7.0.

        """
        super().__init__()
        # "setting rho = 3 nearly equalizes the truncation error at each step, but that rho in range of 5 to 10 performs
        # much better for sampling images. This suggests that errors near rho_min have a large impact.
        # We set rho = 7 for the remainder of this paper" - Karras et al.
        self.rho = rho
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def get_sigmas(
        self,
        n: int,
        append_zero: bool = True,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Construct the noise schedule of Karras et al. (2022).

        Args:
            n (int): Number of steps.
            append_zero (bool): Whether to append a zero at the end of the sigmas. Defaults to True.
            device (torch.device): Device on which to create the sigmas. Defaults to torch.device("cpu").
            dtype (torch.dtype): Data type for the sigmas. Defaults to torch.float32.

        Returns:
            torch.Tensor: The noise schedule sigmas. (n + 1, 1, 1, 1) if append_zero, else (n, 1, 1, 1)

        """
        ramp = torch.linspace(0, 1, n, dtype=dtype, device=device)
        min_inv_rho = self.sigma_min ** (1 / self.rho)
        max_inv_rho = self.sigma_max ** (1 / self.rho)
        sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** self.rho
        if append_zero:
            sigmas = append_zero_to_tensor(sigmas)
        return schedule_to_sample_rank(sigmas)
