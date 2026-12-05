"""Implements various scaling (also called preconditioning) utilities for diffusion models as described in Karras et al.

Adapted from Scheikl et al. - Movement Primitive Diffusion
https://github.com/ScheiklP/movement-primitive-diffusion/blob/main/movement_primitive_diffusion/models/scaling.py

"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Scaling(ABC, torch.nn.Module):
    """Abstract base class for scaling (preconditioning) utilities in diffusion models.

    Subclasses must implement the __call__ method to return scaling factors for the diffusion model.
    """

    sigma_data: float = 1.0

    @abstractmethod
    def __call__(self, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return c_skip, c_out, c_in, c_noise scaling factors for the diffusion model.

        Args:
            sigma (torch.Tensor): A tensor representing the noise levels.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                - c_skip (torch.Tensor): The scaling factor for the skip connection.
                - c_out (torch.Tensor): The scaling factor for the output.
                - c_in (torch.Tensor): The scaling factor for the input.
                - c_noise (torch.Tensor): The scaling factor for the noise.

        """
        raise NotImplementedError


class KarrasScaling(Scaling):
    """Implements the scaling (preconditioning) utility as described in Karras et al. for diffusion models.

    This scaling is used to condition the model on the noise level (sigma) and the data standard deviation (sigma_data).
    This lets the model predict something in between the absolute value and epsilon, depending on the sigma value.

    """

    def __init__(self, sigma_data: float = 1.0) -> None:
        """Initialize the scaling utility with the given sigma_data value.

        Args:
            sigma_data (float): The data standard deviation used for scaling. Defaults to 1.0 since we assume
                Gaussian normalization.

        """
        super().__init__()
        self.sigma_data = sigma_data

    def __call__(self, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute scaling coefficients for Karras scaling.

        Args:
            sigma (torch.Tensor): A tensor representing the noise levels. (1/b, 1/t, 1/k)

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                - c_skip: Skip connection scaling factor. Same shape as sigma.
                - c_out: Output scaling factor. Same shape as sigma.
                - c_in: Input scaling factor. Same shape as sigma.
                - c_noise: Noise input for the model. Same shape as sigma.

        """
        c_skip = self.sigma_data**2 / (sigma**2 + self.sigma_data**2)
        c_out = sigma * self.sigma_data / (sigma**2 + self.sigma_data**2) ** 0.5
        c_in = 1.0 / (sigma**2 + self.sigma_data**2) ** 0.5
        eps = 1e-9 * (sigma == 0.0)
        c_noise = torch.log(sigma + eps) / 4.0  # avoid log(0)

        return c_skip, c_out, c_in, c_noise
