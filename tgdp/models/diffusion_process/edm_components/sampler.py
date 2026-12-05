"""Sampler implementations for EDM diffusion models."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable

import torch
from tensordict import TensorDict

from tgdp.models.diffusion_process.utils import init_step_infos, record_step

logger = logging.getLogger(__name__)

DenoiseFn = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]


class BaseEDMSampler(ABC):
    """EDM samplers implement update rules for iterative denoising."""

    @abstractmethod
    def sample(
        self,
        denoise_fn: DenoiseFn,
        noisy_sample: torch.Tensor,
        sigmas: torch.Tensor,
        return_steps: bool = False,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Sample loop to calculate the noise-free sample.

        Args:
            denoise_fn (DenoiseFn): Callable (noisy, sigma, step_idx) -> denoised.
                Handles denoising, conditioning and scaling internally.
            noisy_sample (torch.Tensor): Initial noisy sample to denoise. (batch, [time], *features)
            sigmas (torch.Tensor): Sigma values for each diffusion step, followed by a final zero. (steps + 1, 1, 1, 1)
            return_steps (bool): If True, return the intermediate samples.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - denoised_sample: The denoised sample. (batch, [time], *features)
                - infos: The sample before every step and the final sample under "steps" if return_steps is set, else
                  empty. (steps + 1, batch, [time], *features)

        """
        raise NotImplementedError


class DDPMSampler(BaseEDMSampler):
    """Ancestral DDPM in EDM sigma space. Stochastic."""

    @torch.no_grad()
    def sample(
        self,
        denoise_fn: DenoiseFn,
        noisy_sample: torch.Tensor,
        sigmas: torch.Tensor,
        return_steps: bool = False,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Sample using ancestral DDPM update in EDM/Karras sigma space.

        Args:
            denoise_fn (DenoiseFn): Callable (noisy, sigma, step_idx) -> denoised.
                Handles denoising, conditioning and scaling internally.
            noisy_sample (torch.Tensor): Initial noisy sample to denoise. (batch, [time], *features)
            sigmas (torch.Tensor): Sigma values for each diffusion step, followed by a final zero. (steps + 1, 1, 1, 1)
            return_steps (bool): If True, return the intermediate samples.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - denoised_sample: The denoised sample. (batch, [time], *features)
                - infos: The sample before every step and the final sample under "steps" if return_steps is set, else
                  empty. (steps + 1, batch, [time], *features)

        """
        infos = init_step_infos(noisy_sample, len(sigmas), return_steps)

        for i in range(len(sigmas) - 1):
            sigma_curr, sigma_next = sigmas[i], sigmas[i + 1]

            denoised = denoise_fn(noisy_sample, sigma_curr, i)

            # Ancestral update: mean + stochastic term. Last step is deterministic.
            sigma_up = sigma_next * ((sigma_curr**2 - sigma_next**2) / sigma_curr**2).clamp(min=0).sqrt()
            sigma_down = (sigma_next**2 - sigma_up**2).clamp(min=0).sqrt()
            sd_sc = sigma_down / sigma_curr
            one_m_sd = 1.0 - sigma_down / sigma_curr
            mean = sd_sc * noisy_sample + one_m_sd * denoised

            if i < len(sigmas) - 2:
                eps = torch.randn_like(noisy_sample)
                noisy_sample = mean + sigma_up * eps
            else:
                # Last step: deterministic, no additional noise.
                noisy_sample = mean

            if return_steps:
                record_step(infos, i, noisy_sample)

        return noisy_sample, infos.detach()


class _KarrasChurnMixin:
    """Mixin for the Euler sampler with Karras et al. churn parameters."""

    def __init__(
        self,
        *,
        s_churn: float = 0.0,
        s_tmin: float = 0.0,
        s_tmax: float = float("inf"),
        s_noise: float = 1.0,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.s_churn = s_churn
        self.s_tmin = s_tmin
        self.s_tmax = s_tmax
        self.s_noise = s_noise

    def _apply_churn(
        self, sigmas: torch.Tensor, i: int, noisy_sample: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply Karras churn: inject Langevin-like noise and return inflated sigma_hat.

        Per Karras et al. 2022 (Algorithm 2), churn adds stochasticity at intermediate
        noise levels by inflating sigma to sigma_hat = sigma * (1 + gamma) and re-noising
        the sample accordingly. Only sigmas in [s_tmin, s_tmax] receive non-zero gamma.

        Args:
            sigmas (torch.Tensor): Full sigma schedule. (steps + 1, 1, 1, 1)
            i (int): Current step index into sigmas.
            noisy_sample (torch.Tensor): Current noisy trajectory. (batch, time, features)

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - sigma_hat: Inflated noise level. Same shape as sigmas[i].
                - noisy_sample: The re-noised sample. (batch, time, features)

        """
        sigma = sigmas[i]
        base_gamma = min(self.s_churn / (len(sigmas) - 1), 2**0.5 - 1)

        # Per-element gamma: base_gamma inside the churn band, 0 outside.
        in_band = (sigma >= self.s_tmin) & (sigma <= self.s_tmax)
        gamma = torch.where(in_band, torch.full_like(sigma, base_gamma), torch.zeros_like(sigma))

        sigma_hat = sigma * (1 + gamma)
        eps = torch.randn_like(noisy_sample) * self.s_noise
        # churn_scale is 0 where gamma=0, so no noise is injected outside the band.
        churn_scale = (sigma_hat**2 - sigma**2).clamp(min=0).sqrt()
        noisy_sample = noisy_sample + eps * churn_scale

        return sigma_hat, noisy_sample


class EulerSampler(_KarrasChurnMixin, BaseEDMSampler):
    """First-order ODE solver (Karras et al.). Optional churn."""

    def __init__(
        self,
        s_churn: float = 0.0,
        s_tmin: float = 0.0,
        s_tmax: float = float("inf"),
        s_noise: float = 1.0,
    ) -> None:
        """Initialize the EulerSampler.

        Args:
            s_churn (float): Amount of stochasticity during sampling.
            s_tmin (float): Minimum sigma for churn.
            s_tmax (float): Maximum sigma for churn.
            s_noise (float): Multiplier for noise added before Euler step.

        """
        super().__init__(s_churn=s_churn, s_tmin=s_tmin, s_tmax=s_tmax, s_noise=s_noise)

    @torch.no_grad()
    def sample(
        self,
        denoise_fn: DenoiseFn,
        noisy_sample: torch.Tensor,
        sigmas: torch.Tensor,
        return_steps: bool = False,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Sample using Euler steps (no correction).

        Args:
            denoise_fn (DenoiseFn): Callable (noisy, sigma, step_idx) -> denoised.
                Handles denoising, conditioning and scaling internally.
            noisy_sample (torch.Tensor): Initial noisy sample to denoise. (batch, [time], *features)
            sigmas (torch.Tensor): Sigma values for each diffusion step, followed by a final zero. (steps + 1, 1, 1, 1)
            return_steps (bool): If True, return the intermediate samples.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - denoised_sample: The denoised sample. (batch, [time], *features)
                - infos: The sample before every step and the final sample under "steps" if return_steps is set, else
                  empty. (steps + 1, batch, [time], *features)

        """
        infos = init_step_infos(noisy_sample, len(sigmas), return_steps)

        for i in range(len(sigmas) - 1):
            sigma_hat, noisy_sample = self._apply_churn(sigmas, i, noisy_sample)
            denoised = denoise_fn(noisy_sample, sigma_hat, i)
            d = (noisy_sample - denoised) / sigma_hat
            dt = sigmas[i + 1] - sigma_hat
            noisy_sample = noisy_sample + d * dt

            if return_steps:
                record_step(infos, i, noisy_sample)

        return noisy_sample, infos.detach()


__all__ = ["BaseEDMSampler", "DDPMSampler", "EulerSampler", "DenoiseFn"]
