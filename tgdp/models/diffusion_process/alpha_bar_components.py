"""DDPM/DDIM diffusion schedules."""

from __future__ import annotations

import math
from typing import Callable, NamedTuple

import torch

# ---------------------------------------------------------------------------
# Schedule type
# ---------------------------------------------------------------------------


class Schedule(NamedTuple):
    """Alpha-bar diffusion schedule. t=0 is cleanest, t=T-1 is noisiest."""

    alpha_bar: torch.Tensor  # (T, 1, 1, 1)
    alpha: torch.Tensor  # (T, 1, 1, 1)
    beta: torch.Tensor  # (T, 1, 1, 1)
    sigma: torch.Tensor  # (T, 1, 1, 1) sqrt(1 - alpha_bar_t)
    t_continuous: torch.Tensor  # (T, 1, 1, 1) continuous time for t_continuous conditioning


# ---------------------------------------------------------------------------
# DDPM/DDIM schedules (t in [0, 1], t=0 clean, t=1 noisy)
# ---------------------------------------------------------------------------


def dv_linear_alpha_bar(
    t: torch.Tensor,
    beta0: float = 0.1,
    beta1: float = 20.0,
) -> torch.Tensor:
    """DV linear schedule (Diffusion Veteran, CleanDiffuser). alpha_bar(t) for t in [0, 1]. t=0 -> clean, t=1 -> noisy.

    log_alpha = -(beta1 - beta0) / 4 * t^2 - beta0 / 2 * t
    alpha = exp(log_alpha)
    alpha_bar = alpha^2 (VP-SDE marginal)
    """
    log_alpha = -(beta1 - beta0) / 4.0 * (t**2) - beta0 / 2.0 * t
    alpha = log_alpha.exp()
    return (alpha**2).clamp(min=0.0, max=1.0)


def cosine_alpha_bar(
    t: torch.Tensor,
    C_1: float = 0.001,
    C_2: float = 0.008,
) -> torch.Tensor:
    """Continuous cosine alpha_bar(t), t in [0, 1], with t=0 clean and t=1 noisy.

    Note: this is the continuous cosine form. The iDDPM schedule applies an additional
    discrete clipped-ratio recursion on top of this curve; see ``iddpm_cosine`` below.
    """
    return (torch.sin(0.5 * math.pi * (1.0 - t) / (C_2 + 1)) ** 2).clamp(min=C_1, max=1.0)


def iddpm_cosine_alpha_bar(
    t: torch.Tensor,
    C_1: float = 0.001,
    C_2: float = 0.008,
) -> torch.Tensor:
    """Discrete iDDPM cosine alpha_bar on a length-T timestep grid."""
    num_steps = t.shape[0]
    dtype = t.dtype
    device = t.device
    u = torch.zeros(num_steps + 1, device=device, dtype=dtype)

    def alpha_bar_j(j: torch.Tensor) -> torch.Tensor:
        t_j = 1.0 - j.to(dtype=dtype) / num_steps
        return cosine_alpha_bar(t_j, C_1=0.0, C_2=C_2).clamp(min=1e-12, max=1.0)

    for j in torch.arange(num_steps, 0, -1, device=device, dtype=torch.int64):
        ratio = (alpha_bar_j(j - 1) / alpha_bar_j(j)).clamp(min=C_1)
        u[j - 1] = ((u[j] ** 2 + 1.0) / ratio - 1.0).sqrt()

    # u is noisiest->cleanest; flip to t=0 clean ... t=T-1 noisy.
    u = u[:-1].flip(0)
    alpha_bar = 1.0 / (1.0 + u**2)
    return alpha_bar.clamp(min=1e-12, max=1.0)


# ---------------------------------------------------------------------------
# DDPM/DDIM schedule builder
# ---------------------------------------------------------------------------

DEFAULT_COSINE = {"C_1": 0.001, "C_2": 0.008}
DEFAULT_DV_LINEAR = {"beta0": 0.1, "beta1": 20.0}

_SCHEDULES: dict[str, tuple[dict, Callable, tuple[float, float]]] = {
    "dv_linear": (DEFAULT_DV_LINEAR, dv_linear_alpha_bar, (0.001, 1.0)),
    "cosine": (DEFAULT_COSINE, cosine_alpha_bar, (0.0, 1.0)),
    "iddpm_cosine": (DEFAULT_COSINE, iddpm_cosine_alpha_bar, (0.0, 1.0)),
}


def _resolve_schedule(
    alpha_bar_schedule: str, schedule_config: dict | None
) -> tuple[Callable, dict, tuple[float, float]]:
    """Merge schedule defaults with overrides. Returns (alpha_bar_fn, kwargs, (t_min, t_max))."""
    try:
        defaults, alpha_bar_fn, t_range = _SCHEDULES[alpha_bar_schedule]
    except KeyError:
        raise ValueError(f"Unknown alpha_bar_schedule: {alpha_bar_schedule}") from None
    cfg = schedule_config or {}
    unknown = sorted(set(cfg) - set(defaults))
    if unknown:
        raise ValueError(
            f"Unknown schedule_config keys {unknown} for '{alpha_bar_schedule}'; known: {sorted(defaults)}."
        )
    opts = {**defaults, **cfg}
    return alpha_bar_fn, opts, t_range


def get_diffusion_schedule(
    num_steps: int,
    alpha_bar_schedule: str = "cosine",
    schedule_config: dict | None = None,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> Schedule:
    """Compute alpha-bar schedule for DDPM and DDIM.

    t=0 is cleanest, t=num_steps-1 is noisiest. sigma_t = sqrt(1 - alpha_bar_t).
    t_continuous is the continuous time in [t_min, 1] used for t_continuous conditioning.

    Args:
        num_steps (int): Number of diffusion steps T.
        alpha_bar_schedule (str): "dv_linear", "cosine", or "iddpm_cosine".
        schedule_config (dict | None): Optional overrides. Uses literature defaults when absent.
            - dv_linear: beta0 (0.1), beta1 (20.0)
            - cosine: C_1 (0.001), C_2 (0.008) continuous cosine discretization.
            - iddpm_cosine: same cosine base curve, but iDDPM clipped-ratio discrete recursion.
        device (torch.device): Device for tensors. Defaults to cpu.
        dtype (torch.dtype): Dtype for tensors. Defaults to float32.

    Returns:
        Schedule: Namedtuple with:
           - alpha_bar: (T, 1, 1, 1) cumulative product of alphas
           - alpha: (T, 1, 1, 1) 1 - beta_t
           - beta: (T, 1, 1, 1) variance schedule
           - sigma: (T, 1, 1, 1) sqrt(1 - alpha_bar_t)
           - t_continuous: (T, 1, 1, 1) continuous time values for t_continuous conditioning

    """
    alpha_bar_fn, opts, (t_min, t_max) = _resolve_schedule(alpha_bar_schedule, schedule_config)
    t_cont = torch.linspace(t_min, t_max, num_steps, device=device, dtype=dtype)
    alpha_bar = alpha_bar_fn(t_cont, **opts)

    alpha_bar_prev = torch.cat([torch.ones(1, device=device, dtype=dtype), alpha_bar[:-1]])
    alpha = alpha_bar / alpha_bar_prev
    beta = 1.0 - alpha
    sigma = (1.0 - alpha_bar).clamp(min=1e-8).sqrt()  # noise std in forward process: sqrt(1 - alpha_bar_t)
    return Schedule(
        alpha_bar.view(-1, 1, 1, 1),
        alpha.view(-1, 1, 1, 1),
        beta.view(-1, 1, 1, 1),
        sigma.view(-1, 1, 1, 1),
        t_cont.view(-1, 1, 1, 1),
    )


def get_t_range(alpha_bar_schedule: str, schedule_config: dict | None = None) -> tuple[float, float]:
    """Return (t_min, t_max) for continuous t sampling."""
    _, _, t_range = _resolve_schedule(alpha_bar_schedule, schedule_config)
    return t_range


def alpha_bar_sigma_at_continuous_t(
    t: torch.Tensor,
    alpha_bar_schedule: str,
    schedule_config: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute alpha_bar and sigma for continuous t. Used for continuous noise sampling in loss().

    Args:
        t (torch.Tensor): Continuous time. t=0 clean, t=1 noisy. (batch,) or ()
        alpha_bar_schedule (str): "dv_linear" or "cosine".
        schedule_config (dict | None): Optional overrides. Uses literature defaults when absent.

    Returns:
        tuple[torch.Tensor, torch.Tensor]:
            - alpha_bar: Cumulative product alpha_bar_t. Same shape as t.
            - sigma: sqrt(1 - alpha_bar). Same shape as t.

    """
    assert alpha_bar_schedule != "iddpm_cosine", (
        "iddpm_cosine is a discrete schedule; use cosine for continuous sampling."
    )
    alpha_bar_fn, opts, _t_range = _resolve_schedule(alpha_bar_schedule, schedule_config)
    alpha_bar = alpha_bar_fn(t, **opts)
    sigma = (1.0 - alpha_bar).clamp(min=1e-8).sqrt()
    return alpha_bar, sigma
