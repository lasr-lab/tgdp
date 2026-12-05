"""Shared utilities for diffusion process implementations."""

from __future__ import annotations

import torch
from tensordict import TensorDict


def init_step_infos(
    noisy_sample: torch.Tensor,
    num_sigmas: int,
    return_steps: bool,
) -> TensorDict:
    """Initialize the step infos that record the sample before every diffusion step and the final sample.

    Args:
        noisy_sample (torch.Tensor): Initial noisy sample; used to infer batch shape and device. (batch, [time],
            *features)
        num_sigmas (int): Length of the sigma schedule (number of steps + 1).
        return_steps (bool): Whether to allocate storage for the steps.

    Returns:
        TensorDict: The key "steps" with storage for the samples if return_steps is set, else empty.
            (num_sigmas, batch, [time], *features)

    """
    if not return_steps:
        return TensorDict({})
    infos = TensorDict(
        {"steps": torch.empty((num_sigmas, *noisy_sample.shape), device=noisy_sample.device, dtype=noisy_sample.dtype)}
    )
    infos["steps"][0] = noisy_sample
    return infos


def record_step(infos: TensorDict, step_idx: int, noisy_sample: torch.Tensor) -> None:
    """Store the sample after the diffusion step step_idx at steps[step_idx + 1].

    Args:
        infos (TensorDict): TensorDict from init_step_infos (modified in place).
        step_idx (int): Current step index (0-based).
        noisy_sample (torch.Tensor): Updated noisy sample after the step. (batch, [time], *features)

    """
    infos["steps"][step_idx + 1] = noisy_sample
