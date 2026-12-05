"""Tensor utilities for diffusion processes."""

from __future__ import annotations

import torch


def ensure_noise_tensor(
    sigma: float | torch.Tensor,
    reference: torch.Tensor,
) -> torch.Tensor:
    """Pad a noise level (sigma or ``c_noise``) with trailing singleton axes to the shape ``(1/b, 1, 1)``.

    Use this for noise levels that do not come from the noise schedulers, e.g. the noise level passed to
    ``compute_guide_values`` or the noise conditioning of the alpha-bar diffusion. The noise schedulers already return
    sigmas of this shape.

    Args:
        sigma (float | torch.Tensor): Scalar or tensor noise level / conditioning signal, e.g. (), (b,) or
            (b, t, k).
        reference (torch.Tensor): Tensor whose device and dtype the returned tensor takes.

    Returns:
        torch.Tensor: Tensor with ``ndim >= 3`` and trailing singleton axes for broadcast over samples.

    """
    t = torch.as_tensor(sigma, device=reference.device, dtype=reference.dtype)
    while t.ndim < 3:
        t = t.unsqueeze(-1)
    return t


def global_c_noise(c_noise: torch.Tensor, name: str) -> torch.Tensor:
    """Return the noise conditioning of a network that takes one noise level per sample.

    Args:
        c_noise (torch.Tensor): Noise conditioning. () or (1/b, 1, ..., 1)
        name (str): The network, for the error message.

    Returns:
        torch.Tensor: One noise conditioning per sample. (1/b, 1)

    Raises:
        ValueError: If c_noise holds more than one noise level per sample, e.g. per timestep or per feature group.

    """
    if c_noise.ndim == 0:
        return c_noise.reshape(1, 1)
    if any(n != 1 for n in c_noise.shape[1:]):
        raise ValueError(
            f"{name} takes one noise level per sample, got a noise conditioning of shape {tuple(c_noise.shape)}."
        )
    return c_noise.reshape(c_noise.shape[0], 1)
