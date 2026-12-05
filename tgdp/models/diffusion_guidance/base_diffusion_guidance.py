"""Base class for diffusion guidance models."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import torch
from tensordict import TensorDict

from ..guides.base_guide import BaseGuide

logger = logging.getLogger(__name__)


def resolve_guide_key(guides: torch.nn.ModuleDict, guide_key: str | None, *, context: str) -> str:
    """Resolve the guide used for guidance (CFG conditioning or TGDP training reweighting).

    Args:
        guides (torch.nn.ModuleDict): Registered guides.
        guide_key (str | None): Explicit guidance guide name, or None to auto-select when unambiguous.
        context (str): Class name used in error messages.

    Returns:
        str: Resolved guide name.

    Raises:
        ValueError: If there are no guides, ``guide_key`` is unknown, or multiple guides exist without ``guide_key``.

    """
    guide_names = list(guides.keys())
    if len(guide_names) == 0:
        raise ValueError(f"{context}: at least one guide is required.")

    if guide_key is None:
        if len(guide_names) == 1:
            return guide_names[0]
        raise ValueError(f"{context}: guide_key must be set when multiple guides are registered ({guide_names}).")

    if guide_key not in guides:
        raise ValueError(f"{context}: guide_key '{guide_key}' not found in guides. Available: {guide_names}.")

    return guide_key


def log_auxiliary_guides(guides: torch.nn.ModuleDict, guide_key: str, *, context: str) -> None:
    """Log the registered guides that are not used for guidance.

    Args:
        guides (torch.nn.ModuleDict): Registered guides.
        guide_key (str): Guide name used for guidance.
        context (str): Class name used in log messages.

    """
    for name in guides.keys():
        if name != guide_key:
            logger.info(
                "%s: Guide '%s' is registered but is not guide_key; it will not be used for guidance "
                "(but may still be trained and used for plan selection via planner.ensemble_guide_key).",
                context,
                name,
            )


def total_correction(score_corrections: TensorDict) -> torch.Tensor:
    """Sum the score corrections of all guides.

    Args:
        score_corrections (TensorDict): The score correction of every guide. (batch, [time], *features) per guide.

    Returns:
        torch.Tensor: The summed score correction. (batch, [time], *features)

    """
    return torch.stack([v for _, v in score_corrections.items()]).sum(dim=0)


class BaseDiffusionGuidance(torch.nn.Module, ABC):
    """Base class for diffusion guidance models (CFG, CG, unguided, etc.)."""

    @abstractmethod
    def forward(
        self,
        noisy_sample: torch.Tensor,
        c_noise: torch.Tensor,
        extra_inputs: TensorDict | None,
        diffusion_step: int,
    ) -> tuple[torch.Tensor, TensorDict | None]:
        """Perform a forward pass of the diffusion model.

        The diffusion process applies the score correction in its own parameterization.

        Args:
            noisy_sample (torch.Tensor): The noisy input sample tensor. (batch, [time], *features)
            c_noise (torch.Tensor): Noise conditioning for the network. (1/b, 1, 1).
            extra_inputs (TensorDict | None): Additional inputs for the model.
            diffusion_step (int): The diffusion step from T-1 (noisiest) down to 0 (cleanest).

        Returns:
            tuple[torch.Tensor, TensorDict | None]:
                - network_output: Output of the diffusion network. (batch, [time], *features)
                - score_corrections: Score correction scale * grad log p(y | x) of every guide w.r.t. the network
                  input, or None without classifier guidance. (batch, [time], *features) per guide.

        """
        raise NotImplementedError

    def predict_values(
        self,
        noisy_sample: torch.Tensor,
        c_noise: torch.Tensor,
        extra_inputs: TensorDict | None,
        key: str,
    ) -> torch.Tensor:
        """Predict the values of a guide for the given sample and c_noise.

        Called by the diffusion process. The process converts sigma to c_noise (process-specific)
        and passes c_noise directly.

        Args:
            noisy_sample (torch.Tensor): The noisy input sample tensor. (batch, [time], *features)
            c_noise (torch.Tensor): Noise conditioning for the network. (1/b, 1, 1).
            extra_inputs (TensorDict | None): Additional inputs for the model.
            key (str): The guide whose values to compute.

        Returns:
            torch.Tensor: The guide values. (batch, 1)

        """
        guide = self.guides[key]
        assert isinstance(guide, BaseGuide), f"Guide {key} is not a BaseGuide instance."
        return guide.predict_value(noisy_sample, c_noise, extra_inputs)

    @abstractmethod
    def compute_model_output_and_sample_weights_for_loss(
        self,
        noisy_sample: torch.Tensor,
        c_noise: torch.Tensor,
        clean_sample: torch.Tensor,
        clean_c_noise: torch.Tensor,
        extra_inputs: TensorDict | None,
        batch: TensorDict,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute the model output and sample weights for the loss.

        This method computes the forward pass of the model, potentially applying guidance-model specific preprocessing.
        It returns the model output and sample weights for the loss. If no sample weights are needed, None is returned.

        Args:
            noisy_sample (torch.Tensor): The noisy input sample tensor. (batch, [time], *features)
            c_noise (torch.Tensor): Noise conditioning for the network. (1/b, 1, 1).
            clean_sample (torch.Tensor): The network input of the clean sample. The guide values of the training
                samples are computed on it. (batch, [time], *features)
            clean_c_noise (torch.Tensor): The noise conditioning of the clean sample, the lowest noise level of the
                diffusion process. (1/b, 1, 1)
            extra_inputs (TensorDict | None): Additional inputs for the model.
            batch (TensorDict): Batch data as a TensorDict.

        Returns:
            tuple[torch.Tensor, torch.Tensor | None]:
                - model_output: Model output tensor. (batch, [time], *features)
                - sample_weights: Sample weights tensor. (batch, [1], *1) or None.

        """
        raise NotImplementedError
