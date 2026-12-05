"""Base class for diffusion process models (DDPM, DDIM, etc.)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from tensordict import TensorDict

from ...inpainting_conditioning import ConditionType
from ..diffusion_guidance.base_diffusion_guidance import BaseDiffusionGuidance
from ..guides.base_guide import BaseGuide


class BaseDiffusionProcess(torch.nn.Module, ABC):
    """Base class for diffusion process models (EDM, DDPM, DDIM).

    The process owns the noise schedule, the sampling loop and the loss, and delegates the network prediction and
    the guidance to the diffusion guidance. Samples have a time axis, (batch, time, *features), and noise levels have
    the layout (1/b, 1/t, 1/k).
    """

    def __init__(self, diffusion_guidance: BaseDiffusionGuidance, diffusion_steps: int) -> None:
        """Initialize the base diffusion process.

        Args:
            diffusion_guidance (BaseDiffusionGuidance): The diffusion guidance to use for the diffusion process.
            diffusion_steps (int): The number of diffusion steps to use for the diffusion process.

        """
        super().__init__()
        # Diffusion guidance.
        self.diffusion_guidance = diffusion_guidance
        # Diffusion steps.
        self.diffusion_steps = diffusion_steps

    @abstractmethod
    def sample(
        self,
        sample_shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
        conditions: ConditionType | None,
        extra_inputs: TensorDict | None,
        return_steps: bool = False,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Run the sampling loop and return the denoised sample.

        Args:
            sample_shape (tuple[int, ...]): Shape of the sample. (batch, [time], *features)
            device (torch.device): Device for tensors.
            dtype (torch.dtype): Dtype for tensors.
            conditions (ConditionType | None): Inpainting conditions.
            extra_inputs (TensorDict | None): Extra inputs for the guidance model.
            return_steps (bool): If True, return the sample before every step and the final sample under "steps".

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - denoised_sample: The denoised sample. (batch, [time], *features)
                - step_infos: Information of the sampling steps if return_steps is set.

        """
        raise NotImplementedError

    @abstractmethod
    def loss(
        self,
        sample: torch.Tensor,
        conditions: ConditionType | None,
        extra_inputs: TensorDict | None,
        batch: TensorDict,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the diffusion loss (sigma is sampled inside).

        Args:
            sample (torch.Tensor): Clean sample. (batch, [time], *features)
            conditions (ConditionType | None): Inpainting conditions.
            extra_inputs (TensorDict | None): Additional inputs for the model.
            batch (TensorDict): Batch data as a TensorDict.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - loss: Loss value. ()
                - info: TensorDict containing additional information.

        """
        raise NotImplementedError

    def guide_loss(
        self,
        noisy_sample: torch.Tensor,
        sample: torch.Tensor,
        c_noise: torch.Tensor,
        extra_inputs: TensorDict | None,
        batch: TensorDict,
        infos: TensorDict,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the guide losses by iterating over the guides.

        Args:
            noisy_sample (torch.Tensor): The conditioned noisy network input: c_in * x for EDM, x_t for DDPM/DDIM.
                (batch, [time], *features)
            sample (torch.Tensor): The clean sample as network input, for guides that are not noise-conditional.
                (batch, [time], *features)
            c_noise (torch.Tensor): Noise conditioning for the network. (1/b, 1/t, 1/k).
            extra_inputs (TensorDict | None): Additional inputs for the model.
            batch (TensorDict): Batch data as a TensorDict.
            infos (TensorDict): TensorDict to store the losses.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - loss: Sum of the guide losses. ()
                - infos: The input infos with the guide losses added.

        """
        # Initialize loss.
        loss = torch.tensor(0.0, device=noisy_sample.device)

        # Compute the losses of all guides.
        for name, guide in self.diffusion_guidance.guides.items():
            assert isinstance(guide, BaseGuide), f"Guide {name} is not a BaseGuide instance."
            if guide.has_network():
                guide_loss, guide_info = guide.loss(
                    noisy_sample=noisy_sample,
                    sample=sample,
                    c_noise=c_noise,
                    extra_inputs=extra_inputs,
                    batch=batch,
                )
                loss += guide_loss
                infos["losses"][f"guide_{name}"] = guide_loss.detach()
                infos["losses_info"][f"guide_{name}"] = guide_info

        return loss, infos

    @abstractmethod
    def compute_guide_values(
        self,
        noisy_sample: torch.Tensor,
        sigma: torch.Tensor,
        extra_inputs: TensorDict | None,
        key: str,
    ) -> torch.Tensor:
        """Compute guide values; delegates to diffusion guidance predict_values.

        Args:
            noisy_sample (torch.Tensor): The noisy sample. (batch, [time], *features)
            sigma (torch.Tensor): The noise level. () or (1/b, 1/t, 1/k)
            extra_inputs (TensorDict | None): Additional inputs for the model.
            key (str): The guide whose values to compute.

        Returns:
            torch.Tensor: The guide values. (batch, 1)

        """
        raise NotImplementedError
