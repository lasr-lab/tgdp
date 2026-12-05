"""Classifier-Guided Diffusion Model."""

from __future__ import annotations

import numpy as np
import torch
from omegaconf.dictconfig import DictConfig
from tensordict import TensorDict

from ...networks.diffusion.base_diffusion_net import BaseDiffusionNet
from ...utils.extra_inputs import concat_extra_inputs
from .base_diffusion_guidance import BaseDiffusionGuidance


class ClassifierGuidedDiffusionGuidance(BaseDiffusionGuidance):
    """Classifier-Guided Diffusion Model.

    The guides provide the score correction scale * grad log p(y | x), which the diffusion process adds to the score of
    the denoiser, following the derivation of classifier guidance by Dhariwal and Nichol (2021). The gradient is
    computed once per denoising step at the current sample.
    """

    def __init__(
        self,
        network: BaseDiffusionNet,
        guides: DictConfig | torch.nn.ModuleDict,
        # Guidance and sampling params.
        guide_scales: dict[str, float] | None = None,
        guide_sample_until_step: int = 0,
    ) -> None:
        """Initialize the Classifier-Guided Diffusion Model.

        Args:
            network (BaseDiffusionNet): Diffusion network.
            guides (Union[DictConfig, torch.nn.ModuleDict]): Dictionary containing the classifier guidance networks.
            guide_scales (dict[str, float] | None): Dictionary containing the scales of the guides. If None, all
                scales are set to 1.
            guide_sample_until_step (int): Number of final steps (0-indexed) for which to skip classifier-gradients.
                If set to k, gradients are not applied for the last k steps (diffusion_step in {0, 1, ..., k-1}).

        Raises:
            ValueError: If there is no guide, or a guide has no noise-conditional network, which the gradients at the
                noisy samples need.

        """
        super().__init__()

        # Diffusion and Guide Networks.
        self.network = network
        if guides is None:
            guides = {}
        self.guides = guides if isinstance(guides, torch.nn.ModuleDict) else torch.nn.ModuleDict(guides)
        if len(self.guides) == 0:
            raise ValueError("Classifier-guided diffusion needs at least one guide.")
        for name, guide in self.guides.items():
            if not guide.has_network() or not guide.noise_conditional:
                raise ValueError(f"Classifier-guided diffusion needs a noise-conditional network for guide {name!r}.")

        # Guide scales.
        if guide_scales is not None:
            self.guide_scales = guide_scales
        else:
            self.guide_scales = {str(k): 1.0 for k in guides.keys()}
        assert np.all([k in self.guide_scales for k in guides.keys()]), "Scales must be provided for all guides."

        # Sampling parameters.
        self.guide_sample_until_step = guide_sample_until_step

    @torch.no_grad()
    def forward(
        self,
        noisy_sample: torch.Tensor,
        c_noise: torch.Tensor,
        extra_inputs: TensorDict | None,
        diffusion_step: int,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the network output and the score corrections of the guides.

        The score correction of a guide is scale * grad log p(y | x) w.r.t. the network input. It is zero for the last
        guide_sample_until_step diffusion steps. The diffusion process applies it in its own parameterization.

        Args:
            noisy_sample (torch.Tensor): The network input. (batch, [time], *features)
            c_noise (torch.Tensor): Noise conditioning for the network. (1/b, 1, 1).
            extra_inputs (TensorDict | None): Additional inputs for the model.
            diffusion_step (int): The diffusion step from T-1 (noisiest) down to 0 (cleanest).

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - network_output: Output of the diffusion network. (batch, [time], *features)
                - score_corrections: The score correction of every guide. (batch, [time], *features) per guide.

        """
        network_output = self.network(noisy_sample, c_noise, concat_extra_inputs(extra_inputs))

        score_corrections = TensorDict({})
        for guide_name, guide in self.guides.items():
            # Skip guidance for the last guide_sample_until_step steps.
            if diffusion_step < self.guide_sample_until_step:
                score_corrections[guide_name] = self.guide_scales[guide_name] * torch.zeros_like(noisy_sample)
                continue

            with torch.enable_grad():
                _, grads = guide.gradients(noisy_sample, c_noise, extra_inputs)

            score_corrections[guide_name] = self.guide_scales[guide_name] * grads

        return network_output, score_corrections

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

        This method computes the forward pass of the model.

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
        # Predict the denoised sample.
        network_output = self.network(noisy_sample, c_noise, concat_extra_inputs(extra_inputs))
        return network_output, None
