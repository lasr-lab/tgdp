"""Classifier-Free Diffusion Model."""

from __future__ import annotations

import torch
from omegaconf.dictconfig import DictConfig
from tensordict import TensorDict

from ...networks.diffusion.base_diffusion_net import BaseDiffusionNet
from ...utils.extra_inputs import concat_extra_inputs, repeat_extra_inputs
from ..guides.base_guide import BaseGuide
from .base_diffusion_guidance import BaseDiffusionGuidance, log_auxiliary_guides, resolve_guide_key


class ClassifierFreeDiffusionGuidance(BaseDiffusionGuidance):
    """Classifier-Free Diffusion Model."""

    def __init__(
        self,
        network: BaseDiffusionNet,
        guides: DictConfig | torch.nn.ModuleDict,
        guide_scale: float = 1.0,
        guide_key: str | None = None,
        dropout_probability: float = 0.25,
        empty_set_value: float = 0.0,
    ) -> None:
        """Initialize the Classifier-Free Diffusion Model.

        Args:
            network (BaseDiffusionNet): Diffusion network.
            guides (DictConfig | torch.nn.ModuleDict): Dictionary containing the guides.
            guide_scale (float): The scale of the conditioned diffusion target. Values > 1 amplify guidance
                beyond the conditional prediction; 1.0 gives standard conditional generation; 0.0 gives unconditional.
            guide_key (str | None): Guide used for CFG conditioning. Defaults to the sole guide when only one is
                registered; must be set explicitly when multiple guides are registered.
            dropout_probability (float): The probability of dropping a condition.
            empty_set_value (float): Value to use for empty set conditions in the guides.

        """
        assert 0 <= dropout_probability <= 1, "Dropout probability must be in [0,1]."
        super().__init__()

        # Diffusion Network and Guides.
        self.network = network
        if guides is None:
            guides = {}
        self.guides = guides if isinstance(guides, torch.nn.ModuleDict) else torch.nn.ModuleDict(guides)

        # Guide scale and dropout probability.
        self.guide_key = resolve_guide_key(self.guides, guide_key, context="ClassifierFreeDiffusionGuidance")
        log_auxiliary_guides(self.guides, self.guide_key, context="ClassifierFreeDiffusionGuidance")
        self.guide_scale = guide_scale
        self.dropout_probability = dropout_probability
        self.empty_set_value = empty_set_value

    @torch.no_grad()
    def forward(
        self,
        noisy_sample: torch.Tensor,
        c_noise: torch.Tensor,
        extra_inputs: TensorDict | None,
        diffusion_step: int,
    ) -> tuple[torch.Tensor, None]:
        """Apply one step of classifier-free diffusion to the noisy sample.

        Args:
            noisy_sample (torch.Tensor): The noisy input sample tensor. (batch, [time], *features)
            c_noise (torch.Tensor): Noise conditioning for the network. (1/b, 1, 1).
            extra_inputs (TensorDict | None): Additional inputs for the model.
            diffusion_step (int): The diffusion step from T-1 (noisiest) down to 0 (cleanest).

        Returns:
            tuple[torch.Tensor, None]:
                - network_output: Output of the diffusion network. (batch, [time], *features)
                - score_corrections: None, there is no classifier guidance.

        """
        # Compute the denoised sample.
        diffusion_targets = self._compute_diffusion_targets(noisy_sample, c_noise, extra_inputs)

        # Apply the weighting of diffusion targets.
        model_output = (1 - self.guide_scale) * diffusion_targets[
            "unconditional"
        ] + self.guide_scale * diffusion_targets["conditional"]

        return model_output, None

    def _compute_diffusion_targets(
        self,
        noisy_sample: torch.Tensor,
        c_noise: torch.Tensor,
        extra_inputs: TensorDict | None,
    ) -> TensorDict:
        """Compute the diffusion target for the noisy sample.

        Args:
            noisy_sample (torch.Tensor): The noisy input sample tensor. (batch, [time], *features)
            c_noise (torch.Tensor): Noise conditioning for the network. (1/b, 1, 1).
            extra_inputs (TensorDict | None): Additional inputs for the model.

        Returns:
            TensorDict: Diffusion targets for conditional and unconditional models.
                Keys map to tensors of shape (batch, [time], *features).

        """
        # Initialize extra inputs if None.
        if extra_inputs is None:
            extra_inputs = TensorDict.from_dict({"global_condition": {}})

        # Repeat tensors.
        repeat_shape = (2,) + (1,) * (noisy_sample.dim() - 1)
        noisy_sample_batch = noisy_sample.repeat(repeat_shape)
        if c_noise.shape[0] == 1:
            c_noise_batch = c_noise
        else:
            c_noise_batch = c_noise.repeat(repeat_shape)
        extra_inputs_batch = repeat_extra_inputs(extra_inputs, n=2)

        # Compute the conditional values for the guidance guide.
        guide = self.guides[self.guide_key]
        conditional_values = guide.cfg_target(
            sample_shape=noisy_sample.shape, device=noisy_sample.device, dtype=noisy_sample.dtype
        )
        extra_inputs_batch["global_condition"][self.guide_key] = torch.concat(
            [conditional_values, self.empty_set_value * torch.ones_like(conditional_values)], dim=0
        )  # (2*batch, 1)

        # Compute the denoising targets.
        denoised_sample_batch = self.network(noisy_sample_batch, c_noise_batch, concat_extra_inputs(extra_inputs_batch))

        # Return the diffusion targets.
        diffusion_targets = TensorDict(
            {
                "conditional": denoised_sample_batch[: noisy_sample.shape[0]],
                "unconditional": denoised_sample_batch[noisy_sample.shape[0] :],
            }
        )
        return diffusion_targets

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

        This method computes the forward pass of the model, applying CFG dropout of the conditions.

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
        # Compile extra inputs depending on whether to use dropout or not.
        if extra_inputs is None:
            extra_inputs = TensorDict.from_dict({"global_condition": {}})
        extra_inputs_conditional = extra_inputs.copy()
        dropout_mask = torch.rand((noisy_sample.shape[0], 1), device=noisy_sample.device) < self.dropout_probability
        with torch.no_grad():
            guide = self.guides[self.guide_key]
            assert isinstance(guide, BaseGuide), f"Guide {self.guide_key} is not a BaseGuide instance."
            values = dropout_mask * self.empty_set_value + torch.logical_not(dropout_mask) * guide.training_value(
                clean_sample, clean_c_noise, extra_inputs, batch
            )
            extra_inputs_conditional["global_condition"][self.guide_key] = values

        # Predict the network output in the parameterization of the diffusion process.
        model_output = self.network(noisy_sample, c_noise, concat_extra_inputs(extra_inputs_conditional))

        return model_output, None
