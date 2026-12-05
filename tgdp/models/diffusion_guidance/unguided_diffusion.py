"""Unguided Diffusion Model."""

from __future__ import annotations

import torch
from omegaconf.dictconfig import DictConfig
from tensordict import TensorDict

from ...networks.diffusion.base_diffusion_net import BaseDiffusionNet
from ...utils.extra_inputs import concat_extra_inputs
from .base_diffusion_guidance import BaseDiffusionGuidance


class UnguidedDiffusionGuidance(BaseDiffusionGuidance):
    """Unguided Diffusion Model."""

    def __init__(
        self,
        network: BaseDiffusionNet,
        guides: DictConfig | torch.nn.ModuleDict,
        # Training params.
        reweight_samples: bool = False,
        reweight_factor: float = 1.0,
        reweight_bias: float = 0.0,
        reweight_guide_key: str | None = None,
        reweight_mean_normalize: bool = True,
    ) -> None:
        """Initialize the Unguided Diffusion Model.

        Args:
            network (BaseDiffusionNet): Diffusion network.
            guides (Union[DictConfig, torch.nn.ModuleDict]): Guides. These can be used for training and reweighting the
                batch samples. If a DictConfig, it will be converted to a ModuleDict.
            reweight_samples (bool): Whether to reweight the samples based on the key. w = exp(factor*(value-bias))
            reweight_factor (float): Factor by which to reweight the samples.
            reweight_bias (float): Bias subtracted from the value before reweighting.
            reweight_guide_key (str | None): Key of the guide to use for reweighting the samples; required if
                reweight_samples is True.
            reweight_mean_normalize (bool): Whether to mean-normalize sample weights. If False, matches the Diffusion
                Veteran implementation of CleanDiffuser.

        """
        assert not reweight_samples or reweight_guide_key is not None, (
            "Reweighting the samples needs a reweight_guide_key."
        )
        super().__init__()

        # Diffusion and Guide Network.
        self.network = network
        if guides is None:
            guides = {}
        self.guides = guides if isinstance(guides, torch.nn.ModuleDict) else torch.nn.ModuleDict(guides)

        # Training parameters.
        self.reweight_samples = reweight_samples
        self.reweight_factor = reweight_factor
        self.reweight_bias = reweight_bias
        self.reweight_guide_key = reweight_guide_key
        self.reweight_mean_normalize = reweight_mean_normalize

    @torch.no_grad()
    def forward(
        self,
        noisy_sample: torch.Tensor,
        c_noise: torch.Tensor,
        extra_inputs: TensorDict | None,
        diffusion_step: int,
    ) -> tuple[torch.Tensor, None]:
        """Perform a forward pass of the diffusion model.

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
        return self._compute_diffusion_targets(noisy_sample, c_noise, extra_inputs)["diffusion"], None

    def _compute_diffusion_targets(
        self,
        noisy_sample: torch.Tensor,
        c_noise: torch.Tensor,
        extra_inputs: TensorDict | None = None,
    ) -> TensorDict:
        """Compute the diffusion target for the noisy sample.

        Args:
            noisy_sample (torch.Tensor): The noisy input sample tensor. (batch, [time], *features)
            c_noise (torch.Tensor): Noise conditioning for the network. (1/b, 1, 1).
            extra_inputs (TensorDict | None): Additional inputs for the model.

        Returns:
            TensorDict: Denoised samples with key 'diffusion'. (batch, [time], *features)

        """
        # Initialize extra inputs if None.
        if extra_inputs is None:
            extra_inputs = TensorDict.from_dict({"global_condition": {}})

        # Compute the denoised sample.
        denoised_sample = self.network(noisy_sample, c_noise, concat_extra_inputs(extra_inputs))

        return TensorDict({"diffusion": denoised_sample})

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

        This method computes the forward pass of the model. Optionally reweights samples
        based on guide values when reweight_samples is enabled.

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
        model_output = self.network(noisy_sample, c_noise, concat_extra_inputs(extra_inputs))

        # We reweight the samples based on the guide values.
        if self.reweight_samples:
            with torch.no_grad():
                assert self.reweight_guide_key is not None
                values = self.guides[self.reweight_guide_key].training_value(
                    clean_sample, clean_c_noise, extra_inputs, batch
                )
            sample_weights = torch.exp(self.reweight_factor * (values - self.reweight_bias)).view(
                [noisy_sample.shape[0]] + [1] * (noisy_sample.dim() - 1)
            )
            if self.reweight_mean_normalize:
                sample_weights = sample_weights / sample_weights.mean(dim=0, keepdim=True)
        else:
            sample_weights = torch.ones(
                ([noisy_sample.shape[0]] + [1] * (noisy_sample.dim() - 1)), device=noisy_sample.device
            )

        return model_output, sample_weights
