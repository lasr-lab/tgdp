"""EDM diffusion process. Components are in edm_components subpackage."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from tgdp.inpainting_conditioning import ConditionType, apply_conditions
from tgdp.models.diffusion_guidance.base_diffusion_guidance import BaseDiffusionGuidance, total_correction
from tgdp.models.diffusion_process.edm_components.noise_schedulers import (
    BaseEDMNoiseScheduler,
    KarrasNoiseScheduler,
)
from tgdp.models.diffusion_process.edm_components.sampler import BaseEDMSampler, DenoiseFn, EulerSampler
from tgdp.models.diffusion_process.edm_components.scaling import KarrasScaling, Scaling
from tgdp.models.diffusion_process.edm_components.sigma_distributions import (
    BaseSigmaDistribution,
    RandLogLogistic,
)
from tgdp.models.losses import DiffusionL2, DiffusionLoss
from tgdp.utils.tensor_utils import ensure_noise_tensor

from .base_diffusion_process import BaseDiffusionProcess


class EDMDiffusionProcess(BaseDiffusionProcess):
    """EDM diffusion process."""

    def __init__(
        self,
        diffusion_guidance: BaseDiffusionGuidance,
        diffusion_steps: int,
        scaling: Scaling = KarrasScaling(sigma_data=1.0),
        noise_scheduler: BaseEDMNoiseScheduler = KarrasNoiseScheduler(sigma_min=0.002, sigma_max=80, rho=7),
        noise_distribution: BaseSigmaDistribution = RandLogLogistic(loc=0.5, scale=0.5, min_value=0.002, max_value=80),
        sampler: BaseEDMSampler = EulerSampler(),
        conditioned_loss: bool = True,
        mask_conditioned_loss: bool = True,
        loss_fn: DiffusionLoss = DiffusionL2(),
    ) -> None:
        """Initialize the EDMDiffusionProcess.

        Args:
            diffusion_guidance (BaseDiffusionGuidance): The diffusion guidance to use for sampling.
            diffusion_steps (int): The number of diffusion steps to use.
            scaling (Scaling): The scaling to use for the model.
            noise_scheduler (BaseEDMNoiseScheduler): The noise scheduler to use for the model.
            noise_distribution (BaseSigmaDistribution): The noise distribution to use for the model.
            sampler (BaseEDMSampler): The sampler to use for the model.
            conditioned_loss (bool): Whether to condition the loss on the conditions.
            mask_conditioned_loss (bool): Whether to apply the conditions to the denoised sample before the loss, so
                that the conditioned dimensions do not contribute to it.
            loss_fn (DiffusionLoss): The loss function to use for the model.

        """
        super().__init__(diffusion_guidance=diffusion_guidance, diffusion_steps=diffusion_steps)
        self.scaling = scaling
        self.noise_scheduler = noise_scheduler
        self.noise_distribution = noise_distribution
        self.sampler = sampler
        self.conditioned_loss = conditioned_loss
        self.mask_conditioned_loss = mask_conditioned_loss
        self.loss_fn = loss_fn

    def compute_guide_values(
        self,
        noisy_sample: torch.Tensor,
        sigma: torch.Tensor,
        extra_inputs: TensorDict | None,
        key: str,
    ) -> torch.Tensor:
        """Compute guide values for the noisy sample.

        The guide networks receive the network input ``c_in * noisy_sample``, the input the guides are trained on (see
        ``loss``): noise-conditional guides on noisy samples, the other guides on clean samples, i.e. at sigma 0.
        Callers pass the EDM-space ``noisy_sample`` after ``apply_conditions``. The noise conditioning uses at least
        the sigma_min of the noise scheduler, the smallest sigma of sampling.

        Args:
            noisy_sample (torch.Tensor): The noisy sample in EDM space. (batch, [time], *features)
            sigma (torch.Tensor): The noise level. () or (1/b, 1/t, 1/k)
            extra_inputs (TensorDict | None): Additional inputs for the model.
            key (str): The guide whose values to compute.

        Returns:
            torch.Tensor: The guide values. (batch, 1)

        """
        sigma = ensure_noise_tensor(sigma, noisy_sample)
        _, _, c_in, _ = self.scaling(sigma)
        _, _, _, c_noise = self.scaling(sigma.clamp(min=self.noise_scheduler.sigma_min))
        network_in = c_in * noisy_sample
        return self.diffusion_guidance.predict_values(network_in, c_noise, extra_inputs, key=key)

    def sample(
        self,
        sample_shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
        conditions: ConditionType | None,
        extra_inputs: TensorDict | None,
        return_steps: bool = False,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Sample from the EDM diffusion process.

        Args:
            sample_shape (tuple[int, ...]): Shape of the sample. (batch, [time], *features)
            device (torch.device): Device of the sample.
            dtype (torch.dtype): Data type of the sample.
            conditions (ConditionType | None): Inpainting conditions.
            extra_inputs (TensorDict | None): Additional inputs for the model.
            return_steps (bool): Whether to return the sample before every sampling step and the final sample.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - sample: The denoised sample. (batch, [time], *features)
                - info: Empty unless return_steps is set. Then it holds "steps", the sample before every step and
                  the final sample (steps + 1, batch, [time], *features), divided by (sigma**2 + sigma_data**2)**0.5 of
                  their step.

        """
        # Get the noise schedule and sample the initial noisy sample.
        sigmas = self.noise_scheduler.get_sigmas(self.diffusion_steps, device=device, dtype=dtype)
        sigma_max = self.noise_scheduler.get_sigma_max(sample_shape, device, dtype)
        noise = torch.randn(sample_shape, device=device, dtype=dtype)
        noisy_sample = noise * sigma_max

        # Condition the noisy sample.
        sigma_data_sq = getattr(self.scaling, "sigma_data", 1.0) ** 2
        sample_marginal_std = (sigmas[0] ** 2 + sigma_data_sq) ** 0.5
        noisy_sample = apply_conditions(
            sample=noisy_sample, conditions=conditions, sample_marginal_std=sample_marginal_std
        )

        # Make the denoising function and sample the denoised sample.
        denoise_fn = self._make_denoise_fn(conditions, extra_inputs)
        denoised_sample, info = self.sampler.sample(denoise_fn, noisy_sample, sigmas, return_steps)

        if return_steps:
            # Reset the conditioned entries of the logged steps, which drift in the sampler update.
            edm_std = (sigmas**2 + sigma_data_sq) ** 0.5
            if conditions is not None:
                for k in range(info["steps"].shape[0]):
                    info["steps"][k] = apply_conditions(
                        sample=info["steps"][k], conditions=conditions, sample_marginal_std=edm_std[k]
                    )
            info["steps"] = info["steps"] / edm_std

        return denoised_sample, info

    def _make_denoise_fn(
        self,
        conditions: ConditionType | None,
        extra_inputs: TensorDict | None,
    ) -> DenoiseFn:
        """Return a function that denoises the noisy sample, including conditioning and scaling.

        Args:
            conditions (ConditionType | None): Inpainting conditions.
            extra_inputs (TensorDict | None): Additional inputs for the model.

        Returns:
            DenoiseFn: Function (noisy_sample, sigma, step_idx) -> denoised_sample with
                - noisy_sample (torch.Tensor): The noisy sample in EDM space. (batch, [time], *features)
                - sigma (torch.Tensor): The noise level of the sampler step. (1, 1, 1) or (1, time, 1)
                - step_idx (int): The index of the sampler step, 0 for the noisiest step.
                - denoised_sample (torch.Tensor): The conditioned denoised sample. (batch, [time], *features)

        """

        def denoise(noisy_sample: torch.Tensor, sigma: torch.Tensor, step_idx: int) -> torch.Tensor:
            """Denoise the noisy sample, including conditioning and scaling."""
            # Condition the noisy sample with the conditions in edm space.
            sigma_data_sq = getattr(self.scaling, "sigma_data", 1.0) ** 2
            marginal_std = (sigma**2 + sigma_data_sq) ** 0.5
            noisy_sample = apply_conditions(
                sample=noisy_sample,
                conditions=conditions,
                sample_marginal_std=marginal_std,
            )
            c_skip, c_out, c_in, c_noise = self.scaling(sigma)

            network_input = c_in * noisy_sample
            diffusion_step = self.diffusion_steps - 1 - step_idx  # counts down from T-1 (noisiest) to 0 (cleanest)

            # Predict the denoised sample (depending on the Scaling, the net predicts x0, the noise, or a mix).
            out, score_corrections = self.diffusion_guidance(
                network_input,
                c_noise,
                extra_inputs,
                diffusion_step=diffusion_step,
            )
            denoised = c_skip * noisy_sample + c_out * out

            # Classifier guidance: the guided denoiser is D + sigma^2 * grad_x log p(y | x). The correction is w.r.t.
            # the network input c_in * x, so grad_x = c_in * grad of the network input.
            if score_corrections is not None:
                denoised = denoised + sigma**2 * c_in * total_correction(score_corrections)

            # Apply conditioning to the denoised sample.
            return apply_conditions(denoised, conditions)

        return denoise

    def loss(
        self,
        sample: torch.Tensor,
        conditions: ConditionType | None,
        extra_inputs: TensorDict | None,
        batch: TensorDict,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the loss for the diffusion model.

        Args:
            sample (torch.Tensor): The input sample tensor. (batch, [time], *features)
            conditions (ConditionType | None): A dictionary of conditions for the model.
            extra_inputs (TensorDict | None): Additional inputs for the model.
            batch (TensorDict): Batch data as a TensorDict.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - loss: Loss value. ()
                - info: TensorDict containing additional information.

        """
        infos = TensorDict.from_dict({"losses": TensorDict({}), "losses_info": TensorDict({})})

        sigma = self.noise_distribution.sample(
            shape=(len(sample), *[1] * (sample.ndim - 1)), device=sample.device, dtype=sample.dtype
        )

        # Initialize loss.
        loss = 0.0

        # Noise is first drawn from a normal distribution with mean 0 and std 1, then scaled by sigma (the desired std).
        noise = torch.randn_like(sample)
        noise = noise * sigma

        # Forward process of diffusion probabilistic model. See https://arxiv.org/pdf/2206.00927.pdf and https://arxiv.org/pdf/2206.00364.pdf
        noisy_sample = sample + noise

        # Get scaling factors.
        c_skip, c_out, c_in, c_noise = self.scaling(sigma)

        # Condition the noisy and the clean sample.
        clean_sample = sample
        if self.conditioned_loss:
            sigma_data_sq = getattr(self.scaling, "sigma_data", 1.0) ** 2
            noisy_sample = apply_conditions(
                sample=noisy_sample,
                conditions=conditions,
                sample_marginal_std=(sigma**2 + sigma_data_sq) ** 0.5,
            )
            clean_sample = apply_conditions(sample=sample, conditions=conditions)

        # Scale the noisy sample.
        network_input = c_in * noisy_sample

        # The clean sample is the network input at sigma 0; its noise conditioning is that of sigma_min, the smallest
        # sigma of sampling.
        _, _, c_in_clean, _ = self.scaling(torch.zeros_like(sigma))
        clean_input = c_in_clean * clean_sample
        _, _, _, clean_c_noise = self.scaling(torch.full_like(sigma, self.noise_scheduler.sigma_min))

        # Predict the denoised sample (depending on the Scaling, the network predicts x0, the noise, or a mix).
        network_output, sample_weights = self.diffusion_guidance.compute_model_output_and_sample_weights_for_loss(
            network_input, c_noise, clean_input, clean_c_noise, extra_inputs, batch
        )
        denoised_sample = c_skip * noisy_sample + c_out * network_output

        # Apply conditioning to the denoised sample.
        if self.mask_conditioned_loss:
            denoised_sample = apply_conditions(denoised_sample, conditions)

        # Karras et al. scale samples by 1/c_out**2.
        c_out_sq = c_out**2
        if sample_weights is not None:
            sample_weights = sample_weights / c_out_sq
        else:
            sample_weights = torch.ones_like(denoised_sample) / c_out_sq

        # Compute the denoising error.
        diffusion_loss, diffusion_info = self.loss_fn(denoised_sample, sample, sample_weights=sample_weights)
        loss += diffusion_loss
        infos["losses"]["diffusion"] = diffusion_loss.detach()
        infos["losses_info"]["diffusion"] = diffusion_info

        # Compute the guide losses. Guides that are not noise-conditional get the clean network input.
        guide_loss, infos = self.guide_loss(
            noisy_sample=network_input,
            sample=clean_input,
            c_noise=c_noise,
            extra_inputs=extra_inputs,
            batch=batch,
            infos=infos,
        )
        loss = loss + guide_loss

        # Return the loss and the infos.
        return loss, infos
