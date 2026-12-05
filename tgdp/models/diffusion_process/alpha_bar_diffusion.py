"""Alpha-bar diffusion processes: DDPM and DDIM.

Both DDPM and DDIM share the same forward process and training loss. DDPM uses stochastic
reverse steps; DDIM uses deterministic steps. Use DDPM when you want stochastic sampling
(e.g. for diversity); use DDIM for deterministic or faster sampling.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence

import torch
from tensordict import TensorDict

from tgdp.inpainting_conditioning import ConditionType, apply_conditions, get_condition_mask
from tgdp.models.diffusion_guidance.base_diffusion_guidance import BaseDiffusionGuidance, total_correction
from tgdp.models.diffusion_process.alpha_bar_components import (
    Schedule,
    alpha_bar_sigma_at_continuous_t,
    get_diffusion_schedule,
    get_t_range,
)
from tgdp.models.losses import DiffusionL2, DiffusionLoss
from tgdp.utils.tensor_utils import ensure_noise_tensor

from .base_diffusion_process import BaseDiffusionProcess
from .utils import init_step_infos, record_step

_EPS = 1e-8


class BaseAlphaBarDiffusionProcess(BaseDiffusionProcess):
    """Base class for DDPM and DDIM. Shared forward process, loss, and sampling loop."""

    def __init__(
        self,
        # core model
        diffusion_guidance: BaseDiffusionGuidance,
        diffusion_steps: int,
        predictor_type: str = "epsilon",
        conditioning_input_type: str = "t_discrete",
        # schedule
        alpha_bar_schedule: str = "cosine",
        schedule_config: dict | None = None,
        # training
        noise_sampling: str = "discrete",
        conditioned_loss: bool = True,
        mask_conditioned_loss: bool = True,
        loss_fn: DiffusionLoss = DiffusionL2(),
        # inference
        temperature: float = 1.0,
        x0_clip: Sequence[float] | None = None,
    ) -> None:
        """Initialize alpha-bar diffusion process.

        Args:
            diffusion_guidance (BaseDiffusionGuidance): Model that predicts epsilon or x0 given (noisy_sample,
                c_noise).
            diffusion_steps (int): Number of diffusion steps T.
            predictor_type (str): "epsilon" (network predicts noise) or "absolute" (network predicts x0).
            conditioning_input_type (str): "t_discrete" (step index in {0,...,T-1}) or "t_continuous" (time in
                [0,1]).
            alpha_bar_schedule (str): "dv_linear", "cosine" or "iddpm_cosine". See
                ``get_diffusion_schedule``.
            schedule_config (dict | None): Overrides for the schedule. None uses literature defaults.
            noise_sampling (str): "discrete" (sample step index) or "continuous" (sample t in [0,1]).
                t_discrete requires noise_sampling="discrete".
            conditioned_loss (bool): Apply inpainting conditions during loss computation.
            mask_conditioned_loss (bool): Exclude the conditioned dimensions from the loss.
            loss_fn (DiffusionLoss): Loss on prediction (default MSE).
            temperature (float): Scale of the initial noise of sampling, as in Ajay et al. and CleanDiffuser. Below 1
                gives less diverse samples.
            x0_clip (Sequence[float] | None): (min, max) of the predicted clean sample during sampling, as the x_min and
                x_max of CleanDiffuser; the noise prediction is recomputed from the clipped clean sample. None for no
                clipping.

        Raises:
            ValueError: If predictor_type, noise_sampling or conditioning_input_type is unknown, continuous noise
                sampling is combined with t_discrete conditioning or the iddpm_cosine schedule, or x0_clip is not
                (min, max).

        """
        super().__init__(diffusion_guidance=diffusion_guidance, diffusion_steps=diffusion_steps)
        if noise_sampling not in ("discrete", "continuous"):
            raise ValueError(f"Unknown noise_sampling {noise_sampling!r}; expected 'discrete' or 'continuous'.")
        if conditioning_input_type not in ("t_discrete", "t_continuous"):
            raise ValueError(
                f"Unknown conditioning_input_type {conditioning_input_type!r}; expected 't_discrete' or 't_continuous'."
            )
        if noise_sampling == "continuous" and alpha_bar_schedule == "iddpm_cosine":
            raise ValueError("iddpm_cosine is a discrete schedule; use cosine with noise_sampling='continuous'.")
        if noise_sampling == "continuous" and conditioning_input_type == "t_discrete":
            raise ValueError(
                "conditioning_input_type='t_discrete' requires noise_sampling='discrete'. "
                "Use 't_continuous' with noise_sampling='continuous'."
            )
        self.temperature = temperature
        if x0_clip is not None and (len(x0_clip) != 2 or x0_clip[0] > x0_clip[1]):
            raise ValueError(f"x0_clip must be (min, max) with min <= max, got {x0_clip}.")
        self.x0_clip = None if x0_clip is None else (float(x0_clip[0]), float(x0_clip[1]))
        self.alpha_bar_schedule = alpha_bar_schedule
        self.schedule_config = schedule_config or {}
        if predictor_type not in ("epsilon", "absolute"):
            raise ValueError(f"Unknown predictor_type {predictor_type!r}; expected 'epsilon' or 'absolute'.")
        self.predictor_type = predictor_type
        self.conditioning_input_type = conditioning_input_type
        self.conditioned_loss = conditioned_loss
        self.mask_conditioned_loss = mask_conditioned_loss
        self.loss_fn = loss_fn
        self.noise_sampling = noise_sampling

    def _get_c_noise(
        self,
        ref: torch.Tensor,
        *,
        t_idx: int | torch.Tensor | None = None,
        t_continuous: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute network noise conditioning.

        The caller must supply the value that matches the conditioning_input_type (t_idx or t_continuous).

        Args:
            ref (torch.Tensor): Tensor whose device and dtype the noise conditioning takes. (batch, [time], *features)
            t_idx (int | torch.Tensor | None): Discrete step index. () or (batch,)
            t_continuous (torch.Tensor | None): Continuous time. (batch,) or (1/b, 1/t, 1/k)

        Returns:
            torch.Tensor: Noise conditioning for the network. (1/b, 1/t, 1/k)

        """
        if self.conditioning_input_type == "t_discrete":
            val = torch.as_tensor(t_idx, device=ref.device, dtype=ref.dtype)
        else:
            val = torch.as_tensor(t_continuous, device=ref.device, dtype=ref.dtype)
        return ensure_noise_tensor(val, ref)

    def _network_output_to_pred(
        self,
        noisy_sample: torch.Tensor,
        network_output: torch.Tensor,
        sigma_t: torch.Tensor,
        alpha_bar_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert network output to (x0_pred, epsilon_pred) based on predictor_type.

        Args:
            noisy_sample (torch.Tensor): Noisy sample x_t. (batch, [time], *features)
            network_output (torch.Tensor): Network prediction of epsilon or x0. (batch, [time], *features)
            sigma_t (torch.Tensor): Noise level sigma_t. (1/b, 1/t, 1/k)
            alpha_bar_t (torch.Tensor): Cumulative product alpha_bar_t. (1/b, 1/t, 1/k)

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - x0_pred: Predicted clean sample. (batch, [time], *features)
                - epsilon_pred: Predicted noise. (batch, [time], *features)

        """
        sigma_b = sigma_t
        sqrt_alpha = alpha_bar_t.sqrt()
        if self.predictor_type == "epsilon":
            epsilon_pred = network_output
            x0_pred = (noisy_sample - sigma_b * epsilon_pred) / (sqrt_alpha + _EPS)
        else:
            x0_pred = network_output
            epsilon_pred = (noisy_sample - sqrt_alpha * x0_pred) / (sigma_b + _EPS)
        return x0_pred, epsilon_pred

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def compute_guide_values(
        self,
        noisy_sample: torch.Tensor,
        sigma: torch.Tensor,
        extra_inputs: TensorDict | None,
        key: str,
    ) -> torch.Tensor:
        """Compute guide values at the given noise level.

        Args:
            noisy_sample (torch.Tensor): Noisy input sample. (batch, [time], *features)
            sigma (torch.Tensor): Noise level. () or (1/b, 1/t, 1/k)
            extra_inputs (TensorDict | None): Extra inputs for the guidance model.
            key (str): The guide whose values to compute.

        Returns:
            torch.Tensor: The guide values. (batch, 1)

        """
        schedule = self._get_schedule(noisy_sample.device, noisy_sample.dtype)
        c_noise = self._closest_step_c_noise(ensure_noise_tensor(sigma, noisy_sample), noisy_sample, schedule)
        return self.diffusion_guidance.predict_values(noisy_sample, c_noise, extra_inputs, key=key)

    def _closest_step_c_noise(self, sigma: torch.Tensor, ref: torch.Tensor, schedule: Schedule) -> torch.Tensor:
        """Compute the noise conditioning of the schedule step closest to each entry of sigma.

        Args:
            sigma (torch.Tensor): The noise level. (1/b, 1/t, 1/k)
            ref (torch.Tensor): Tensor whose device and dtype the noise conditioning takes. (batch, [time], *features)
            schedule (Schedule): The diffusion schedule.

        Returns:
            torch.Tensor: Noise conditioning for the network. (1/b, 1/t, 1/k)

        """
        idx = (schedule.sigma.reshape(-1, 1) - sigma.reshape(1, -1)).abs().argmin(dim=0).reshape(sigma.shape)
        return self._get_c_noise(ref, t_idx=idx, t_continuous=schedule.t_continuous.reshape(-1)[idx])

    def _get_schedule(self, device: torch.device, dtype: torch.dtype) -> Schedule:
        """Get diffusion schedule for the current diffusion_steps.

        Supports unpacking to (alpha_bar, alpha, beta, sigma, t_continuous).

        Args:
            device (torch.device): Device for the schedule tensors.
            dtype (torch.dtype): Dtype for the schedule tensors.

        Returns:
            Schedule: The diffusion schedule, every field of shape (T, 1, 1, 1).

        """
        return get_diffusion_schedule(
            self.diffusion_steps,
            self.alpha_bar_schedule,
            self.schedule_config,
            device,
            dtype,
        )

    @abstractmethod
    def _reverse_step(
        self,
        noisy_sample: torch.Tensor,
        x0_pred: torch.Tensor,
        epsilon_pred: torch.Tensor,
        schedule: Schedule,
        t_idx: int,
    ) -> torch.Tensor:
        """Return next noisy_sample (at t_idx-1). Subclasses implement DDPM vs DDIM update.

        Args:
            noisy_sample (torch.Tensor): Noisy sample at t_idx. (batch, [time], *features)
            x0_pred (torch.Tensor): Predicted clean sample. (batch, [time], *features)
            epsilon_pred (torch.Tensor): Predicted noise. (batch, [time], *features)
            schedule (Schedule): The diffusion schedule.
            t_idx (int): Current step index.

        Returns:
            torch.Tensor: Next noisy sample at t_idx-1. (batch, [time], *features)

        """
        raise NotImplementedError

    @torch.no_grad()
    def sample(
        self,
        sample_shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
        conditions: ConditionType | None,
        extra_inputs: TensorDict | None,
        return_steps: bool = False,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Sample via reverse diffusion. Uses _reverse_step for DDPM (stochastic) or DDIM (deterministic).

        Args:
            sample_shape (tuple[int, ...]): Shape of the sample to generate. (batch, [time], *features)
            device (torch.device): Device for tensors.
            dtype (torch.dtype): Dtype for tensors.
            conditions (ConditionType | None): Inpainting conditions.
            extra_inputs (TensorDict | None): Extra inputs for the guidance model.
            return_steps (bool): If True, return the sample before every step and the final sample under "steps".

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - denoised_sample: The denoised sample. (batch, [time], *features)
                - step_infos: Empty unless return_steps is set. Then it holds "steps", the initial sample and the
                  sample after every step (steps + 1, batch, [time], *features).

        """
        # T steps indexed 0..T-1 matching the training distribution (randint(0, T)).
        T = self.diffusion_steps
        schedule = get_diffusion_schedule(T, self.alpha_bar_schedule, self.schedule_config, device, dtype)

        # Initialize the noisy sample and apply the initial conditions.
        noisy_sample = self.temperature * torch.randn(sample_shape, device=device, dtype=dtype)
        noisy_sample = apply_conditions(sample=noisy_sample, conditions=conditions)

        # Initialize the step info.
        infos = init_step_infos(noisy_sample, T + 1, return_steps)

        # Denoising loop: step from noisiest (t=T-1) down to t=0.
        for i in range(T - 1, -1, -1):
            c_noise = self._get_c_noise(noisy_sample, t_idx=i, t_continuous=schedule.t_continuous[i])

            # Compute the network output.
            network_output, score_corrections = self.diffusion_guidance(
                noisy_sample,
                c_noise,
                extra_inputs,
                diffusion_step=i,
            )
            x0_pred, epsilon_pred = self._network_output_to_pred(
                noisy_sample, network_output, schedule.sigma[i], schedule.alpha_bar[i]
            )

            # Classifier guidance (Dhariwal and Nichol): the guided noise prediction is epsilon - sigma * correction.
            if score_corrections is not None:
                epsilon_pred = epsilon_pred - schedule.sigma[i] * total_correction(score_corrections)
                x0_pred = (noisy_sample - schedule.sigma[i] * epsilon_pred) / (schedule.alpha_bar[i].sqrt() + _EPS)

            # Keep the predicted clean sample within x0_clip, with the noise prediction that matches it.
            if self.x0_clip is not None:
                x0_pred = x0_pred.clamp(*self.x0_clip)
                epsilon_pred = (noisy_sample - schedule.alpha_bar[i].sqrt() * x0_pred) / (schedule.sigma[i] + _EPS)

            # Apply the reverse step (DDPM/DDIM update) and re-apply conditions.
            # At the final step (i=0), return x0_pred directly to avoid adding posterior noise.
            if i > 0:
                noisy_sample = self._reverse_step(noisy_sample, x0_pred, epsilon_pred, schedule, i)
                noisy_sample = apply_conditions(sample=noisy_sample, conditions=conditions)
            else:
                noisy_sample = apply_conditions(sample=x0_pred, conditions=conditions)

            # Record the step.
            if return_steps:
                record_step(infos, T - 1 - i, noisy_sample)

        return noisy_sample, infos.detach()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _sample_discrete_timesteps(
        self,
        sample: torch.Tensor,
        schedule: Schedule,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample discrete step indices.

        Returns (alpha_bar_t, sigma_t, t_idx, t_continuous); alpha_bar_t, sigma_t and t_continuous have the shape
        (batch, 1, ..., 1) with the rank of ``sample``, t_idx has the shape (batch,).

        Args:
            sample (torch.Tensor): Clean sample. (batch, [time], *features)
            schedule (Schedule): The diffusion schedule.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                - alpha_bar_t: Cumulative product alpha_bar_t. (batch, 1, ..., 1)
                - sigma_t: Noise level sigma_t. (batch, 1, ..., 1)
                - t_idx: Step indices. (batch,)
                - t_continuous: Continuous time of the step indices. (batch, 1, ..., 1)

        """
        B = sample.shape[0]
        view = (B,) + (1,) * (sample.ndim - 1)
        t = torch.randint(0, self.diffusion_steps, (B,), device=sample.device, dtype=torch.long)
        return (
            schedule.alpha_bar[t].view(view),
            schedule.sigma[t].view(view),
            t,
            schedule.t_continuous[t].view(view),
        )

    def _sample_continuous_timesteps(
        self,
        sample: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample continuous t in [t_min, t_max]. Returns (alpha_bar_t, sigma_t, t_continuous).

        Args:
            sample (torch.Tensor): Clean sample. (batch, [time], *features)

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - alpha_bar_t: Cumulative product alpha_bar_t. (batch, 1, ..., 1)
                - sigma_t: Noise level sigma_t. (batch, 1, ..., 1)
                - t_continuous: Continuous time. (batch,)

        """
        # view = (B, 1, 1, ...) for broadcasting alpha_bar_t and sigma_t over batch.
        B, view = sample.shape[0], (sample.shape[0],) + (1,) * (sample.ndim - 1)
        t_min, t_max = get_t_range(self.alpha_bar_schedule, self.schedule_config)
        t = torch.rand(B, device=sample.device, dtype=sample.dtype) * (t_max - t_min) + t_min
        alpha_bar_t, sigma_t = alpha_bar_sigma_at_continuous_t(t, self.alpha_bar_schedule, self.schedule_config)
        return alpha_bar_t.view(view), sigma_t.view(view), t

    def loss(
        self,
        sample: torch.Tensor,
        conditions: ConditionType | None,
        extra_inputs: TensorDict | None,
        batch: TensorDict,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute diffusion loss.

        Loss is computed in the network's native prediction space: epsilon for epsilon
        predictor, x0 for absolute predictor. This ensures correct loss weighting
        (e.g. uniform-in-epsilon for simplified DDPM). With mask_conditioned_loss,
        conditioned regions contribute zero loss via get_condition_mask folded into sample_weights.

        Args:
            sample (torch.Tensor): Clean sample. (batch, [time], *features)
            conditions (ConditionType | None): Inpainting conditions.
            extra_inputs (TensorDict | None): Extra inputs for the guidance model.
            batch (TensorDict): Batch data as a TensorDict.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - loss: Loss value. ()
                - infos: TensorDict with losses and losses_info.

        """
        infos = TensorDict.from_dict({"losses": TensorDict({}), "losses_info": TensorDict({})})
        schedule = self._get_schedule(sample.device, sample.dtype)

        # Sample the discrete or continuous timesteps and compute the noise conditioning.
        if self.noise_sampling == "discrete":
            alpha_bar_t, sigma_t, t, t_continuous = self._sample_discrete_timesteps(sample, schedule)
            c_noise = self._get_c_noise(sample, t_idx=t, t_continuous=t_continuous)
        else:
            alpha_bar_t, sigma_t, t = self._sample_continuous_timesteps(sample)
            c_noise = self._get_c_noise(sample, t_idx=None, t_continuous=t)

        # Forward process: x_t = sqrt(alpha_bar_t) * x_0 + sigma_t * epsilon.
        epsilon = torch.randn_like(sample)
        noisy_sample = alpha_bar_t.sqrt() * sample + sigma_t * epsilon
        clean_sample = sample
        if self.conditioned_loss:
            noisy_sample = apply_conditions(sample=noisy_sample, conditions=conditions)
            clean_sample = apply_conditions(sample=sample, conditions=conditions)

        # Compute the network output and guidance-model sample weights (e.g. reweight_samples by mc_return). The clean
        # sample gets the noise conditioning of the schedule step closest to sigma 0.
        clean_c_noise = self._closest_step_c_noise(torch.zeros_like(sigma_t), sample, schedule)
        network_output, guidance_sample_weights = (
            self.diffusion_guidance.compute_model_output_and_sample_weights_for_loss(
                noisy_sample, c_noise, clean_sample, clean_c_noise, extra_inputs, batch
            )
        )

        # Loss in network's native prediction space (epsilon or x0).
        loss_target = epsilon if self.predictor_type == "epsilon" else sample
        # Guidance-model importance weights (e.g. DV reweight_samples).
        sample_weights = guidance_sample_weights
        if self.mask_conditioned_loss:
            mask = get_condition_mask(sample, conditions)
            sample_weights = mask if sample_weights is None else sample_weights * mask

        # Compute the diffusion loss and append the loss info.
        diffusion_loss, diffusion_info = self.loss_fn(network_output, loss_target, sample_weights=sample_weights)
        infos["losses"]["diffusion"] = diffusion_loss.detach()
        infos["losses_info"]["diffusion"] = diffusion_info

        # Compute the guide losses (this also appends the guide loss info).
        guide_loss, infos = self.guide_loss(
            noisy_sample=noisy_sample,
            sample=clean_sample,
            c_noise=c_noise,
            extra_inputs=extra_inputs,
            batch=batch,
            infos=infos,
        )
        return diffusion_loss + guide_loss, infos


class DDPMDiffusionProcess(BaseAlphaBarDiffusionProcess):
    """DDPM with ancestral (stochastic) reverse sampling."""

    def _reverse_step(
        self,
        noisy_sample: torch.Tensor,
        x0_pred: torch.Tensor,
        epsilon_pred: torch.Tensor,
        schedule: Schedule,
        t_idx: int,
    ) -> torch.Tensor:
        """DDPM reverse: ancestral sampling x_{t-1} = mu_t + sigma_reverse * z.

        Returns:
            torch.Tensor: Next noisy sample at t_idx-1. (batch, [time], *features)

        """
        alpha_bar_t = schedule.alpha_bar[t_idx]
        alpha_bar_prev = schedule.alpha_bar[t_idx - 1]
        alpha_t = schedule.alpha[t_idx]
        beta_t = schedule.beta[t_idx]
        sigma_t = schedule.sigma[t_idx]

        # Posterior mean mu_t = (1/sqrt(alpha_t)) * (x_t - (beta_t/sigma_t) * epsilon_pred).
        coef1 = 1.0 / (alpha_t.sqrt() + _EPS)
        coef2 = beta_t / (sigma_t + _EPS)
        mu = coef1 * (noisy_sample - coef2 * epsilon_pred)
        # Posterior variance for ancestral sampling: beta_tilde = (1 - alpha_bar_{t-1})/(1 - alpha_bar_t) * beta_t.
        beta_tilde = (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t + _EPS) * beta_t
        sigma_reverse = beta_tilde.clamp(min=_EPS).sqrt()
        return mu + sigma_reverse * torch.randn_like(noisy_sample)


class DDIMDiffusionProcess(BaseAlphaBarDiffusionProcess):
    """DDIM with deterministic reverse sampling."""

    def _reverse_step(
        self,
        noisy_sample: torch.Tensor,
        x0_pred: torch.Tensor,
        epsilon_pred: torch.Tensor,
        schedule: Schedule,
        t_idx: int,
    ) -> torch.Tensor:
        """DDIM reverse: x_{t-1} = sqrt(alpha_bar_{t-1}) * x_0_pred + sigma_{t-1} * epsilon_pred.

        Returns:
            torch.Tensor: Next noisy sample at t_idx-1 (deterministic). (batch, [time], *features)

        """
        return schedule.alpha_bar[t_idx - 1].sqrt() * x0_pred + schedule.sigma[t_idx - 1] * epsilon_pred
