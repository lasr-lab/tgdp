"""Temperature-Guided Diffusion Model."""

from __future__ import annotations

import numpy as np
import torch
from omegaconf.dictconfig import DictConfig
from tensordict import TensorDict

from tgdp.networks.diffusion.base_diffusion_net import BaseDiffusionNet

from ...utils.extra_inputs import concat_extra_inputs, repeat_extra_inputs
from ..guides.base_guide import BaseGuide
from ..guides.monte_carlo_return import MonteCarloReturnGuide
from .base_diffusion_guidance import BaseDiffusionGuidance, log_auxiliary_guides, resolve_guide_key


class TemperatureGuidedDiffusionGuidance(BaseDiffusionGuidance):
    """Temperature-Guided Diffusion Model."""

    def __init__(
        self,
        network: BaseDiffusionNet,
        guides: DictConfig | torch.nn.ModuleDict,
        guide_scale: float = 20.0,
        guide_key: str | None = None,
        max_temperature: float = 3.0,
        # Sampling params.
        target_temperature: float = 3.0,
        temperature_base: float = 0.0,
        high_base_target: bool = True,
        guide_scale_alpha: float = 4.0,
        # Training params.
        discrete_temperature_distribution: bool = False,
        one_temperature_per_sample: bool = False,
        unbiased_loss_probability: float = 0.25,
        unbiased_loss_assignment: str = "sample",
        n_subbatches: int = 1,
        batch_normalize_values: bool = False,
        batch_normalize_weights: bool = True,
        temperature_tilt: str = "weighting",
    ) -> None:
        """Initialize the Temperature-Guided Diffusion Model.

        Args:
            network (BaseDiffusionNet): Diffusion network.
            guides (DictConfig | torch.nn.ModuleDict): Dictionary containing the guides.
            guide_scale (float): The maximum scale of the guidance step along the difference of the high-temperature
                and the unconditional outputs, which is added to the base output (see high_base_target) after the
                attenuation by guide_scale_alpha. 0 gives the base output.
            guide_key (str | None): Guide whose values drive training-time temperature reweighting. Defaults to the
                sole guide when only one is registered; must be set explicitly when multiple guides are registered.
            max_temperature (float): Maximum distance of the training temperatures from temperature_base.
            target_temperature (float): Target temperature for sampling.
            temperature_base (float): Base temperature of the diffusion model. The training temperatures are centered
                on it, so sampling evaluates the target and its mirror 2 * temperature_base - target_temperature
                within the trained range if they lie within max_temperature of it.
            high_base_target (bool): Whether the guided output starts from the target temperature output (True) or
                the unconditional base temperature output (False).
            guide_scale_alpha (float): Exponent alpha of the guidance attenuation clip(c, 0, 1)^alpha, where c is the
                cosine similarity between the guidance directions of the high and low temperature targets.
            discrete_temperature_distribution (bool): Whether to use a discrete temperature distribution during
                training. If True, the temperature takes on the discrete values [t_0 - t_max, t_0, t_0 + t_max].
            one_temperature_per_sample (bool): If True, each sample in the batch is assigned its own temperature during
                training; if False, each subbatch is assigned one temperature, shared by its samples. If True,
                batch_normalize_weights must be False, and unbiased_loss_assignment is ignored.
            unbiased_loss_probability (float): Probability of a sample (or subbatch) to be trained at the base
                temperature, i.e. with the weights exp(T_base V - T_base^2/2), which are 1 for a base temperature of 0.
            unbiased_loss_assignment (str): How samples are assigned to the unbiased loss, i.e. to the base
                temperature. "sample": every subbatch contains a random number (binomial with
                unbiased_loss_probability) of unbiased samples. "subbatch": every subbatch is unbiased with
                probability unbiased_loss_probability.
            n_subbatches (int): Number of subbatches to use for temperature sampling and normalization.
            batch_normalize_values (bool): Batch normalize the guide values during training to zero mean unit variance.
            batch_normalize_weights (bool): Whether to batch normalize the sample weights during training.
            temperature_tilt (str): How the training data is tilted by exp(T V - T^2/2). "weighting" weights uniformly
                drawn samples, "sampling" trains with unit weights on samples that the data loader draws with
                probability proportional to exp(T V) and stores with their temperature under "temperature".

        """
        assert 0 <= unbiased_loss_probability <= 1, "Unbiased Loss probability must be in [0,1]."
        assert not one_temperature_per_sample or not batch_normalize_weights, (
            "Batch normalization of weights is not supported when using one temperature per sample."
        )
        assert unbiased_loss_assignment in ("sample", "subbatch"), (
            "unbiased_loss_assignment must be 'sample' or 'subbatch'."
        )
        assert temperature_tilt in ("weighting", "sampling"), "temperature_tilt must be 'weighting' or 'sampling'."
        assert temperature_tilt == "weighting" or (
            n_subbatches == 1 and not one_temperature_per_sample and not batch_normalize_values
        ), "Sampling by temperature needs one temperature per batch and unnormalized values."
        super().__init__()

        # Diffusion Network and Guides.
        self.network = network
        if guides is None:
            guides = {}
        self.guides = guides if isinstance(guides, torch.nn.ModuleDict) else torch.nn.ModuleDict(guides)

        self.guide_key = resolve_guide_key(self.guides, guide_key, context="TemperatureGuidedDiffusionGuidance")
        log_auxiliary_guides(self.guides, self.guide_key, context="TemperatureGuidedDiffusionGuidance")
        guide = self.guides[self.guide_key]
        assert temperature_tilt == "weighting" or (
            isinstance(guide, MonteCarloReturnGuide) and not guide.noise_conditional
        ), "Sampling by temperature needs the Monte Carlo returns of the dataset as values."

        # Sampling parameters.
        self.guide_scale = guide_scale
        self.high_base_target = high_base_target
        self.max_temperature = max_temperature
        self.target_temperature = target_temperature
        self.temperature_base = temperature_base
        self.guide_scale_alpha = guide_scale_alpha

        # Training parameters.
        self.discrete_temperature_distribution = discrete_temperature_distribution
        self.one_temperature_per_sample = one_temperature_per_sample
        self.unbiased_loss_probability = unbiased_loss_probability
        self.unbiased_loss_assignment = unbiased_loss_assignment
        self.n_subbatches = n_subbatches
        self.batch_normalize_values = batch_normalize_values
        self.batch_normalize_weights = batch_normalize_weights
        self.temperature_tilt = temperature_tilt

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
        # Compute the denoised sample.
        diffusion_targets = self._compute_diffusion_targets(noisy_sample, c_noise, extra_inputs)

        # Apply the weighting of diffusion targets.
        if self.target_temperature != self.temperature_base and self.guide_scale > 0:
            cosine_similarity = torch.cosine_similarity(
                (diffusion_targets["high-conditional"] - diffusion_targets["unconditional"]).view(
                    noisy_sample.shape[0], -1
                ),
                (diffusion_targets["unconditional"] - diffusion_targets["low-conditional"]).view(
                    noisy_sample.shape[0], -1
                ),
                dim=1,
            )
            adaptive_guide_scale = (
                self.guide_scale * cosine_similarity.clip(min=0, max=1) ** self.guide_scale_alpha
            ).view([noisy_sample.shape[0]] + [1] * (noisy_sample.dim() - 1))
            base = (
                diffusion_targets["high-conditional"] if self.high_base_target else diffusion_targets["unconditional"]
            )
            grad = diffusion_targets["high-conditional"] - diffusion_targets["unconditional"]
            model_output = base + adaptive_guide_scale * grad
        else:
            model_output = (
                diffusion_targets["high-conditional"] if self.high_base_target else diffusion_targets["unconditional"]
            )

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
            TensorDict: Diffusion targets (unconditional, high-conditional, low-conditional). (batch, [time], *features)

        """
        # Initialize extra inputs if None.
        if extra_inputs is None:
            extra_inputs = TensorDict.from_dict({"global_condition": {}})

        # Repeat tensors for 3-way classifier-free guidance (uncond, high, low).
        repeat_shape = (3,) + (1,) * (noisy_sample.dim() - 1)
        noisy_sample_batch = noisy_sample.repeat(repeat_shape)
        if c_noise.shape[0] == 1:
            c_noise_batch = c_noise
        else:
            c_noise_batch = c_noise.repeat(repeat_shape)
        extra_inputs_batch = repeat_extra_inputs(extra_inputs, n=3)

        # Compile the unconditional (base temperature) and conditional (target temperature and its mirror around the
        # base temperature) extra inputs.
        ones = torch.ones((noisy_sample.shape[0], 1), device=noisy_sample.device, dtype=noisy_sample.dtype)
        extra_inputs_batch["global_condition"]["temperature"] = torch.concat(
            [
                self.temperature_base / self.max_temperature * ones,
                self.target_temperature / self.max_temperature * ones,
                (2 * self.temperature_base - self.target_temperature) / self.max_temperature * ones,
            ]
        )

        # Compute the denoising targets.
        denoised_sample_batch = self.network(noisy_sample_batch, c_noise_batch, concat_extra_inputs(extra_inputs_batch))

        # Return the diffusion targets.
        diffusion_targets = TensorDict(
            {
                "unconditional": denoised_sample_batch[: noisy_sample.shape[0]],
                "high-conditional": denoised_sample_batch[noisy_sample.shape[0] : 2 * noisy_sample.shape[0]],
                "low-conditional": denoised_sample_batch[2 * noisy_sample.shape[0] :],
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

        This method draws the training temperatures and computes the network output at these temperatures and the
        sample weights exp(T V - T^2/2). With temperature_tilt "sampling", the temperatures come from the batch and the
        weights are 1.

        Args:
            noisy_sample (torch.Tensor): The noisy input sample tensor. (batch, [time], *features)
            c_noise (torch.Tensor): The noise conditioning for the network. (1/b, 1, 1).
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
        # Prepare extra inputs for the conditional diffusion.
        if extra_inputs is None:
            extra_inputs = TensorDict.from_dict({"global_condition": {}})
        extra_inputs_conditional = extra_inputs.copy()

        # Samples drawn by temperature are trained at their temperature with unit weights.
        if self.temperature_tilt == "sampling":
            temperature = batch["temperature"].to(noisy_sample.device, noisy_sample.dtype).view(-1, 1)
            extra_inputs_conditional["global_condition"]["temperature"] = temperature / self.max_temperature
            model_output = self.network(noisy_sample, c_noise, concat_extra_inputs(extra_inputs_conditional))
            return model_output, torch.ones_like(temperature).view([-1] + [1] * (noisy_sample.dim() - 1))

        # Compute the value signal for training-time temperature reweighting.
        with torch.no_grad():
            guide = self.guides[self.guide_key]
            assert isinstance(guide, BaseGuide), "All guides must be instances of BaseGuide."
            values = guide.training_value(clean_sample, clean_c_noise, extra_inputs, batch)

        # Normalize the values.
        if self.batch_normalize_values:
            values = (values - values.mean(dim=0, keepdim=True)) / (values.std(dim=0, keepdim=True) + 1e-6)

        # Sample the temperatures, centered on the base temperature.
        if self.one_temperature_per_sample:
            if self.discrete_temperature_distribution:
                temperature = torch.from_numpy(
                    np.random.choice(
                        [
                            self.temperature_base + self.max_temperature,
                            self.temperature_base,
                            self.temperature_base - self.max_temperature,
                        ],
                        size=(noisy_sample.shape[0], 1),
                    ),
                ).to(noisy_sample.device, noisy_sample.dtype)
            else:
                temperature = self.temperature_base + self.max_temperature * (
                    2 * torch.rand((noisy_sample.shape[0], 1), device=noisy_sample.device, dtype=noisy_sample.dtype) - 1
                )

            # Randomly set temperatures to the base temperature.
            dropout = torch.rand_like(temperature) < self.unbiased_loss_probability
            temperature = temperature * (~dropout) + self.temperature_base * dropout

            # Set the temperature for the biased loss part.
            extra_inputs_conditional["global_condition"]["temperature"] = temperature / self.max_temperature

            # Compute sample weights for the biased loss part. Match subbatch formula: exp(tau*V - tau^2/2).
            sample_weights = torch.exp(values * temperature - temperature**2 / 2.0).view(
                [noisy_sample.shape[0]] + [1] * (noisy_sample.dim() - 1)
            )  # (batch, 1, 1)

        else:
            # Sample the number of zero temperature samples from a binomial distribution.
            if self.unbiased_loss_assignment == "sample":
                n_zero_temperature_samples = np.random.binomial(
                    n=noisy_sample.shape[0] // self.n_subbatches, p=self.unbiased_loss_probability
                )
            else:
                n_zero_temperature_samples = 0

            # Sample the temperature for the biased loss part.
            if self.discrete_temperature_distribution:
                temperature = torch.from_numpy(
                    np.random.choice(
                        [
                            self.temperature_base + self.max_temperature,
                            self.temperature_base,
                            self.temperature_base - self.max_temperature,
                        ],
                        size=(self.n_subbatches, 1),
                    ),
                ).to(noisy_sample.device, noisy_sample.dtype)
            else:
                temperature = self.temperature_base + self.max_temperature * (
                    2 * torch.rand((self.n_subbatches, 1), device=noisy_sample.device, dtype=noisy_sample.dtype) - 1
                )

            # Randomly set some subbatch temperatures to the base temperature with prob unbiased_loss_prob.
            if self.unbiased_loss_assignment == "subbatch":
                temperature = (temperature - self.temperature_base) * (
                    torch.rand((self.n_subbatches, 1), device=noisy_sample.device) > self.unbiased_loss_probability
                ) + self.temperature_base

            # Upsample to the batch size and set the base temperature of the unbiased samples.
            assert noisy_sample.shape[0] % self.n_subbatches == 0, "The batch size must be divisible by n_subbatches."
            temperature = torch.repeat_interleave(temperature, noisy_sample.shape[0] // self.n_subbatches, dim=0)
            if n_zero_temperature_samples > 0:
                temperature = temperature.view(self.n_subbatches, -1)
                temperature[:, :n_zero_temperature_samples] = self.temperature_base
                temperature = temperature.view(-1, 1)

            # Set the temperature for the biased loss part.
            extra_inputs_conditional["global_condition"]["temperature"] = temperature / self.max_temperature

            # Compute sample weights exp(tau*V - tau^2/2).
            sample_weights = torch.exp(values * temperature - temperature**2 / 2.0).view(
                self.n_subbatches, -1
            )  # (subbatch, -1)

            # Batch normalize the weights per subbatch.
            if self.batch_normalize_weights:
                sample_weights[:, n_zero_temperature_samples:] /= sample_weights[:, n_zero_temperature_samples:].mean(
                    dim=1, keepdim=True
                )

            # Reshape to (batch, 1, 1).
            sample_weights = sample_weights.view(
                [noisy_sample.shape[0]] + [1] * (noisy_sample.dim() - 1)
            )  # (batch, 1, 1)

        # Predict the network output in the parameterization of the diffusion process.
        model_output = self.network(noisy_sample, c_noise, concat_extra_inputs(extra_inputs_conditional))

        return model_output, sample_weights
