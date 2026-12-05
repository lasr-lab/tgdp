"""Planner that uses a diffusion model to generate plans of states and/or actions."""

from __future__ import annotations

import logging
from typing import cast

import torch
from tensordict import TensorDict

from tgdp.inpainting_conditioning import (
    ConditionType,
    generate_observation_condition,
)
from tgdp.models.diffusion_process.base_diffusion_process import BaseDiffusionProcess
from tgdp.models.planning.base_planner import BasePlanner

logger = logging.getLogger(__name__)


class DiffusionPlanner(BasePlanner):
    """Diffusion-based planner for generating plans of states and/or actions."""

    def __init__(
        self,
        diffusion_process: BaseDiffusionProcess,
        # Sample dimensions.
        horizon: int,
        action_dim: int,
        observation_dim: int,
        plan_actions: bool,
        plan_observations: bool,
        # Inpainting conditioning.
        observation_conditioning: bool = True,
        # Ensemble parameters.
        ensemble_num_samples: int = 1,
        ensemble_reduction: str | None = "max",
        ensemble_guide_key: str | None = None,
    ) -> None:
        """Initialize the DiffusionPlanner with a diffusion process model.

        The diffusion_process owns the schedule and sampling loop; the planner calls its sample(), loss() and
        compute_guide_values().

        Args:
            diffusion_process (BaseDiffusionProcess): The diffusion process to use. Owns the schedule and sampling.
            horizon (int): The horizon of the plan.
            action_dim (int): The dimension of the action.
            observation_dim (int): The dimension of the observation.
            plan_actions (bool): Whether to plan actions.
            plan_observations (bool): Whether to plan observations.
            observation_conditioning (bool): Whether to condition on the observation.
            ensemble_num_samples (int): The number of samples to generate for the ensemble.
            ensemble_reduction (str | None): The reduction method to use for the ensemble; only "max" is supported.
                Only used with more than one sample.
            ensemble_guide_key (str | None): Key of the guide whose predicted values rank the plans of the ensemble;
                None computes no values.

        Raises:
            ValueError: If the ensemble has more than one sample and an ensemble_reduction other than "max", or an
                ensemble_guide_key that is not a guide with a network.

        """
        assert plan_actions or plan_observations, "At least one of plan_actions or plan_observations must be True."
        assert plan_observations or not observation_conditioning, (
            "Observation condition inpainting is only valid when diffusing observations."
        )
        if ensemble_num_samples > 1 and ensemble_reduction != "max":
            raise ValueError(
                f"Unknown ensemble_reduction {ensemble_reduction!r} for {ensemble_num_samples} samples; expected 'max'."
            )
        if ensemble_num_samples > 1:
            guides = diffusion_process.diffusion_guidance.guides
            guide = (
                guides[ensemble_guide_key] if ensemble_guide_key is not None and ensemble_guide_key in guides else None
            )
            if guide is None or not guide.has_network():
                raise ValueError(
                    f"The '{ensemble_reduction}' ensemble reduction needs a guide with a network as "
                    f"ensemble_guide_key, got {ensemble_guide_key!r}; guides with a network: "
                    f"{[k for k, g in guides.items() if g.has_network()]}."
                )

        super().__init__(horizon, plan_observations, plan_actions)
        self.diffusion_process = diffusion_process
        self.horizon = horizon
        self.action_dim = action_dim
        self.observation_dim = observation_dim
        self.sample_dimensions = (action_dim if plan_actions else 0) + (observation_dim if plan_observations else 0)

        # Conditioning parameters.
        self.observation_conditioning = observation_conditioning

        # Ensemble parameters.
        self.ensemble_num_samples = ensemble_num_samples
        self.ensemble_reduction = ensemble_reduction
        self.ensemble_guide_key = ensemble_guide_key

    def plan(self, observation: torch.Tensor) -> torch.Tensor:
        """Compute a plan for the given observation.

        This method generates an ensemble of candidate plans based on the provided observation. It then selects the
        best plan from the ensemble according to a specified reduction method.

        Args:
            observation (torch.Tensor): The current observation. (batch_size, observation_dim)

        Returns:
            torch.Tensor: The plan for each observation. (batch_size, horizon, sample_dimensions)

        """
        # Diffuse an ensemble of plans.
        plan_ensemble, values, _ = self.compute_plan_ensemble(observation=observation)

        # Reduce the ensemble to a single plan.
        if self.ensemble_num_samples > 1:
            plan = self._reduce_plan_ensemble(plan_ensemble, values)
        else:
            plan = plan_ensemble

        return plan

    def compute_plan_ensemble(
        self,
        observation: torch.Tensor,
        num_samples: int | None = None,
        return_steps: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, TensorDict]:
        """Compute an ensemble of plans for the given observation.

        This method generates an ensemble of candidate plans based on the provided observation, using the diffusion
        model and sampler. The method can also return intermediate steps of the diffusion process if requested.

        Args:
            observation (torch.Tensor): The current observation. (batch_size, observation_dim)
            num_samples (int | None): The number of samples to generate. If None, the number of samples is the
                ensemble_num_samples. Defaults to None.
            return_steps (bool): If True, return the intermediate samples of the diffusion process. Defaults to
                False.

        Returns:
            plan (torch.Tensor): The plans of all observations and samples. (batch_size * num_samples, horizon,
                sample_dimensions)
            value (torch.Tensor | None): The values of the plans for ensemble_guide_key, None if it is not set.
                (batch_size * num_samples, 1)
            steps_info (TensorDict): Empty unless return_steps is set. Then it holds "steps", the sample before every
                diffusion step and the final sample. (diffusion_steps + 1, batch_size * num_samples, horizon,
                sample_dimensions)

        """
        # Set num_samples if none is provided, we use the ensemble parameter.
        if num_samples is None:
            num_samples = self.ensemble_num_samples

        # Prepare the observation conditions.
        conditions = {}
        if self.observation_conditioning:
            conditions = generate_observation_condition(
                0,
                observation,
                conditions,
            )

        # Prepare extra inputs.
        extra_inputs = TensorDict({})
        extra_inputs["global_condition"] = TensorDict({})
        extra_inputs = extra_inputs.to(observation.device)

        # Upsample the conditions and extra inputs for ensembling.
        if num_samples > 1:
            conditions, extra_inputs = self._prepare_ensemble_conditions_and_extra_inputs(
                conditions, extra_inputs, num_samples
            )

        ensemble, step_infos = self.diffusion_process.sample(
            sample_shape=(observation.shape[0] * num_samples, self.horizon, self.sample_dimensions),
            device=observation.device,
            dtype=observation.dtype,
            conditions=conditions,
            extra_inputs=extra_inputs,
            return_steps=return_steps,
        )

        if self.ensemble_guide_key is not None:
            sigma_final = torch.tensor(0.0, device=observation.device, dtype=observation.dtype)
            values = cast(
                torch.Tensor,
                self.diffusion_process.compute_guide_values(
                    ensemble, sigma_final, extra_inputs, self.ensemble_guide_key
                ),
            )
        else:
            values = None

        return ensemble, values, step_infos

    def _prepare_ensemble_conditions_and_extra_inputs(
        self,
        conditions: ConditionType,
        extra_inputs: TensorDict,
        num_samples: int,
    ) -> tuple[ConditionType, TensorDict]:
        """Prepare the conditions and extra inputs to diffuse an ensemble of plans as one batch.

        Args:
            conditions (ConditionType): The original conditions dictionary.
                {(t_start, t_end, start_idx, end_idx): condition[batch_size, time, condition_dim]}.
            extra_inputs (TensorDict): The original extra inputs to the model.
            num_samples (int): The number of samples to generate for the ensemble.

        Returns:
            tuple[ConditionType, TensorDict]: The augmented conditions dictionary and extra inputs.
                conditions: {(t_start, t_end, start_idx, end_idx): condition[num_samples*batch_size, time, cond_dim]}.
                extra_inputs: TensorDict{"global_condition": TensorDict}

        """
        # Upsample conditions to the desired number of samples.
        for key, value in conditions.items():
            conditions[key] = value.repeat_interleave(num_samples, dim=0)

        # Upsample extra inputs to the desired number of samples.
        for k1, v1 in extra_inputs.items():
            if isinstance(v1, TensorDict):
                td = TensorDict({})
                for k2, v2 in v1.items():
                    if isinstance(v2, torch.Tensor):
                        td[k2] = v2.repeat_interleave(num_samples, dim=0)
                extra_inputs[k1] = td
            else:
                raise ValueError(f"Unsupported type for extra input {k1}: {type(v1)}. Expected TensorDict.")

        return conditions, extra_inputs

    def _reduce_plan_ensemble(
        self,
        plans: torch.Tensor,
        values: torch.Tensor | None,
    ) -> torch.Tensor:
        """Select the plan with the highest value from each ensemble.

        The plans are of shape (batch_size * num_samples, time, features) and the values of shape
        (batch_size * num_samples, 1). The only reduction is 'max', which selects the plan with the highest value.

        Args:
            plans (torch.Tensor): The sample tensor. (batch_size * num_samples, time, features)
            values (torch.Tensor | None): The values to maximize. (batch_size * num_samples, 1)

        Returns:
            torch.Tensor: The best plan. (batch_size, time, features)

        """
        if self.ensemble_reduction != "max":
            raise ValueError(f"Unknown ensemble_reduction method: {self.ensemble_reduction}")
        if values is None:
            raise ValueError("The 'max' ensemble reduction needs values. Set ensemble_guide_key.")
        if values.shape != (plans.shape[0], 1):
            raise ValueError(f"The ensemble needs one value per plan, (n_plans, 1), got {tuple(values.shape)}.")
        best_indices = torch.argmax(values.view(-1, self.ensemble_num_samples), dim=1)
        best_indices = self.ensemble_num_samples * torch.arange(len(best_indices), device=plans.device) + best_indices

        # Select and return the best samples.
        return plans[best_indices]

    def loss(self, batch: TensorDict) -> tuple[torch.Tensor, TensorDict]:
        """Calculate the loss for the planner.

        Args:
            batch (TensorDict): Batch of data to calculate the loss on.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - loss: Loss value. ()
                - info: TensorDict containing additional information.

        """
        # Prepare the sample.
        observations = batch["observations"] if self.plan_observations else None
        actions = batch["actions"] if self.plan_actions else None
        sample = torch.cat([i for i in [actions, observations] if i is not None], dim=2)

        # Prepare the observation conditions.
        conditions = {}
        if self.observation_conditioning and observations is not None:
            conditions = generate_observation_condition(
                0,
                observations[:, 0, :],
                conditions,
            )

        # Prepare extra inputs.
        extra_inputs = TensorDict.from_dict({"global_condition": TensorDict({})})
        extra_inputs = extra_inputs.to(sample.device)

        # Call loss of the diffusion process (sigma is sampled inside the process).
        loss, loss_info = self.diffusion_process.loss(
            sample=sample,
            conditions=conditions,
            extra_inputs=extra_inputs,
            batch=batch,
        )
        return loss, loss_info
