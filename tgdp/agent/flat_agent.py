"""FlatAgent module for planning and acting using diffusion models.

This module defines the FlatAgent class, which plans with a diffusion planner and selects actions with a policy.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from functools import partial
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict

from ..models.planning.base_planner import BasePlanner
from ..models.policy.base_policy import BasePolicy
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)

LOG_DICT_BUFFER_SIZE = 1000


class FlatAgent(BaseAgent):
    """An agent that uses diffusion to predict the trajectory and a policy to select the action."""

    def __init__(
        self,
        planner: BasePlanner,
        policy: BasePolicy,
        observation_dim: int,
        replan_frequency: int = 1,
        optimizer: partial[torch.optim.Optimizer] = partial(torch.optim.Adam, lr=1e-4),
        lr_scheduler: partial[torch.optim.lr_scheduler.LRScheduler] | None = None,
    ) -> None:
        """Initialize the FlatAgent class.

        Args:
            planner (BasePlanner): The planner to be used for trajectory planning.
            policy (BasePolicy): The policy to be used for action selection.
            observation_dim (int): The number of observation dimensions.
            replan_frequency (int): The frequency at which to replan. This needs to be lower than the horizon.
                Defaults to 1.
            optimizer (partial[torch.optim.Optimizer]): The optimizer to use for training. ``lr`` is a float or a dict
                from module paths of the agent to learning rates (see build_param_groups); ``weight_decay`` is a float
                or a dict with the keys of ``lr``. This must be a partial (e.g. Hydra ``_partial_: true``) so kwargs
                can be injected. Defaults to torch.optim.Adam.
            lr_scheduler (partial[torch.optim.lr_scheduler.LRScheduler] | None): The learning rate scheduler to use
                for training. This needs to be a partial object so that it can then be instantiated with the right
                parameters (e.g., functools.partial(...)). Defaults to None.

        """
        super().__init__()
        # Checking for invalid arguments.
        assert planner.horizon > replan_frequency, "Replan frequency must be lower than the horizon."

        # Model.
        self.planner = planner
        self.policy = policy
        self.trainable_models = {
            k: v
            for k, v in {
                "planner": planner,
                "policy": policy,
            }.items()
            if any(p.requires_grad for p in v.parameters())
        }

        # Observation dimension.
        self.observation_dim = observation_dim

        # Replanning.
        self.replan_frequency = replan_frequency
        self.plan_step = None  # Stateful. Keeps track of the current step in the plan for each environment.
        self.plan = None  # Stateful. Keeps track of the plan per env.

        # Optimizer. If the lr is a dict, the parameters are split into param groups by module path.
        self._setup_optimizer(optimizer, lr_scheduler)

    def _setup_optimizer(
        self,
        optimizer: partial[torch.optim.Optimizer],
        lr_scheduler: partial[torch.optim.lr_scheduler.LRScheduler] | None,
    ) -> None:
        """Build ``self.optimizer`` and optionally ``self.lr_scheduler`` from Hydra ``partial`` factories.

        If ``lr`` is a dict, the parameters of the trainable models are split into param groups by build_param_groups.
        Otherwise, all parameters form one group. Without ``weight_decay``, the optimizer's own default applies (0.01
        for AdamW, 0 for Adam).

        Raises:
            ValueError: If ``weight_decay`` is a dict while ``lr`` is a float.

        """
        kw = optimizer.keywords
        # Resolve OmegaConf to plain Python so we can branch on dict vs scalar; Hydra often passes DictConfig.
        lr_raw: Any = OmegaConf.to_container(kw["lr"], resolve=True) if isinstance(kw["lr"], DictConfig) else kw["lr"]
        wd_raw: Any = kw.get("weight_decay")
        wd_raw = OmegaConf.to_container(wd_raw, resolve=True) if isinstance(wd_raw, DictConfig) else wd_raw

        if isinstance(lr_raw, dict):
            named_parameters = [
                (name, param)
                for model_key, model in self.trainable_models.items()
                for name, param in model.named_parameters(prefix=model_key)
            ]
            param_groups = build_param_groups(named_parameters, lr_raw, wd_raw)
            for group in param_groups:
                logger.info(
                    f"Optimizer param group {group['name']!r}: {sum(p.numel() for p in group['params'])} parameters, "
                    f"lr {group['lr']}, weight decay {group.get('weight_decay', 'optimizer default')}."
                )
            # Pass top-level lr/wd so the partial does not leave the dict kwargs on the optimizer (Hydra partial).
            defaults = {k: param_groups[0][k] for k in ("lr", "weight_decay") if k in param_groups[0]}
            self.optimizer = optimizer(param_groups, **defaults)
        else:
            # Scalar lr: one param group for all agent parameters.
            if isinstance(wd_raw, dict):
                raise ValueError("optimizer weight_decay as a dict requires lr to be a dict (per-module setup).")
            defaults = {"lr": float(lr_raw)}
            if wd_raw is not None:
                defaults["weight_decay"] = float(wd_raw)
            self.optimizer = optimizer(self.parameters(), **defaults)

        # Learning rate scheduler. This instantiates the partial object.
        if lr_scheduler is not None:
            self.lr_scheduler = lr_scheduler(self.optimizer)

    ############################################# Planning and Acting ##############################################

    def act(self, observation: torch.Tensor) -> torch.Tensor:
        """Compute the next action for the agent based on the current observation.

        Computes the action, given the observation. If necessary, it (re-)computes the plan for the observation.

        Args:
            observation (torch.Tensor): The current observation. (batch, observation_dim)

        Returns:
            torch.Tensor: The action to take for each observation. (batch, action_dim)

        """
        # Checking for invalid inputs.
        assert observation.ndim == 2 and observation.shape[1] == self.observation_dim, (
            "Observation must be of shape [Batch, Observation Features]."
        )
        assert observation.device == next(self.parameters()).device, (
            "Observation must be on the same device as the model."
        )
        assert observation.dtype == next(self.parameters()).dtype, "Observation must be of the same dtype as the model."

        # Check if mode eval.
        if self.training:
            logger.warning("You are calling agent.act in training mode. You should probably call agent.eval() first.")

        # Increment the plan step.
        if self.plan_step is not None:
            assert len(self.plan_step) == len(observation), "The number of parallel environments is inconsistent."
            self.plan_step += 1

        # For the first time we plan (after a run is started/all episodes were deleted), all plans have to be computed.
        if self.plan is None or self.plan_step is None:
            self.plan_step = torch.zeros(len(observation), device=observation.device, dtype=torch.int64)
            self.plan = self.planner.plan(observation=observation)

        # Replan the plans that reached the replan frequency.
        elif (self.plan_step == self.replan_frequency).any():
            replan_mask = self.plan_step == self.replan_frequency
            self.plan_step[replan_mask] = 0
            self.plan[replan_mask] = self.planner.plan(observation=observation[replan_mask])

        # Get the next action from the plan.
        assert isinstance(self.plan_step, torch.Tensor), "The plan must be initialized."
        t_idx = self.plan_step
        action = self.policy.compute_action(observation, self.plan, t_idx)

        return action

    ############################################## Stateful Agent ##############################################

    def delete_episode(self, idx: None | int | Sequence[int] | np.ndarray = None) -> None:
        """Delete existing plans of the agent.

        Delete existing plans of the agent. This is used when we run a fixed number of episodes in parallel and delete
        the plans of the episodes that have been completed.

        Args:
            idx (None | int | Sequence[int] | np.ndarray): The index of the batch to delete the plan for. If None,
                deletes the plans for all batches.

        """
        # If this is called before the first act(), we don't have to do anything.
        if self.plan_step is None or self.plan is None:
            return

        # Check if the indices are inside the bounds.
        if isinstance(idx, int):
            assert idx < len(self.plan), "The index is out of bounds."
        elif isinstance(idx, list):
            assert all(i < len(self.plan) for i in idx), "The index is out of bounds."

        # Delete plans.
        if idx is None:
            self.plan = None
            self.plan_step = None
        else:
            delete_mask = torch.ones(len(self.plan), dtype=torch.bool)
            delete_mask[idx] = False
            self.plan = self.plan[delete_mask]
            self.plan_step = self.plan_step[delete_mask]

    def stash_episodes(self) -> None:
        """Stash the current plans of the agent.

        This method is used to save the current planning state while running evaluation rollouts.

        """
        assert not hasattr(self, "stashed_episodes"), (
            "You are trying to stash the episodes of the agent, but you already have stashed episodes. "
            "You should restore the stashed episodes first."
        )
        self.stashed_episodes = {
            "plan": self.plan,
            "plan_step": self.plan_step,
        }

        # Delete episodes.
        self.delete_episode()

    def restore_episodes(self) -> None:
        """Restore the stashed episodes of the agent.

        This method is used to restore the stashed planning state after evaluation rollouts.

        """
        assert hasattr(self, "stashed_episodes"), (
            "You are trying to restore the episodes of the agent, but you don't have stashed episodes. "
            "You should stash the episodes first."
        )
        self.plan = self.stashed_episodes["plan"]
        self.plan_step = self.stashed_episodes["plan_step"]
        del self.stashed_episodes

    ############################################## Training ##############################################

    def training_step(self, batch: TensorDict, batch_idx: int) -> torch.Tensor:
        """Perform a training step on the batch of data for all models.

        Args:
            batch (TensorDict): The batch of data to train on.
            batch_idx (int): The index of the batch.

        Returns:
            torch.Tensor: The sum of the losses of all models still in training. ()

        """
        # Check if mode train.
        if not self.training:
            logger.warning(
                "You are calling agent.training_step in evaluation mode. You should probably call agent.train() first."
            )

        # Compute the losses.
        losses_sum = torch.zeros((), device=batch["observations"].device, dtype=batch["observations"].dtype)
        for key_model, v in self.trainable_models.items():
            loss, loss_info = v.loss(
                batch,
            )
            losses_sum += loss

            # Logging. We buffer the log dicts as lightning inbuilds are quite slow.
            loss_log_dict = loss_info["losses"].flatten_keys(separator="/").detach()
            info_log_dict = loss_info["losses_info"].flatten_keys(separator="/").detach()
            if not hasattr(self, "_log_dict_buffer"):
                self._log_dict_buffer = {}
                self._log_dict_counts = {}
            for prefix, log_dict in (("losses", loss_log_dict), ("losses_info", info_log_dict)):
                for key in log_dict.keys():
                    key_flat = f"{prefix}/{key_model}/{key}"
                    self._log_dict_buffer[key_flat] = self._log_dict_buffer.get(key_flat, 0.0) + log_dict[key]
                    self._log_dict_counts[key_flat] = self._log_dict_counts.get(key_flat, 0) + 1

        # Log the mean of the buffered values every LOG_DICT_BUFFER_SIZE batches and at the end of the epoch.
        log_now = (batch_idx + 1) % LOG_DICT_BUFFER_SIZE == 0 or batch_idx + 1 == self.trainer.num_training_batches
        if log_now and hasattr(self, "_log_dict_buffer"):
            for key, value in self._log_dict_buffer.items():
                # The count weights the mean of this chunk in the epoch mean of Lightning.
                count = self._log_dict_counts[key]
                self.log(key, float(value) / count, on_step=False, on_epoch=True, batch_size=count)
            self._log_dict_buffer = {}
            self._log_dict_counts = {}

        return losses_sum

    def configure_optimizers(
        self,
    ) -> dict[str, Any]:
        """Return the optimizer and optionally lr scheduler for the model.

        Returns:
            dict[str, Any]: Dictionary with the keys:
                - optimizer: The optimizer to use for training the model.
                - lr_scheduler: The learning rate scheduler to use for training the model. Only present if a
                  scheduler is set.

        """
        if hasattr(self, "lr_scheduler"):
            return {"optimizer": self.optimizer, "lr_scheduler": self.lr_scheduler}
        return {"optimizer": self.optimizer}


def build_param_groups(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    lr: dict[str, float],
    weight_decay: float | dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Split parameters into optimizer param groups by module path.

    The keys of lr are module paths, e.g. ``planner`` or ``planner.diffusion_process.diffusion_guidance.guides``, and
    an optional ``default``. Every parameter belongs to the group of the longest key that is a parent module path of
    its name, else to ``default``. A group has the lr of its key and the weight decay of its key in weight_decay, a
    dict with the keys of lr, or the weight decay of a float weight_decay.

    Args:
        named_parameters (Iterable[tuple[str, torch.nn.Parameter]]): The parameters with their full names.
        lr (dict[str, float]): The learning rate of every module path and the optional default.
        weight_decay (float | dict[str, float] | None): The weight decay of all groups, of every key of lr, or None
            for the optimizer's default.

    Returns:
        list[dict[str, Any]]: The param groups with "name", "params", "lr" and, if weight_decay is set,
            "weight_decay", in the order of their first parameter.

    Raises:
        ValueError: If weight_decay is a dict with other keys than lr, a parameter is covered by no key while lr has
            no default, or a key covers no parameter.

    """
    if isinstance(weight_decay, dict) and set(weight_decay) != set(lr):
        raise ValueError(
            f"The optimizer weight_decay keys {sorted(weight_decay)} differ from its lr keys {sorted(lr)}."
        )
    paths = sorted((k for k in lr if k != "default"), key=len, reverse=True)
    groups: dict[str, list[torch.nn.Parameter]] = {}
    for name, param in named_parameters:
        key = next((path for path in paths if name.startswith(path + ".")), "default")
        if key not in lr:
            raise ValueError(f"The parameter {name} is covered by no optimizer lr key, and lr has no default.")
        groups.setdefault(key, []).append(param)
    unused = sorted(set(lr) - set(groups) - {"default"})
    if unused:
        raise ValueError(f"The optimizer lr keys {unused} cover no parameter.")
    param_groups = []
    for key, params in groups.items():
        group: dict[str, Any] = {"name": key, "params": params, "lr": float(lr[key])}
        if weight_decay is not None:
            group["weight_decay"] = float(weight_decay[key] if isinstance(weight_decay, dict) else weight_decay)
        param_groups.append(group)
    return param_groups
