"""Implementations for various loss functions used in different models.

This module provides base classes for defining loss functions, including diffusion losses, value losses, and policy
losses.
Adapted from Janner et al. - Diffuser
https://github.com/jannerm/diffuser/blob/main/diffuser/models/helpers.py
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn.functional as F
from tensordict import TensorDict

# The keys of the weight configuration of WeightedDiffusionLoss.
WEIGHT_CONFIG_KEYS = (
    "first_action_weight",
    "next_observation_weight",
    "weight_discount",
)


class BaseLoss(torch.nn.Module, ABC):
    """Abstract base class for all loss functions used in the models.

    This class defines the interface for loss computation, requiring subclasses to implement the forward method.
    """

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, TensorDict]:
        """Compute the forward pass for the loss function."""
        raise NotImplementedError

    def __call__(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, TensorDict]:
        """Call the forward method to compute the loss.

        Args:
            *args: Positional arguments for the forward method.
            **kwargs: Keyword arguments for the forward method.

        Returns:
           Tuple(torch.Tensor, TensorDict): A tuple containing:
                - loss (torch.Tensor): The computed loss value.
                - info (TensorDict): A dictionary containing additional information about the loss.

        """
        return self.forward(*args, **kwargs)


class DiffusionLoss(BaseLoss):
    """Base class for diffusion losses."""

    def forward(
        self,
        pred: torch.Tensor,
        targ: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the loss between the predicted and target output of the diffusion model.

        Args:
            pred (Tensor): The predicted values. (batch, time, features)
            targ (Tensor): The target values. (batch, time, features)
            sample_weights (Tensor): The weights of the loss elements, broadcastable to pred.
            If none, all elements are weighted equally. Defaults to None. (batch, [time], [features])

        Returns:
            tuple: A tuple containing:
                - loss (torch.Tensor): The loss. ()
                - dict: A dictionary containing additional info about the loss.

        """
        loss = self._loss(pred, targ)
        if sample_weights is not None:
            assert sample_weights.ndim == pred.ndim == targ.ndim, "Weights, pred and targ must have the same ndim."
            loss = loss * sample_weights
        loss = loss.mean()
        return loss, TensorDict({}).detach()

    @abstractmethod
    def _loss(self, pred: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
        """Compute the loss between the predicted and target values.

        Args:
            pred (torch.Tensor): The predicted values. (batch, time, features)
            targ (torch.Tensor): The target values. (batch, time, features)

        Returns:
            torch.Tensor: The computed loss. (batch, time, features)

        """
        raise NotImplementedError


class DiffusionL2(DiffusionLoss):
    """Computes the mean squared error (MSE) loss between predictions and targets for diffusion models."""

    def _loss(self, pred: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
        """Compute the mean squared error (MSE) loss between the predicted and target values.

        Args:
            pred (torch.Tensor): The predicted values. (batch, time, features)
            targ (torch.Tensor): The target values. (batch, time, features)

        Returns:
            torch.Tensor: The computed MSE loss. (batch, time, features)

        """
        return F.mse_loss(pred, targ, reduction="none")


class WeightedDiffusionLoss(DiffusionLoss):
    """Base class for weighted diffusion losses."""

    weights: torch.Tensor

    def __init__(
        self,
        action_dim: int,
        observation_dim: int,
        horizon: int,
        weight_config: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the weighted loss function, given the weight configuration.

        Args:
            action_dim (int): The dimension of the action space.
            observation_dim (int): The dimension of the observation space.
            horizon (int): The length of the trajectory.
            weight_config (dict): A dictionary containing the weight configuration. It may contain the following keys:
                - first_action_weight: float
                    Coefficient on the loss of the first action (time index 0)
                - next_observation_weight: float
                    Coefficient on the loss of the next observation (time index 1)
                - weight_discount: float
                    Multiplies t^th timestep of trajectory loss by weight_discount**t

        """
        super().__init__()
        weights = self._compute_loss_weights(action_dim, observation_dim, horizon, weight_config)
        # Register the weights as a buffer so that they will be put on the right device via model.to().
        self.register_buffer("weights", weights)
        self.action_dim = action_dim
        self.observation_dim = observation_dim

    def _compute_loss_weights(
        self,
        action_dim: int,
        observation_dim: int,
        horizon: int,
        weight_config: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Generate the loss weights for the loss function, given the weight configuration.

        Args:
            weight_config (dict): A dictionary containing the weight configuration. It may contain the following keys:
                - first_action_weight: float
                    Coefficient on the loss of the first action (time index 0)
                - next_observation_weight: float
                    Coefficient on the loss of the next observation (time index 1)
                - weight_discount: float
                    Multiplies t^th timestep of trajectory loss by weight_discount**t
            action_dim (int): The dimension of the action space.
            observation_dim (int): The dimension of the observation space.
            horizon (int): The length of the trajectory.

        """
        weight_config = weight_config or {}
        unknown = sorted(set(weight_config) - set(WEIGHT_CONFIG_KEYS))
        if unknown:
            raise ValueError(f"Unknown weight_config keys {unknown}; known: {sorted(WEIGHT_CONFIG_KEYS)}.")

        # Initialize the weights tensor.
        weights = torch.ones(horizon, action_dim + observation_dim, dtype=torch.float32)

        # Set the weights of the first action and the next observation.
        if "first_action_weight" in weight_config:
            self.first_action_index = 0
            weights[self.first_action_index, :action_dim] = weight_config["first_action_weight"]
        if "next_observation_weight" in weight_config:
            self.next_observation_index = 1
            weights[self.next_observation_index, action_dim:] *= weight_config["next_observation_weight"]

        # Discount the loss with the trajectory timestep.
        if "weight_discount" in weight_config:
            discount = weight_config["weight_discount"]
            weights = weights * discount ** torch.arange(horizon, dtype=torch.float32).unsqueeze(1)

        # Normalize the weights.
        weights = weights / weights.mean()

        return weights

    def forward(
        self,
        pred: torch.Tensor,
        targ: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the forward pass for the loss function.

        Args:
            pred (torch.Tensor): The predicted values. (batch, time, features)
            targ (torch.Tensor): The target values. (batch, time, features)
            sample_weights (torch.Tensor): The weights of the loss elements, broadcastable to pred.
            If none, all elements are weighted equally. Defaults to None. (batch, [time], [features])

        Returns:
            tuple: A tuple containing:
                - weighted_loss (torch.Tensor): The mean weighted loss. ()
                - info(TensorDict): Contains additional info about the loss. This may include:
                    - "a0_loss" (torch.Tensor): The loss for the first action.
                    - "o1_loss" (torch.Tensor): The loss for the next observation.
                    - "action_loss" (torch.Tensor): The loss for all actions.
                    - "observation_loss" (torch.Tensor): The loss for all observations.

        """
        # Compute the weighted loss
        loss = self._loss(pred, targ)

        if sample_weights is not None:
            assert sample_weights.ndim == pred.ndim == targ.ndim, "Weights, pred and targ must have the same ndim."
            weighted_loss = loss * self.weights * sample_weights
        else:
            weighted_loss = loss * self.weights

        # Compute loss infos.
        loss_info = TensorDict({})
        if self.action_dim > 0:
            loss_info["action_loss"] = (
                weighted_loss[:, :, : self.action_dim] / self.weights[:, : self.action_dim]
            ).mean()
        if self.observation_dim > 0:
            loss_info["observation_loss"] = (
                weighted_loss[:, :, -self.observation_dim :] / self.weights[:, -self.observation_dim :]
            ).mean()
        if hasattr(self, "first_action_index"):
            loss_info["a0_loss"] = (
                weighted_loss[:, self.first_action_index, : self.action_dim]
                / self.weights[self.first_action_index, : self.action_dim]
            ).mean()
        if hasattr(self, "next_observation_index"):
            loss_info["o1_loss"] = (
                weighted_loss[:, self.next_observation_index, self.action_dim :]
                / self.weights[self.next_observation_index, self.action_dim :]
            ).mean()

        return weighted_loss.mean(), loss_info.detach()


class WeightedDiffusionL2(WeightedDiffusionLoss):
    """Computes the weighted mean squared error (MSE) loss between predictions and targets for diffusion models."""

    def _loss(self, pred: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
        """Compute the mean squared error (MSE) loss between the predicted and target values.

        Args:
            pred (torch.Tensor): The predicted values. (batch, time, features)
            targ (torch.Tensor): The target values. (batch, time, features)

        Returns:
            torch.Tensor: The computed MSE loss. (batch, time, features)

        """
        return F.mse_loss(pred, targ, reduction="none")


class ValueLoss(BaseLoss):
    """Base class for value losses."""

    def forward(
        self,
        pred: torch.Tensor,
        targ: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the loss and additional statistics between predictions and targets.

        Args:
            pred (torch.Tensor): The predicted values. (batch, [time], value_dim)
            targ (torch.Tensor): The target values. (batch, [time], value_dim)
            sample_weights (torch.Tensor | None): The per sample weights for the loss, with as many dimensions as pred
                and broadcastable to it. If None, all samples are weighted equally. Defaults to None. (batch, [time], 1)

        Returns:
            tuple: A tuple containing:
                - loss (torch.Tensor): The computed loss value. ()
                - info (dict): A dictionary containing additional statistics:
                    - "mean_pred" (torch.Tensor): Mean of the predicted values.
                    - "mean_targ" (torch.Tensor): Mean of the target values.
                    - "min_pred" (torch.Tensor): Minimum of the predicted values.
                    - "min_targ" (torch.Tensor): Minimum of the target values.
                    - "max_pred" (torch.Tensor): Maximum of the predicted values.
                    - "max_targ" (torch.Tensor): Maximum of the target values.
                    - "corr" (float or np.NaN): Correlation coefficient between predictions and targets if there are
                        multiple predictions, otherwise NaN.

        """
        if sample_weights is not None:
            assert sample_weights.ndim == pred.ndim == targ.ndim, "Weights, pred and targ must have the same ndim."
            loss = (self._loss(pred, targ) * sample_weights).mean()
        else:
            loss = self._loss(pred, targ).mean()

        if len(pred) > 1 and len(pred.shape) <= 2:
            corr = torch.corrcoef(torch.stack([pred.squeeze(), targ.squeeze()]))[0, 1]
        else:
            corr = torch.nan

        info = {
            "mean_pred": pred.mean(),
            "mean_targ": targ.mean(),
            "min_pred": pred.min(),
            "min_targ": targ.min(),
            "max_pred": pred.max(),
            "max_targ": targ.max(),
            "corr": corr,
        }

        return loss, TensorDict(info).detach()

    @abstractmethod
    def _loss(self, pred: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
        """Compute the loss between the predicted and target values.

        Args:
            pred (torch.Tensor): The predicted values. (batch, [time], value_dim)
            targ (torch.Tensor): The target values. (batch, [time], value_dim)

        Returns:
            torch.Tensor: The computed loss. (batch, [time], value_dim)

        """
        raise NotImplementedError("This method should be implemented by subclasses.")


class ValueL2(ValueLoss):
    """Computes the mean squared error (MSE) loss between predictions and targets for value models."""

    def _loss(self, pred: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
        """Compute the mean squared error (MSE) loss between the predicted and target values.

        Args:
            pred (torch.Tensor): The predicted values. (batch, [time], value_dim)
            targ (torch.Tensor): The target values. (batch, [time], value_dim)

        Returns:
            torch.Tensor: The computed MSE loss. (batch, [time], value_dim)

        """
        return F.mse_loss(pred, targ, reduction="none")


class PolicyLoss(BaseLoss):
    """Base class for policy losses."""

    def forward(
        self,
        pred: torch.Tensor,
        targ: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the loss between the predicted and target output of the policy.

        Args:
            pred (Tensor): The predicted values. (batch, action_dim)
            targ (Tensor): The target values. (batch, action_dim)
            sample_weights (torch.Tensor | None): The per sample weights for the loss, broadcastable to pred. If None,
                all samples are weighted equally. Defaults to None. (batch, 1) or (batch, action_dim)

        Returns:
            tuple: A tuple containing:
                - loss (torch.Tensor): The loss. ()
                - dict: A dictionary containing additional info about the loss.

        """
        loss = self._loss(pred, targ)
        if sample_weights is not None:
            loss = loss * sample_weights
        loss = loss.mean()

        return loss, TensorDict({}).detach()

    @abstractmethod
    def _loss(self, pred: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
        """Compute the loss between the predicted and target values.

        Args:
            pred (torch.Tensor): The predicted values. (batch, action_dim)
            targ (torch.Tensor): The target values. (batch, action_dim)

        Returns:
            torch.Tensor: The computed loss. (batch, action_dim)

        """
        raise NotImplementedError("This method should be implemented by subclasses.")


class PolicyL2(PolicyLoss):
    """Computes the mean squared error (MSE) loss between predictions and targets for policy models."""

    def _loss(self, pred: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
        """Compute the mean squared error (MSE) loss between the predicted and target values.

        Args:
            pred (torch.Tensor): The predicted values. (batch, action_dim)
            targ (torch.Tensor): The target values. (batch, action_dim)

        Returns:
            torch.Tensor: The computed MSE loss. (batch, action_dim)

        """
        return F.mse_loss(pred, targ, reduction="none")
