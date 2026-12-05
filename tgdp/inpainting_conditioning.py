"""Conditioning utilities for state/action inpainting."""

from __future__ import annotations

import torch

ConditionType = dict[
    tuple[int | None, int | None, int | None, int | None],
    torch.Tensor,
]


def get_condition_mask(sample: torch.Tensor, conditions: ConditionType | None) -> torch.Tensor:
    """Return a binary mask: 1 for free dimensions, 0 for conditioned dimensions.

    Use this to zero out loss for conditioned regions (e.g. inpainting) by multiplying
    with sample_weights. Conditioned dimensions occupy the same tensor indices in both
    x0 and epsilon space, so the mask works in either prediction space.

    Args:
        sample (torch.Tensor): Reference tensor for shape. (batch_size, time, features)
        conditions (ConditionType | None): Dictionary of conditions.
            {(t_start, t_end, start_idx, end_idx): condition[batch_size, time, condition_dim]}.

    Returns:
        torch.Tensor: Mask of same shape as sample. 1.0 for free, 0.0 for conditioned.

    """
    mask = torch.ones_like(sample)
    if conditions is None:
        return mask
    for t_start, t_end, start_idx, end_idx in conditions:
        mask[:, t_start:t_end, start_idx:end_idx] = 0.0
    return mask


def apply_conditions(
    sample: torch.Tensor,
    conditions: ConditionType | None,
    sample_marginal_std: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply conditioning to the sample.

    Args:
        sample (torch.Tensor): The unconditioned sample. (batch_size, time, features)
        conditions (ConditionType | None): Dictionary of observation conditions of all samples of the batch.
            {(t_start, t_end, start_idx, end_idx): condition[batch_size, time, condition_dim]}.
        sample_marginal_std (torch.Tensor | None): Marginal standard deviation of the noisy sample, broadcastable to
            the sample. If None, the condition values are not scaled.

    Returns:
        torch.Tensor: Conditioned sample. (batch_size, time, features)

    """
    out = sample.clone()
    if conditions is None:
        return out

    # Apply conditions.
    apply_conditions_(out, conditions, sample_marginal_std)
    return out


def apply_conditions_(
    sample: torch.Tensor,
    conditions: ConditionType | None,
    sample_marginal_std: torch.Tensor | None = None,
) -> None:
    """Apply conditioning to the sample in place by replacing the conditioned entries with the condition values.

    Args:
        sample (torch.Tensor): The unconditioned sample. (batch_size, time, features)
        conditions (ConditionType | None): Dictionary of observation conditions of all samples of the batch.
            {(t_start, t_end, start_idx, end_idx): condition[batch_size, time, condition_dim]}.
        sample_marginal_std (torch.Tensor | None): Marginal standard deviation of the noisy sample, broadcastable to
            the sample. If provided, the condition values are scaled by it.

    """
    if conditions is None:
        return

    # Add trailing dimensions so the sample marginal std broadcasts against the conditions.
    if sample_marginal_std is not None:
        while sample_marginal_std.ndim < sample.ndim:
            sample_marginal_std = sample_marginal_std.unsqueeze(-1)

    # Iterate over all conditions and apply them to the sample.
    for (t_start, t_end, start_idx, end_idx), condition in conditions.items():
        assert sample.shape[0] == condition.shape[0], "Batch size of sample and observation condition must be the same."

        # Scale the condition values by the marginal standard deviation of the noisy sample.
        target_value = condition if sample_marginal_std is None else sample_marginal_std * condition
        sample[:, t_start:t_end, start_idx:end_idx] = target_value


def generate_observation_condition(
    t_idx: int,
    observation: torch.Tensor,
    conditions: ConditionType | None = None,
) -> ConditionType:
    """Generate conditions for the given observation.

    Args:
        t_idx (int): The time index.
        observation (torch.Tensor): The observation tensor. (batch_size, observation_dimensions)
        conditions (ConditionType | None): The existing conditions dictionary to add to. Input None to create a new
            dictionary. {(t_start, t_end, start_idx, end_idx): condition[batch_size, time, condition_dim]}.

    Returns:
        ConditionType: Condition dictionary.
            {(t_start, t_end, start_idx, end_idx): condition[batch_size, time, condition_dim]}.

    """
    if conditions is None:
        conditions = {}
    conditions[(t_idx, t_idx + 1, -observation.shape[1], None)] = observation.unsqueeze(1)
    return conditions
