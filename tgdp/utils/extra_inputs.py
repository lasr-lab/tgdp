"""Utility functions for handling extra inputs to models."""

from __future__ import annotations

import tensordict
import torch


def concat_extra_inputs(extra_inputs: tensordict.TensorDict | None) -> tensordict.TensorDict:
    """Concatenate each entry of the extra inputs to a single tensor.

    This method concatenates the entries of the extra inputs. The input should be a TensorDict that contains
    the TensorDict `global_condition`, whose tensors can be concatenated along the last dimension. Empty entries are
    set to `None`. If `extra_inputs` is `None`, it returns a TensorDict with `global_condition` set to `None`.

    Args:
        extra_inputs (TensorDict | None): The extra inputs. Each entry is a TensorDict of tensors, e.g.
            "global_condition" of (batch, condition_dim).

    Returns:
        TensorDict: The concatenated extra inputs. Each entry is None or the tensors of the entry concatenated along
            the last dimension in sorted key order, e.g. (batch, sum of condition_dim) for "global_condition".

    """
    if extra_inputs is None:
        out = tensordict.TensorDict({})
        out["global_condition"] = None
        return out
    out = tensordict.TensorDict({})
    for k, v in extra_inputs.items():
        assert isinstance(v, tensordict.TensorDict), f"Expected TensorDict, got {type(v)} for key {k}"
        if v.is_empty():
            out[k] = None
        else:
            out[k] = v.cat_from_tensordict(dim=-1, sorted=True)

    return out


def repeat_extra_inputs(extra_inputs: tensordict.TensorDict, n: int) -> tensordict.TensorDict:
    """Repeat the extra inputs n times along the batch (0) dimension.

    If any of the extra input fields is empty, it will be left empty.

    Args:
        extra_inputs (TensorDict): The extra inputs. Each entry is a TensorDict of tensors, e.g.
            "global_condition" of (batch, condition_dim).
        n (int): Number of times to repeat along the batch dimension.

    Returns:
        TensorDict: The repeated extra inputs. Each tensor is tiled n times along the batch dimension, e.g.
            (n * batch, condition_dim) for "global_condition".

    """
    out = tensordict.TensorDict({})
    for k, v in extra_inputs.items():
        assert isinstance(v, tensordict.TensorDict), f"Expected TensorDict, got {type(v)} for key {k}"
        if v.is_empty():
            out[k] = tensordict.TensorDict({})
        else:
            batch_size = [n * v.batch_size[0], *v.batch_size[1:]] if v.batch_size else []
            out[k] = v.apply(lambda t: t.repeat(n, *([1] * (t.ndim - 1))), batch_size=batch_size)
    return out


def get_condition(
    extra_inputs: tensordict.TensorDict | None, key: str, has_embedding: bool, name: str
) -> torch.Tensor | None:
    """Return the condition of a network under key, after checking that it matches the network's embedding.

    Args:
        extra_inputs (tensordict.TensorDict | None): The concatenated extra inputs of the network.
        key (str): The condition, e.g. "global_condition".
        has_embedding (bool): Whether the network has an embedding for the condition.
        name (str): The network, for the error message.

    Returns:
        torch.Tensor | None: The condition, None if there is none. (batch, condition_dim)

    Raises:
        ValueError: If a condition is given without an embedding, or an embedding gets no condition.

    """
    condition = None
    if extra_inputs is not None and key in extra_inputs.keys() and extra_inputs[key] is not None:
        condition = extra_inputs[key]
    if condition is not None and not has_embedding:
        raise ValueError(f"{name} received a {key} but has no embedding for it.")
    if condition is None and has_embedding:
        raise ValueError(f"{name} has an embedding for the {key} but received none.")
    return condition
