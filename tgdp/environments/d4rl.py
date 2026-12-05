"""Components for using the D4RL environments."""

from __future__ import annotations

import importlib
import logging
import sys
from typing import Any

import gym
import numpy as np

from ..utils.setup import native_stderr_suppressed

logger = logging.getLogger(__name__)


# The D4RL suites of the experiments. D4RL catches their import errors and reports them only on stderr.
D4RL_SUITES = ("d4rl.gym_mujoco",)


def import_d4rl() -> None:
    """Import d4rl, which registers its environments with gym, and the D4RL suites of the experiments.

    The first import discards stderr output if external output is suppressed. The suites are imported again without
    redirection, so that a suite that failed to import raises its error instead of leaving its environments
    unregistered.

    """
    if "d4rl" not in sys.modules:
        with native_stderr_suppressed():
            import d4rl  # noqa: F401
    for suite in D4RL_SUITES:
        importlib.import_module(suite)


def _iter_env_candidates(env: Any) -> Any:
    """Yield env objects from outer wrappers inward."""
    seen: set[int] = set()
    cur: Any | None = env
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        nxt: Any | None = None
        if hasattr(cur, "env"):
            nxt = cur.env
        elif hasattr(cur, "wrapped_env"):
            nxt = cur.wrapped_env
        cur = nxt


def _read_mujoco_qpos_qvel(source: Any) -> np.ndarray | None:
    """Read concatenated qpos/qvel from a MuJoCo env."""
    if hasattr(source, "data") and hasattr(source.data, "qpos") and hasattr(source.data, "qvel"):
        return np.concatenate(
            [
                np.asarray(source.data.qpos, dtype=np.float64).reshape(-1),
                np.asarray(source.data.qvel, dtype=np.float64).reshape(-1),
            ]
        )
    return None


def _read_env_state_from_env(env: Any) -> Any | None:
    """Read simulator state for rollout ``info``.

    Returns None if the environment does not expose a readable simulator state.
    """
    for candidate in _iter_env_candidates(env):
        qpos_qvel = _read_mujoco_qpos_qvel(candidate)
        if qpos_qvel is not None:
            return qpos_qvel

    return None


def gymnasium_d4rl_env_mapping(env_name: str) -> str:
    """Map D4RL dataset names to the gymnasium environments used for rendering.

    Args:
        env_name (str): The D4RL dataset name, e.g. "halfcheetah-medium-v2".

    Returns:
        str: The gymnasium environment name.

    """
    if "halfcheetah" in env_name:
        return "HalfCheetah-v5"
    if "hopper" in env_name:
        return "Hopper-v5"
    if "walker2d" in env_name:
        return "Walker2d-v5"
    raise ValueError(f"No gymnasium rendering environment for {env_name}.")


class D4RL2GymnasiumCompatWrapper(gym.Wrapper):
    """Wrapper to make gym environments compatible with the gymnasium interface.

    This wrapper splits the done flag into terminated and truncated flags, as required by the gymnasium interface. It
    also ensures that the reset method returns the initial observation and an empty info dictionary.
    """

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Take a step in the environment using the given action.

        This method takes an action in the environment and returns the new observation, reward, terminated flag,
        truncated flag, and info dictionary. It splits the done flag into terminated and truncated flags.

        Args:
            action (np.ndarray): The action to take in the environment.

        Returns:
            obs (np.ndarray): The new observation of the environment.
            reward (float): The reward received after taking the action.
            terminated (bool): Whether the episode has terminated.
            truncated (bool): Whether the episode has been truncated.
            info (dict): An info dictionary containing additional information about the step.

        """
        obs, reward, done, info = self.env.step(action)
        truncated = info.get("TimeLimit.truncated", False)
        terminated = done and not truncated

        return obs, float(reward), terminated, truncated, info

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        """Reset the environment and return the initial observation and info dictionary.

        The reset method returns the initial observation and an empty info dictionary.
        This is needed to ensure compatibility with the gymnasium interface.

        Args:
            **kwargs (Any): Additional keyword arguments to pass to the reset method.

        Returns:
            obs (np.ndarray): The initial observation of the environment.
            info (dict): An empty info dictionary.

        """
        obs = self.env.reset(**kwargs)
        info = {}
        return obs, info

    def seed(self, seed: int | None = None) -> Any:
        """Seed the innermost environment.

        D4RL's ProxyEnv wrappers (e.g. the NormalizedBoxEnv around the locomotion environments) do not forward ``seed``
        to the env they wrap, so the innermost env is seeded directly.

        Args:
            seed (int | None): The seed. None seeds from the operating system.

        Returns:
            Any: The return value of the innermost env's ``seed``.

        """
        *_, innermost = _iter_env_candidates(self.env)
        return innermost.seed(seed)


class D4RLAddStateToInfoGymWrapper(gym.Wrapper):
    """Wrapper to add the state to the info dictionary for D4RL Gym environments.

    This wrapper adds the state to the info dictionary. This is needed for rendering.
    """

    def __init__(self, env: gym.Env) -> None:
        """Initialize the D4RLAddStateToInfoGymWrapper.

        Args:
            env (gym.Env): The Gym environment to wrap.

        """
        super().__init__(env)

    def step(self, action: np.ndarray) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Step the environment and attach simulator state to `info`.

        Args:
            action (np.ndarray): Action to apply to the wrapped environment.

        Returns:
            tuple[Any, float, bool, bool, dict[str, Any]]: The tuple `(obs, reward, terminated, truncated, info)` as
                returned by the wrapped environment, but with an additional `info["states"]` entry.

        """
        # We are assuming that gymnasium split of term and trunc, as provided by the compat wrapper.
        obs, reward, terminated, truncated, info = self.env.step(action)  # type: ignore[no-untyped-call]
        states = _read_env_state_from_env(self.env)
        if states is not None:
            info["states"] = states
        return obs, float(reward), terminated, truncated, info  # type: ignore[return-value]

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        """Reset the environment and attach simulator state to `info`.

        Args:
            **kwargs (Any): Forwarded to the wrapped environment's `reset`.

        Returns:
            tuple[Any, dict[str, Any]]: The tuple `(obs, info)` as returned by the wrapped environment, but with an
                additional `info["states"]` entry.

        """
        obs, info = self.env.reset(**kwargs)
        states = _read_env_state_from_env(self.env)
        if states is not None:
            info["states"] = states
        return obs, info
