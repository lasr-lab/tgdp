"""Rendering utilities for MuJoCo-based environments."""

from __future__ import annotations

import logging
import os
from typing import Any, cast

import gymnasium
import mujoco
import numpy as np
from gymnasium.envs.mujoco.mujoco_env import MujocoEnv

from ..environments.d4rl import gymnasium_d4rl_env_mapping
from ..utils.setup import DEFAULT_MUJOCO_GL
from .base_renderer import BaseRenderer
from .utils import save_video

os.environ.setdefault("MUJOCO_GL", DEFAULT_MUJOCO_GL)
logger = logging.getLogger(__name__)


def _suppress_egl_errors() -> None:
    """Suppress EGL_NOT_INITIALIZED errors at shutdown."""
    import importlib

    def wrap(f: Any) -> Any:
        def safe(self: Any) -> None:
            try:
                f(self)
            except Exception:
                pass

        return safe

    for m, c in [("mujoco.egl", "GLContext"), ("gymnasium.envs.mujoco.mujoco_rendering", "OffScreenViewer")]:
        try:
            cls = getattr(importlib.import_module(m), c)
            cls.__del__ = wrap(cls.__del__)
        except Exception:
            pass


_suppress_egl_errors()


class MuJoCoLocomotionRenderer(BaseRenderer):
    """Renderer for MuJoCo locomotion environments.

    This renderer sets the states of the gymnasium MuJoCo environment that corresponds to the D4RL task and renders
    rollouts. The camera follows the root, and the floor of the render model is enlarged to floor_half_size, since
    rollouts leave the floor plane of the environments (20 or 40 m) within seconds.
    """

    render_env: MujocoEnv
    floor_half_size: float = 2000.0
    _closed: bool = False

    def __init__(
        self,
        env_name: str,
        run_dir: str,
    ) -> None:
        """Initialize the MuJoCoLocomotionRenderer.

        Args:
            env_name (str): The name of the D4RL locomotion environment.
            run_dir (str): Directory of the current run; outputs go to run_dir/render.

        """
        super().__init__(run_dir)

        self.env_name = gymnasium_d4rl_env_mapping(env_name)
        self.render_env = cast(MujocoEnv, gymnasium.make(self.env_name, render_mode="rgb_array").unwrapped)

        # Get dimensions of the environment state.
        self.qpos_dim = self.render_env.model.nq

        # Enlarge the floor planes and repeat their texture accordingly, so the checker size stays the same.
        model = self.render_env.model
        for geom in np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE):  # type: ignore[attr-defined]
            scale = self.floor_half_size / model.geom_size[geom, 0]
            model.geom_size[geom, :2] *= scale
            if model.geom_matid[geom] >= 0:
                model.mat_texrepeat[model.geom_matid[geom]] *= scale

        # The camera and the lights of the world body follow the root, offset by their configured x-positions.
        default_cam_config = self.render_env.mujoco_renderer.default_cam_config or {}
        self._lookat_x = float(default_cam_config.get("lookat", [0.0])[0])
        self._world_lights = np.flatnonzero(model.light_bodyid == 0)
        self._world_light_x = model.light_pos[self._world_lights, 0].copy()

    def close(self) -> None:
        """Close the gymnasium MuJoCo environment and its OpenGL context. Safe to call multiple times."""
        if self._closed:
            return
        self._closed = True
        self.render_env.close()

    def _set_render_env_state(self, state: np.ndarray) -> None:
        """Set the state of the locomotion environment and move the camera and the world lights with the root.

        Args:
            state (np.ndarray): State vector containing qpos and qvel. (nq + nv,)

        """
        qpos = state[: self.qpos_dim]
        qvel = state[self.qpos_dim :]
        # The world lights follow the root, since their shadows only cover the region around them. They move before
        # set_state, which computes the light positions of the frame.
        self.render_env.model.light_pos[self._world_lights, 0] = self._world_light_x + qpos[0]
        self.render_env.set_state(qpos, qvel)
        # Gymnasium renders with a free camera that tracks no body, so the camera follows the root here.
        self.render_env.mujoco_renderer._get_viewer("rgb_array").cam.lookat[0] = self._lookat_x + qpos[0]

    def _observation_to_env_state(self, observation: np.ndarray) -> np.ndarray:
        """Build a simulator state vector from an observation, padding the root x-position with zero.

        Args:
            observation (np.ndarray): The D4RL locomotion observation. (observation_dim,)

        Returns:
            np.ndarray: The simulator state vector of qpos and qvel. (observation_dim + 1,)

        """
        # D4RL locomotion observations omit the root x-position.
        return np.concatenate([[0.0], observation])

    def render_frames_from_states(
        self,
        states: np.ndarray,
    ) -> np.ndarray:
        """Render a sequence of frames from a sequence of environment states.

        Args:
            states (np.ndarray): Array of environment states to render. (n_frames, nq + nv)

        Returns:
            np.ndarray: Array of rendered RGB frames (images). (n_frames, height, width, 3)

        """
        frames: np.ndarray | None = None
        for idx, s in enumerate(states):
            self._set_render_env_state(s)
            frame = np.asarray(self.render_env.render())
            if frames is None:
                frames = np.empty((len(states), *frame.shape), dtype=frame.dtype)
            frames[idx] = frame
        return frames if frames is not None else np.empty((0, 0, 0, 3), dtype=np.uint8)

    def render_rollout(
        self,
        rollout: dict[str, np.ndarray],
        file_name: str = "rollout.mp4",
        **kwargs: Any,
    ) -> None:
        """Render a rollout and save it as a video.

        Args:
            rollout (Dict[str, np.ndarray]): Rollout dictionary with the simulator "states" (n_steps + 1, nq + nv) or
                "observations" (n_steps + 1, observation_dim).
            file_name (str): Name of the output video file (default: "rollout.mp4").
            **kwargs: Additional keyword arguments for rendering; "fps" sets the video frame rate (default: 60).

        """
        frames = self.render_frames_from_states(self._get_states_from_rollout(rollout))
        save_video(frames, self.render_output_path(file_name), fps=kwargs.get("fps", 60))

    def _get_states_from_rollout(self, rollout: dict[str, np.ndarray]) -> np.ndarray:
        """Extract states from a rollout dictionary.

        The simulator states of the rollout are preferred, since the observations omit the root x-position.

        Args:
            rollout (Dict[str, np.ndarray]): Rollout dictionary with "states" (n_steps + 1, nq + nv) or "observations"
                (n_steps + 1, observation_dim).

        Returns:
            np.ndarray: Array of states to render, the "states" if present, else the states of
                _get_states_from_observations. (n_steps + 1, nq + nv)

        """
        if "states" in rollout:
            return np.array(rollout["states"])

        if "observations" not in rollout:
            raise KeyError("Rollout must contain 'states' or 'observations' key.")

        logger.warning("States not found in rollout; using observations. This may not work correctly for rendering.")
        return self._get_states_from_observations(rollout["observations"])

    def _get_states_from_observations(self, observations: np.ndarray) -> np.ndarray:
        """Build simulator states from observations with padded defaults.

        Args:
            observations (np.ndarray): The observations. (n_frames, observation_dim)

        Returns:
            np.ndarray: The simulator states. (n_frames, observation_dim + 1)

        """
        return np.array([self._observation_to_env_state(observation) for observation in observations])
