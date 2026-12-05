"""Base class for rendering."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseRenderer(ABC):
    """Abstract base class for rendering rollouts.

    Subclasses implement the rendering of the specific environments.
    """

    def close(self) -> None:
        """Release rendering resources (e.g., EGL/OpenGL contexts).

        Override in subclasses that allocate external resources. Safe to call multiple times.
        """
        pass

    def __init__(
        self,
        run_dir: str,
    ) -> None:
        """Initialize the BaseRenderer with a directory for rendering outputs.

        Args:
            run_dir (str): The base directory where rendered outputs will be saved.

        """
        self.run_dir = run_dir
        self.render_dir = os.path.join(run_dir, "render")

    def ensure_render_dir(self) -> None:
        """Create the render output directory when saving artifacts to an existing run.

        Raises:
            FileNotFoundError: If the run directory does not exist yet.

        """
        if not os.path.isdir(self.run_dir):
            raise FileNotFoundError(f"Run directory {self.run_dir!r} does not exist. Run with --mode train first.")
        os.makedirs(self.render_dir, exist_ok=True)

    def render_output_path(self, file_name: str) -> str:
        """Return a path under render_dir, creating the directory if needed.

        Args:
            file_name (str): Output file name relative to the render directory.

        Returns:
            str: Absolute path for the output file.

        """
        self.ensure_render_dir()
        return os.path.join(self.render_dir, file_name)

    @abstractmethod
    def render_rollout(
        self,
        rollout: dict[str, np.ndarray],
        file_name: str = "rollout.mp4",
        **kwargs: Any,
    ) -> None:
        """Render a rollout visualization and save it to a file.

        Args:
            rollout (Dict[str, np.ndarray]): The rollout data to visualize, an episode of Trainer.rollout_episodes
                with "observations" (n_steps + 1, observation_dim) and optionally the simulator "states"
                (n_steps + 1).
            file_name (str, optional): The name of the output file. Defaults to "rollout.mp4".
            **kwargs: Additional keyword arguments for rendering; renderers ignore the ones they do not use.

        """
        raise NotImplementedError
