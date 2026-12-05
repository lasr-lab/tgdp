"""Utility functions for saving rendered videos."""

from __future__ import annotations

import logging

import numpy as np
from imageio import get_writer

logger = logging.getLogger(__name__)


def save_video(
    video_frames: np.ndarray,
    file_path: str,
    fps: float = 60,
) -> None:
    """Save a video to disk.

    Args:
        video_frames (np.ndarray): A numpy array of shape (T, H, W, C) containing the video frames in RGB.
        file_path (str): The path to save the video to.
        fps (float): The frames per second of the video.

    """
    logger.debug(f"Saving video to {file_path}.")

    # Ensure the array is in uint8 format
    if video_frames.dtype != np.uint8:
        video_frames = (video_frames * 255).astype(np.uint8)

    # Save the video using imageio.
    with get_writer(file_path, fps=fps) as writer:
        for frame in video_frames:
            writer.append_data(frame)  # type: ignore[union-attr]
