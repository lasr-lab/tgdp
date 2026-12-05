"""Setup module for tgdp package."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import threading
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

# MuJoCo offscreen backend used when ``MUJOCO_GL`` is not set.
DEFAULT_MUJOCO_GL: str = "egl"

# Seed of the last set_seed call, None if the process is not seeded.
_active_seed: int | None = None


def configure_mujoco_gl_backend() -> str:
    """Set ``MUJOCO_GL`` to :data:`DEFAULT_MUJOCO_GL` if it is not set, and strip and lower-case it otherwise.

    For the ``egl`` and ``osmesa`` backends, ``PYOPENGL_PLATFORM`` is set to the same backend.

    Returns:
        str: The MuJoCo OpenGL backend (lower case).

    """
    resolved = os.environ.setdefault("MUJOCO_GL", DEFAULT_MUJOCO_GL).lower().strip()
    os.environ["MUJOCO_GL"] = resolved

    if resolved == "osmesa":
        os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    elif resolved == "egl":
        os.environ["PYOPENGL_PLATFORM"] = "egl"

    return resolved


def set_seed(seed: int) -> None:
    """Seed the Python, NumPy and PyTorch random number generators and enable deterministic PyTorch algorithms.

    The first call must come before the first CUDA operation of the process; later calls reseed the generators.

    Args:
        seed (int): The random seed.

    """
    import random

    global _active_seed

    # cuBLAS reads the workspace config when its handle is created.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    _active_seed = seed
    logger.info(f"Seed {seed} set for Python, NumPy and PyTorch; deterministic PyTorch algorithms enabled.")


def get_active_seed() -> int | None:
    """Return the seed of the last set_seed call.

    Returns:
        int | None: The seed, or None if set_seed was not called in this process.

    """
    return _active_seed


def seeded_reset(env: Any, seed: int) -> tuple[Any, Any]:
    """Seed an environment through its seed method and reset it.

    Args:
        env (Any): The environment.
        seed (int): The seed.

    Returns:
        tuple[Any, Any]: The observation and info returned by ``reset``.

    """
    env.seed(seed)
    return env.reset()


def draw_env_seed() -> int:
    """Draw an environment seed from the global NumPy random number generator.

    Returns:
        int: A seed in ``[0, 2**31)``.

    """
    return int(np.random.randint(2**31))


# External logging suppression: blacklist noisy third-party loggers and stdout/stderr output.
_SUPPRESSED_LOGGER_PREFIXES = (
    "mujoco",
    "d4rl",
    "gymnasium",
    "absl",
    "OpenGL",
    "glfw",
    "Cython",
    "lightning",
    "lightning_utilities",
    "pytorch_lightning",
)

# Substrings or ``r/regex/`` patterns matched against log messages and streamed output.
_SUPPRESSED_OUTPUT_PATTERNS = (
    "warning: all of online environments libraries in d4rl",  # D4RL update to Minari notice.
    "these new versions include large bug fixes",
    "the story behind this switch",
    "litlogger",  # PyTorch Lightning logger tip.
    "dep_util is deprecated",  # Deprecation notice from setuptools. Triggered from cython.
    "load_module() method is deprecated",
    "pkg_resources is deprecated",
    "the 'warn' method is deprecated",
    "glfwerror",
    "x11: the display environment variable is missing",
    "mujoco_gl is not set",  # Mujoco OpenGL backend warning.
    "successfully imported opengl backend",
    "mujoco library version is",
    "checkpoint directory exists and is not empty",
    "load datafile",  # D4RL dataset loading progress bar.
    "gpu available:",  # PyTorch Lightning startup info.
    "tpu available:",
    "hpu available:",
    "local_rank:",
    "r/\\[rank:\\s*\\d+\\]/",  # PyTorch Lightning rank-prefixed messages.
)

_suppression_installed = False


def _build_suppression_patterns() -> list[str | re.Pattern[str]]:
    """Compile output blacklist patterns, including one regex for external logger names."""
    compiled: list[str | re.Pattern[str]] = []
    for pattern in _SUPPRESSED_OUTPUT_PATTERNS:
        if pattern.startswith("r/") and pattern.endswith("/"):
            compiled.append(re.compile(pattern[2:-1], re.IGNORECASE))
        else:
            compiled.append(pattern)

    logger_names = "|".join(re.escape(name) for name in _SUPPRESSED_LOGGER_PREFIXES)
    compiled.append(re.compile(rf"\[(?:{logger_names})[^\]]*\]", re.IGNORECASE))
    return compiled


def _should_suppress(text: str, patterns: list[str | re.Pattern[str]]) -> bool:
    """Return True when text matches any blacklisted substring or regex pattern."""
    text_lower = text.lower()
    return any(
        pattern.lower() in text_lower if isinstance(pattern, str) else bool(pattern.search(text))
        for pattern in patterns
    )


class _FilteredStream:
    """Stream wrapper that drops lines matching blacklisted output patterns."""

    def __init__(
        self,
        stream: Any,
        patterns: list[str | re.Pattern[str]],
        *,
        suppress_empty_lines: bool = True,
    ) -> None:
        self.stream = stream
        self.patterns = patterns
        self.suppress_empty_lines = suppress_empty_lines
        self._buffer = ""

    def write(self, text: str) -> None:
        # Tqdm and similar progress bars use carriage returns without newlines.
        if "\r" in text and "\n" not in text:
            if not _should_suppress(text, self.patterns):
                self.stream.write(text)
            return

        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._write_line(line + "\n")

    def _write_line(self, line: str) -> None:
        if _should_suppress(line, self.patterns):
            return
        if self.suppress_empty_lines and line.strip() == "":
            return
        self.stream.write(line)

    def flush(self) -> None:
        if self._buffer:
            self._write_line(self._buffer)
            self._buffer = ""
        self.stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


def _install_output_filters(patterns: list[str | re.Pattern[str]]) -> None:
    """Wrap process output streams and route all logging stream handlers through them."""
    filtered_stdout = _FilteredStream(sys.stdout, patterns, suppress_empty_lines=False)
    filtered_stderr = _FilteredStream(sys.stderr, patterns, suppress_empty_lines=True)
    sys.stdout = filtered_stdout
    sys.stderr = filtered_stderr

    registered_loggers = (logging.getLogger(name) for name in logging.root.manager.loggerDict if isinstance(name, str))
    loggers = [logging.root, *registered_loggers]
    for external_logger in loggers:
        for handler in external_logger.handlers:
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                handler.setStream(filtered_stderr)


def suppress_external_logging(suppress: bool = False) -> None:
    """Suppress logging and warnings from external libraries like d4rl, gymnasium and mujoco.

    This function should be called after loading the config to use the suppress_external_logging setting.

    Args:
        suppress (bool): Override suppression setting. True to suppress, False to show.

    """
    global _suppression_installed

    # Return early if suppression is not enabled.
    if not suppress or _suppression_installed:
        return

    _suppression_installed = True
    logger.info("Suppressing most external logging. If you are missing information, disable suppression.")

    # Set environment variables to suppress messages from external libraries.
    os.environ.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")  # Suppress the D4RL notices of missing optional suites.

    # Suppress all Python warnings globally, including direct stderr writes from warnings.showwarning.
    warnings.filterwarnings("ignore")
    warnings.simplefilter("ignore")
    warnings.showwarning = lambda *args, **kwargs: None

    _install_output_filters(_build_suppression_patterns())


_native_stderr_lock = threading.RLock()


@contextlib.contextmanager
def native_stderr_suppressed() -> Iterator[None]:
    """Discard everything written to the stderr file descriptor while active, if external output is suppressed.

    This also catches output of compiled extensions, which bypasses the Python stream filters. Exceptions raised inside
    are printed after stderr is restored. A lock keeps concurrent threads from saving the redirected descriptor as the
    one to restore; stderr output of other threads is discarded as well while one is active.

    """
    if not _suppression_installed:
        yield
        return
    with _native_stderr_lock:
        sys.stderr.flush()
        saved_fd = os.dup(2)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 2)
        os.close(devnull_fd)
        try:
            yield
        finally:
            sys.stderr.flush()
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
