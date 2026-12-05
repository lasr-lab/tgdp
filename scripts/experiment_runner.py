"""Shared experiment runner utilities for training and evaluation scripts."""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import lightning  # noqa: F401, prevents double logging
import numpy as np
import optuna
import torch
from omegaconf import DictConfig
from optuna.storages.journal import JournalFileBackend

from tgdp.utils.configs import (
    check_for_existing_config,
    instantiate_config,
    load_config,
    register_resolvers,
    save_config,
)
from tgdp.utils.setup import set_seed, suppress_external_logging

logger = logging.getLogger(__name__)

Trial = optuna.Trial
ModeHandler = Callable[[DictConfig], None]

# Default values for Optuna optimization.
DEFAULT_OPTIM_N_TRIALS = 100
DEFAULT_OPTIM_N_JOBS = 1
DEFAULT_OPTIM_N_ROLLOUT_EPISODES = 64


def setup_runner() -> None:
    """Configure logging, OmegaConf resolvers, and PyTorch defaults for experiment scripts."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
        handlers=[logging.StreamHandler()],
    )
    register_resolvers()
    torch.set_float32_matmul_precision("medium")
    torch.set_default_dtype(torch.float32)
    torch.backends.cudnn.benchmark = True


@dataclass(frozen=True)
class OptimSpec:
    """Algorithm-specific Optuna search space for an experiment runner.

    Runtime settings (storage path, trial count, parallelism, rollouts per trial) are read from
    ``cfg.optim`` with shared defaults; see ``DEFAULT_OPTIM_*`` constants in this module. The study is stored in the
    run folder, ``<run_dir>/optim.log``, unless ``cfg.optim.storage_path`` is set.

    Attributes:
        suggest_and_apply (Callable[[Trial, DictConfig], None]): Suggest parameters and apply them to a config copy.
        enqueue_params (Callable[[DictConfig], dict[str, Any]] | None): Default trial params enqueued before search.

    """

    suggest_and_apply: Callable[[Trial, DictConfig], None]
    enqueue_params: Callable[[DictConfig], dict[str, Any]] | None = None


@dataclass(frozen=True)
class RunnerSpec:
    """Configuration for a thin experiment entrypoint script.

    Attributes:
        config_dir (str): Hydra config directory passed to ``load_config``.
        modes (tuple[str, ...]): CLI mode choices and dispatch targets for this runner.
        description (str): Optional argparse description shown in ``--help``.
        optim (OptimSpec | None): Optuna configuration; required when ``optim`` is in ``modes``.

    """

    config_dir: str
    modes: tuple[str, ...]
    description: str = ""
    optim: OptimSpec | None = None


def train(cfg: DictConfig) -> None:
    """Train the model using the provided configuration.

    Args:
        cfg (DictConfig): Experiment configuration.

    """
    trainer, _, renderer = instantiate_config(cfg)
    renderer.close()
    trainer.train()


def test(cfg: DictConfig) -> None:
    """Test the trained model and render the first rollout episode.

    Args:
        cfg (DictConfig): Experiment configuration.

    """
    cfg.trainer.load_ckpt = True
    trainer, dataset, renderer = instantiate_config(cfg)
    try:
        n_episodes = cfg.trainer.get("n_test_episodes", 100)
        episodes = trainer.rollout_episodes(n_episodes)
        returns = [np.sum(ep["rewards"]) for ep in episodes]
        episode_lengths = [len(ep["rewards"]) for ep in episodes]
        logger.info(f"Return mean ({cfg.experiment_name}): {np.mean(returns)}, std: {np.std(returns)}")
        logger.info(
            f"Episode length mean ({cfg.experiment_name}): {np.mean(episode_lengths)}, std: {np.std(episode_lengths)}"
        )
        norm_env = dataset.make_env()
        if hasattr(norm_env, "get_normalized_score"):
            norm_returns = 100 * norm_env.get_normalized_score(np.array(returns))  # type: ignore[attr-defined]
            logger.info(
                f"Normalized return mean: {np.mean(norm_returns)}, std: {np.std(norm_returns)}, "
                f"ste: {np.std(norm_returns) / np.sqrt(len(norm_returns))}"
            )
        norm_env.close()
        renderer.render_rollout(episodes[0])
    finally:
        renderer.close()


def optim(cfg: DictConfig, optim_spec: OptimSpec) -> None:
    """Optimize sampling parameters using Optuna for the given configuration.

    Args:
        cfg (DictConfig): Experiment configuration.
        optim_spec (OptimSpec): Optimization specification for this runner.

    """
    storage_path = str(cfg.get("optim", {}).get("storage_path") or os.path.join(cfg.run_dir, "optim.log"))

    study = optuna.create_study(
        direction="maximize",
        storage=optuna.storages.JournalStorage(JournalFileBackend(file_path=storage_path)),
        study_name=f"{cfg.experiment_name}",
        load_if_exists=True,
    )
    # The sampler seed is offset by the number of existing trials, so that a resumed study draws new parameters.
    seed = cfg.get("seed")
    study.sampler = optuna.samplers.TPESampler(
        n_startup_trials=40, seed=None if seed is None else int(seed) + len(study.trials)
    )

    if optim_spec.enqueue_params is not None:
        study.enqueue_trial(optim_spec.enqueue_params(cfg), skip_if_exists=True)

    n_trials = int(cfg.get("optim", {}).get("n_trials", DEFAULT_OPTIM_N_TRIALS))
    n_completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    n_trials = max(0, n_trials - n_completed)
    n_jobs = int(cfg.get("optim", {}).get("n_jobs", DEFAULT_OPTIM_N_JOBS))
    n_rollout = int(cfg.get("optim", {}).get("n_rollout_episodes", DEFAULT_OPTIM_N_ROLLOUT_EPISODES))

    def objective(trial: Trial) -> float:
        cfg_cp = cfg.copy()
        cfg_cp.trainer.load_ckpt = True
        optim_spec.suggest_and_apply(trial, cfg_cp)
        trainer, _, renderer = instantiate_config(cfg_cp)
        renderer.close()
        episodes = trainer.rollout_episodes(n_rollout)
        returns = [np.sum(ep["rewards"]) for ep in episodes]
        return float(np.mean(returns))

    study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs)


def _build_mode_handlers(spec: RunnerSpec) -> dict[str, ModeHandler]:
    """Build the mode dispatch table from the runner spec.

    Args:
        spec (RunnerSpec): Runner configuration.

    Returns:
        dict[str, ModeHandler]: Mapping from mode name to handler callable.

    """
    handlers: dict[str, ModeHandler] = {}
    if "train" in spec.modes:
        handlers["train"] = train
    if "test" in spec.modes:
        handlers["test"] = test
    if "optim" in spec.modes:
        if spec.optim is None:
            raise ValueError("RunnerSpec.optim must be set when 'optim' is in modes.")
        handlers["optim"] = partial(optim, optim_spec=spec.optim)
    return handlers


def run_cli(spec: RunnerSpec) -> None:
    """Parse CLI arguments and run the requested experiment mode.

    Args:
        spec (RunnerSpec): Runner configuration.

    """
    setup_runner()

    parser = argparse.ArgumentParser(description=spec.description or None)
    parser.add_argument("--env", type=str, required=True, help="Environment name (e.g., hopper-medium-v2)")
    parser.add_argument(
        "--mode",
        type=str,
        choices=list(spec.modes),
        default="train",
    )
    args, overrides = parser.parse_known_args()

    config = load_config(args.env, spec.config_dir, overrides)
    suppress_external_logging(suppress=config.get("suppress_external_logging", False))
    check_for_existing_config(config, config.run_dir, break_on_differences=False)
    if config.get("seed") is not None:
        set_seed(int(config.seed))

    if args.mode == "train":
        save_config(config, config.run_dir)

    handlers = _build_mode_handlers(spec)
    if args.mode not in handlers:
        raise ValueError(f"Unknown mode '{args.mode}'. Available modes: {sorted(handlers)}.")
    handlers[args.mode](config)
