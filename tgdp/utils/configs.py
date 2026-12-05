"""Utility functions for handling configuration files."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import hydra
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from ..datasets import BaseDataset
from ..rendering import BaseRenderer
from ..training import BaseTrainer
from .setup import configure_mujoco_gl_backend

logger = logging.getLogger(__name__)


def register_resolvers() -> None:
    """Register custom resolvers for OmegaConf."""
    if not OmegaConf.has_resolver("add"):
        OmegaConf.register_new_resolver("add", lambda *numbers: sum(numbers))


def check_for_existing_config(cfg: DictConfig, run_dir: str, break_on_differences: bool = True) -> bool:
    """Check if a configuration file already exists in the run directory and compare it with the current configuration.

    Args:
        cfg (DictConfig): The current configuration to compare.
        run_dir (str): The directory where the configuration file is expected to be found.
        break_on_differences (bool): If True, will raise an error if differences are found.

    Returns:
        bool: True if the configurations match, False otherwise.

    """
    config_path = os.path.join(run_dir, "config.yaml")
    if not os.path.exists(config_path):
        return False

    old_cfg = OmegaConf.load(config_path)
    assert isinstance(old_cfg, DictConfig), "Loaded configuration is not a DictConfig."
    differences = compare_configs(cfg, old_cfg)

    if differences:
        logger.warning(f"A previous run that created the run directory {run_dir} used a different config:")
        for k, v_new, v_old in differences:
            logger.warning(f"{k}: {v_old} -> {v_new}")

        if break_on_differences:
            raise ValueError("Configuration mismatch detected. Please check the differences above.")
        else:
            logger.info("Differences found but not breaking execution. Continuing with the current configuration.")
        return False

    return True


def compare_configs(config1: DictConfig, config2: DictConfig, path: str = "") -> list[tuple[str, Any, Any]]:
    """Recursively compare two OmegaConf DictConfigs and return a list of differences.

    Args:
        config1 (DictConfig): The first OmegaConf DictConfig to compare.
        config2 (DictConfig): The second OmegaConf DictConfig to compare.
        path (str): Current path in the config structure (used for recursion).

    Returns:
        list[tuple[str, Any, Any]]: List of tuples containing (path, value1, value2) for each difference.

    """
    differences = []

    # Get all keys from both configs. Conf.keys() includes ??? and interpolation keys.
    all_keys = set(config1.keys()) | set(config2.keys())

    for key in all_keys:
        key = str(key)
        # Construct the current path
        current_path = f"{path}.{key}" if path else key

        # Check if the key exists in both configs
        # Interpolations are fields that are not resolved yet. We can skip them since they are reported elsewhere.
        if (key in config1.keys() and OmegaConf.is_interpolation(config1, key)) or (
            key in config2.keys() and OmegaConf.is_interpolation(config2, key)
        ):
            pass
        # Missing keys are ??? fields. We can skip them since they are reported elsewhere.
        elif (key in config1.keys() and OmegaConf.is_missing(config1, key)) or (
            key in config2.keys() and OmegaConf.is_missing(config2, key)
        ):
            pass
        # If key is missing on one of the configs, it will be reported as a difference.
        elif key not in config1 and key in config2:
            differences.append((current_path, "<missing>", config2[key]))
        elif key not in config2 and key in config1:
            differences.append((current_path, config1[key], "<missing>"))

        else:
            value1 = config1[key]
            value2 = config2[key]

            # Recursively compare nested DictConfigs
            if isinstance(value1, DictConfig) and isinstance(value2, DictConfig):
                differences.extend(compare_configs(value1, value2, current_path))
            # Compare non-DictConfig values
            elif value1 != value2:
                differences.append((current_path, value1, value2))

    return differences


def instantiate_config(cfg: DictConfig) -> tuple[BaseTrainer, BaseDataset, BaseRenderer]:
    """Instantiate the configuration.

    Sets cfg.observation_dim and cfg.action_dim from the instantiated dataset.

    Args:
        cfg (DictConfig): The configuration with the dataset, renderer, agent and trainer entries.

    Returns:
        tuple[BaseTrainer, BaseDataset, BaseRenderer]: (trainer, dataset, renderer) instantiated from the config.

    """
    configure_mujoco_gl_backend()
    # Instantiate all objects
    dataset = hydra.utils.instantiate(cfg.dataset)
    renderer = hydra.utils.instantiate(cfg.renderer)
    cfg.observation_dim = dataset.observation_dim
    cfg.action_dim = dataset.action_dim
    agent = hydra.utils.instantiate(cfg.agent)
    trainer = hydra.utils.instantiate(
        cfg.trainer,
        agent=agent,
        dataset=dataset,
    )
    return trainer, dataset, renderer


def load_config(
    env_name: str,
    experiment_dir: str,
    overrides: list[str],
) -> DictConfig:
    """Load and merge configuration files based on environment name.

    This function initializes the Hydra configuration system, composes the configuration based on the provided
    environment name and overrides.

    Args:
        env_name (str): Name of the environment (e.g., "hopper-medium-v2").
        experiment_dir (str): Directory containing the configuration files.
        overrides (list[str]): List of override strings to apply to the configuration.

    Returns:
        DictConfig: The composed configuration object.

    """
    overrides = [f"env={env_name}", *overrides]
    env_config, dataset_config = config_mapping(env_name, experiment_dir)

    if env_config is not None:
        overrides.append(f"+environments/{env_config}={env_config}")
    if dataset_config is not None:
        overrides.append(f"+environments/{env_config}/datasets={dataset_config}")

    # Compose configuration
    with initialize_config_dir(config_dir=os.path.abspath(experiment_dir), version_base="1.3"):
        cfg = compose(config_name="root", overrides=overrides)

    return cfg


def save_config(cfg: DictConfig, run_dir: str) -> None:
    """Save the configuration to a file.

    Args:
        cfg (DictConfig): The configuration object to save.
        run_dir (str): Directory where the configuration file is saved.

    """
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(run_dir, "config.yaml"))
    logger.info(f"Configuration saved to {os.path.join(run_dir, 'config.yaml')}")


def config_mapping(env_name: str, base_dir: str) -> tuple[str | None, str | None]:
    """Map from environment names to dataset configurations and environment-dataset pairs.

    This provides utility functions to map environment names to their corresponding dataset and environment
    configurations.

    Configurations for different experiments are assumed to follow a folder structure:
    # <config_dir/experiment_name> # e.g., "config/baselines/ajay_dd"
    # ├── environments
    # │   ├── <env_name>: # e.g., "locomotion"
    # │   │   ├── datasets
    # │   │   │   ├── <dataset_name>.yaml: # e.g., "halfcheetah-medium-replay", "hopper-medium-expert"...
    # │   │   │   └── ... -> Dataset specific overrides. Overrides defaults and environment overrides.
    # │   │   └── <env_name>.yaml -> Environment specific overrides. Overrides defaults.
    # │   └── ...
    # ├── defaults.yaml -> Default configuration file that is used for all experiments. May be overridden.
    # └── root.yaml -> Base configuration file for the experiment. Contains placeholders and globals.

    This function then returns the names of the environment and dataset configurations based on the provided environment
    name.

    Args:
        env_name (str): Name of the environment.
        base_dir (str): Base directory of the configuration files.

    Returns:
        tuple[str | None, str | None]: The environment configuration name and the dataset configuration name.

    """
    env_config = _environment_mapping(env_name, base_dir)

    if env_config is None:
        return None, None
    dataset_config = _dataset_mapping(env_name, env_config, base_dir)

    return env_config, dataset_config


def _environment_mapping(env_name: str, base_dir: str) -> str | None:
    """Map environment names to environment configurations.

    Args:
        env_name (str): Name of the environment.
        base_dir (str): Base directory for the configuration files.

    Returns:
        str | None: Environment configuration name, or None if not found.

    """
    # env dir: project_root/base_dir/environments
    env_dir = os.path.join(os.path.abspath(base_dir), "environments")

    if any([s in env_name for s in ["hopper", "halfcheetah", "walker"]]):
        env_config = "locomotion"
    else:
        env_config = None

    if env_config is not None and os.path.exists(os.path.join(env_dir, env_config)):
        logger.info(f"Found environment configuration '{env_config}' in {env_dir}.")
        return env_config
    else:
        logger.warning(f"Environment '{env_name}' not recognized or configuration not found in {env_dir}")
        return None


def _dataset_mapping(env_name: str, env_config: str, base_dir: str) -> str | None:
    """Map environment names to specific environment-dataset configurations.

    Args:
        env_name (str): Name of the environment.
        env_config (str): Name of the environment configuration.
        base_dir (str): Base directory for the configuration files.

    Returns:
        str | None: The matched environment-dataset string, or None if not found.

    """
    dataset_config: str | None = None
    dataset_dir = os.path.join(base_dir, "environments", env_config, "datasets")

    # Locomotion datasets
    if env_config == "locomotion":
        for env in ["halfcheetah", "hopper", "walker2d"]:
            for dataset in ["medium-replay", "medium-expert", "medium"]:  # medium goes last
                if f"{env}-{dataset}" in env_name:
                    dataset_config = f"{env}-{dataset}"
                    break

    # If no specific dataset is found, return None
    else:
        dataset_config = None

    if dataset_config is not None and os.path.exists(os.path.join(dataset_dir, f"{dataset_config}.yaml")):
        logger.info(f"Found dataset configuration '{dataset_config}' in {dataset_dir}.")
        return dataset_config
    else:
        logger.info(f"Dataset configuration '{dataset_config}' not found in {dataset_dir}. Proceeding with defaults.")
        return None
