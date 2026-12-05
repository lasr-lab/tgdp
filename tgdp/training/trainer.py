"""Trainer class for training an agent on a dataset."""

from __future__ import annotations

import logging
from collections import OrderedDict
from os import path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.utils
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.loggers import Logger as LightningLogger
from omegaconf.dictconfig import DictConfig
from tqdm import tqdm

if TYPE_CHECKING:
    import gym

from ..agent.base_agent import BaseAgent
from ..datasets import BaseDataset
from ..utils.setup import draw_env_seed, get_active_seed, seeded_reset
from .base_trainer import BaseTrainer
from .callbacks import (
    ModelSummaryCallback,
    NamedModelCheckpoint,
    RNGStateCallback,
    SimpleTQDMProgressBarCallback,
    TestAgentCallback,
    UpdateEMACallback,
)
from .dataloaders import make_train_dataloader

logger = logging.getLogger(__name__)


class Trainer(BaseTrainer):
    """Trainer class for training an agent on a dataset."""

    def __init__(
        self,
        # Experiment name
        experiment_name: str,
        # Components
        agent: BaseAgent,
        dataset: BaseDataset,
        # Training parameters
        train_batch_size: int = 128,
        n_train_epochs: int = -1,
        n_train_steps_per_epoch: int = 1000,
        accumulate_grad_batches: int = 1,
        n_dataloader_workers: int = 8,
        # EMA parameters
        ema_decay: float = 0.99,
        step_start_ema: int = 1000,
        update_ema_every: int = 10,
        # Testing parameters
        n_test_episodes: int = 16,
        test_every_n_epochs: int | None = None,
        start_test_step: int = 0,
        truncate_test_after_n_steps: int | None = None,
        # Loading of previous runs
        load_ckpt: bool = True,
        resume_training: bool = False,
        load_ckpt_folder: str | None = None,
        load_ckpt_step: int | str | dict = "latest",
        # Checkpointing parameters
        save_freq: int = 1000,
        label_freq: int | None = 100000,
        results_dir: str = "results/",
        # Additional logging parameters.
        lightning_logger: LightningLogger | None = None,
        log_learning_rate: bool = False,
        device: torch.device | str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> None:
        """Initialize the trainer.

        Args:
            experiment_name (str): The name of the experiment.
            agent (BaseAgent): The agent to train.
            dataset (BaseDataset): The dataset to train on.
            train_batch_size (int): The batch size for training.
            n_train_epochs (int): The number of training epochs. If -1, the trainer will train indefinitely.
            n_train_steps_per_epoch (int): The number of training steps per epoch.
            accumulate_grad_batches (int): The number of batches to accumulate gradients over.
            n_dataloader_workers (int): The number of worker processes of the training dataloader.
            ema_decay (float): The decay value for the EMA.
            step_start_ema (int): The step at which to start the EMA.
            update_ema_every (int): The number of steps between EMA updates.
            n_test_episodes (int): The number of episodes to test the agent on.
            test_every_n_epochs (int | None): The number of epochs between testing the agent. If None, the agent is
                not tested.
            start_test_step (int): The step at which to start testing the agent.
            truncate_test_after_n_steps (int | None): If set, cap the number of environment steps per episode during
                test rollouts. If None, dataset.max_episode_length is used.
            load_ckpt (bool): Whether to load a checkpoint.
            resume_training (bool): Whether to resume training from the checkpoint. If False, the trainer will start
                from scratch; the model can still be loaded.
            load_ckpt_folder (str | None): The folder of the ckpt to load. If None, the results_dir/experiment_name
                folder is used.
            load_ckpt_step (int | str | dict): The step of the checkpoint to load. If 'latest', the latest
                checkpoint is loaded. A dict maps model keys to the steps of their checkpoints.
            save_freq (int): The number of training steps between saves of the latest model, rounded down to whole
                epochs and at least one epoch. 0 for no latest checkpoint.
            label_freq (int | None): The number of training steps between saves of labeled checkpoints, which are not
                overwritten, rounded down to whole epochs and at least one epoch. None or 0 for no labeled checkpoints.
            lightning_logger (LightningLogger | None): The logger to use for logging
            results_dir (str): The directory to save the results to.
            log_learning_rate (bool): Whether to log the learning rate.
            device (torch.device | str): The device to use for training.

        Raises:
            ValueError: If resume_training is combined with a dict load_ckpt_step.

        """
        self.dataset = dataset
        self.agent = agent
        self.truncate_test_after_n_steps = truncate_test_after_n_steps

        # Loading checkpoint.
        def _load_weights(ckpt_path: str, model: torch.nn.Module, key: str | None = None) -> None:
            """Load the weights from a checkpoint."""
            key_msg = f"for key {key} " if key else ""
            logger.debug(f"Loading weights {key_msg}from {ckpt_path}")
            try:
                checkpoint = torch.load(ckpt_path, map_location=str(device), weights_only=False)
                state_dict = checkpoint["state_dict"]
                if key is not None:
                    state_dict = OrderedDict({k: v for k, v in state_dict.items() if k.startswith(key)})
                model.load_state_dict(state_dict, strict=key is None)
            except FileNotFoundError as error:
                raise FileNotFoundError(f"The checkpoint at {ckpt_path} could not be loaded.") from error
            logger.info(f"Loaded checkpoint from {ckpt_path} {key_msg}at step {checkpoint['global_step']}.")

        # If we want to load a checkpoint, we need to specify the folder and the step.
        self.resume_next_fit_from = None
        if load_ckpt:
            # If no ckpt folder is specified, we use the one from a previous run.
            if load_ckpt_folder is None:
                load_ckpt_folder = path.join(results_dir, experiment_name)
            if resume_training and isinstance(load_ckpt_step, (dict, DictConfig)):
                raise ValueError(
                    "resume_training restores one full checkpoint and takes no per-model steps; set "
                    "trainer.load_ckpt_step to latest or a single step."
                )
            # If we want to load a specific checkpoint, we need to specify the step else we load the latest one.
            if load_ckpt_step == "latest" or load_ckpt_step is None or isinstance(load_ckpt_step, (dict, DictConfig)):
                ckpt_file = "model-latest.ckpt"
            else:
                ckpt_file = f"model-step={load_ckpt_step}.ckpt"
            ckpt_path = path.join(load_ckpt_folder, "checkpoints", ckpt_file)
            # Try loading the checkpoint from the specified location.
            _load_weights(ckpt_path, self.agent)
            # If we have specified different steps of different parts of the model, we need to load them separately.
            if isinstance(load_ckpt_step, (dict, DictConfig)):
                for k, v in load_ckpt_step.items():
                    key_ckpt_path = path.join(load_ckpt_folder, "checkpoints", f"model-step={v}.ckpt")
                    _load_weights(key_ckpt_path, self.agent, key=str(k))
            # We might also want to recover the state of optimizers and the global step.
            if resume_training:
                self.resume_next_fit_from = ckpt_path
        else:
            logger.info("No checkpoint loaded. Starting from scratch.")
            if resume_training:
                logger.warning(
                    "Resume training is set to True but no checkpoint is loaded. The trainer will start from scratch."
                )

        # Put the agent on the device
        self.device = torch.device(device) if isinstance(device, str) else device
        self.agent.to(device=self.device, dtype=torch.float32)

        # Compute the number of batches per epoch.
        n_batches_per_epoch = n_train_steps_per_epoch * accumulate_grad_batches

        # Dataloaders.
        self.dataloader = make_train_dataloader(
            self.dataset,
            self.agent,
            batch_size=train_batch_size,
            n_batches=n_batches_per_epoch,
            num_workers=n_dataloader_workers,
            pin_memory=self.device.type == "cuda",
        )

        # Initialization of the lighting trainer. Here we specify all Callbacks.
        super().__init__(
            accelerator="cpu" if self.device.type == "cpu" else "gpu",
            devices=[self.device.index] if self.device.type == "cuda" and self.device.index is not None else 1,
            logger=lightning_logger,
            # Lightning requires this for the ModelCheckpoint callback below.
            enable_checkpointing=True,
            # Has to be set to false. We use our own progress bar.
            enable_progress_bar=False,
            # Has to be set to false. We use our own model summary.
            enable_model_summary=False,
            limit_train_batches=n_batches_per_epoch,
            max_epochs=n_train_epochs,
            # Gradients are accumulated over this many batches per optimizer step.
            accumulate_grad_batches=accumulate_grad_batches,
            callbacks=[
                # Logging/Monitoring callbacks
                SimpleTQDMProgressBarCallback(),
                ModelSummaryCallback(depth=4, report_zero_param=False),
                *([LearningRateMonitor(logging_interval="epoch")] if log_learning_rate else []),
                *(
                    [
                        TestAgentCallback(
                            num_episodes=n_test_episodes,
                            test_every_n_epochs=test_every_n_epochs,
                            start_test_step=start_test_step,
                        )
                    ]
                    if n_test_episodes > 0 and test_every_n_epochs is not None
                    else []
                ),
                # Functional callbacks
                ## Save the generator states in checkpoints if the process is seeded
                *([RNGStateCallback()] if get_active_seed() is not None else []),
                ## Update EMA
                UpdateEMACallback(
                    ema_decay=ema_decay, step_start_ema=step_start_ema, update_ema_every=update_ema_every
                ),
                ## Checkpointing the latest model
                *(
                    [
                        NamedModelCheckpoint(
                            dirpath=f"{results_dir}/{experiment_name}/checkpoints",
                            filename="model-latest",
                            save_top_k=1,
                            every_n_epochs=max(1, save_freq // n_train_steps_per_epoch),
                            enable_version_counter=False,
                        )
                    ]
                    if save_freq > 0
                    else []
                ),
                ## Checkpointing without overwriting
                *(
                    [
                        NamedModelCheckpoint(
                            dirpath=f"{results_dir}/{experiment_name}/checkpoints",
                            filename="model-{step}",
                            save_top_k=-1,  # Keep checkpoints
                            every_n_epochs=max(1, label_freq // n_train_steps_per_epoch),
                            enable_version_counter=False,
                        )
                    ]
                    if label_freq is not None and label_freq > 0
                    else []
                ),
            ],
        )

    def train(self) -> None:
        """Train the agent."""
        # Set model to training mode
        self.agent.train()

        # The ckpt_path tells the trainer to resume training from the checkpoint.
        # If the ckpt_path is None, the trainer will start from scratch (we still might load model parameters in init).
        # The checkpoint is resumed only in the first call of train; later calls continue from the current state.
        resume_next_fit_from = self.resume_next_fit_from
        self.resume_next_fit_from = None
        super().fit(
            self.agent,
            self.dataloader,
            ckpt_path=resume_next_fit_from,
        )

    @torch.no_grad()
    def rollout_episodes(
        self,
        n_episodes: int = 1,
    ) -> list[dict[str, Any]]:
        """Rollout episodes using the agent in evaluation mode.

        Args:
            n_episodes (int): The number of episodes to rollout. Defaults to 1.

        Returns:
            list[dict[str, Any]]: The collected episodes, one dict per episode with n_steps the number of steps taken:
                - "observations" (np.ndarray): The observations, including the final one. (n_steps + 1, *obs_shape)
                - "next_observations" (np.ndarray): The observations after every step. (n_steps, *obs_shape)
                - "actions" (np.ndarray): The unnormalized, clipped actions. (n_steps, *act_shape)
                - "rewards" (np.ndarray): The rewards. (n_steps, 1)
                - "terminals" (np.ndarray): Whether the episode terminated at the step. (n_steps, 1)
                - "truncateds" (np.ndarray): Whether the episode was truncated at the step. (n_steps, 1)
                - "infos" (list[dict]): The environment infos of every step, with the simulator "states" if the
                  environment provides them. (n_steps)
                - "states" (list): Only if the environment provides simulator states. The simulator states, aligned
                  with the observations: the state before every step and the final one. (n_steps + 1)

        """
        # Set the agent to evaluation mode
        self.agent.eval()

        # The episodes end after truncate_test_after_n_steps steps if set, else after the dataset's default.
        max_episode_length = (
            self.truncate_test_after_n_steps
            if self.truncate_test_after_n_steps is not None
            else self.dataset.max_episode_length
        )

        logger.debug(f"Rolling out {n_episodes} episodes with a maximum length of {max_episode_length} steps.")

        # Stash the agent's plans so the rollouts do not change them.
        self.agent.stash_episodes()
        envs: list[gym.Env] = []
        try:
            # Create one environment per episode.
            for _ in range(n_episodes):
                envs.append(self.dataset.make_env(include_state_in_info=True))

            # Initialize the episode dicts.
            obs_shape = envs[0].observation_space.shape
            act_shape = envs[0].action_space.shape
            if obs_shape is None:
                raise ValueError("Environment(s) not properly initialized or observation_space.shape is None.")
            if act_shape is None:
                raise ValueError("Environment(s) not properly initialized or action_space.shape is None.")

            # Action space bounds.
            action_space = envs[0].action_space
            if hasattr(action_space, "low") and hasattr(action_space, "high"):
                action_low = np.array(action_space.low, dtype=np.float32)  # type: ignore
                action_high = np.array(action_space.high, dtype=np.float32)  # type: ignore
            else:
                action_low = -np.inf
                action_high = np.inf

            # Observations tensor is one step longer: includes the final observation.
            episodes = [
                {
                    "observations": np.zeros((max_episode_length + 1, *obs_shape), dtype=np.float32),
                    "next_observations": np.zeros((max_episode_length, *obs_shape), dtype=np.float32),
                    "actions": np.zeros((max_episode_length, *act_shape), dtype=np.float32),
                    "rewards": np.zeros((max_episode_length, 1), dtype=np.float32),
                    "terminals": np.zeros((max_episode_length, 1), dtype=bool),
                    "truncateds": np.zeros((max_episode_length, 1), dtype=bool),
                    "infos": [{} for _ in range(max_episode_length)],
                }
                for _ in range(n_episodes)
            ]

            # Keep track of which episodes are still running.
            episodes_running = [True] * n_episodes

            # Reset all environments with seeds drawn from the global NumPy generator and collect the observations.
            observations = []
            infos = []
            for env in envs:
                obs, inf = seeded_reset(env, draw_env_seed())
                observations.append(obs)
                infos.append(inf)
            observations = np.stack(observations)

            # The simulator states are recorded like the observations, if the environments provide them.
            states = [inf.get("states") for inf in infos]
            record_states = states[0] is not None
            if record_states:
                for eps in episodes:
                    eps["states"] = [None] * (max_episode_length + 1)

            for step in tqdm(
                range(max_episode_length),
                desc=f"Rolling out {n_episodes} episodes",
                leave=False,
                bar_format="{desc:<20}{percentage:3.0f}%|{bar}{r_bar}",
            ):
                logger.debug(f"Rollout step {step}")

                # Map from env index to action index (we only act in envs that are not yet done).
                mapping = np.arange(n_episodes)[episodes_running]

                # the agent works in normalized space, we store non-normalized observations and actions
                observations_normed = self.dataset.normalize(observations, "observations")
                actions_normed = (
                    self.agent.act(
                        observation=torch.from_numpy(observations_normed).to(device=self.device, dtype=torch.float32),
                    )
                    .cpu()
                    .numpy()
                )
                actions = self.dataset.unnormalize(actions_normed, "actions")
                actions = np.clip(actions, action_low, action_high)

                # Environment step for all environments
                next_observations, rewards, terminals, truncateds, infos = map(
                    np.array, zip(*[envs[mapping[i]].step(actions[i]) for i in range(len(observations))])
                )

                # Update the episode data for each environment
                for i in range(len(observations)):
                    episodes[mapping[i]]["observations"][step] = observations[i]
                    episodes[mapping[i]]["next_observations"][step] = next_observations[i]
                    episodes[mapping[i]]["actions"][step] = actions[i]
                    episodes[mapping[i]]["rewards"][step] = rewards[i]
                    episodes[mapping[i]]["terminals"][step] = terminals[i]
                    episodes[mapping[i]]["truncateds"][step] = truncateds[i]
                    episodes[mapping[i]]["infos"][step] = infos[i]
                    if record_states:
                        episodes[mapping[i]]["states"][step] = states[i]

                    # An episode that reaches the maximum length keeps its last next observation.
                    if step == max_episode_length - 1:
                        episodes[mapping[i]]["observations"][step + 1] = next_observations[i]
                        if record_states:
                            episodes[mapping[i]]["states"][step + 1] = infos[i]["states"]

                    # If an episode is done, we finalize it
                    if terminals[i] or truncateds[i]:
                        logger.debug(f"Episode {mapping[i]} is done.")
                        episodes_running[mapping[i]] = False
                        episodes[mapping[i]]["observations"][step + 1] = next_observations[i]
                        if record_states:
                            episodes[mapping[i]]["states"][step + 1] = infos[i]["states"]
                        for k, v in episodes[mapping[i]].items():
                            if k in ("observations", "states"):
                                episodes[mapping[i]][k] = v[: step + 2]
                            else:
                                episodes[mapping[i]][k] = v[: step + 1]

                # Delete finished episodes from the agent.
                if any(terminals) or any(truncateds):
                    self.agent.delete_episode(idx=np.logical_or(terminals, truncateds).nonzero()[0])

                # If all episodes are done, we break the loop.
                if not np.any(episodes_running):
                    self.agent.delete_episode()
                    break

                # The next step only gets the observations and states of the environments that are not done.
                still_running = np.logical_not(np.logical_or(terminals, truncateds))
                observations = next_observations[still_running]
                states = [info.get("states") for info in infos[still_running]]

            return episodes
        finally:
            # Close the environments, reset the agent and unstash the episodes.
            for env in envs:
                env.close()
            self.agent.delete_episode()
            self.agent.restore_episodes()
