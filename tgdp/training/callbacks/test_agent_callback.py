"""Callback for testing the agent in the environment during training."""

from __future__ import annotations

import logging
from typing import Any, cast

import lightning.pytorch as pl
import numpy as np
import wandb
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger

from ...agent.base_agent import BaseAgent
from ..base_trainer import BaseTrainer

logger = logging.getLogger(__name__)


class TestAgentCallback(pl.Callback):
    """Test the agent on the environment and log the results."""

    def __init__(
        self,
        num_episodes: int,
        test_every_n_epochs: int | None = None,
        start_test_step: int = 0,
    ) -> None:
        """Initialize the TestAgentCallback.

        Args:
            num_episodes (int): The number of episodes to test the agent on.
            test_every_n_epochs (int): The number of epochs between testing the agent.
            start_test_step (int): The step at which to start testing the agent.

        """
        self.num_episodes = num_episodes
        self.test_every_n_epochs = test_every_n_epochs
        self.start_test_step = start_test_step
        self._norm_env = None

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, *_: Any) -> None:
        """Call at the end of every training epoch."""
        # Casting to required subclasses.
        trainer = cast(BaseTrainer, trainer)
        pl_module = cast(BaseAgent, pl_module)

        if (
            trainer.global_step >= self.start_test_step
            and self.test_every_n_epochs is not None
            and (trainer.current_epoch + 1) % self.test_every_n_epochs == 0
        ):
            # Set the agent to evaluation mode
            pl_module.eval()

            # Run the episodes
            episodes = trainer.rollout_episodes(self.num_episodes)
            # Log the results
            rewards = np.array([ep["rewards"].sum() for ep in episodes])
            episode_lengths = np.array([len(ep["rewards"]) for ep in episodes])

            # Normalize the returns to the D4RL score.
            if self._norm_env is None:
                self._norm_env = trainer.dataset.make_env()
            rewards = 100 * self._norm_env.get_normalized_score(np.array(rewards))  # type: ignore

            if trainer.logger is not None:
                trainer.logger.log_metrics(
                    {
                        "episodes/episode_reward_mean": float(rewards.mean()),
                        "episodes/episode_length_mean": float(episode_lengths.mean()),
                        "episodes/episode_dones": float(len(episode_lengths)),
                    },
                    step=trainer.global_step,
                )
            # Log histograms if the logger supports this.
            if isinstance(trainer.logger, TensorBoardLogger):
                trainer.logger.experiment.add_histogram(
                    "episodes/episode_rewards", rewards, global_step=trainer.global_step
                )
                trainer.logger.experiment.add_histogram(
                    "episodes/episode_lengths", episode_lengths, global_step=trainer.global_step
                )
            elif isinstance(trainer.logger, WandbLogger):
                table = wandb.Table(data=np.stack([rewards, episode_lengths]).T, columns=["reward", "length"])
                trainer.logger.experiment.log(
                    {"episodes/episode_stats": table, "trainer/global_step": trainer.global_step}
                )
            # Put the model back in training mode
            pl_module.train()

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Release persistent callback resources."""
        if self._norm_env is not None:
            self._norm_env.close()
            self._norm_env = None

    def on_exception(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        exception: BaseException,
    ) -> None:
        """Release persistent callback resources on exceptions."""
        self.on_fit_end(trainer, pl_module)
