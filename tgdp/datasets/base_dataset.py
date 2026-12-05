"""Base class for the Dataset classes."""

from __future__ import annotations

import logging

import gym
import numpy as np
from tensordict import TensorDict
from torch.utils.data import Dataset

from .normalizers import BaseNormalizer
from .numpy_datastore import NumpyDatastore

logger = logging.getLogger(__name__)


class BaseDataset(Dataset):
    """A dataset class that loads data from a dataset and provides an interface to sample sequences from it.

    A dataset should contain at least the following fields:
        - observations(np.ndarray): The observations of the environment.
        - actions(np.ndarray): The actions taken by the agent.
        - terminations(np.ndarray): A boolean array indicating whether the episode was terminated at each step.
        - truncations(np.ndarray): A boolean array indicating whether the episode was truncated at each step.
    Optional fields are:
        - rewards(np.ndarray): The rewards received by the agent at each step.
        - mc_returns(np.ndarray): The Monte Carlo returns for each step (computed if compute_mc_return is True).
    """

    def __init__(
        self,
        # Environment name.
        env_name: str,
        # Normalizers.
        normalizers: dict[str, BaseNormalizer],
        # Datastore size.
        max_n_episodes: int = 10000,
        max_episode_length: int = 1000,
        # Reward/MC-return parameters.
        terminal_penalty: float = 0.0,
        compute_mc_return: bool = False,
        discount: float | None = 0.99,
        # Sampling parameters.
        horizon: int = 1,
        jump_step_stride: int = 1,
        padding_terminations: str | None = None,  # [None, 'zero']
        padding_truncations: str | None = None,  # [None, 'zero']
    ) -> None:
        """Initialize the BaseDataset.

        Args:
            env_name (str): The name of the environment to load.
            normalizers (Dict[str, BaseNormalizer]): A dictionary of normalizers for the dataset fields.
            max_n_episodes (int): The maximum number of episodes to store in the dataset.
            max_episode_length (int): The maximum length of an episode.
            terminal_penalty (float): The penalty added to the reward of the last transition of a terminated episode.
            compute_mc_return (bool): If True, compute Monte Carlo returns for each episode.
                This is only possible if episodes contain rewards.
            discount (float): The discount factor for the Monte Carlo returns.
            horizon (int): The number of steps to include in each sequence.
            jump_step_stride (int): The stride for the jump step sampling. If n, only every n-th step is sampled.
                The padding is adjusted accordingly.
            padding_terminations (str | None): The padding mode to use for terminated sequences. Can be None or
                'zero'.
            padding_truncations (str | None): The padding mode to use for truncated sequences. Can be None or 'zero'.

        """
        super().__init__()
        # Check the input parameters.
        assert padding_terminations in [None, "zero"], f"Invalid padding mode: {padding_terminations}"
        assert padding_truncations in [None, "zero"], f"Invalid padding mode: {padding_truncations}"

        # Dataset parameters
        self.env_name = env_name
        self.max_n_episodes = max_n_episodes
        self.max_episode_length = max_episode_length

        # Monte Carlo return parameters
        self.terminal_penalty = terminal_penalty
        self.compute_mc_return = compute_mc_return
        self.discount = discount

        # Sampling parameters
        self.horizon = horizon
        self.jump_step_stride = jump_step_stride
        self.padding_terminations = padding_terminations
        self.padding_truncations = padding_truncations

        # Indices that map indexes to sequences in memory
        self.indices = []

        # Initialize the datastore. An episode holds up to max_episode_length steps. With padding, the path also holds
        # the padding of the last window, which is at most the one of a window that starts at the last step of an
        # episode, [data_T, padding, ...].
        pad = self.padding_terminations is not None or self.padding_truncations is not None
        max_path_length = self.max_episode_length + (self.horizon - 1) * self.jump_step_stride * int(pad)
        self.data = NumpyDatastore(max_path_length, max_n_episodes)

        # Load the dataset.
        logger.debug(f"Trying to load dataset from environment {env_name}.")
        self._load_dataset(env_name)
        logger.info(f"Dataset loaded. Number of episodes: {len(self.data)}. Number of unique samples: {len(self)}.")

        # Compute the statistics of all normalizers, which are instantiated in the config file, from the dataset.
        self.normalizers = normalizers
        for k in self.normalizers.keys():
            self.normalizers[k].set_statistics(self.data.get_field(k, flatten=True).astype(np.float32))

        # Action and observation dimensions
        self.observation_dim = self.data.get_field("observations").shape[-1]
        self.action_dim = self.data.get_field("actions").shape[-1]

    def __len__(self) -> int:
        """Return the number of sequences in the dataset."""
        return len(self.indices)

    def __getitem__(self, idx: int) -> TensorDict:
        """Return a sequence from the dataset.

        Args:
            idx (int): The index of the sequence to return. This is an index into the indices list.

        Returns:
            TensorDict: A TensorDict containing the data for the sequence. The keys are the fields of the dataset,
                each normalized if it has a normalizer, e.g. "observations" (horizon, observation_dim), "actions"
                (horizon, action_dim) and "rewards", "terminations" and "truncations" (horizon,). "padding" (horizon,)
                marks the steps after the end of the episode.

        """
        # Get the data from the datastore.
        path_idx, start, end = self.indices[idx]
        data = self.data.get_episode_data(path_idx, slice(start, end, self.jump_step_stride))

        # Normalize the data.
        for k in self.normalizers:
            data[k] = self.normalizers[k].normalize(data[k])

        # Add information about where padding occurs (result index i = episode index start + i * jump_step_stride).
        data["padding"] = (
            start + np.arange(data["observations"].shape[0]) * self.jump_step_stride
        ) >= self.data.get_episode_length(path_idx)

        return TensorDict.from_dict(data)

    def make_env(self, include_state_in_info: bool = False) -> gym.Env:
        """Create and return a single environment.

        Args:
            include_state_in_info (bool): If True, include the state in the info dictionary.

        Returns:
            gym.Env: A single environment.

        """
        raise NotImplementedError

    def normalize(
        self,
        X: np.ndarray,
        key: str,
    ) -> np.ndarray:
        """Normalize the data X for the given key.

        Args:
            X (np.ndarray): The data to normalize. (batch, [time], *features)
            key (str): The key of the normalizer to use.

        Returns:
            np.ndarray: The normalized data. (batch, [time], *features)

        """
        # Use the normalizer for the given key.
        if key in self.normalizers.keys():
            return self.normalizers[key].normalize(X)

        # If the key is not found, we return the data unchanged.
        logger.warning(f"Normalizer for key {key} not found. Returning data unchanged.")
        return X

    def unnormalize(
        self,
        X: np.ndarray,
        key: str,
    ) -> np.ndarray:
        """Unnormalize the data X for the given key.

        Args:
            X (np.ndarray): The data to unnormalize. (batch, [time], *features)
            key (str): The key of the normalizer to use.

        Returns:
            np.ndarray: The unnormalized data. (batch, [time], *features)

        """
        # Use the normalizer for the given key.
        if key in self.normalizers.keys():
            return self.normalizers[key].unnormalize(X)

        # If the key is not found, we return the data unchanged.
        logger.debug(f"Normalizer for key {key} not found. Returning data unchanged.")
        return X

    def _add_episode(self, data: dict[str, np.ndarray]) -> None:
        """Add a full episode to the dataset and the windows that start in it to the indices.

        The episode is padded if its padding mode is set, the terminal penalty is added to the reward of the last
        transition of a terminated episode, and the Monte Carlo returns are computed if compute_mc_return is set.

        Args:
            data (dict[str, np.ndarray]): The data of the episode. The final step is terminal or truncated.

        """
        episode_idx = self.data.add_episode(data)

        # The number of steps of the episode that contain data (not padding).
        path_length = self.data.get_episode_length(episode_idx)

        # Terminal and truncation flags.
        terminated = self.data.get_episode_data(episode_idx, path_length - 1, "terminations")
        truncated = self.data.get_episode_data(episode_idx, path_length - 1, "truncations")
        pad_episode = (self.padding_terminations is not None and terminated) or (
            self.padding_truncations is not None and truncated
        )

        # Add padding. We here pad observations with zeros. Actions are implicitly zero-padded.
        if pad_episode:
            self.data.set_episode_data(episode_idx, slice(path_length, None), "observations", np.array(0.0))

        # Apply the terminal penalty to the last transition if the episode is terminated (but not truncated).
        if "rewards" in self.data.keys() and terminated and not truncated and self.terminal_penalty is not None:
            self.data.set_episode_data(
                episode_idx,
                path_length - 1,
                "rewards",
                self.data.get_episode_data(episode_idx, path_length - 1, "rewards") + self.terminal_penalty,
            )

        # Compute Monte Carlo return over the episode and its padding up to max_episode_length.
        if self.compute_mc_return and "rewards" in self.data.keys():
            mc_returns = self.data.get_episode_data(episode_idx, slice(0, None), "rewards").copy()
            for i in reversed(range(max(path_length, self.max_episode_length) - 1)):
                mc_returns[i] += self.discount * mc_returns[i + 1]
            self.data.set_episode_data(episode_idx, slice(0, None), "mc_returns", mc_returns)

        # Add the indices (episode_idx, start, start + (horizon - 1) * jump_step_stride + 1) of the windows. With
        # padding, the windows run into the padding and start up to the step before the last step of the episode,
        # [data_T-1, data_T or its padding, padding, ...]; without, they end at the last step.
        if pad_episode:
            max_t_start = path_length - 2
        else:
            max_t_start = path_length - ((self.horizon - 1) * self.jump_step_stride) - 1
        self.indices.extend(
            (episode_idx, start, start + (self.horizon - 1) * self.jump_step_stride + 1)
            for start in range(max_t_start + 1)
        )

    def _load_dataset(self, env_name: str) -> None:
        """Load the dataset from the environment.

        Args:
            env_name (str): The name of the environment.

        """
        raise NotImplementedError

    def _append_data_from_dict(self, data: dict[str, np.ndarray]) -> None:
        """Append data from a numpy array to the dataset.

        This method appends data from a dictionary to the dataset. The dictionary should contain the keys
        'observations', 'actions', 'terminations', and 'truncations'. If the key 'rewards' is present, it will also
        be added to the dataset. The data is chunked into episodes based on the termination and truncation flags.
        This method is used for D4RL datasets, which are dictionaries containing the data in numpy arrays.

        Args:
            data (dict[str, np.ndarray]): The data to load. Should at least contain the keys 'observations', 'actions',
            'terminations', 'truncations'.

        """
        # Keys to add to the dataset.
        keys = ["observations", "actions", "terminations", "truncations"]
        if "rewards" in data.keys():
            keys.append("rewards")
        assert np.all([k in data for k in keys]), "Data does not contain all necessary fields."

        # Chunk the loaded dataset into episodes.
        n_eps = 0
        i_eps_start = 0
        for i in range(data["truncations"].shape[0]):
            if data["truncations"][i] or data["terminations"][i]:
                self._add_episode({k: data[k][i_eps_start : i + 1] for k in keys})
                i_eps_start = i + 1
                n_eps += 1
        logger.debug(f"Loaded {n_eps} episodes.")
