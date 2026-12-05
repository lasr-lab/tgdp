"""Datastore that stores the episodes of a dataset in numpy arrays."""

import logging
from typing import Iterable, overload

import numpy as np

logger = logging.getLogger(__name__)


class NumpyDatastore:
    """Datastore that stores episodic data in preallocated numpy arrays.

    Every field is an array of shape (max_n_episodes, max_path_length, *field_shape). The steps of an episode after its
    length are zero, or hold the values set with set_episode_data, e.g. the padding of the dataset.
    """

    def __init__(self, max_path_length: int, max_n_episodes: int) -> None:
        """Initialize the datastore.

        Args:
            max_path_length (int): The maximum length of a path, i.e. of an episode and its padding.
            max_n_episodes (int): The maximum number of episodes.

        """
        self.max_path_length = max_path_length
        self.max_n_episodes = max_n_episodes

        # The fields of the datastore.
        self.data = {}

        # The number of stored episodes, which is also the index of the next episode.
        self.dataset_length = 0

        # The number of steps of every episode.
        self.episode_lengths = np.zeros(self.max_n_episodes, dtype=np.int32)

        # Floating point fields are stored in float32.
        self.float_dtype = np.dtype(np.float32)

    def __len__(self) -> int:
        """Return the number of episodes stored in the datastore.

        Returns:
            int: The number of episodes in the datastore.

        """
        return self.dataset_length

    def keys(self) -> Iterable[str]:
        """Return the keys of the datastore.

        Returns:
            Iterable[str]: The keys of the datastore.

        """
        return self.data.keys()

    def add_episode(self, episode_data: dict[str, np.ndarray]) -> int:
        """Add an episode to the datastore.

        Fields that do not exist yet are created with the shape and data type of the given data.

        Args:
            episode_data (dict[str, np.ndarray]): The data of every field of the episode, each of shape
                (episode_length, *field_shape). The episode length is the one of "observations".

        Returns:
            int: The index of the episode.

        Raises:
            RuntimeError: If the datastore already holds max_n_episodes episodes.

        """
        episode_idx = self.dataset_length
        if episode_idx >= self.max_n_episodes:
            raise RuntimeError("The dataset is full. Cannot add another episode.")
        episode_length = len(episode_data["observations"])
        assert episode_length <= self.max_path_length, (
            f"Path length {episode_length} exceeds maximum episode length {self.max_path_length}."
        )

        for k, v in episode_data.items():
            v = np.asarray(v)
            if k not in self.data.keys():
                logger.debug(f"Field {k} not found in data store. Adding it.")
                self._add_field(k, v.shape[1:], self.float_dtype if "float" in str(v.dtype) else v.dtype)
            self.data[k][episode_idx, : len(v)] = v

        self.episode_lengths[episode_idx] = episode_length
        self.dataset_length += 1
        return episode_idx

    def get_episode_length(self, episode_idx: int) -> int:
        """Get the length of an episode.

        Args:
            episode_idx (int): The index of the episode.

        Returns:
            int: The length of the episode.

        """
        return self.episode_lengths[episode_idx]

    def get_field(self, key: str, flatten: bool = False) -> np.ndarray:
        """Return the field with the given key.

        Args:
            key (str): The key of the field.
            flatten (bool): If True, concatenate the steps of all episodes up to their episode lengths.

        Returns:
            np.ndarray: The field. (n_episodes, max_path_length, *field_shape), or (n_steps, *field_shape) if flatten,
                with n_steps the summed episode lengths. An empty (0,) array if the field does not exist.

        """
        if key not in self.data.keys():
            logger.warning(f"Field {key} not found. Returning empty array.")
            return np.empty((0,), dtype=self.float_dtype)
        if flatten:
            return np.concatenate([self.data[key][i, :length] for i, length in enumerate(self.episode_lengths)])
        return self.data[key][: self.dataset_length]

    @overload
    def get_episode_data(self, episode_idx: int, step_idx: int | slice, key: str) -> np.ndarray: ...
    @overload
    def get_episode_data(self, episode_idx: int, step_idx: int | slice, key: None = None) -> dict[str, np.ndarray]: ...
    def get_episode_data(
        self, episode_idx: int, step_idx: int | slice = slice(None), key: str | None = None
    ) -> dict[str, np.ndarray] | np.ndarray:
        """Get data from the datastore. If key is None, return all fields.

        Args:
            episode_idx (int): The index of the episode.
            step_idx (int, slice): The index of the step. If slice, return the data for the slice.
            key (str | None): The key of the field to get, or None for all fields.

        Returns:
            dict[str, np.ndarray] | np.ndarray: The data of the field, or a dict of the data of every field if key is
                None. (*field_shape) for an int step_idx, (n_steps, *field_shape) for a slice.

        """
        if key is None:
            return {k: v[episode_idx, step_idx] for k, v in self.data.items()}
        return self.data[key][episode_idx, step_idx]

    def set_episode_data(self, episode_idx: int, step_idx: int | slice, key: str, data: np.ndarray) -> None:
        """Set the data of a field for a specific episode and step, without changing the episode length.

        A field that does not exist yet is created with the shape and data type of the given data.

        Args:
            episode_idx (int): The index of the episode.
            step_idx (int, slice): The index of the step.
            key (str): The field to set.
            data (np.ndarray): The value to set.

        """
        if key not in self.data.keys():
            logger.debug(f"Field {key} not found in data store. Adding it.")
            self._add_field(key, data.shape[1:], self.float_dtype if "float" in str(data.dtype) else data.dtype)
        self.data[key][episode_idx, step_idx] = data

    def _add_field(self, key: str, shape: tuple, dtype: np.dtype) -> None:
        """Add a zero-initialized field of shape (max_n_episodes, max_path_length, *shape) to the datastore.

        Args:
            key (str): The key of the field.
            shape (tuple): The shape of the field at one step.
            dtype (np.dtype): The data type of the field.

        """
        self.data[key] = np.zeros((self.max_n_episodes, self.max_path_length, *shape), dtype=dtype)
