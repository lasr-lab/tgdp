"""D4RL Dataset Class."""

import logging

import gym

from ..environments import D4RL2GymnasiumCompatWrapper, D4RLAddStateToInfoGymWrapper, import_d4rl
from .base_dataset import BaseDataset

logger = logging.getLogger(__name__)


class D4RLDataset(BaseDataset):
    """A dataset class that loads data from a d4rl dataset and provides an interface to sample sequences from it.

    This class is a subclass of BaseDataset and provides methods to create environments and load datasets from d4rl.
    It creates the d4rl gym environments with the gymnasium interface for evaluation rollouts.
    It also handles the loading of datasets from d4rl environments, converting them into a format compatible with the
    BaseDataset class.

    """

    def make_env(self, include_state_in_info: bool = False) -> gym.Env:
        """Create and return a single environment.

        Create and return a single environment. Note that D4RL envs already include a TimeLimit wrapper. This returns
        the original gym environment from d4rl with a wrapper for the gymnasium interface.

        Args:
            include_state_in_info (bool): If True, include the state in the info dictionary.

        Returns:
            gym.Env: A single environment.

        """
        import_d4rl()

        env = D4RL2GymnasiumCompatWrapper(gym.make(self.env_name))
        if include_state_in_info:
            env = D4RLAddStateToInfoGymWrapper(env)
        return env

    def _load_dataset(
        self,
        env_name: str,
    ) -> None:
        """Load the dataset from a d4rl environment.

        This loads the dataset with gym, since D4RL registers its datasets as gym environments.

        Args:
            env_name (str): The name of the d4rl environment to load.

        """
        import_d4rl()

        env = gym.make(env_name)
        dataset = env.get_dataset()  # type: ignore[no-untyped-call]

        # Every Dataset should contain at least the following fields:
        keys = [
            ("observations", "observations"),
            ("actions", "actions"),
            ("terminals", "terminations"),
            ("timeouts", "truncations"),
        ]
        # In addition, we check for the presence of the following fields:
        if "rewards" in dataset:
            keys.append(("rewards", "rewards"))

        self._append_data_from_dict({key: dataset[original_key] for original_key, key in keys})
