"""Normalizers for datasets."""

# Adapted from Janner et al. - Planning with Diffusion for Flexible Behavior Synthesis
# https://github.com/jannerm/diffuser/blob/main/diffuser/datasets/normalization.py

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseNormalizer(ABC):
    """Abstract base class for normalizers that compute and apply normalization statistics to datasets.

    Subclasses should implement methods to compute statistics, normalize, and unnormalize data.
    """

    def __init__(
        self,
        X: np.ndarray | None = None,
    ) -> None:
        """Initialize the normalization class.

        Args:
            X (np.ndarray | None): Optional initial data array to set statistics.

        """
        super().__init__()
        if X is not None:
            self.set_statistics(X)

    def set_statistics(
        self,
        X: np.ndarray,
    ) -> None:
        """Set the statistics of the normalizer to the statistics of the data X.

        Args:
            X (np.ndarray): The data to set the statistics to.

        """
        self.statistics = self.compute_statistics(X)

    @abstractmethod
    def compute_statistics(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Compute and return normalization statistics for the given data X.

        Args:
            X (np.ndarray): The data to compute statistics from. (n_samples, *features)

        Returns:
            dict[str, np.ndarray]: The computed statistics, each broadcastable to (1, *features).

        """
        raise NotImplementedError

    @abstractmethod
    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize the data x.

        Args:
            x (np.ndarray): The data to normalize. (..., *features)

        Returns:
            np.ndarray: The normalized data. Same shape as x.

        """
        raise NotImplementedError()

    @abstractmethod
    def unnormalize(self, x: np.ndarray) -> np.ndarray:
        """Unnormalize the data x.

        Args:
            x (np.ndarray): The data to unnormalize. (..., *features)

        Returns:
            np.ndarray: The unnormalized data. Same shape as x.

        """
        raise NotImplementedError()


class GaussianNormalizer(BaseNormalizer):
    """Normalizes to zero mean and unit variance."""

    def compute_statistics(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Compute the mean and standard deviation of the data X.

        This computes the mean and standard deviation of the data X, which are used to normalize the data.
        If the standard deviation is zero for a dimension, it is set to 1 to avoid division by zero.

        Args:
            X (np.ndarray): The data to compute the statistics of. (n_samples, *features)

        Returns:
            dict[str, np.ndarray]: The computed statistics, "means" (*features) and "stds" (*features).

        """
        # We use np.float128 to avoid overflow/underflow issues when computing mean and std. Arrays instead of NumPy
        # scalars, so the statistics of 1-D data stay assignable.
        means = np.asarray(np.mean(X, axis=0, dtype=np.float128), dtype=X.dtype)
        stds = np.asarray(np.std(X, axis=0, dtype=np.float128), dtype=X.dtype)
        # For constant dims, we set the std to 1 to avoid division by zero.
        stds[stds == 0.0] = 1.0
        return {"means": means, "stds": stds}

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize the data x.

        Args:
            x (np.ndarray): The data to normalize. (..., *features)

        Returns:
            np.ndarray: The normalized data. Same shape as x.

        """
        return (x - self.statistics["means"]) / self.statistics["stds"]

    def unnormalize(self, x: np.ndarray) -> np.ndarray:
        """Unnormalize the data x.

        Args:
            x (np.ndarray): The data to unnormalize. (..., *features)

        Returns:
            np.ndarray: The unnormalized data. Same shape as x.

        """
        return x * self.statistics["stds"] + self.statistics["means"]


class LimitsNormalizer(BaseNormalizer):
    """Normalizes to the range [min_value, max_value]."""

    def __init__(self, min_value: float = -1.0, max_value: float = 1.0) -> None:
        """Initialize the normalization class.

        Args:
            min_value (float): The minimum value of the range.
            max_value (float): The maximum value of the range.

        """
        super().__init__()
        self.norm_min = min_value
        self.norm_max = max_value

    def compute_statistics(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Compute the min and max of the data X.

        This computes the minimum and maximum of the data X, which are used to normalize the data.
        If the maximum and minimum are equal for a dimension, we lower the minimum and raise the maximum by 1/2 to avoid
        division by zero.

        Args:
            X (np.ndarray): The data to compute the statistics of. (n_samples, *features)

        Returns:
            dict[str, np.ndarray]: The computed statistics, "mins" (*features) and "maxs" (*features).

        """
        # Arrays instead of NumPy scalars, so the statistics of 1-D data stay assignable.
        mins = np.asarray(np.min(X, axis=0))
        maxs = np.asarray(np.max(X, axis=0))
        degenerate_dims = maxs == mins
        mins[degenerate_dims] = mins[degenerate_dims] - 1 / 2
        maxs[degenerate_dims] = maxs[degenerate_dims] + 1 / 2
        return {"mins": mins, "maxs": maxs}

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize the data x to the range [min_value, max_value].

        Args:
            x (np.ndarray): The data to normalize. (..., *features)

        Returns:
            np.ndarray: The normalized data. Same shape as x.

        """
        m = self.norm_max - self.norm_min
        b = self.statistics["maxs"] * self.norm_min - self.statistics["mins"] * self.norm_max
        return (m * x + b) / (self.statistics["maxs"] - self.statistics["mins"])

    def unnormalize(self, x: np.ndarray) -> np.ndarray:
        """Unnormalize the data x from the range [min_value, max_value] to the original range.

        Args:
            x (np.ndarray): The data to unnormalize. (..., *features)

        Returns:
            np.ndarray: The unnormalized data. Same shape as x.

        """
        m = (self.statistics["maxs"] - self.statistics["mins"]) / (self.norm_max - self.norm_min)
        b = (self.statistics["mins"] * self.norm_max - self.statistics["maxs"] * self.norm_min) / (
            self.norm_max - self.norm_min
        )
        return m * x + b


class FixedValueNormalizer(BaseNormalizer):
    """Normalizes by a fixed factor."""

    def __init__(self, value: float = 1.0) -> None:
        """Initialize the normalization class.

        Args:
            value (float): The value to normalize by.

        """
        super().__init__()
        self.value = value

    def compute_statistics(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """We don't need to compute any statistics for a fixed value normalizer.

        Args:
            X (np.ndarray): The data to compute the statistics of. (n_samples, *features)

        Returns:
            dict[str, np.ndarray]: The computed statistics, an empty dict.

        """
        return {}

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize the data x by the value.

        Args:
            x (np.ndarray): The data to normalize. (..., *features)

        Returns:
            np.ndarray: The normalized data. Same shape as x.

        """
        return x / self.value

    def unnormalize(self, x: np.ndarray) -> np.ndarray:
        """Unnormalize the data x by the value.

        Args:
            x (np.ndarray): The data to unnormalize. (..., *features)

        Returns:
            np.ndarray: The unnormalized data. Same shape as x.

        """
        return x * self.value
