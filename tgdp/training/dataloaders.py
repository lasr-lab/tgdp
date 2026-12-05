"""Data loaders for training."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
from tensordict import TensorDict

from ..agent.base_agent import BaseAgent
from ..datasets import BaseDataset
from ..models.diffusion_guidance import TemperatureGuidedDiffusionGuidance


def make_train_dataloader(
    dataset: BaseDataset,
    agent: BaseAgent,
    batch_size: int,
    n_batches: int,
    num_workers: int,
    pin_memory: bool,
) -> torch.utils.data.DataLoader:
    """Return the data loader that trains the agent.

    Windows are drawn uniformly, or by temperature if the planner's guidance has temperature_tilt "sampling", and
    fetched as whole batches.

    Args:
        dataset (BaseDataset): The training dataset.
        agent (BaseAgent): The agent to train.
        batch_size (int): The batch size.
        n_batches (int): The number of batches per epoch.
        num_workers (int): The number of worker processes.
        pin_memory (bool): Whether to pin the batches in memory.

    Returns:
        torch.utils.data.DataLoader: The data loader.

    Raises:
        ValueError: If temperature sampling is combined with a horizon below 2, since the policy transitions are
            taken from the first two steps of the uniformly drawn policy windows.

    """
    planner = getattr(agent, "planner", None)
    guidance = getattr(getattr(planner, "diffusion_process", None), "diffusion_guidance", None)
    if isinstance(guidance, TemperatureGuidedDiffusionGuidance) and guidance.temperature_tilt == "sampling":
        if dataset.horizon < 2:
            raise ValueError("Temperature sampling needs a horizon of at least 2.")
        batch_dataset = TemperatureBatchDataset(dataset)
        batch_sampler = TemperatureBatchSampler(dataset, guidance, batch_size, n_batches)
    else:
        batch_dataset = BatchDataset(dataset)
        sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=n_batches * batch_size)
        batch_sampler = torch.utils.data.BatchSampler(sampler, batch_size, drop_last=False)
    return torch.utils.data.DataLoader(
        batch_dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_collate_batch,
    )


def window_values(dataset: BaseDataset) -> np.ndarray:
    """Return the normalized Monte Carlo return at the start of every window of the dataset.

    Args:
        dataset (BaseDataset): The dataset.

    Returns:
        np.ndarray: The value of every window. (windows,)

    """
    idx = np.asarray(dataset.indices)
    mc_returns = np.asarray(dataset.data.get_field("mc_returns"))[idx[:, 0], idx[:, 1]].reshape(len(idx), -1)[:, :1]
    return dataset.normalizers["mc_returns"].normalize(mc_returns)[:, 0].astype(np.float64)


class TemperatureBatchSampler(torch.utils.data.Sampler):
    """Sample batches of windows in proportion to exp(T V) for the training temperatures T of a TGDP guidance.

    Every batch has one temperature T, drawn like the guidance draws it, centered on its base temperature, and a number
    of unbiased samples at the base temperature (binomial with the "sample" unbiased_loss_assignment, otherwise
    all of them with probability unbiased_loss_probability). The window of a sample at temperature T is drawn with
    probability proportional to exp(T V), with V the normalized Monte Carlo return at the start of the window, and every
    sample also gets a uniformly drawn window for the policy.
    """

    def __init__(
        self,
        dataset: BaseDataset,
        guidance: TemperatureGuidedDiffusionGuidance,
        batch_size: int,
        n_batches: int,
    ) -> None:
        """Initialize the batch sampler.

        Args:
            dataset (BaseDataset): The training dataset.
            guidance (TemperatureGuidedDiffusionGuidance): The guidance whose temperature distribution is sampled.
            batch_size (int): The batch size.
            n_batches (int): The number of batches per epoch.

        """
        self.dataset = dataset
        self.guidance = guidance
        self.batch_size = batch_size
        self.n_batches = n_batches

    def __len__(self) -> int:
        """Return the number of batches per epoch."""
        return self.n_batches

    def __iter__(self) -> Iterator[list[tuple[int, int, float]]]:
        """Yield the (window, policy window, temperature) triples of the batches of one epoch."""
        g = self.guidance
        # The windows are drawn on the CPU, where torch.multinomial is deterministic.
        values = torch.as_tensor(window_values(self.dataset))
        for _ in range(self.n_batches):
            if g.discrete_temperature_distribution:
                temperature = float(
                    np.random.choice(
                        [
                            g.temperature_base + g.max_temperature,
                            g.temperature_base,
                            g.temperature_base - g.max_temperature,
                        ]
                    )
                )
            else:
                temperature = g.temperature_base + g.max_temperature * (2 * np.random.random() - 1)
            if g.unbiased_loss_assignment == "sample":
                n_base = np.random.binomial(self.batch_size, g.unbiased_loss_probability)
            else:
                n_base = self.batch_size * int(np.random.random() < g.unbiased_loss_probability)
            temperatures = [g.temperature_base] * n_base + [temperature] * (self.batch_size - n_base)
            windows = []
            for t, n in ((g.temperature_base, n_base), (temperature, self.batch_size - n_base)):
                if t == 0:
                    windows += torch.randint(len(values), (n,)).tolist()
                elif n > 0:
                    logits = t * values
                    windows += torch.multinomial(torch.exp(logits - logits.max()), n, replacement=True).tolist()
            policy_windows = torch.randint(len(values), (self.batch_size,)).tolist()
            yield list(zip(windows, policy_windows, temperatures, strict=True))


class BatchDataset(torch.utils.data.Dataset):
    """Dataset that returns the windows of a batch of dataset indices as one batch."""

    def __init__(self, dataset: BaseDataset) -> None:
        """Initialize the dataset.

        Args:
            dataset (BaseDataset): The dataset of the windows.

        """
        self.dataset = dataset
        self.fetch = BatchFetcher(dataset)

    def __len__(self) -> int:
        """Return the number of windows."""
        return len(self.dataset)

    def __getitems__(self, indices: list[int]) -> TensorDict:
        """Return the batch of the given dataset indices."""
        return self.fetch(np.array(indices))


class TemperatureBatchDataset(BatchDataset):
    """Dataset that returns whole batches for (window, policy window, temperature) triples.

    A batch holds the entries of the windows, their temperatures under "temperature" (batch, 1), and the first
    transition of the policy windows under "policy/observations", "policy/next_observations" and "policy/actions".
    """

    def __getitems__(self, items: list[tuple[int, int, float]]) -> TensorDict:
        """Return the batch of the given triples."""
        batch = self.fetch(np.array([window for window, _, _ in items]))
        policy = self.fetch(np.array([window for _, window, _ in items]))
        batch["temperature"] = torch.tensor([[t] for _, _, t in items], dtype=torch.float32)
        batch["policy/observations"] = policy["observations"][:, 0]
        batch["policy/next_observations"] = policy["observations"][:, 1]
        batch["policy/actions"] = policy["actions"][:, 0]
        return batch


class BatchFetcher:
    """Fetch the windows of a batch from the numpy datastore at once with vectorized indexing.

    The batches hold the entries of BaseDataset.__getitem__ for every window.
    """

    def __init__(self, dataset: BaseDataset) -> None:
        """Initialize the fetcher.

        Args:
            dataset (BaseDataset): The dataset.

        """
        self.dataset = dataset
        self._indices = np.asarray(dataset.indices)

    def __call__(self, idx: np.ndarray) -> TensorDict:
        """Return the windows of the given dataset indices as one batch."""
        ds = self.dataset
        store = ds.data
        indices = self._indices[idx]
        episode, start = indices[:, 0], indices[:, 1]
        steps = start[:, None] + np.arange(ds.horizon) * ds.jump_step_stride  # (batch, horizon)
        data = {k: v[episode[:, None], steps] for k, v in store.data.items()}
        for k in ds.normalizers:
            data[k] = ds.normalizers[k].normalize(data[k])
        data["padding"] = steps >= store.episode_lengths[episode][:, None]
        return TensorDict.from_dict(data, batch_size=torch.Size([len(idx)]))


def _collate_batch(batch: object) -> object:
    """Return the batch, which BatchDataset already collated."""
    return batch
