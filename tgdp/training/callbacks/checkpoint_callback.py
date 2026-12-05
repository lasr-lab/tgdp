"""LightningCallback for saving checkpoints."""

from __future__ import annotations

from lightning.pytorch.callbacks import ModelCheckpoint


class NamedModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint whose state key includes the checkpoint file name.

    Several of these callbacks with the same monitor and save interval can be used together.
    """

    @property
    def state_key(self) -> str:
        """Return the key of the callback state, built from the monitor, the save interval and the file name."""
        return self._generate_state_key(
            monitor=self.monitor,
            mode=self.mode,
            every_n_train_steps=self._every_n_train_steps,
            every_n_epochs=self._every_n_epochs,
            train_time_interval=self._train_time_interval,
            filename=self.filename,
        )
