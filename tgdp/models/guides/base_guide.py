"""Base class for guidance models.

Guidance models are supposed to implement both classifier and classifier-free guidance modes.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import torch
from tensordict import TensorDict

from ...networks.guides.base_guide_net import BaseGuideNet
from ...utils.extra_inputs import concat_extra_inputs
from ..losses import BaseLoss

logger = logging.getLogger(__name__)


class BaseGuide(torch.nn.Module, ABC):
    """Base class for guidance models.

    Guidance models are supposed to implement both classifier and classifier-free guidance modes. A guide is trained
    with the diffusion model and answers three questions: the value of a training sample (training_value), the
    prediction of its network for a plan at inference (predict_value, and its gradients for classifier guidance), and
    the value classifier-free guidance conditions on at inference (cfg_target).

    A subclass needs to implement the following methods:
    - `_training_value`: Compute the value of the given sample during training. This may simply use the information in
        the batch (e.g., when the value is the reward) or use the network (e.g., for the Bellman value). This is used
        during training. It may be called from the loss function of the guide or from the diffusion model (e.g.,
        for weight computation in temperature-guided diffusion).
    - `_loss`: Compute the loss of the model with the current mini-batch. The noise level may be None if the model is
        trained without noise conditioning. The 'loss' method calls this method with the appropriate noise.

    Optionally, a subclass may override the following methods:
    - `_predict_value`: Predicts the value based on the input sample and noise level. The noise level may be None
        if the model is trained without noise conditioning. The 'predict_value' method calls this method with the
        appropriate noise. Per default, this method returns the output of the network. If needed, additional processing
        steps such as summing over the features or applying a non-linearity can be added here. This is used for example
        to get the value of the guide network when doing Monte Carlo sample selection.
    - `cfg_target`: Returns the target value for the guidance model to condition on at inference time. Per default,
        this is cfg_target_value. This should not use the network, but may use statistics. These are used as targets
        for classifier-free guidance.
    - `gradients`: Returns the gradients of the guidance model with respect to the input sample. For this, we need to
        use the (noise-conditional) network and backprop through it. Per default, this returns the gradients wrt. the
        output of the _predict_value method. If needed, additional processing steps such as masking part of the
        gradients may be added here. This is used for classifier guidance.


    Do not override the 'loss', 'predict_value', 'training_value', or 'has_network' methods.
    """

    def __init__(
        self,
        noise_conditional: bool,
        network: BaseGuideNet | None = None,
        loss_fn: BaseLoss | None = None,
        cfg_target_value: float | None = None,
    ) -> None:
        """Initialize the base guidance model.

        Args:
            noise_conditional (bool): Whether the network is noise-conditional. If True, it is trained on and predicts
                the values of noisy samples at their noise level and provides the gradients of classifier guidance;
                if False, it is trained on and predicts the values of clean samples. The network needs to support the
                chosen mode.
            network (BaseGuideNet | None): The guide network.
            loss_fn (BaseLoss | None): The loss function of the guide network.
            cfg_target_value (float | None): The value classifier-free guidance conditions on at inference.

        """
        assert (network is None and loss_fn is None) or (network is not None and loss_fn is not None), (
            "Either both network and loss_fn must be provided, or neither."
        )
        super().__init__()

        # The network and loss function to be used for guidance.
        self.network = network
        self.loss_fn = loss_fn

        # Whether the network is noise-conditional (for CG) or not (for CFG).
        self.noise_conditional = noise_conditional

        # The value classifier-free guidance conditions on.
        self.cfg_target_value = cfg_target_value

    ###### Used at inference time ######
    def predict_value(
        self,
        noisy_sample: torch.Tensor,
        c_noise: torch.Tensor,
        extra_inputs: TensorDict | None = None,
    ) -> torch.Tensor:
        """Predict value for the guidance model.

        Predicts the value using the network based on the input sample and noise level. Depending on the training mode,
        this calls '_predict_value' with the appropriate noise level or None. This is used for example to get the
        value of the guide network when doing Monte Carlo sample selection.

        Args:
            noisy_sample (torch.Tensor): The noisy input sample. (batch, [time], *features)
            c_noise (torch.Tensor): The noise conditioning c_noise. (1/b, 1, 1).
            extra_inputs (TensorDict | None): Additional inputs for the model. Defaults to None.

        Returns:
            torch.Tensor: The predicted value based on the input sample and noise level. (batch, 1)

        """
        c_noise_for_network = c_noise if self.noise_conditional else None
        return self._predict_value(noisy_sample, c_noise_for_network, extra_inputs)

    def _predict_value(
        self,
        noisy_or_clean_sample: torch.Tensor,
        c_noise_or_none: torch.Tensor | None,
        extra_inputs: TensorDict | None,
    ) -> torch.Tensor:
        """Predict value for the guidance model.

        Predicts the value based on the input sample and noise level. The noise level may be None if the model is
        trained without noise conditioning. The 'predict_value' method calls this with appropriate noise.
        Per default, this method returns the output of the network. If needed, additional processing steps such as
        summing over the features or applying a non-linearity can be added here. This is used for example to get the
        value of the guide network when doing Monte Carlo sample selection.

        Args:
            noisy_or_clean_sample (torch.Tensor): The input to the network. If we use noise-conditional networks, this
                is the noisy sample. If not, this is the original sample. (batch, [time], *features)
            c_noise_or_none (torch.Tensor | None): Noise conditioning (1/b, 1, 1). None for noise-free.
            extra_inputs (TensorDict): Additional inputs for the model. Defaults to None.

        Returns:
            torch.Tensor: The predicted value based on the input sample and noise level. (batch, 1)

        """
        assert self.network is not None, (
            "You called the predict_value function of a guide that is not trained. This should not happen."
        )
        return self.network(noisy_or_clean_sample, c_noise_or_none, concat_extra_inputs(extra_inputs))

    def cfg_target(
        self,
        sample_shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return the target value for conditioning in CFG.

        Returns the target value for the guidance model to condition on at inference time. This should
        return a static target value for the guidance model. Per default this returns cfg_target_value. This should
        not use the network, but may use statistics. These values are used as targets for classifier-free guidance.

        Args:
            sample_shape (tuple[int, ...]): The shape of the sample tensor. (batch, [time], *features)
            device (torch.device): The device of the target value tensor.
            dtype (torch.dtype): The dtype of the target value tensor.

        Returns:
            torch.Tensor: The target value tensor. (batch, 1)

        Raises:
            ValueError: If cfg_target_value is not set.

        """
        if self.cfg_target_value is None:
            raise ValueError(f"{type(self).__name__} has no cfg_target_value to condition classifier-free guidance on.")
        return self.cfg_target_value * torch.ones((sample_shape[0], 1), device=device, dtype=dtype)

    def gradients(
        self,
        noisy_sample: torch.Tensor,
        c_noise: torch.Tensor,
        extra_inputs: TensorDict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the gradients of the guidance model with respect to the input sample.

        Returns the gradients of the guidance model with respect to the input sample. For this, we need to
        use the (noise-conditional) network and backprop through it. Per default, this returns the gradients wrt. the
        output of the predict_value method. If needed, additional processing steps such as masking part of the
        gradients may be added here. This is used for classifier guidance.

        Args:
            noisy_sample (torch.Tensor): The noisy input sample. (batch, [time], *features)
            c_noise (torch.Tensor): The noise conditioning c_noise. (1/b, 1, 1).
            extra_inputs (TensorDict | None): Additional inputs for the model. Defaults to None.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - value: Predicted value from the guidance model. (batch, 1)
                - gradients: Gradients of the guidance output w.r.t. the input sample. (batch, [time], *features)

        """
        assert self.network is not None, "You are trying to call gradients on a guide without a model."
        assert self.noise_conditional, (
            "You are trying to call gradients on a guide that is not trained in noise-conditional mode. "
            "This should not happen."
        )

        # Compute gradients w.r.t. a detached copy of the noisy sample.
        noisy_sample = noisy_sample.detach().requires_grad_()
        y = self.predict_value(noisy_sample, c_noise, extra_inputs)
        grad = torch.autograd.grad([y.sum()], [noisy_sample])[0]
        return y, grad

    ###### Used at training time ######
    def has_network(self) -> bool:
        """Return whether the guide has a network, which is trained with the diffusion model."""
        return self.network is not None

    def training_value(
        self,
        sample: torch.Tensor,
        c_noise: torch.Tensor,
        extra_inputs: TensorDict | None,
        batch: TensorDict,
    ) -> torch.Tensor:
        """Compute the value of the given sample during training.

        Compute the value of the given sample during training. This may simply use the information in the batch (e.g.,
        when the value is the reward) or use the network (e.g., for the Bellman value). This is used during training.
        It may be called from the loss function of the guide or from the diffusion model (e.g., for weight computation
        in temperature-guided diffusion).

        Args:
            sample (torch.Tensor): The sample passed by the caller. The diffusion guidance passes the network input
                of the clean training sample. (batch, [time], *features)
            c_noise (torch.Tensor): The noise conditioning of the sample; the diffusion guidance passes the lowest noise
                level of the diffusion process. Only noise-conditional guides use it. (1/b, 1, 1).
            extra_inputs (TensorDict): Additional inputs for the model. Defaults to None.
            batch (TensorDict): TensorDict containing the current mini-batch.

        Returns:
            torch.Tensor: The value of the given sample during training. (batch, 1)

        """
        c_noise_for_network = c_noise if self.noise_conditional else None
        return self._training_value(sample, c_noise_for_network, extra_inputs, batch)

    @abstractmethod
    def _training_value(
        self,
        sample: torch.Tensor,
        c_noise_or_none: torch.Tensor | None,
        extra_inputs: TensorDict | None,
        batch: TensorDict,
    ) -> torch.Tensor:
        """Compute the value of the given sample during training.

        This method is used to compute the value of the given sample during training. It is called by the
        'training_value' method. It is implemented by subclasses.

        Args:
            sample (torch.Tensor): The sample passed by the caller. The diffusion guidance passes the network input
                of the clean training sample. (batch, [time], *features)
            c_noise_or_none (torch.Tensor | None): Noise conditioning (1/b, 1, 1). None for noise-free.
            extra_inputs (TensorDict): Additional inputs for the model. Defaults to None.
            batch (TensorDict): TensorDict containing the current mini-batch.

        """
        raise NotImplementedError

    def loss(
        self,
        noisy_sample: torch.Tensor,
        sample: torch.Tensor,
        c_noise: torch.Tensor,
        extra_inputs: TensorDict | None,
        batch: TensorDict,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the loss of the model with the current mini-batch.

        This computes the loss by calling the '_loss' function providing the c_noise or None, depending on the training
        mode. When conditioning on noise, we pass the c_noise; otherwise we pass None.

        Args:
            noisy_sample (torch.Tensor): The noisy sample used as input to the network when conditioning on noise.
                This is scaled and conditioned. (batch, [time], *features)
            sample (torch.Tensor): The network input of the clean sample, used when not conditioning on noise (for
                EDM c_in * x at sigma 0). (batch, [time], *features)
            c_noise (torch.Tensor): The noise_level. (1/b, 1, 1).
            extra_inputs (TensorDict): Additional inputs for the model.
            batch (TensorDict): TensorDict containing the current mini-batch.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - loss: Loss value. ()
                - info: TensorDict containing additional information.

        """
        assert self.network is not None, "You called the loss function of a guide that is not trained."

        # If we use noise-conditional networks, we call the network with the noisy sample and c_noise.
        # If not, we call it with the original sample and c_noise_or_none = None.
        return self._loss(
            # Network inputs for value prediction.
            noisy_or_clean_sample=noisy_sample if self.noise_conditional else sample,
            c_noise_or_none=c_noise if self.noise_conditional else None,
            extra_inputs=extra_inputs,
            batch=batch,
        )

    @abstractmethod
    def _loss(
        self,
        # Network inputs for value prediction.
        noisy_or_clean_sample: torch.Tensor,
        c_noise_or_none: torch.Tensor | None,
        extra_inputs: TensorDict | None,
        batch: TensorDict,
    ) -> tuple[torch.Tensor, TensorDict]:
        """Compute the loss of the given sample.

        Compute the loss of the model with the current mini-batch. The noise level may be None if the model is
        trained without noise conditioning. The 'loss' method calls this method with the appropriate noise. Needs to be
        implemented by subclasses.

        Args:
            noisy_or_clean_sample (torch.Tensor): The input to the network. If we use noise-conditional networks, this
                is the noisy sample. If not, this is the original sample. (batch, [time], *features)
            c_noise_or_none (torch.Tensor | None): Noise level when conditioning; None for noise-free. (1/b, 1, 1).
            extra_inputs (TensorDict | None): Additional inputs for the model.
            batch (TensorDict): Batch data as a TensorDict.

        Returns:
            tuple[torch.Tensor, TensorDict]:
                - loss: Loss value. ()
                - info: TensorDict containing additional information.

        """
        raise NotImplementedError
