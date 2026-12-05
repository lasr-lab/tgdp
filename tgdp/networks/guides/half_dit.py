"""Half Diffusion Transformer (DiT) Classifier Network.

This network predicts values of (noisy) trajectories, e.g. for guidance.
Adapted from https://github.com/CleanDiffuserTeam/CleanDiffuser/blob/8cc60d410e365e04cb3838e7c42e0c45f72e85b1/cleandiffuser/nn_diffusion/dit.py
The output head, a linear layer on the features of the first timestep, follows the DVHorizonCritic of Lu et
al. (Diffusion Veteran) in
https://github.com/CleanDiffuserTeam/CleanDiffuser/blob/24ed3b86c9bb5b02a3f75ef7680831ec217560fc/cleandiffuser/utils/building_blocks.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from ...utils.extra_inputs import get_condition
from ...utils.tensor_utils import global_c_noise
from ..embeddings import BaseEmbedding, SinusoidalProjection
from ..layers.transformer import DiTBlock
from .base_guide_net import BaseGuideNet


class HalfDiT(BaseGuideNet):
    """Half Diffusion Transformer (DiT) Classifier Network.

    This class implements a 1D Transformer-based architecture that predicts a value for a (noisy) trajectory.

    """

    def __init__(
        self,
        input_size: int,
        out_size: int,
        sigma_embedding: BaseEmbedding | None,
        global_condition_embedding: BaseEmbedding | None,
        hidden_size: int = 384,
        n_heads: int = 6,
        depth: int = 12,
        dropout: float = 0.0,
    ) -> None:
        """Initialize the HalfDiT value network.

        Args:
            input_size (int): Input dimension.
            out_size (int): Output dimension.
            sigma_embedding (BaseEmbedding | None): Sigma embedding module. None for a network that is not
                noise-conditional.
            global_condition_embedding (BaseEmbedding | None): Global condition embedding module. None for no global
                condition.
            hidden_size (int): Hidden size of the transformer.
            n_heads (int): Number of attention heads.
            depth (int): Number of transformer blocks.
            dropout (float): Dropout rate.

        """
        super().__init__()

        # Embed sigma and global conditions from extra_inputs.
        condition_size = 0
        if sigma_embedding is not None:
            self.sigma_embedding = sigma_embedding
            condition_size = sigma_embedding.embedding_size
        if global_condition_embedding is not None:
            self.global_condition = global_condition_embedding
            if sigma_embedding is not None:
                assert self.sigma_embedding.embedding_size == self.global_condition.embedding_size, (
                    "sigma_embedding and global_condition_embedding must have the same embedding size."
                )
            else:
                condition_size = global_condition_embedding.embedding_size

        # Condition projection of the summed sigma and condition embeddings to the hidden size.
        projected_condition_size = 0
        if condition_size != 0:
            self.condition_projection = nn.Sequential(
                nn.Linear(condition_size, hidden_size), nn.Mish(), nn.Linear(hidden_size, hidden_size), nn.Mish()
            )
            projected_condition_size = hidden_size

        # Transformer Positional Embedding.
        self.positional_embedding = SinusoidalProjection(hidden_size)
        self.pos_emb_cache = None

        # Input Projection.
        self.input_projection = nn.Linear(input_size, hidden_size)

        # Transformer Layers
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_size, n_heads, projected_condition_size, dropout) for _ in range(depth)]
        )

        # Final Layer.
        self.final_layer = nn.Linear(hidden_size, out_size)

        # Initialize weights.
        self.initialize_weights()

    def initialize_weights(self) -> None:
        """Initialize the weights of the transformer layers, embedding modules, and output layers."""

        # Initialize transformer layers:
        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize time step embedding MLP:
        if hasattr(self, "sigma_embedding") and self.sigma_embedding is not None:
            for module in self.sigma_embedding.modules():
                if isinstance(module, nn.Linear):
                    torch.nn.init.xavier_uniform_(module.weight)
                    torch.nn.init.constant_(module.bias, 0)

        # Initialize global condition embedding MLP:
        if hasattr(self, "global_condition") and self.global_condition is not None:
            for module in self.global_condition.modules():
                if isinstance(module, nn.Linear):
                    torch.nn.init.xavier_uniform_(module.weight)
                    torch.nn.init.constant_(module.bias, 0)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            if hasattr(block, "adaLN_modulation") and block.adaLN_modulation is not None:
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Initialize the output layer:
        nn.init.xavier_uniform_(self.final_layer.weight)
        nn.init.constant_(self.final_layer.bias, 0)

    def forward(
        self,
        noisy_sample: torch.Tensor,
        c_noise_or_none: torch.Tensor | None,
        extra_inputs: TensorDict | None = None,
    ) -> torch.Tensor:
        """Predict the value of a (noisy) trajectory.

        Args:
            noisy_sample (torch.Tensor): Noisy sample input. (batch, horizon, input_size)
            c_noise_or_none (torch.Tensor | None): Noise conditioning. (1/b, 1, 1). None for noise-free.
            extra_inputs (TensorDict | None): Extra inputs for the model.

        Returns:
            torch.Tensor: Output of the model. (batch, out_size)

        """
        x = noisy_sample  # (batch, horizon, input_size)

        # Positional Embeddings.
        if (
            self.pos_emb_cache is None
            or self.pos_emb_cache.shape[0] != x.shape[1]
            or self.pos_emb_cache.device != x.device
            or self.pos_emb_cache.dtype != x.dtype
        ):
            self.pos_emb_cache = (
                self.positional_embedding(torch.arange(x.shape[1], device=x.device).unsqueeze(-1))
                .detach()
                .to(dtype=x.dtype)
            )  # (horizon, hidden_size)

        # Embed input and add positional embeddings.
        x = self.input_projection(x) + self.pos_emb_cache[None,]  # (batch, horizon, hidden_size)

        # Embed c_noise.
        if (c_noise_or_none is not None) != hasattr(self, "sigma_embedding"):
            raise ValueError(
                "HalfDiT needs a noise conditioning exactly if it has a sigma_embedding, got "
                f"{'one' if c_noise_or_none is not None else 'none'}."
            )
        global_feature = None
        if c_noise_or_none is not None:
            # (batch/1, sigma_embedding_size)
            global_feature = self.sigma_embedding(global_c_noise(c_noise_or_none, "HalfDiT"))

        # Global condition embedding.
        global_condition = get_condition(extra_inputs, "global_condition", hasattr(self, "global_condition"), "HalfDiT")
        if global_condition is not None:
            global_condition = self.global_condition(global_condition)  # (batch, global_condition_size)
            if global_feature is not None:
                global_feature = global_feature + global_condition  # (batch, condition_size)
            else:
                global_feature = global_condition

        # Condition projection.
        if global_feature is not None:
            global_feature = self.condition_projection(global_feature)  # (batch, hidden_size)

        # Transformer blocks.
        for block in self.blocks:
            x = block(x, global_feature)  # (batch, horizon, hidden_size)

        # Final layer on the features of the first timestep.
        x = self.final_layer(x)  # (batch, horizon, out_size)
        return x[:, 0, :]  # (batch, out_size)
