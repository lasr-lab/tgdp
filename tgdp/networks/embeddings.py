"""A collection of embedding classes for use in neural network architectures.

Features embeddings for the noise level, position, and conditions.

Adapted from Scheikl et al. - Movement Primitive Diffusion
https://github.com/ScheiklP/movement-primitive-diffusion/blob/main/movement_primitive_diffusion/networks/sigma_embeddings.py
"""

import math
from copy import deepcopy

import torch


class BaseEmbedding(torch.nn.Module):
    """Base class for sigma/position/condition embeddings. These may be static or learning."""

    embedding_size: int  # output size of the embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embeds the input.

        Args:
            x (torch.Tensor): Input tensor containing input values. (batch, 1)

        Returns:
            torch.Tensor: Output tensor after applying the embedding. (batch, embedding_size)

        """
        raise NotImplementedError("This method should be implemented by subclasses.")


class PassThroughEmbedding(BaseEmbedding):
    """Embedding that passes the input through unchanged.

    This embedding simply returns the input tensor as is. The embedding size is the size of the input features.
    """

    def __init__(self, embedding_size: int = 1) -> None:
        """Initialize the PassThroughEmbedding.

        Args:
            embedding_size (int): Size of the input features, which is also the size of the embedding.

        """
        super().__init__()
        self.embedding_size = embedding_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the input tensor unchanged.

        Args:
            x (torch.Tensor): Input tensor. (batch, embedding_size)

        Returns:
            torch.Tensor: The same input tensor. (batch, embedding_size)

        """
        return x


class FourierFeaturesProjection(BaseEmbedding):
    """Fourier features projection.

    Input is projected using Fourier features with random weights.

    Args:
        embedding_size (int): Size of the embedding.
        std (float): Standard deviation of the Gaussian distribution.

    """

    # Frozen random frequencies, stored as a parameter as in the FourierEmbedding of CleanDiffuser.
    weight: torch.nn.Parameter

    def __init__(self, embedding_size: int, std: float = 16.0) -> None:
        """Initialize the FourierFeaturesProjection with the specified embedding size and standard deviation.

        Args:
            embedding_size (int): Size of the embedding. Must be even.
            std (float, optional): Standard deviation of the Gaussian distribution for weight init. Defaults to 16.0.

        """
        super().__init__()
        if embedding_size % 2 != 0:
            raise ValueError(f"FourierFeaturesProjection needs an even embedding size, got {embedding_size}.")
        self.weight = torch.nn.Parameter(torch.randn([embedding_size // 2, 1]) * std, requires_grad=False)
        self.embedding_size = embedding_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed the input tensor using Fourier features.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, 1) or (batch,).

        Returns:
            torch.Tensor: Output tensor after applying the Fourier features embedding, shape (batch, embedding_size).

        """
        if len(x.shape) == 1:
            x = x.unsqueeze(1)
        f = 2 * torch.pi * x @ self.weight.T
        return torch.cat([f.cos(), f.sin()], dim=-1)


class FourierFeaturesEmbedding(BaseEmbedding):
    """Fourier features embedding.

    Input is embedded using Fourier features, and then passed through a
    linear layer, a non-linearity, and another linear layer.

    Args:
        embedding_size (int): Size of the embedding.
        std (float): Standard deviation of the Gaussian distribution.

    """

    def __init__(self, embedding_size: int, std: float = 16.0) -> None:
        """Initialize the FourierFeaturesEmbedding with the specified embedding size and standard deviation.

        Args:
            embedding_size (int): Size of the embedding. embedding_size // 4 must be even, e.g. a multiple of 8.
            std (float, optional): Standard deviation of the Gaussian distribution for weight init. Defaults to 16.0.

        """
        super().__init__()
        if (embedding_size // 4) % 2 != 0:
            raise ValueError(f"FourierFeaturesEmbedding needs an even embedding_size // 4, got {embedding_size}.")
        self.embedding_size = embedding_size
        self.embed = torch.nn.Sequential(
            FourierFeaturesProjection(embedding_size=embedding_size // 4, std=std),
            torch.nn.Linear(embedding_size // 4, embedding_size),
            torch.nn.Mish(),
            torch.nn.Linear(embedding_size, embedding_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the FourierFeaturesEmbedding.

        Args:
            x (torch.Tensor): Input tensor to be embedded. (batch, 1)

        Returns:
            torch.Tensor: Output tensor after applying the Fourier features embedding. (batch, embedding_size)

        """
        return self.embed(x.squeeze(-1))


class MLPEmbedding(BaseEmbedding):
    """MLP embedding.

    Input is embedded using a multi-layer perceptron. Input size defaults to 1, but can be set to any value.
    Consists of a linear layer to the embedding size, hidden_layers linear layers of size
    embedding_size * hidden_size_factor, each followed by the non-linearity, and a linear output layer.

    Args:
        embedding_size (int): Size of the embedding.

    """

    def __init__(
        self,
        embedding_size: int,
        input_size: int = 1,
        hidden_size_factor: int = 2,
        hidden_layers: int = 1,
        activation_fn: torch.nn.Module = torch.nn.Mish(),
    ) -> None:
        """Initialize the MLP Embeddings module.

        Args:
            embedding_size (int): The size of the embedding vector.
            input_size (int, optional): The size of the input vector. Defaults to 1.
            hidden_size_factor (int, optional): The factor by which the hidden layer size is increased. Defaults to 2.
            hidden_layers (int, optional): The number of hidden layers with size embedding_size*hidden_size_factor.
                Without hidden layers, the network is [input_size->embedding_size->embedding_size]. Defaults to 1.
            activation_fn (torch.nn.Module, optional): The activation function to be used. Defaults to torch.nn.Mish().

        """
        super().__init__()
        self.embedding_size = embedding_size
        self.embed = torch.nn.Sequential(
            torch.nn.Linear(input_size, embedding_size),
            deepcopy(activation_fn),
            *[
                torch.nn.Sequential(
                    torch.nn.Linear(
                        embedding_size * (hidden_size_factor if int(i > 0) else 1), embedding_size * hidden_size_factor
                    ),
                    deepcopy(activation_fn),
                )
                for i in range(hidden_layers)
            ],
            torch.nn.Linear(embedding_size * (hidden_size_factor if int(hidden_layers > 0) else 1), embedding_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the embedding.

        Args:
            x (torch.Tensor): Input tensor containing x values. (batch, input_size)

        Returns:
            torch.Tensor: Output tensor after applying the embedding. (batch, embedding_size)

        """
        return self.embed(x)


# From https://github.com/CleanDiffuserTeam/CleanDiffuser/blob/8cc60d410e365e04cb3838e7c42e0c45f72e85b1/cleandiffuser/utils/utils.py
class PositionalProjection(BaseEmbedding):
    """Positional embedding using sinusoidal functions.

    This embedding maps input positions to a higher-dimensional space using
    sinusoidal functions, similar to the positional encodings used in transformer models.

    Args:
        embedding_size (int): Size of the embedding. Must be even.
        max_positions (int, optional): Maximum number of positions. Defaults to 10000.
        endpoint (bool, optional): Whether to use the endpoint in frequency calculation. Defaults to False.

    """

    def __init__(self, embedding_size: int, max_positions: int = 10000, endpoint: bool = False) -> None:
        """Initialize the PositionalProjection.

        Args:
            embedding_size (int): Size of the embedding. Must be even.
            max_positions (int, optional): Maximum number of positions. Defaults to 10000.
            endpoint (bool, optional): Whether to use the endpoint in frequency calculation. Defaults to False.

        """
        super().__init__()
        if embedding_size % 2 != 0:
            raise ValueError(f"PositionalProjection needs an even embedding size, got {embedding_size}.")
        self.embedding_size = embedding_size
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the positional embedding for the input tensor.

        Args:
            x (torch.Tensor): Input tensor of positions, shape (batch, 1).

        Returns:
            torch.Tensor: Positional embedding tensor, shape (batch, embedding_size).

        """
        freqs = torch.arange(start=0, end=self.embedding_size // 2, dtype=x.dtype, device=x.device)
        freqs = freqs / (self.embedding_size // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x * freqs
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x


class PositionalEmbedding(BaseEmbedding):
    """Positional embedding using sinusoidal functions.

    This embedding maps input positions to a higher-dimensional space using
    sinusoidal functions, similar to the positional encodings used in transformer models.
    It then applies a linear layer, a non-linearity, and another linear layer.

    Args:
        embedding_size (int): Size of the embedding. Must be even.
        hidden_size_factor (int, optional): The factor by which the hidden layer size is increased. Defaults to 2.
        max_positions (int, optional): Maximum number of positions. Defaults to 10000.
        endpoint (bool, optional): Whether to use the endpoint in frequency calculation. Defaults to False.

    """

    def __init__(
        self, embedding_size: int, hidden_size_factor: int = 2, max_positions: int = 10000, endpoint: bool = False
    ) -> None:
        """Initialize the PositionalEmbedding.

        Args:
            embedding_size (int): Size of the embedding. Must be even.
            hidden_size_factor (int, optional): The factor by which the hidden layer size is increased. Defaults to 2.
            max_positions (int, optional): Maximum number of positions. Defaults to 10000.
            endpoint (bool, optional): Whether to use the endpoint in frequency calculation. Defaults to False.

        """
        super().__init__()
        self.embedding_size = embedding_size
        self.embed = torch.nn.Sequential(
            PositionalProjection(embedding_size=embedding_size, max_positions=max_positions, endpoint=endpoint),
            torch.nn.Linear(embedding_size, hidden_size_factor * embedding_size),
            torch.nn.Mish(),
            torch.nn.Linear(hidden_size_factor * embedding_size, embedding_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the embedding.

        Args:
            x (torch.Tensor): Input tensor containing input values. (batch, 1)

        Returns:
            torch.Tensor: Output tensor after applying the embedding. (batch, embedding_size)

        """
        return self.embed(x)


class SinusoidalProjection(BaseEmbedding):
    """Sinusoidal projection.

    Input is embedded using sinusoidal projection.

    Args:
        embedding_size (int): Size of the embedding.

    """

    def __init__(self, embedding_size: int) -> None:
        """Initialize the SinusoidalProjection with the specified embedding size.

        Args:
            embedding_size (int): Size of the embedding. Must be even.

        """
        super().__init__()
        if embedding_size % 2 != 0:
            raise ValueError(f"SinusoidalProjection needs an even embedding size, got {embedding_size}.")
        self.embedding_size = embedding_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embeds the input using sinusoidal projection.

        Args:
            x (torch.Tensor): Input tensor containing input values. (batch, 1)

        Returns:
            torch.Tensor: Output tensor after applying the embedding. (batch, embedding_size)

        """
        device = x.device
        half_dim = self.embedding_size // 2
        embedding = math.log(10000) / (half_dim - 1)
        embedding = torch.exp(torch.arange(half_dim, device=device) * -embedding)
        embedding = x * embedding.unsqueeze(0)  # (batch, embedding_size/2)
        embedding = torch.cat((embedding.sin(), embedding.cos()), dim=-1)
        return embedding


class SinusoidalEmbedding(BaseEmbedding):
    """Sinusoidal embedding.

    Input is embedded using sinusoidal projection, and then passed through a
    linear layer, a non-linearity, and another linear layer.
    """

    def __init__(self, embedding_size: int, hidden_size_factor: int = 2) -> None:
        """Initialize the Sinusoidal Embeddings module.

        Args:
            embedding_size (int): The size of the embedding vector.
            hidden_size_factor (int, optional): The factor by which the hidden layer size is increased. Defaults to 2.

        """
        super().__init__()
        self.embedding_size = embedding_size
        self.embed = torch.nn.Sequential(
            SinusoidalProjection(embedding_size=embedding_size),
            torch.nn.Linear(embedding_size, embedding_size * hidden_size_factor),
            torch.nn.Mish(),
            torch.nn.Linear(embedding_size * hidden_size_factor, embedding_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the embedding.

        Args:
            x (torch.Tensor): Input tensor containing input values. (batch, 1)

        Returns:
            torch.Tensor: Output tensor after applying the embedding. (batch, embedding_size)

        """
        return self.embed(x)
