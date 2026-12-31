r"""Trainable dense feature-to-parameter network."""

import torch

from .base import BaseInputModule


class FeedForwardNet(BaseInputModule):
    r"""Map features to raw parameters through dense hidden layers.

    Parameters
    ----------
    input_size : int
        Number of input features.
    output_size : int
        Number of raw distribution parameters.
    hidden_sizes : sequence of int, default=[]
        Hidden layer widths; the default has no hidden layers.
    hidden_activation : callable, default=torch.nn.ReLU
        Zero-argument constructor called for each hidden activation.
    output_activation : callable, optional
        Zero-argument constructor for an optional output activation.
    batch_norm : bool, default=False
        Add batch normalization before each hidden activation.
    dropout : float, default=0.0
        Dropout probability after each hidden activation.

    Attributes
    ----------
    layers : torch.nn.Sequential
        Registered linear, normalization, activation, and dropout layers.

    Notes
    -----
    Each hidden block is linear, optional batch normalization, activation,
    then optional dropout. The final linear layer has only the optional
    output activation. With no hidden layers, this is a single linear map.
    Device and tensor contracts are described in the survcraft.inputs package.
    """
    def __init__(
        self,
        input_size,
        output_size,
        hidden_sizes=[],
        hidden_activation=torch.nn.ReLU,
        output_activation=None,
        batch_norm=False,
        dropout=0,
        # precision=torch.float32,
    ):
        r"""Initialize the feature map and its registered state.

        See Also
        --------
        FeedForwardNet : Constructor parameters.
        """
        super().__init__(input_size, output_size)
        layers = []
        for n, io_sizes in enumerate(
            zip([input_size, *hidden_sizes], [*hidden_sizes, output_size])
        ):
            layers.append(torch.nn.Linear(*io_sizes))
            if n < len(hidden_sizes):  # hidden layer
                if batch_norm:
                    layers.append(torch.nn.BatchNorm1d(io_sizes[1]))
                layers.append(hidden_activation())
                if dropout > 0:
                    layers.append(torch.nn.Dropout(dropout))
            else:  # output layer
                if output_activation is not None:
                    layers.append(output_activation())
        self.layers = torch.nn.Sequential(*layers)

    def forward(self, X):
        r"""Map a feature batch to unconstrained distribution parameters.

        Parameters
        ----------
        X : torch.Tensor, shape (n_samples, input_size)
            Floating features on the module device.

        Returns
        -------
        torch.Tensor, shape (n_samples, output_size)
            Raw parameter values, before distribution transformations.
        """
        return self.layers(X)
