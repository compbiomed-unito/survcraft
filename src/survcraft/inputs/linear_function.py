r"""Fixed affine feature-to-parameter map for simulation."""

import torch

from .base import BaseInputModule


class LinearFunctionInputModule(BaseInputModule):
    r"""Apply a fixed affine map to feature tensors.

    Parameters
    ----------
    input_size : int
        Number of input features.
    output_size : int
        Number of raw distribution parameters.
    mode : {'identity', 'random'}, default='identity'
        Use a rectangular identity matrix or uniform random weights.
    multiplier : float, default=1.0
        Multiply the weight matrix by this value.
    shift : float, default=0.0
        Add this scalar to every output.
    use_first_n_feats : int, optional
        Set weight rows after this many features to zero.
    seed : int, optional
        Seed the local PyTorch generator in random mode.

    Attributes
    ----------
    linear_params : torch.Tensor, shape (input_size, output_size)
        Registered weight buffer, multiplied by multiplier.
    shift : float
        Scalar added to the output.

    Notes
    -----
    Computes :math:`Y=XW+s`. Identity mode uses a rectangular identity
    matrix; random mode uses a local generator and uniform [0, 1) weights.
    Rows after use_first_n_feats are zeroed before applying multiplier.
    Weights are buffers and are not optimized. Unknown modes are not
    validated explicitly and currently fail during construction.
    """
    def __init__(
        self,
        input_size,
        output_size,
        mode="identity",
        multiplier=1.0,
        shift=0.0,
        use_first_n_feats=None,
        seed=None,
    ):
        r"""Initialize the feature map and its registered state.

        See Also
        --------
        LinearFunctionInputModule : Constructor parameters.
        """
        super().__init__(input_size, output_size)

        if mode == "identity":
            lin_params = torch.eye(input_size, output_size)
        elif mode == "random":
            g = torch.Generator()
            if seed is not None:
                g.manual_seed(seed)
            lin_params = torch.rand(input_size, output_size, generator=g)

        if use_first_n_feats is not None:
            lin_params[use_first_n_feats:] = 0.0

        self.register_buffer("linear_params", multiplier * lin_params)
        self.shift = shift

    def forward(self, x):
        r"""Map a feature batch to unconstrained distribution parameters.

        Parameters
        ----------
        x : torch.Tensor, shape (n_samples, input_size)
            Floating features on the module device.

        Returns
        -------
        torch.Tensor, shape (n_samples, output_size)
            Raw parameter values, before distribution transformations.
        """
        return torch.matmul(x, self.linear_params) + self.shift
