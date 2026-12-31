r"""Base class for feature-to-parameter maps."""

import torch


class BaseInputModule(torch.nn.Module):
    r"""Base class for feature-to-parameter maps.

    Parameters
    ----------
    input_size : int
        Number of input features.
    output_size : int
        Number of raw distribution parameters.

    Attributes
    ----------
    input_size : int
        Number of input features.
    output_size : int
        Number of raw distribution parameters.

    Notes
    -----
    Subclasses call ``super().__init__(input_size, output_size)`` and
    implement :meth:`forward`. Device and tensor contracts are described in
    the survcraft.inputs package.
    """
    def __init__(self, input_size, output_size):
        r"""Store the input and output sizes.

        See Also
        --------
        BaseInputModule : Constructor parameters.
        """
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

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
        raise NotImplementedError(
            f"{type(self).__name__} must implement forward."
        )
