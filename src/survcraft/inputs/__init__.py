r"""Feature-to-parameter PyTorch modules for survival models.

Notes
-----
Inputs are floating feature tensors of shape ``(n_samples, input_size)``;
outputs are raw distribution parameters of shape ``(n_samples, output_size)``.
The caller manages device and dtype. Parameter constraints are applied by
survival modules, not these feature maps.
"""

from .base import BaseInputModule
from .feed_forward import FeedForwardNet
from .linear_function import LinearFunctionInputModule

__all__ = ["BaseInputModule", "FeedForwardNet", "LinearFunctionInputModule"]
