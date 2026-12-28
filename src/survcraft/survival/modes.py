r"""Differentiable survival distributions and parameter transformations.

Notes
-----
A survival module maps unconstrained raw parameters to named distribution
parameters and evaluates a selected quantity. See :class:`BaseSurvivalModule`
for mode, shape, and device contracts. For nonnegative event time T,
:math:`F(t)=P(T\leq t)`, :math:`S(t)=1-F(t)`, :math:`f(t)=F'(t)`, and
:math:`h(t)=f(t)/S(t)`. Concrete docstrings describe numerical departures
from these identities. Risk is a ranking score, with larger values
indicating earlier events; it is implemented only by selected modules.
"""

import functools
import math
from typing import Callable, NamedTuple
import torch
from warnings import warn

# for compatibility with older torch version (e.g. 1.4)
if not hasattr(torch, "pi"):
    import math

    torch.pi = math.pi
if not hasattr(torch, "square"):
    torch.square = lambda x: x * x


class SurvivalParameter(torch.nn.Module):
    r"""Transform a named group of unconstrained distribution parameters.

    Parameters
    ----------
    name : str
        Dictionary key for the transformed parameter group.
    n : int, default=1
        Number of raw values in the group; zero is used for parameter-free models.
    func : callable, optional
        Tensor transformation applied after optional soft bounding.
    bound : float or array-like, optional
        Soft bound b applied as ``b * tanh(x / b)`` before transformation;
        should be positive and broadcastable to x.

    Attributes
    ----------
    name : str
        Parameter key used by BaseSurvivalModule.preprocess_params.
    n : int
        Raw group width.
    func : callable or None
        Optional transformation.
    bound : torch.Tensor or None
        Registered soft-bound buffer when supplied.

    Notes
    -----
    For raw input x, the output is :math:`g(b\tanh(x/b))` when a bound
    and transformation g are supplied. Either operation may be omitted.
    Input and output keep the same shape.
    """

    # FIXME bound is currently never used, remove if not needed
    def __init__(self, name, n=1, func=None, bound=None):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        SurvivalParameter : Constructor parameters, inherited options, and formulas.
        """
        super().__init__()
        self.name = name
        self.n = n
        self.func = func
        if bound is None:
            self.bound = None
        else:
            self.register_buffer("bound", torch.tensor(bound))

    def forward(self, x):
        r"""Apply optional soft bounding followed by the parameter transform.

        Parameters
        ----------
        x : torch.Tensor
            Unconstrained parameter values, typically shape (n_samples, n).

        Returns
        -------
        torch.Tensor
            Transformed values with the same shape as x.
        """
        y = x
        # soft clamp if any bound
        if self.bound is not None:
            y = torch.tanh(y / self.bound) * self.bound
        # apply trasformation if any
        if self.func is not None:
            y = self.func(y)
        return y


class FreeParameter(SurvivalParameter):
    r"""Keep raw parameter values unconstrained by default.

    Parameters
    ----------
    name : str
        Dictionary key for the transformed parameter group.
    n : int, default=1
        Number of raw values in the group; zero is used for parameter-free models.
    func : callable, optional
        Tensor transformation applied after optional soft bounding.
    bound : float or array-like, optional
        Soft bound b applied as ``b * tanh(x / b)`` before transformation;
        should be positive and broadcastable to x.

    Notes
    -----
    Inherits :class:`SurvivalParameter`, including optional func and bound.
    With defaults, the transformation is the identity.
    """
    pass


class PositiveParameter(SurvivalParameter):
    r"""Map raw values to positive parameters with softplus.

    Parameters
    ----------
    name : str
        Dictionary key for the transformed parameter group.
    n : int, default=1
        Number of raw values in the group; zero is used for parameter-free models.
    func : callable, optional
        Transformation after soft bounding; defaults to torch.nn.Softplus().
    bound : float or array-like, optional
        Soft bound b applied as ``b * tanh(x / b)`` before transformation;
        should be positive and broadcastable to x.

    Notes
    -----
    Default transformation: :math:`g(x)=\log(1+\exp(x))`, using
    PyTorch's stable softplus implementation. Custom functions are not
    checked for positivity. Inherits the :class:`SurvivalParameter` contract.
    """

    def __init__(self, name, n=1, func=torch.nn.Softplus(), bound=None):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        PositiveParameter : Constructor parameters, inherited options, and formulas.
        """
        super().__init__(name, n, func=func, bound=bound)


class SoftmaxParameter(SurvivalParameter):
    r"""Map a raw vector to normalized probability weights.

    Parameters
    ----------
    name : str
        Dictionary key for the transformed parameter group.
    n : int
        Number of weights; must exceed one.
    func : callable, optional
        Transformation after soft bounding; defaults to softmax over the last axis.
    bound : float or array-like, optional
        Soft bound b applied as ``b * tanh(x / b)`` before transformation;
        should be positive and broadcastable to x.

    Raises
    ------
    AssertionError
        If n is not greater than one.

    Notes
    -----
    Default transformation: :math:`p_j=\exp(x_j)/\sum_k\exp(x_k)`.
    Inherits the :class:`SurvivalParameter` shape and bounding contract.
    """
    def __init__(self, name, n, func=torch.nn.Softmax(dim=-1), bound=None):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        SoftmaxParameter : Constructor parameters, inherited options, and formulas.
        """
        assert (
            n > 1
        ), f"softmax with {n} parameter(s), must be greater than 1!"  # FIXME make this a warning
        super().__init__(name, n, func=func, bound=bound)



# TODO explore if we can in someway automate batch handling, maybe with functorch or torch.vmap?
# Modes evaluated at times. With per-sample times of shape (n_samples, m),
# each sample is evaluated only at its own m times (see BaseSurvivalModule).
TIME_MODES = frozenset({
    "failure", "survival", "density", "hazard", "survival_and_density",
    "log_failure", "log_survival", "log_density", "log_hazard",
})

# natural logarithms of the modes of the same name without the prefix
LOG_MODES = frozenset({"log_failure", "log_survival", "log_density", "log_hazard"})

# survival_and_density returns this triple of quantities, each shaped, checked
# and clamped like the mode of the same name
JOINT_OUTPUTS = ("survival", "density", "hazard")

# outputs carrying a trailing cause axis of length n_causes in forward;
# the all-cause survival has none
CAUSE_MODES = frozenset({
    "failure", "density", "hazard", "log_failure", "log_density", "log_hazard",
})
# all time quantities, in a fixed order
QUANTITIES = ("failure", "survival", "density", "hazard",
              "log_failure", "log_survival", "log_density", "log_hazard")
