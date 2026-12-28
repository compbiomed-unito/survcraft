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

_LN2 = math.log(2.0)


def log1mexp(x):
    r"""Compute log(1 - exp(x)) for x <= 0 without cancellation.

    Parameters
    ----------
    x : torch.Tensor
        Nonpositive values, e.g. a log survival.

    Returns
    -------
    torch.Tensor
        ``log(1 - exp(x))``, -inf at x = 0.

    Notes
    -----
    Uses ``log(-expm1(x))`` near zero and ``log1p(-exp(x))`` below
    ``-log 2`` (Maechler, 2012). Each branch receives inputs valid for it, so
    the unselected branch cannot produce NaN gradients; x = 0 gives -inf
    with zero gradient instead of an infinite one.
    """
    near_zero = x > -_LN2
    zero = x == 0
    x_near = torch.where(near_zero & ~zero, x, -_LN2)
    x_far = torch.where(near_zero, -_LN2, x)
    out = torch.where(near_zero, torch.log(-torch.expm1(x_near)), torch.log1p(-torch.exp(x_far)))
    return out.masked_fill(zero, float("-inf"))


def safe_log(x, epsilon=1e-12):
    r"""Take a logarithm after clamping to a numerical floor.

    Parameters
    ----------
    x : torch.Tensor
        Values to transform.
    epsilon : float or torch.Tensor, default=1e-12
        Lower bound, moved to x.device if needed; should be positive.

    Returns
    -------
    torch.Tensor
        ``log(clamp(x, min=epsilon))`` with the same shape as x.

    Notes
    -----
    The logarithm used by the default log modes. Values below the
    floor, zero included, give ``log(epsilon)`` (a large finite penalty) with
    zero gradient; the floor also keeps 1/x finite, so subnormal values
    cannot produce infinite gradients. NaN stays NaN and positive infinity
    stays infinite, so invalid predictions yield a non-finite loss that the
    divergence policy reports.
    """
    if isinstance(epsilon, torch.Tensor):
        # a registered buffer may live on another device than the predictions
        epsilon = epsilon.to(x.device)
    return torch.log(torch.clamp(x, min=epsilon))


def safe_log1m(x, epsilon=1e-12):
    r"""Take log(1 - x) with log1p, floored like :func:`safe_log`.

    Parameters
    ----------
    x : torch.Tensor
        Values to transform, e.g. a failure probability.
    epsilon : float, default=1e-12
        Lower bound of 1 - x; should be positive.

    Returns
    -------
    torch.Tensor
        ``log1p(-x)``, at least ``log(epsilon)``.

    Notes
    -----
    Accurate for small x, where ``log(1 - x)`` loses its relative precision.
    Values with 1 - x below the floor, x >= 1 included, give
    ``log(epsilon)`` with zero gradient; the branch x >= 1 is masked before
    log1p, so it cannot produce NaN gradients. NaN stays NaN.
    """
    at_least_one = x >= 1.0
    out = torch.log1p(-x.masked_fill(at_least_one, 0.0)).masked_fill(at_least_one, -math.inf)
    return out.clamp(min=math.log(epsilon))
