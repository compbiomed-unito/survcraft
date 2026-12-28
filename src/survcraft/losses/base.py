r"""Composable scalar objectives for right-censored survival models.

Notes
-----
Losses receive the model itself and request the prediction modes they
need. See :class:`BaseSurvivalLoss` for tensor, device, and composition
contracts. Classification objectives omit uninformative censored pairs;
they do not implement inverse-probability-of-censoring weighting (IPCW).
"""

import torch
from torch import Tensor
from typing import Callable
import abc
import inspect

from .numerics import safe_log  # re-exported: the floor of the default log modes

__all__ = [
    "BrierLoss",
    "SquaredLoss",
    "PartialLikelihoodLoss",
    "FullLikelihoodLoss",
    "BrierBatchTimesLoss",
    "BCEBatchTimesLoss",
]


def check_survival_outcomes(events, times):
    r"""Check event dtype and outcome shapes, returning integer cause codes.

    Parameters
    ----------
    events : torch.Tensor of bool or integer, shape (n_samples,)
        Observed-event indicators, or cause codes with 0 for right censoring
        and k >= 1 for an event of cause k.
    times : torch.Tensor, shape (n_samples,)
        Matching event or censoring times.

    Returns
    -------
    torch.Tensor of int64, shape (n_samples,)
        Cause codes; a boolean tensor becomes codes 0/1 (a single cause).

    Raises
    ------
    TypeError
        If events is neither boolean nor integer.
    ValueError
        If events is not one-dimensional or times has a different shape.

    Notes
    -----
    This helper does not check nonnegativity of codes or times, finiteness,
    nonempty input, device compatibility, or that codes do not exceed the
    number of model causes: those checks need a device-to-host readback and
    are performed once on the CPU by the adapters
    (:meth:`survcraft.adapters.SurvivalPredictor.train`). Callers must satisfy
    the full loss contract.
    """
    if events.dtype is not torch.bool and (events.is_floating_point() or events.is_complex()):
        raise TypeError(
            f"Expected events to be a boolean vector or integer cause codes, got {events.dtype}"
        )
    if len(events.shape) != 1:
        raise ValueError(
            f"Expected event to be a vector, got {events.shape}"
        )

    if events.shape != times.shape:
        raise ValueError(
            f"Expected event and time to be equal length vectors, got {events.shape=} != {times.shape=}"
        )
    # .long() is a no-op for int64 and maps booleans to codes 0/1
    return events.long()


def _select_cause(x, events):
    r"""Select, for each sample, the cause axis entry of its observed cause.

    Parameters
    ----------
    x : torch.Tensor, shape (n_samples, ..., n_causes)
        Cause-specific predictions, with any axes between samples and causes.
    events : torch.Tensor of int64, shape (n_samples,)
        Cause codes, 0 meaning right censoring.

    Returns
    -------
    torch.Tensor, shape (n_samples, ...)
        ``x[i, ..., events[i] - 1]``; censored samples read cause 1.

    Notes
    -----
    A single cause absorbs every event, whatever its code: selecting the only
    column is free (no readback) and keeps direct calls, which bypass the
    adapter, safe. For K > 1 codes are assumed not to exceed K: that check
    needs a device-to-host readback, so it is done once on the CPU by the
    adapter; an out-of-range code makes gather fail, not pass silently.
    """
    if x.shape[-1] == 1:
        return x[..., 0]
    # code k -> column k-1, broadcast over the axes between samples and causes
    idx = (events - 1).clamp_min(0).view(-1, *[1] * (x.ndim - 1)).expand(*x.shape[:-1], 1)
    return x.gather(-1, idx).squeeze(-1)


def _is_default(value, default):
    r"""Tell whether a stored constructor argument equals its default."""
    if default is inspect.Parameter.empty:
        return False  # no default to compare with: always shown
    if isinstance(value, Tensor):
        # buffers such as epsilon are stored as tensors (possibly float32)
        if default is None:
            return False
        default = torch.as_tensor(default, dtype=value.dtype)
        return value.shape == default.shape and torch.equal(value.detach().cpu(), default)
    return value == default


def _format_param(value):
    r"""Format a constructor argument compactly for a loss description."""
    if isinstance(value, Tensor):
        value = value.item() if value.ndim == 0 else value.tolist()
    return f"{value:g}" if isinstance(value, float) else repr(value)


class BaseSurvivalLoss(torch.nn.Module, abc.ABC):
    r"""Define scalar model-aware losses and arithmetic composition.

    Notes
    -----
    Each loss is called as ``loss(model, x, event, time)``. Features have
    shape ``(n_samples, n_features)``; events and floating times have shape
    ``(n_samples,)``. Times must be finite and nonnegative. Events are
    boolean indicators (True for an observed event, False for right
    censoring) or integer cause codes (0 for right censoring, k >= 1 for
    cause k). The model implements :class:`survcraft.adapters.TorchModel`
    prediction modes, following the
    :class:`survcraft.survival.BaseSurvivalModule` contract: shared
    time vectors give ``(n_samples, n_times, n_causes)`` for failure,
    density and hazard and ``(n_samples, n_times)`` for survival, with
    ``n_causes = 1`` for single-risk models; summaries give vectors.

    Losses return a zero-dimensional tensor to minimize. Not all objectives
    yield finite or differentiable results for empty or event-free inputs.
    The caller controls training/evaluation mode and autograd.

    Move model, data, and loss buffers to compatible devices. Estimator
    training does not move the loss automatically. ``loss.to(device)``
    moves registered buffers and nested losses; ordinary tensor attributes
    such as ClassificationFixedTimesLoss.times do not follow this move.

    Arithmetic constructs :class:`LinearCombinationLoss`: ``a + b``,
    ``a * c``, and ``c * a`` are supported for losses a, b and scalar c.
    Nested combinations are flattened, preserving their modules and
    coefficients, and compute :math:`L=\sum_j c_jL_j`. Loss objects are
    shared rather than cloned. Subtraction, division, and ``sum(losses)``
    starting from integer zero are not implemented.

    Examples
    --------
    >>> objective = FullLikelihoodLoss() + 0.1 * PartialLikelihoodLoss()
    >>> len(objective.losses)
    2

    See Also
    --------
    survcraft.adapters.SurvivalPredictor : Mini-batch optimization.
    """
    # Constructor arguments that change the value of the objective, each stored
    # in the attribute of the same name. Implementation choices such as
    # gpu_mode are left out: they change how the value is computed, not the value.
    objective_params: tuple = ()

    def extra_repr(self):
        r"""List the objective arguments that differ from their defaults.

        Returns
        -------
        str
            Comma-separated ``name=value`` pairs, empty when every argument in
            :attr:`objective_params` has its default value. Defaults are read
            from the signature of this class's constructor.
        """
        signature = inspect.signature(type(self).__init__).parameters
        parts = []
        for name in self.objective_params:
            if not hasattr(self, name):
                continue
            value = getattr(self, name)
            parameter = signature.get(name)
            default = inspect.Parameter.empty if parameter is None else parameter.default
            if not _is_default(value, default):
                parts.append(f"{name}={_format_param(value)}")
        return ", ".join(parts)

    def history_key(self):
        r"""Return the name under which this loss is recorded in training histories.

        Returns
        -------
        str
            The class name alone when every objective argument has its
            default value, e.g. ``"BrierLoss"``, otherwise followed by the
            non-default arguments, e.g. ``"FullLikelihoodLoss(censoring_alpha=0.5)"``.
            Losses that differ only in implementation options (gpu_mode)
            share a key, as they compute the same value.
        """
        params = self.extra_repr()
        return f"{type(self).__name__}({params})" if params else type(self).__name__

    @abc.abstractmethod
    def forward(self, model: torch.nn.Module, x: Tensor, event: torch.BoolTensor, time: Tensor, *, check_divergence: str = "raise"):
        r"""Compute a scalar objective by requesting model predictions.

        Parameters
        ----------
        model : torch.nn.Module
            Callable ``model(mode, x, times=None, *, check_divergence="raise")`` following the prediction
            contract of survcraft.adapters.TorchModel.
        x : torch.Tensor, shape (n_samples, n_features)
            Floating feature matrix on the model device.
        event : torch.Tensor of bool or int, shape (n_samples,)
            Observed-event indicators or cause codes (0 for right censoring).
        time : torch.Tensor, shape (n_samples,)
            Finite nonnegative event or censoring times on the model device.
        check_divergence : {"raise", "warn", "no"}, default="raise"
            Policy forwarded to the model: raise or warn on non-finite
            predictions, or disable the checks for no.

        Returns
        -------
        torch.Tensor, shape ()
            Scalar loss to minimize, differentiable where the selected objective
            and predictions allow.

        Notes
        -----
        Subclasses choose prediction modes and reduction; see the shared
        :class:`BaseSurvivalLoss` contract.
        """

    def __add__(self, other):
        r"""
        Adds the 'other' loss to the current loss.
        Only ever called by the python interpreter, not by user code."""
        return LinearCombinationLoss([self, other], torch.tensor([1.0, 1.0]))

    def __mul__(self, num: float):
        r"""Multiplies the loss by a scalar.
        Only ever called by the python interpreter, not by user code.
        """
        return LinearCombinationLoss([self], torch.tensor([num]))

    def __rmul__(self, num: float):
        r"""Same as __mul__, for handling the case of a scalar on the left, 
        without raising a TypeError but by falling to the other case instead.
        Only ever called by the python interpreter, not by user code."""
        return self * num


class LinearCombinationLoss(BaseSurvivalLoss):
    r"""Compute a weighted sum of component scalar objectives.

    Parameters
    ----------
    losses : sequence of BaseSurvivalLoss
        Component objectives, including optional nested combinations.
    coeffs : torch.Tensor, shape (n_losses,)
        Floating coefficients, one per supplied component.

    Attributes
    ----------
    losses : torch.nn.ModuleList
        Flattened registered component losses.
    coeffs : torch.Tensor
        Registered flattened coefficient buffer.

    Raises
    ------
    AssertionError
        If coefficients do not match the number of supplied losses.

    Notes
    -----
    No normalization is applied to the coefficients. Construction currently
    creates CPU unit-coefficient tensors for simple components; build on
    CPU then move the whole combination when using an accelerator.
    """
    def __init__(self, losses, coeffs):
        r"""Initialize objective options and registered state.

        See Also
        --------
        LinearCombinationLoss : Constructor parameters and objective definition.
        """
        super().__init__()
        assert (len(losses),) == coeffs.shape

        self.losses = torch.nn.ModuleList()
        coeff_acc = []
        for l, c in zip(losses, coeffs):
            ll, cc = (
                (l.losses, l.coeffs)
                if isinstance(l, LinearCombinationLoss)
                else ([l], torch.tensor([1.0]))
            )
            self.losses.extend(ll)
            coeff_acc.append(c * cc)
        self.register_buffer("coeffs", torch.cat(coeff_acc))

    def forward(self, model, x, event, time, *, check_divergence="raise"):
        r"""Compute the scalar objective defined by this loss.

        Parameters
        ----------
        model : torch.nn.Module
            Callable ``model(mode, x, times=None, *, check_divergence="raise")`` following the prediction
            contract of survcraft.adapters.TorchModel.
        x : torch.Tensor, shape (n_samples, n_features)
            Floating feature matrix on the model device.
        event : torch.Tensor of bool, shape (n_samples,)
            True for an observed event, False for right censoring.
        time : torch.Tensor, shape (n_samples,)
            Finite nonnegative event or censoring times on the model device.
        check_divergence : {"raise", "warn", "no"}, default="raise"
            Policy forwarded to the model: raise or warn on non-finite
            predictions, or disable the checks for no.

        Returns
        -------
        torch.Tensor, shape ()
            Scalar loss to minimize, differentiable where the selected objective
            and predictions allow.

        See Also
        --------
        LinearCombinationLoss : Implemented formula and reduction.
        BaseSurvivalLoss : Shared model, tensor, and device contracts.
        """
        acc = torch.zeros_like(self.coeffs)
        for i, l in enumerate(self.losses):
            acc[i] = l(model, x, event, time, check_divergence=check_divergence)
        return torch.dot(acc, self.coeffs)

    def extra_repr(self):
        r"""Leave the module representation to the registered components."""
        return ""

    def history_key(self):
        r"""Return the weighted sum of the component keys.

        Returns
        -------
        str
            For example ``"1 * FullLikelihoodLoss + 0.1 * BrierLoss"``.
        """
        return " + ".join(
            f"{c.item():g} * {l.history_key()}" for l, c in zip(self.losses, self.coeffs)
        )

    def __str__(self):
        r"""Format the flattened weighted objectives.

        Returns
        -------
        str
            Coefficients and component descriptions joined by plus signs.
        """
        return " + ".join(f"{c} * {l}" for l, c in zip(self.losses, self.coeffs))
