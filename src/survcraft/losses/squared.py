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

def _evaluate_at_paired_times(model, mode, x, times, rows, gpu, check_divergence, fill=1.0):
    r"""Evaluate each sample at specific, paired times.

    Meant to be called by loss modules that need predictions at the
    observed times of each sample, e.g. the likelihood of (time, cause) pairs.

    Parameters
    ----------
    model : callable
        ``model(mode, x, times, *, check_divergence)`` accepting per-sample
        times of shape (n, 1) and returning (n, 1) or (n, 1, K), as
        :class:`survcraft.adapters.TorchModel` does.
    mode : str
        Prediction mode, e.g. ``"survival"`` or ``"hazard"``.
    x : torch.Tensor, shape (n, n_features)
        Feature matrix.
    times : torch.Tensor, shape (n,)
        Observed times; sample i is evaluated at ``times[i]`` only.
    rows : torch.Tensor of bool, shape (n,), or None
        Samples whose prediction is needed; None means all of them.
    gpu : bool
        True: evaluate every row with fixed shapes (no data-dependent
        indexing, no host synchronization). False: evaluate only ``rows``.
    check_divergence : {"raise", "warn", "no"}
        Policy forwarded to the model. On the gpu path the model also checks
        the rows that are not needed.
    fill : float, default=1.0
        Value held by the rows that are not needed, e.g. 0.0 for log modes,
        so callers can sum on the full batch without further masking.

    Returns
    -------
    torch.Tensor, shape (n,) or (n, K)
        Prediction of sample i at time t_i, aligned with the full batch.
        Rows not needed hold ``fill``.

    Notes
    -----
    Times are passed as per-sample times (one column), so modules that
    support them evaluate O(n) pairs instead of an (n, n) matrix; the others
    fall back to the matrix inside the module.
    """
    if rows is None or gpu:
        preds = model(mode, x, times.unsqueeze(-1), check_divergence=check_divergence)
    else:
        preds = model(mode, x[rows], times[rows].unsqueeze(-1), check_divergence=check_divergence)
    
    # drop the single time column: (n, 1) -> (n,), (n, 1, K) -> (n, K)
    preds = preds[:, 0]

    if rows is None:
        return preds
    if gpu:
        # Every row was evaluated: neutralize the ones not needed. masked_fill
        # also blocks their gradient, so NaN or inf there cannot reach the loss.
        mask = rows.view(-1, *[1] * (preds.ndim - 1))  # broadcast over causes
        return preds.masked_fill(~mask, fill)
    # Only `rows` were evaluated: put them back into a full-size tensor of
    # fill values. index_put is out of place and differentiable.
    full = preds.new_full((len(times),) + preds.shape[1:], fill)
    return full.index_put((rows,), preds)


def compute_fll(model, x, events, times, gpu, censoring_alpha, check_divergence="raise"):
    r"""Evaluate the full negative log likelihood of (time, cause) outcomes.

    Parameters
    ----------
    model, x, times
        As in :meth:`FullLikelihoodLoss.forward`.
    events : torch.Tensor of int64, shape (n,)
        Cause codes, 0 meaning right censoring.
    gpu : bool
        Evaluation path of :func:`_evaluate_at_paired_times`.
    censoring_alpha : float
        Weight of the censored term.
    check_divergence : {"raise", "warn", "no"}
        Policy forwarded to the model.

    Returns
    -------
    torch.Tensor, shape ()
        With cause-specific hazards :math:`h_k` and all-cause survival
        :math:`S`, the subdensity of cause k is :math:`h_kS`, so

        .. math::

            L=-\frac1N\sum_i\Bigl[[d_i>0]\log h_{d_i}(t_i)
                +w_i\log S(t_i)\Bigr],\qquad
            w_i=[d_i>0]+\alpha[d_i=0],

        with the logarithms given by the ``log_hazard`` and ``log_survival``
        modes of the model.
    """
    observed = events > 0

    # log S(t_i) is needed for every sample: (n,)
    log_survival = _evaluate_at_paired_times(model, "log_survival", x, times, None, gpu, check_divergence)
    # log h_k(t_i) only for events; censored rows hold 0 in every column: (n, K)
    log_hazards = _evaluate_at_paired_times(model, "log_hazard", x, times, observed, gpu, check_divergence, fill=0.0)
    # log hazard of the observed cause, 0 for censored samples: (n,)
    log_hazard = _select_cause(log_hazards, events)

    weight = torch.where(observed, 1.0, censoring_alpha).to(log_survival.dtype)
    return -(log_hazard + weight * log_survival).mean()


class FullLikelihoodLoss(BaseSurvivalLoss):
    r"""Minimize the negative log likelihood of right-censored outcomes.

    Parameters
    ----------
    censoring_alpha : float, default=1.0
        Nonnegative weight multiplying the censored likelihood contribution.
    gpu_mode : bool, default=False
        Evaluate the model on the whole batch with fixed-size masks when True
        (no data-dependent indexing), or only on the samples each term needs
        when False. Both compute the same value, except in training mode with
        batch-dependent layers (e.g. BatchNorm), whose statistics then differ.

    Attributes
    ----------
    censoring_alpha : float
        Weight of the censored term.
    gpu : bool
        Selected evaluation path.

    Raises
    ------
    ValueError
        If censoring_alpha is negative or gpu_mode is not a boolean (the
        legacy reference path selected by None has been removed).

    Notes
    -----
    Events are cause codes :math:`d_i\in\{0,\dots,K\}`, 0 meaning right
    censoring; a boolean indicator is read as a single cause. For batch size
    N and observed times :math:`t_i`, the likelihood of the observed
    (time, cause) pairs uses the subdensity :math:`f_k=h_kS` of the observed
    cause, written in terms of the log cause-specific hazards
    :math:`\log h_k` (mode ``log_hazard``) and the log all-cause survival
    :math:`\log S` (mode ``log_survival``):

    .. math::

        L=-\frac1N\sum_i\Bigl[
            [d_i>0]\log h_{d_i}(t_i)+w_i\log S(t_i)\Bigr],
        \qquad w_i=[d_i>0]+\alpha[d_i=0].

    The loss takes no logarithms itself: log-space formulas of the modules
    are used as they are. The default log modes are floored at
    :math:`\log 10^{-12}` (:func:`survcraft.numerics.safe_log`), so a
    zero or tiny probability is a large finite penalty with zero gradient,
    while NaN or infinities give a non-finite loss that the divergence
    policy reports. Empty groups contribute zero. No cumulative incidence
    integral is computed.

    With a single cause every event is an event of that cause, whatever its
    code, and the likelihood is the usual :math:`e_i\log f_i+\alpha(1-e_i)\log S_i`,
    with :math:`\log f=\log h+\log S`. For K > 1 the codes must not exceed K; to avoid a
    per-batch device-to-host readback this is not checked here but once by
    :meth:`survcraft.adapters.SurvivalPredictor.train`.

    Both paths evaluate each sample only at its own time, through per-sample
    times (:func:`_evaluate_at_paired_times`): O(n) work for modules that
    support them, an (n, n) matrix inside the others.
    """
    # arguments shown in history_key when not at their defaults
    objective_params = ("censoring_alpha",)

    def __init__(self, censoring_alpha: float = 1.0, gpu_mode: bool = False):
        r"""Initialize objective options and registered state.

        See Also
        --------
        FullLikelihoodLoss : Constructor parameters and objective definition.
        """
        super().__init__()

        # parameter to lower weight of censored term of loss
        # see deep survival machines paper for rationale (long tail bias)
        if censoring_alpha < 0:
            raise ValueError(f'censoring alpha must be non negative, got {censoring_alpha}')
        if not isinstance(gpu_mode, bool):
            raise ValueError(
                f"gpu_mode must be True or False, got {gpu_mode!r}"
                + ("; the legacy reference path (None) has been removed" if gpu_mode is None else "")
            )
        self.censoring_alpha = censoring_alpha
        self.gpu = gpu_mode

    def forward(self, model, x, events, times, *, check_divergence="raise"):
        r"""Compute the scalar objective defined by this loss.

        Parameters
        ----------
        model : torch.nn.Module
            Callable ``model(mode, x, times=None, *, check_divergence="raise")``
            following the prediction contract of survcraft.adapters.TorchModel,
            supporting ``survival`` and ``hazard``.
        x : torch.Tensor, shape (n_samples, n_features)
            Floating feature matrix on the model device.
        events : torch.Tensor of bool or int, shape (n_samples,)
            Cause codes, 0 for right censoring and k >= 1 for cause k; a
            boolean tensor is read as codes 0/1.
        times : torch.Tensor, shape (n_samples,)
            Finite nonnegative event or censoring times on the model device.
        check_divergence : {"raise", "warn", "no"}, default="raise"
            Per-call policy following :meth:`BaseSurvivalLoss.forward`.

        Returns
        -------
        torch.Tensor, shape ()
            Scalar loss to minimize, differentiable where the selected objective
            and predictions allow.

        Raises
        ------
        TypeError
            If events are neither boolean nor integer.
        ValueError
            If outcome shapes are invalid.

        See Also
        --------
        FullLikelihoodLoss : Implemented formula and reduction.
        BaseSurvivalLoss : Shared model, tensor, and device contracts.
        """
        events = check_survival_outcomes(events, times)
        return compute_fll(model, x, events, times, self.gpu, self.censoring_alpha, check_divergence)


def compute_squared_loss(expected_times, events, times):
    r"""Penalize observed time errors and early predictions under censoring.

    Parameters
    ----------
    expected_times : torch.Tensor, shape (n_samples,)
        Predicted expected event times.
    events : torch.Tensor of bool, shape (n_samples,)
        Observed-event indicators.
    times : torch.Tensor, shape (n_samples,)
        Observed times.

    Returns
    -------
    torch.Tensor, shape ()
        Mean masked squared error.

    Notes
    -----
    With predicted expected times mi, residuals di = mi - ti, and event
    indicators ei, the implemented objective is

    .. math::

        L=\frac1N\sum_i\left[d_i\,\mathbf{1}\{e_i=1\ \mathrm{or}\ d_i<0\}\right]^2.

    Censored observations are penalized only if the predicted mean is
    earlier than censoring. This is a one-sided squared regression loss;
    it does not account for the censoring distribution.
    """
    # events.unsqueeze(-1)
    deltas = expected_times - times
    weights = torch.logical_or(
        events, deltas < 0
    )  # false/zero only if there is censoring and predicted time is greater than
    return torch.mean(torch.square(deltas * weights))
class SquaredLoss(BaseSurvivalLoss):
    r"""Regress expected event times with a one-sided censoring penalty.

    Notes
    -----
    With predicted expected times mi, residuals di = mi - ti, and event
    indicators ei, the implemented objective is

    .. math::

        L=\frac1N\sum_i\left[d_i\,\mathbf{1}\{e_i=1\ \mathrm{or}\ d_i<0\}\right]^2.

    Censored observations are penalized only if the predicted mean is
    earlier than censoring. This is a one-sided squared regression loss;
    it does not account for the censoring distribution.

    Requests expected_time; the distribution must implement a finite mean.
    """
    def forward(self, model, x, events, times, *, check_divergence="raise"):
        r"""Compute the scalar objective defined by this loss.

        Parameters
        ----------
        model : torch.nn.Module
            Callable ``model(mode, x, times=None, *, check_divergence="raise")`` following the prediction
            contract of survcraft.adapters.TorchModel.
        x : torch.Tensor, shape (n_samples, n_features)
            Floating feature matrix on the model device.
        events : torch.Tensor of bool or int, shape (n_samples,)
            Observed-event indicators or cause codes; any cause is an event.
        times : torch.Tensor, shape (n_samples,)
            Finite nonnegative event or censoring times on the model device.
        check_divergence : {"raise", "warn", "no"}, default="raise"
            Per-call policy following :meth:`BaseSurvivalLoss.forward`.

        Returns
        -------
        torch.Tensor, shape ()
            Scalar loss to minimize, differentiable where the selected objective
            and predictions allow.

        Raises
        ------
        TypeError
            If events are neither boolean nor integer.
        ValueError
            If outcome shapes are invalid.

        See Also
        --------
        SquaredLoss : Implemented formula and reduction.
        BaseSurvivalLoss : Shared model, tensor, and device contracts.
        """
        events = check_survival_outcomes(events, times) > 0  # any cause is an event
        preds = model("expected_time", x, check_divergence=check_divergence)
        return compute_squared_loss(preds, events, times)
