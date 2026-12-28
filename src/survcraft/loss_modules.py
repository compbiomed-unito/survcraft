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

from .survival_modules import safe_log  # re-exported: the floor of the default log modes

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
    :class:`survcraft.survival_modules.BaseSurvivalModule` contract: shared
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
    :math:`\log 10^{-12}` (:func:`survcraft.survival_modules.safe_log`), so a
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


def build_classification_targets(failure, pred_times, events, times):
    r"""Build predictions, informative masks and binary labels for classification.

    Parameters
    ----------
    failure : torch.Tensor, shape (n_samples, n_pred_times, n_causes)
        Cumulative incidence functions :math:`F_k(u_j)` (``failure`` mode).
    pred_times : torch.Tensor, shape (n_pred_times,)
        Shared evaluation times.
    events : torch.Tensor of int64, shape (n_samples,)
        Cause codes, 0 meaning right censoring.
    times : torch.Tensor, shape (n_samples,)
        Observed times.

    Returns
    -------
    preds : torch.Tensor, shape (n_samples, n_pred_times)
        Predicted probability that the outcome of sample i at :math:`u_j`
        is its observed one: the all-cause failure :math:`\sum_kF_k=1-S`
        while at risk, the CIF of the observed cause afterwards.
    mask : torch.Tensor of bool, shape (n_samples, n_pred_times)
        Informative (sample, time) pairs.
    labels : torch.Tensor of bool, shape (n_samples, n_pred_times)
        Binary labels: event occurred by :math:`u_j`.

    Notes
    -----
    With :math:`d_i` the cause code of sample i,

    .. math::

        p_{ij}=\begin{cases}\sum_kF_{ik}(u_j) & t_i>u_j\\
                             F_{id_i}(u_j) & t_i\leq u_j\end{cases},\quad
        M_{ij}=\mathbf{1}\{t_i>u_j\ \mathrm{or}\ d_i>0\},\quad
        y_{ij}=\mathbf{1}\{t_i\leq u_j\}.

    With a single cause every event is an event of that cause. Codes larger
    than ``n_causes`` are not detected here (that would need a
    device-to-host readback); see :func:`_select_cause`.
    """
    # (n, T): sample i is still event-free at u_j; otherwise its outcome at
    # u_j is known, unless it is censored
    at_risk = times.unsqueeze(-1) > pred_times
    mask = at_risk | (events > 0).unsqueeze(-1)
    preds = torch.where(at_risk, failure.sum(dim=-1), _select_cause(failure, events))
    return preds, mask, ~at_risk


class ClassificationLoss(BaseSurvivalLoss):
    r"""Define classification objectives on informative time/outcome pairs.

    Parameters
    ----------
    gpu_mode : bool, default=False
        Use fixed-size masked, elementwise reduction when True, or indexed
        mean reduction when False. These paths are intended for GPU and CPU
        respectively, but either can run on either device. Selection is
        explicit, independent of the input device.

    Attributes
    ----------
    gpu : bool
        Selected reduction path, initialized from gpu_mode.

    Notes
    -----
    Events are cause codes :math:`d_i\in\{0,\dots,K\}`, 0 meaning right
    censoring; a boolean indicator is read as a single cause (codes 0/1).
    The model is evaluated once, in mode ``failure`` (the cumulative
    incidence functions :math:`F_k`), at evaluation times :math:`u_j`. Each
    (sample, time) pair classifies whether an event occurred by :math:`u_j`
    (see :func:`build_classification_targets`): while sample i is at risk,
    the prediction is the all-cause failure :math:`1-S_i(u_j)=\sum_kF_{ik}(u_j)`
    with label 0; after its event of cause k it is :math:`F_{ik}(u_j)` with
    label 1; after its censoring the pair is omitted. For the squared error
    this gives :math:`(1-S_i(u_j))^2` and :math:`(1-F_{ik}(u_j))^2`. With a
    single cause it is the usual all-cause classification of :math:`F`. No
    IPCW correction is applied. :class:`BCEBatchTimesLoss` evaluates its
    objective in log space instead, with a second model evaluation.

    For :class:`survcraft.survival_modules.CompetingRisksSurvivalModule`
    ``failure`` requires a numerical integration.

    The reduction is a mean over all informative (sample, time) pairs, not
    an average of per-time means. An empty mask can produce NaN.

    Event codes must not exceed the number of model causes K. This is not
    checked here, since it needs a device-to-host readback per batch, but
    once on the CPU by :meth:`survcraft.adapters.SurvivalPredictor.train`.

    With gpu_mode=True, predictions and labels keep their full (n, T) shape
    during reduction; excluded predictions are replaced with safe values
    before evaluating the criterion. With gpu_mode=False, informative pairs
    are selected by boolean indexing. Both paths use labels with the
    prediction dtype and compute the same objective up to floating-point
    rounding. Neither repairs invalid upstream gradients. Grid selection can
    still synchronize CUDA even in the masked path.

    Subclasses select times with get_times and a classification criterion
    with get_classification_loss. The indexed path requires a scalar mean;
    the masked path requires reduction="none" and one loss per pair.
    """

    def __init__(self, gpu_mode: bool = False):
        r"""Initialize the reduction path; see ClassificationLoss."""
        super().__init__()
        self.gpu = gpu_mode

    @abc.abstractmethod
    def get_times(self, event: torch.BoolTensor, time: Tensor) -> Tensor:
        r"""Choose the shared classification evaluation grid.

        Parameters
        ----------
        event : torch.Tensor of bool, shape (n_samples,)
            All-cause observed-event indicators.
        time : torch.Tensor, shape (n_samples,)
            Observed event or censoring times.

        Returns
        -------
        torch.Tensor, shape (n_pred_times,)
            Shared evaluation times on the data device.
        """
        ...
    @staticmethod
    @abc.abstractmethod
    def get_classification_loss() -> Callable[..., Tensor]:
        r"""Return the criterion for indexed or masked reduction.

        Returns
        -------
        callable
            Function accepting predictions and labels of the same dtype.
            The default reduction must be a scalar mean for the indexed path.
            For gpu_mode=True, it must also accept reduction="none" and return
            losses matching the input shape.
        """
        ...

    def forward(self, model, x, events, times, *, check_divergence="raise"):
        r"""Compute the scalar objective defined by this loss.

        Parameters
        ----------
        model : torch.nn.Module
            Callable ``model(mode, x, times=None, *, check_divergence="raise")``
            following the prediction contract of survcraft.adapters.TorchModel,
            supporting the ``failure`` mode.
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
        ClassificationLoss : Implemented formula and reduction.
        BaseSurvivalLoss : Shared model, tensor, and device contracts.
        """
        events = check_survival_outcomes(events, times)
        # the evaluation grid depends on events of any cause
        pred_times = self.get_times(events > 0, times)

        failure = model("failure", x, pred_times, check_divergence=check_divergence)
        preds, mask, y = build_classification_targets(failure, pred_times, events, times)

        if self.gpu:
            # Keep masks on-device instead of extracting variable-length pairs.
            # Mask before the criterion: NaNs and invalid BCE probabilities in
            # excluded pairs must never enter its forward/backward calculation.
            safe_preds = preds.masked_fill(~mask, 0.5)
            pair_losses = self.get_classification_loss()(
                safe_preds, y.to(preds.dtype), reduction="none")
            return pair_losses.masked_fill(~mask, 0.0).sum() / mask.sum()
        # informative pairs and their binary outcomes
        return self.get_classification_loss()(preds[mask], y[mask].to(preds.dtype))


class ClassificationBatchTimesLoss(ClassificationLoss):
    r"""Select a capped evaluation grid from batch outcomes.

    Parameters
    ----------
    max_times : int or None, default=100
        Maximum evaluation grid length; should be positive. None keeps every
        candidate time.
    only_event_times : bool, default=True
        Use event times (of any cause) if there are events; otherwise use all
        observed times.
    unique_times : bool, default=False
        Remove duplicates before truncation using torch.unique.
    random_sampling : bool, default=False
        Randomly permute candidates before truncation when the count exceeds
        max_times. Uses the global PyTorch RNG on the time tensor's device.
    gpu_mode
        See :class:`ClassificationLoss`.

    Notes
    -----
    Abstract: subclasses supply get_classification_loss. Without random sampling, takes the first max_times candidates in their
    current order (sorted if unique_times=True). Repeated times otherwise
    contribute repeatedly to the loss. Candidate options are not validated.
    Event-time extraction and optional deduplication still require dynamic
    output sizes on CUDA. With only_event_times=False and unique_times=False,
    grid selection uses no data-dependent host readback.
    """
    # arguments shown in history_key when not at their defaults
    objective_params = ("max_times", "only_event_times", "unique_times", "random_sampling")

    def __init__(self, max_times=100, only_event_times=True, unique_times=False, random_sampling=False, *, gpu_mode=False):
        r"""Initialize objective options and registered state.

        See Also
        --------
        ClassificationBatchTimesLoss : Constructor parameters and objective definition.
        """
        super().__init__(gpu_mode=gpu_mode)
        self.max_times = max_times
        self.only_event_times = only_event_times
        self.unique_times = unique_times
        self.random_sampling = random_sampling

    def get_times(self, events: torch.BoolTensor, times: Tensor) -> Tensor:
        r"""Filter, optionally deduplicate, and cap batch times.

        Parameters
        ----------
        events : torch.Tensor of bool, shape (n_samples,)
            Observed-event indicators.
        times : torch.Tensor, shape (n_samples,)
            Observed times.

        Returns
        -------
        torch.Tensor, shape (n_pred_times,)
            Selected times; see the constructor selection rules.
        """
        t = times
        if self.only_event_times:
            # nonzero synchronizes once on CUDA; its output length is then
            # CPU-visible metadata, avoiding a separate events.any() read.
            event_indices = events.nonzero(as_tuple=True)[0]
            if event_indices.numel():
                t = times.index_select(0, event_indices)
        if self.unique_times:
            t = torch.unique(t)
        if self.max_times is not None and len(t) > self.max_times:
            if self.random_sampling:
                t = t[torch.randperm(len(t), device=t.device)]
            t = t[:self.max_times]

        return t


class ClassificationFixedTimesLoss(ClassificationLoss):
    r"""Use a fixed grid for subclass-defined classification objectives.

    Parameters
    ----------
    times : torch.Tensor, shape (n_pred_times,), optional
        Shared evaluation times on the model device. A real tensor is
        required for evaluation despite the constructor default None.
    gpu_mode
        See :class:`ClassificationLoss`.

    Attributes
    ----------
    times : torch.Tensor or None
        Ordinary attribute, not a registered buffer.

    Notes
    -----
    Abstract: subclasses supply get_classification_loss.
    """
    # arguments shown in history_key when not at their defaults
    objective_params = ("times",)

    def __init__(self, times=None, *, gpu_mode=False):
        r"""Initialize objective options and registered state.

        See Also
        --------
        ClassificationFixedTimesLoss : Constructor parameters and objective definition.
        """
        super().__init__(gpu_mode=gpu_mode)
        self.times = times

    def get_times(self, events, times):
        r"""Return the stored evaluation grid unchanged.

        Parameters
        ----------
        events : torch.Tensor
            Unused batch event indicators.
        times : torch.Tensor
            Unused batch observed times.

        Returns
        -------
        torch.Tensor or None
            The constructor-supplied times attribute.
        """
        return self.times


class BrierBatchTimesLoss(ClassificationBatchTimesLoss):
    r"""Compute unweighted Brier error on a configurable batch grid.

    Parameters are those of :class:`ClassificationBatchTimesLoss`.

    Notes
    -----
    Computes :math:`L=\sum_{ij}M_{ij}(p_{ij}-y_{ij})^2/\sum_{ij}M_{ij}`.
    """
    @staticmethod
    def get_classification_loss():
        r"""Return the mean classification criterion.

        Returns
        -------
        callable
            PyTorch mean squared error, supporting reduction="none".
        """
        return torch.nn.functional.mse_loss
    #classification_loss = test_func
    #classification_loss = torch.nn.functional.mse_loss
class BCEBatchTimesLoss(ClassificationBatchTimesLoss):
    r"""Compute binary cross entropy on a configurable batch grid.

    Parameters are those of :class:`ClassificationBatchTimesLoss`.

    Notes
    -----
    Computes

    .. math::

        L=-\frac{\sum_{ij}M_{ij}[y_{ij}\log p_{ij}
           +(1-y_{ij})\log(1-p_{ij})]}{\sum_{ij}M_{ij}}.

    The logarithms act on :math:`S` while at risk (label 0, since
    :math:`1-p_{ij}=S_i(u_j)`) and on :math:`F_k` after an event of cause k
    (label 1). They are evaluated in log space rather than from
    probabilities: :math:`\log S` comes from the model's ``log_survival``
    mode and :math:`\log F_k` from its ``log_failure`` mode, so the model is
    evaluated twice per call. Computing :math:`\log(1-p)` from a float32
    probability loses all information once :math:`S` falls below about
    6e-8, and rounding can push the all-cause failure :math:`\sum_kF_k`
    of a competing-risks model above one, where PyTorch's
    binary_cross_entropy raises. In log space neither happens, and the
    gradient of a saturated at-risk pair stays that of the cumulative
    hazard. The log terms are not capped, unlike PyTorch's clamp at -100:
    where a module's ``log_failure`` is exact far into its tail (e.g.
    LogNormal, Levy), an early event predicted to be very unlikely can
    give a very large term. Floors inside a module's own log modes still
    apply. ``log_failure`` is evaluated at times clamped to the smallest
    positive normal number of their dtype, so an event at time zero scores
    :math:`-\log F` at that time. This is finite when the module's
    ``log_failure`` is finite for t > 0, as for the built-in distributions,
    whose log modes are exact or floored. A ``log_failure`` derived as
    ``log1mexp(log_survival)`` is -inf wherever :math:`S` rounds to one,
    e.g. a ProportionalHazard module with a steep baseline at very early
    times; the term is not floored here, so the model's divergence check
    reports it (raising by default). Shift zero or near-zero event times to
    a small positive value in such cases.
    """
    @staticmethod
    def get_classification_loss():
        r"""Return the probability-space criterion of the generic path.

        Returns
        -------
        callable
            PyTorch binary cross entropy, supporting reduction="none". Used
            by :meth:`ClassificationLoss.forward`, e.g. by subclasses of
            :class:`ClassificationFixedTimesLoss` that reuse it; this class
            evaluates the same objective in log space instead.
        """
        return torch.nn.functional.binary_cross_entropy

    def forward(self, model, x, events, times, *, check_divergence="raise"):
        r"""Compute the log-space binary cross entropy.

        Parameters
        ----------
        model : torch.nn.Module
            Callable ``model(mode, x, times=None, *, check_divergence="raise")``
            following the prediction contract of survcraft.adapters.TorchModel,
            supporting the ``log_failure`` and ``log_survival`` modes.
        x, events, times, check_divergence
            See :meth:`ClassificationLoss.forward`.

        Returns
        -------
        torch.Tensor, shape ()
            Mean over informative pairs; see :class:`BCEBatchTimesLoss`.
        """
        events = check_survival_outcomes(events, times)
        pred_times = self.get_times(events > 0, times)

        log_survival = model("log_survival", x, pred_times, check_divergence=check_divergence)
        # log F(0) = -inf for many modules, which the model's divergence check
        # rejects even in unused pairs; evaluating at the smallest positive
        # normal time keeps it finite and changes nothing for t > 0.
        log_failure = model("log_failure", x, pred_times.clamp_min(torch.finfo(pred_times.dtype).tiny),
                            check_divergence=check_divergence)
        # Same informative pairs and labels as build_classification_targets.
        at_risk = times.unsqueeze(-1) > pred_times
        after_event = ~at_risk & (events > 0).unsqueeze(-1)
        mask = at_risk | after_event
        # Use the cause term only where an event occurred, so values of other
        # pairs never reach the reduction.
        cause_log_failure = _select_cause(log_failure, events).masked_fill(~after_event, 0.0)
        pair_losses = -torch.where(at_risk, log_survival, cause_log_failure)

        if self.gpu:
            # Fixed-size masked reduction, without dynamic indexing.
            return pair_losses.masked_fill(~mask, 0.0).sum() / mask.sum()
        return pair_losses[mask].mean()


class BrierLoss(BrierBatchTimesLoss):
    r"""Evaluate unweighted Brier error at all unique observed event times.

    Parameters
    ----------
    gpu_mode : bool, default=False
        See :class:`ClassificationLoss`.

    Notes
    -----
    Shortcut for ``BrierBatchTimesLoss(max_times=None, unique_times=True)``:
    evaluation times are all unique event times of any cause, or all unique
    observed times when no events occur, without truncation or sampling.
    A sample contributes at time :math:`u_j`

    .. math::

        \bigl(1-S_i(u_j)\bigr)^2\ \text{if}\ t_i>u_j,\qquad
        \bigl(1-F_{id_i}(u_j)\bigr)^2\ \text{if}\ t_i\leq u_j\ \text{and}\ d_i>0,

    and nothing after censoring.

    See Also
    --------
    BrierBatchTimesLoss : Configurable batch time selection.
    """
    # no objective arguments
    objective_params = ()

    def __init__(self, *, gpu_mode=False):
        r"""Initialize objective options; see BrierLoss."""
        # all unique event times, without cap or sampling
        super().__init__(max_times=None, only_event_times=True, unique_times=True,
                         random_sampling=False, gpu_mode=gpu_mode)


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


def _event_cause_log_hazards(model, x, event_times, event_codes, **kwargs):
    r"""Evaluate each sample's log hazard of the cause of each event, at its time.

    Parameters
    ----------
    model : callable
        Model following the prediction contract of survcraft.adapters.TorchModel.
    x : torch.Tensor, shape (n_samples, n_features)
        Feature matrix.
    event_times : torch.Tensor, shape (n_events,)
        Times of the events.
    event_codes : torch.Tensor of int64 or bool, shape (n_events,)
        Cause codes of the events (booleans read as cause 1).
    **kwargs
        Forwarded to the model, e.g. check_divergence.

    Returns
    -------
    torch.Tensor, shape (n_samples, n_events)
        Entry (j, e) is :math:`\log h_{d_e}(t_e\mid x_j)`, the log hazard
        (mode ``log_hazard``) of sample j for the cause of event e.
    """
    log_hazard = model("log_hazard", x, event_times, **kwargs)  # (n, E, K)
    # select along the event axis: (E, n, K) -> (E, n) -> (n, E)
    return _select_cause(log_hazard.transpose(0, 1), event_codes.long()).transpose(0, 1)


def compute_partial_likelihood_iter(model, x, events, times):
    # dovrebbe essere la versione generale della cox, dove la hazard function dipende dal tempo
    # here we are passing the model, this is not uniform with other losses
    r"""Compute an experimental partial-likelihood variant.

    Parameters
    ----------
    model : torch.nn.Module
        Callable ``model(mode, x, times=None, *, check_divergence="raise")`` following the prediction
        contract of survcraft.adapters.TorchModel.
    x : torch.Tensor, shape (n_samples, n_features)
        Floating feature matrix on the model device.
    events : torch.Tensor of bool, shape (n_samples,)
        True for an observed event, False for right censoring.
    times : torch.Tensor, shape (n_samples,)
        Finite nonnegative event or censoring times on the model device.

    Returns
    -------
    torch.Tensor or float
        Negative sum of event log likelihoods.

    Notes
    -----
    Experimental loop implementation on the model's log hazards.
    Includes singleton risk sets. May return the Python value -0.0 when
    there are no events; does not enforce the scalar tensor contract.
    """
    # inefficient, computing hazard also for censoring times and multiple times for repeated event times
    log_hazards = _event_cause_log_hazards(model, x, times, events)

    acc = 0.0
    for i, t in enumerate(times):
        if events[i]:
            risk_set = times >= t
            if torch.any(risk_set):
                acc += log_hazards[i, i] - torch.logsumexp(log_hazards[risk_set, i], dim=0)
    return -acc

def compute_partial_likelihood_vec(model, x, event, time, epsilon):
    r"""Compute an experimental partial-likelihood variant.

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
    epsilon : float or torch.Tensor
        Numerical floor or denominator offset used by this implementation.

    Returns
    -------
    torch.Tensor, shape ()
        Partial-likelihood objective.

    Notes
    -----
    Experimental vectorized implementation on the model's log hazards.
    Drops singleton risk sets and adds epsilon to denominators, in log
    space. Uses a sum reduction.
    """
    event_time = time[event]
    risk_sets = time.unsqueeze(-1) >= event_time
    # remove eventual risk set with 1 element, since if the hazard is zero then the likelihood is nan
    keep = risk_sets.sum(dim=0) > 1
    log_hazard = _event_cause_log_hazards(model, x, event_time, event[event])
    top = torch.diag(log_hazard[event])[keep]
    # log(sum_{j in R} h_j + epsilon)
    bot = torch.logsumexp(log_hazard.masked_fill(~risk_sets, float("-inf")), dim=-2)
    bot = torch.logaddexp(bot, torch.log(torch.as_tensor(epsilon, dtype=bot.dtype, device=bot.device)))[keep]

    return -torch.sum(top - bot)

def compute_partial_likelihood_vec_safe(model, x, event, time, check_divergence="raise"):
    r"""Compute a stable summed cause-specific hazard partial likelihood.

    Parameters
    ----------
    model : torch.nn.Module
        Callable ``model(mode, x, times=None, *, check_divergence="raise")`` following the prediction
        contract of survcraft.adapters.TorchModel.
    x : torch.Tensor, shape (n_samples, n_features)
        Floating feature matrix on the model device.
    event : torch.Tensor of int64 or bool, shape (n_samples,)
        Cause codes, 0 for right censoring (booleans read as codes 0/1).
    time : torch.Tensor, shape (n_samples,)
        Finite nonnegative event or censoring times on the model device.
    check_divergence : {"raise", "warn", "no"}, default="raise"
        Policy forwarded to the model.

    Returns
    -------
    torch.Tensor, shape ()
        Partial-likelihood objective.

    Notes
    -----
    See :class:`PartialLikelihoodLoss`.
    """
    observed = event > 0
    if not observed.any():
        return torch.zeros((), dtype=time.dtype, device=time.device)

    event_times = time[observed]
    # (n, E): log hazard of every sample for the cause of each event
    log_hazard = _event_cause_log_hazards(model, x, event_times, event[observed], check_divergence=check_divergence)
    risk_sets = time.unsqueeze(-1) >= event_times

    top = torch.diag(log_hazard[observed])
    masked_log_hazard = log_hazard.masked_fill(~risk_sets, float("-inf"))
    bot = torch.logsumexp(masked_log_hazard, dim=0)
    log_lh = top - bot

    if torch.isnan(log_lh).any() or torch.isinf(log_lh).any():
        finite_zero = torch.zeros((), dtype=log_lh.dtype, device=log_lh.device)
        log_lh = torch.where(torch.isfinite(log_lh), log_lh, finite_zero)

    return -torch.sum(log_lh)


def compute_partial_likelihood_sorted(model, x, event, time, epsilon):
    r"""Compute an experimental partial-likelihood variant.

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
    epsilon : float or torch.Tensor
        Numerical floor or denominator offset used by this implementation.

    Returns
    -------
    torch.Tensor, shape ()
        Partial-likelihood objective.

    Notes
    -----
    Experimental approximation using reverse-time sorting and cumulative
    hazards. The current model returns a full hazard matrix, while this
    algorithm assumes one risk value per sample; ordering and event
    broadcasting therefore need review before use. Divides by event count
    and has no event-free guard.
    """
    idx = torch.argsort(-time)
    log_hazard = _event_cause_log_hazards(model, x, time, event)

    event = event[idx]
    log_hazard = log_hazard[idx]
    gamma = log_hazard.max()

    log_cumsum_h = log_hazard.sub(gamma).exp().cumsum(0).add(epsilon).log().add(gamma)
    return - log_hazard.sub(log_cumsum_h).mul(event).sum().div(event.sum())


class PartialLikelihoodLoss(BaseSurvivalLoss):
    r"""Minimize the summed hazard partial likelihood over observed events.

    Notes
    -----
    For each event i, of cause :math:`d_i`, the risk set is
    R(ti) = {j : tj >= ti}. With cause-specific hazards :math:`h_{jk}`, the
    implemented time-dependent cause-specific hazard partial likelihood is

    .. math::

        L=-\sum_{i:d_i>0}\left[\log h_{id_i}(t_i)
           -\log\sum_{j\in R(t_i)}h_{jd_i}(t_i)\right],

    with the log hazards given by the ``log_hazard`` mode of the model (the
    default log modes are floored at :math:`\log 10^{-12}`).

    Samples with an event of another cause stay in the risk set until their
    event time, as in the usual cause-specific Cox model. With a single
    cause this is the all-cause partial likelihood; events are boolean
    indicators or cause codes (0 for right censoring).

    Uses logsumexp for denominators. Tied events share the same full risk
    set (a Breslow-style product); there is no Efron correction. This is a
    sum over events, not a mean, and uses batch risk sets during training.
    Event-free batches return a device-local scalar zero without gradients;
    non-finite log terms are replaced by zero.

    Requests log_hazard.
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
        PartialLikelihoodLoss : Implemented formula and reduction.
        BaseSurvivalLoss : Shared model, tensor, and device contracts.
        """
        events = check_survival_outcomes(events, times)
        return compute_partial_likelihood_vec_safe(model, x, events, times, check_divergence=check_divergence)
