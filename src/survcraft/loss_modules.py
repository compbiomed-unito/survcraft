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

__all__ = [
    "BrierLoss",
    "SquaredLoss",
    "PartialLikelihoodLoss",
    "FullLikelihoodLoss",
    "BrierBatchTimesLoss",
    "BCEBatchTimesLoss",
]


# Outcome encodings understood by check_survival_outcomes, each mapped to the
# prediction mode a classification loss requests for that target:
# - "all_cause": all-cause failure F(t) = 1 - S(t), shape (n, T);
# - "cif": cumulative incidence functions F_k(t), shape (n, T, K);
# - "module_conditional": module-conditional survivals S_k(t) of each cause-specific module, (n, T, K).
TARGET_MODES = {"all_cause": "failure", "cif": "cif", "module_conditional": "module_conditional_survival"}


def check_survival_outcomes(events, times, target="all_cause"):
    r"""Check event dtype and outcome shapes, returning the target encoding.

    Parameters
    ----------
    events : torch.Tensor of bool or integer, shape (n_samples,)
        Observed-event indicators, or cause codes with 0 for right censoring
        and k >= 1 for an event of cause k.
    times : torch.Tensor, shape (n_samples,)
        Matching event or censoring times.
    target : {"all_cause", "cif", "module_conditional"}, default="all_cause"
        Outcome encoding required by the caller. ``"all_cause"`` collapses
        causes into a single event; ``"cif"`` and ``"module_conditional"`` keep the cause
        codes, as needed by competing-risks objectives.

    Returns
    -------
    torch.Tensor of bool or int64, shape (n_samples,)
        For ``"all_cause"``, ``events`` itself if boolean, otherwise the
        all-cause indicator ``events > 0``. For ``"cif"`` and ``"module_conditional"``,
        int64 cause codes; a boolean tensor becomes codes 0/1.

    Raises
    ------
    TypeError
        If events is neither boolean nor integer.
    ValueError
        If events is not one-dimensional, times has a different shape, or
        target is unknown.

    Notes
    -----
    This helper does not check nonnegativity of codes or times, finiteness,
    nonempty input, device compatibility, or that codes do not exceed the
    number of model causes: those checks need a device-to-host readback and
    are performed once on the CPU by the adapters
    (:meth:`survcraft.adapters.SurvivalPredictor.train`). Callers must satisfy
    the full loss contract.
    """
    if target not in TARGET_MODES:
        raise ValueError(f"target must be one of {sorted(TARGET_MODES)}, got {target!r}")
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
    if target == "all_cause":
        # single-risk objectives treat an event of any cause as an event
        return events if events.dtype is torch.bool else events > 0
    # competing-risks targets keep the codes; .long() is a no-op for int64
    # and maps booleans to codes 0/1 (a single cause)
    return events.long()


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
    shape ``(n_samples, n_features)``, boolean event indicators and floating
    times have shape ``(n_samples,)``. Times must be finite and nonnegative;
    True denotes an observed event, False right censoring. The model
    implements :class:`survcraft.adapters.TorchModel` prediction modes,
    returning matrices for shared time vectors and vectors for summaries.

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
            non-default arguments, e.g. ``"BrierLoss(target='module_conditional')"``.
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
            For example ``"1 * FullLikelihoodLoss + 0.1 * BrierLoss(target='module_conditional')"``.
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

def _use_parallelized_standard_fll(model, gpu):
    r"""Decide whether one joint survival/density call is the cheaper path for standard likelihood.

    Parameters
    ----------
    model : callable
        Model passed to the loss.
    gpu : bool
        Evaluation path of the loss.

    Returns
    -------
    bool
        True to use `compute_standard_fll_parallelized`, False to use
        `compute_standard_fll`.

    Notes
    -----
    Both paths compute the same value; they differ in cost.

    - Without a survival module, or if the module cannot evaluate
      ``"survival_and_density"`` at per-sample times natively (it would fall
      back to an (n, n) matrix), the two-call path is kept.
    - ``gpu=True``: the two-call path already evaluates every row for both
      outputs, so one joint call does no extra module work and runs the
      input network and parameter transform once instead of twice. Always
      joint.
    - ``gpu=False``: the two-call path evaluates density only on events and
      survival only on censored samples (n rows in total, network included);
      the joint call evaluates both outputs on every row. Sharing per-row
      intermediates is not expected to compensate for the additional work,
      so it is used only if the module declares ``prefer_joint_call = True``

    The decision reads class attributes only: no device synchronization.
    """
    module = getattr(model, "survival_module", None)
    if module is None:
        return False
    if "survival_and_density" not in getattr(module, "per_sample_modes", ()):
        return False
    return gpu or bool(getattr(module, "prefer_joint_call", False))


def compute_standard_fll_parallelized(model, x, events, times, gpu, censoring_alpha, check_divergence="raise"):
    r"""Evaluate the standard full negative log likelihood with one joint model call.

    Same value and signature as `compute_standard_fll`, but survival and
    density come from a single ``"survival_and_density"`` call instead of two
    separate ones. This pays off for modules that derive one quantity from the
    other (e.g. density = hazard * survival, or finite-element models whose
    survival and density share an expensive solve), because the shared
    intermediates are computed once.

    Parameters
    ----------
    model, x, events, times, censoring_alpha, check_divergence
        As in `compute_standard_fll`.
    gpu : bool
        Unused: the joint call already evaluates the whole batch with fixed
        shapes, which is the gpu path; it is kept for a uniform signature.

    Returns
    -------
    torch.Tensor, shape ()
        :math:`-\frac1N\sum_i[e_i\log f_i(t_i)+\alpha(1-e_i)\log S_i(t_i)]`.

    Notes
    -----
    Each sample is evaluated only at its own time (per-sample times of
    shape (n, 1)), so modules listing ``"survival_and_density"`` in
    ``per_sample_modes`` do O(n) work. :class:`FullLikelihoodLoss` selects
    it through ``joint_call`` (by default when :func:`_use_parallelized_standard_fll` says
    it is cheaper).
    """
    # one call: both outputs of shape (n, 1), sample i at its own time t_i
    survival, density = model("survival_and_density", x, times.unsqueeze(-1),
                              check_divergence=check_divergence)
    # keep f on events and S on censored samples; the other entries become 1
    # (log 0) and masked_fill blocks their gradient, as on the gpu path
    density = density[:, 0].masked_fill(~events, 1.0)
    survival = survival[:, 0].masked_fill(events, 1.0)
    return _standard_fll_from_predictions(density, survival, censoring_alpha)


def _evaluate_at_paired_times(model, mode, x, times, rows, gpu, check_divergence):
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
        Prediction mode, e.g. ``"density"``, ``"survival"``, ``"cs_hazard"``.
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

    Returns
    -------
    torch.Tensor, shape (n,) or (n, K)
        Prediction of sample i at time t_i, aligned with the full batch.
        Rows not needed hold 1.0, whose log is 0, so callers can take logs
        and sum on the full batch without further masking.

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
        return preds.masked_fill(~mask, 1.0)
    # Only `rows` were evaluated: put them back into a full-size tensor of ones.
    # index_put is out of place and differentiable.
    full = preds.new_ones((len(times),) + preds.shape[1:])
    return full.index_put((rows,), preds)


def compute_standard_fll(model, x, events, times, gpu, censoring_alpha, check_divergence="raise"):
    r"""Evaluate the standard full negative log likelihood of the all-cause time.

    Parameters
    ----------
    model, x, times
        As in :meth:`FullLikelihoodLoss.forward`.
    events : torch.Tensor of bool, shape (n,)
        All-cause event indicators.
    gpu : bool
        Evaluation path of :func:`_evaluate_at_paired_times`.
    censoring_alpha : float
        Weight of the censored term.
    check_divergence : {"raise", "warn", "no"}
        Policy forwarded to the model.

    Returns
    -------
    torch.Tensor, shape ()
        :math:`-\frac1N\sum_i[e_i\log f_i(t_i)+\alpha(1-e_i)\log S_i(t_i)]`,
        with logarithms floored by :func:`safe_log`.
    """
    # f on events, S on censored samples; the other entries are 1 (log 0)
    density = _evaluate_at_paired_times(model, "density", x, times, events, gpu, check_divergence)
    survival = _evaluate_at_paired_times(model, "survival", x, times, ~events, gpu, check_divergence)

    return _standard_fll_from_predictions(density, survival, censoring_alpha)


def _standard_fll_from_predictions(density, survival, censoring_alpha):
    r"""Reduce aligned density and survival predictions to the standard full negative log likelihood.

    Parameters
    ----------
    density, survival : torch.Tensor, shape (n,)
        f_i(t_i) on events and S_i(t_i) on censored samples, 1.0 elsewhere.
    censoring_alpha : float
        Weight of the censored term.

    Returns
    -------
    torch.Tensor, shape ()
        Mean negative log likelihood (see :func:`compute_standard_fll`).
    """
    log_lik = safe_log(density) + censoring_alpha * safe_log(survival)
    return -log_lik.mean()


def compute_competing_fll(model, x, events, times, gpu, censoring_alpha, check_divergence="raise"):
    r"""Evaluate the competing-risks full negative log likelihood through module-conditional terms.

    Parameters
    ----------
    model, x, times
        As in :meth:`FullLikelihoodLoss.forward`.
    events : torch.Tensor of int64, shape (n,)
        Cause codes, 0 meaning right censoring.
    gpu, censoring_alpha, check_divergence
        As in :func:`compute_standard_fll`.

    Returns
    -------
    torch.Tensor, shape ()
        With module-conditional hazards :math:`h_k` and survivals :math:`S_k`, the
        subdensity of cause k is :math:`h_kS=h_k\prod_jS_j`, so

        .. math::

            L=-\frac1N\sum_i\Bigl[[d_i>0]\log h_{d_i}(t_i)
                +w_i\sum_k\log S_k(t_i)\Bigr],\qquad
            w_i=[d_i>0]+\alpha[d_i=0].

        Only module-conditional functions appear, each inside its own logarithm: no
        product of probabilities is formed (and cannot underflow) and no
        cumulative incidence integral is needed.
    """
    observed = events > 0

    # S_k(t_i) is needed for every sample: (n, K)
    module_conditional_survival = _evaluate_at_paired_times(model, "module_conditional_survival", x, times, None, gpu, check_divergence)
    # h_k(t_i) only for events; censored rows hold 1 in every column: (n, K)
    cs_hazard = _evaluate_at_paired_times(model, "cs_hazard", x, times, observed, gpu, check_divergence)

    # Hazard of the observed cause: (n,)
    if cs_hazard.shape[-1] == 1:  # if there is only one cause, the hazard is in column 0
        # A single cause absorbs every event, whatever its code: codes > 1 on
        # a single-risk model mean "event". Selecting the only column is free
        # (no readback) and keeps direct calls, which bypass the adapter, safe.
        hazard = cs_hazard[:, 0]
    else: 
        # code k -> column k-1. Censored rows (code 0) read column 0, which
        # holds 1. Codes are assumed not to exceed K: that check needs a
        # device-to-host readback, so it is done once on the CPU by the
        # adapter; an out-of-range code makes gather fail, not pass silently.
        hazard = cs_hazard.gather(-1, (events - 1).clamp_min(0).unsqueeze(-1)).squeeze(-1)  # in this context "gather" returns the hazard of the observed cause, or 1 for censored samples

    weight = torch.where(observed, 1.0, censoring_alpha).to(module_conditional_survival.dtype)
    log_lik = safe_log(hazard) + weight * safe_log(module_conditional_survival).sum(dim=-1)
    return -log_lik.mean()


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
    target : {"all_cause", "module_conditional"}, default="all_cause"
        Likelihood of the all-cause outcome, ignoring causes, or of the
        (time, cause) outcome of a competing-risks model, evaluated through
        its module-conditional distributions.
    joint_call : {"auto", True, False}, default="auto"
        For ``"all_cause"`` only: evaluate survival and density with one
        ``"survival_and_density"`` call (:func:`compute_standard_fll_parallelized`)
        or with two separate calls (:func:`compute_standard_fll`). ``"auto"``
        chooses per call with :func:`_use_parallelized_standard_fll`. Both give the same
        value, so this is not part of :meth:`history_key`; the joint call
        evaluates the whole batch even with gpu_mode=False, which matters
        only for batch-dependent layers in training mode.

    Attributes
    ----------
    censoring_alpha : float
        Weight of the censored term.
    gpu : bool
        Selected evaluation path.
    target : str
        Selected likelihood.
    joint_call : str or bool
        Selected evaluation strategy for ``"all_cause"``.

    Raises
    ------
    ValueError
        If censoring_alpha is negative, target is unknown (``"cif"`` included,
        see Notes), gpu_mode is not a boolean (the legacy reference path
        selected by None has been removed), or joint_call is not one of
        ``"auto"``, True, False.

    Notes
    -----
    **all_cause.** For batch size N, all-cause event indicators
    :math:`e_i=[d_i>0]` and observed times :math:`t_i`,

    .. math::

        L=-\frac1N\sum_i\left[
            e_i\ell(f_i(t_i))
            +\alpha(1-e_i)\ell(S_i(t_i))\right],

    with :math:`\ell` the floored logarithm :func:`safe_log`.

    On a competing-risks model this constrains only the all-cause
    distribution :math:`f=\sum_kh_kS`: the causes are ignored and the module-conditional
    distributions are not identified separately.

    **module_conditional.** Events are cause codes :math:`d_i\in\{0,\dots,K\}`, 0 meaning
    right censoring; a boolean indicator is read as a single cause. The
    likelihood of the observed (time, cause) pairs uses the subdensity
    :math:`f_k=h_kS` of the observed cause. Since :math:`f_k=h_k\prod_jS_j`
    and :math:`S=\prod_jS_j` in terms of the module-conditional hazards :math:`h_k`
    (mode ``cs_hazard``) and survivals :math:`S_k` (mode ``module_conditional_survival``),
    it is evaluated in the decomposed form

    .. math::

        L=-\frac1N\sum_i\Bigl[
            [d_i>0]\,\ell\bigl(h_{d_i}(t_i)\bigr)
            +w_i\sum_k\ell\bigl(S_k(t_i)\bigr)\Bigr],
        \qquad w_i=[d_i>0]+\alpha[d_i=0],

    where only module-conditional functions appear, each inside its own logarithm: no
    product of probabilities can underflow and no cumulative incidence
    integral is computed. There is no separate ``"cif"`` target: the
    likelihood of (time, cause) is the same however the model is
    parametrized, and this is it. With a single cause every event is an
    event of that cause, whatever its code, and the two targets agree up to
    the hazard floor :math:`h=f/\max(S,\epsilon)`. For K > 1 the codes must
    not exceed K; to avoid a per-batch device-to-host readback this is not
    checked here but once by :meth:`survcraft.adapters.SurvivalPredictor.train`.

    Both targets use :math:`\ell(p)=\log\max(p,10^{-12})` (:func:`safe_log`):
    a zero or tiny probability is a large finite penalty with zero gradient,
    while NaN or positive infinity give a non-finite loss that the divergence
    policy reports. Empty groups contribute zero.

    Both paths evaluate each sample only at its own time, through per-sample
    times (:func:`_evaluate_at_paired_times`): O(n) work for modules that support them,
    an (n, n) matrix inside the others. For ``"all_cause"``, ``joint_call``
    chooses between two calls (density, survival) and one joint
    ``"survival_and_density"`` call; see :func:`_use_parallelized_standard_fll` for the
    automatic rule.
    """
    # arguments shown in history_key when not at their defaults
    objective_params = ("censoring_alpha", "target")
    # the likelihood of (time, cause) does not depend on how it is computed:
    # a "cif" target would be the same objective as "module_conditional"
    targets = ("all_cause", "module_conditional")

    def __init__(self, censoring_alpha: float = 1.0, gpu_mode: bool = False, target: str = "module_conditional",
                 joint_call="auto"):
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
        if target not in self.targets:
            raise ValueError(
                f"target must be one of {list(self.targets)}, got {target!r}"
                + ("; the likelihood of (time, cause) is the 'module_conditional' target" if target == "cif" else "")
            )
        if not isinstance(gpu_mode, bool):
            raise ValueError(
                f"gpu_mode must be True or False, got {gpu_mode!r}"
                + ("; the legacy reference path (None) has been removed" if gpu_mode is None else "")
            )
        if not (isinstance(joint_call, bool) or joint_call == "auto"):
            raise ValueError(f'joint_call must be "auto", True or False, got {joint_call!r}')
        self.censoring_alpha = censoring_alpha
        self.gpu = gpu_mode
        self.target = target
        self.joint_call = joint_call

    def forward(self, model, x, events, times, *, check_divergence="raise"):
        r"""Compute the scalar objective defined by this loss.

        Parameters
        ----------
        model : torch.nn.Module
            Callable ``model(mode, x, times=None, *, check_divergence="raise")``
            following the prediction contract of survcraft.adapters.TorchModel,
            supporting ``density`` and ``survival`` (``"all_cause"``) or
            ``cs_hazard`` and ``module_conditional_survival`` (``"module_conditional"``).
        x : torch.Tensor, shape (n_samples, n_features)
            Floating feature matrix on the model device.
        events : torch.Tensor of bool or int, shape (n_samples,)
            Cause codes, 0 for right censoring and k >= 1 for cause k; a
            boolean tensor is read as codes 0/1. For ``"all_cause"`` any
            positive code is an event.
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
        # booleans for "all_cause", int64 cause codes for "module_conditional"
        events = check_survival_outcomes(events, times, self.target)

        if self.target == "module_conditional":
            likelihood = compute_competing_fll
        else:
            # resolved per call: attribute lookups only, no device work
            joint = _use_parallelized_standard_fll(model, self.gpu) if self.joint_call == "auto" else self.joint_call
            likelihood = compute_standard_fll_parallelized if joint else compute_standard_fll
        return likelihood(model, x, events, times, self.gpu, self.censoring_alpha, check_divergence)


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


def build_classification_targets(target, pred_times, events, times, n_causes):
    r"""Build informative masks and binary labels for a classification target.

    Parameters
    ----------
    target : {"module_conditional", "cif", "all_cause"}
        Classification target, see :class:`ClassificationLoss`.
    pred_times : torch.Tensor, shape (n_pred_times,)
        Shared evaluation times.
    events : torch.Tensor of bool or int64, shape (n_samples,)
        Outcome encoding returned by :func:`check_survival_outcomes` for
        ``target``: boolean indicators or cause codes (0 = censored).
    times : torch.Tensor, shape (n_samples,)
        Observed times.
    n_causes : int
        Length K of the cause axis of the predictions; 1 for ``"all_cause"``
        and for single-risk modules.

    Returns
    -------
    mask : torch.Tensor of bool, shape (n_samples, n_pred_times, n_causes)
        Informative (sample, time, cause) triples.
    labels : torch.Tensor of bool, shape (n_samples, n_pred_times, n_causes)
        Binary labels of the probability predicted for ``target``: event
        occurred for ``"all_cause"`` and ``"cif"``, still event-free for
        ``"module_conditional"``.

    Notes
    -----
    With :math:`d_i` the cause code of sample i, the masks and labels are

    .. math::

        \text{cif, all\_cause:}\quad
        M_{ijk}=\mathbf{1}\{t_i>u_j\ \mathrm{or}\ d_i>0\},\quad
        y_{ijk}=\mathbf{1}\{t_i\leq u_j\ \mathrm{and}\ d_i=k\},

        \text{module\_conditional:}\quad
        M_{ijk}=\mathbf{1}\{t_i>u_j\ \mathrm{or}\ d_i=k\},\quad
        y_{ijk}=\mathbf{1}\{t_i>u_j\}.

    With ``n_causes == 1`` every event is an event of the only cause, so
    integer codes are collapsed to the all-cause indicator. Codes larger
    than ``n_causes`` are not detected (that would need a device-to-host
    readback): they match no cause column. Results are broadcast views of
    (n, T, 1) and (n, 1, K) tensors, built without host synchronization.
    """
    # (n, T, 1): sample i is still event-free at u_j. Its complement
    # t_i <= u_j means the outcome at u_j is known, unless i is censored.
    at_risk = (times.unsqueeze(-1) > pred_times).unsqueeze(-1)

    # (n, 1, K): one-hot encoding of the observed cause, code k -> column k-1;
    # censored samples (code 0) match no column. A single cause absorbs every
    # event, which also covers boolean indicators and the "all_cause" target.
    if n_causes == 1:
        cause = (events > 0).unsqueeze(-1)
    else:
        cause = events.unsqueeze(-1) == torch.arange(
            1, n_causes + 1, device=events.device
        )
    cause = cause.unsqueeze(-2)

    if target == "module_conditional":
        # The module-conditional time of cause k is observed only after an event of cause
        # k; an event of another cause censors it. S_k must be 1 while the
        # sample is at risk and 0 after an event of cause k.
        mask = at_risk | cause
        labels = at_risk
    else:
        # "cif" / "all_cause": after any event the outcome is known for every
        # cause. F_k(u_j) must be 1 after an event of cause k and 0 otherwise,
        # including forever after an event of another cause.
        mask = at_risk | (events > 0).view(-1, 1, 1)
        labels = ~at_risk & cause

    shape = (len(times), len(pred_times), n_causes)
    return mask.expand(shape), labels.expand(shape)


class ClassificationLoss(BaseSurvivalLoss):
    r"""Define classification objectives on informative time/outcome pairs.

    Parameters
    ----------
    gpu_mode : bool, default=False
        Use fixed-size masked, elementwise reduction when True, or indexed
        mean reduction when False. These paths are intended for GPU and CPU
        respectively, but either can run on either device. Selection is
        explicit, independent of the input device.
    target : {"module_conditional", "cif", "all_cause"}, default="module_conditional"
        Classified probability. ``"module_conditional"`` uses the module-conditional survivals
        :math:`S_k` produced by each cause-specific module (mode
        ``module_conditional_survival``), ``"cif"`` the cumulative incidence functions
        :math:`F_k` (mode ``cif``), and ``"all_cause"`` the all-cause failure
        probability :math:`F` (mode ``failure``), collapsing causes into a
        single event.

    Attributes
    ----------
    gpu : bool
        Selected reduction path, initialized from gpu_mode.
    target : str
        Selected classification target.

    Raises
    ------
    ValueError
        If target is unknown.

    Notes
    -----
    Events are cause codes :math:`d_i\in\{0,\dots,K\}`, 0 meaning right
    censoring; a boolean indicator is read as a single cause (codes 0/1).
    For evaluation times :math:`u_j` and causes :math:`k`, predictions,
    informative masks and binary labels are

    .. math::

        \text{cif, all\_cause:}\quad p_{ijk}=F_{ik}(u_j),\quad
        M_{ijk}=\mathbf{1}\{t_i>u_j\ \mathrm{or}\ d_i>0\},\quad
        y_{ijk}=\mathbf{1}\{t_i\leq u_j\ \mathrm{and}\ d_i=k\},

        \text{module\_conditional:}\quad p_{ijk}=S_{ik}(u_j),\quad
        M_{ijk}=\mathbf{1}\{t_i>u_j\ \mathrm{or}\ d_i=k\},\quad
        y_{ijk}=\mathbf{1}\{t_i>u_j\},

    with :math:`K=1` and :math:`F_{i1}=F_i` for ``"all_cause"``. Under
    ``"cif"`` an event of another cause is informative with label 0, as the
    CIF of cause k will never reach that sample. Under ``"module_conditional"`` a sample
    at risk contributes for every cause, while after an event of cause k
    only :math:`S_k` is informative: the module-conditional times of the other causes
    are censored by that event. Censoring at or before an evaluation time
    is omitted for every target, and no IPCW correction is applied.

    ``"module_conditional"`` is evaluated in closed form, while ``"cif"`` requires the
    numerical integration of
    :class:`survcraft.survival_modules.CompetingRisksSurvivalModule`. Module-conditional
    survivals are identifiable only under the independence assumption of
    that model. With a single-cause model the three targets coincide up to
    rounding: ``cif`` equals ``failure`` and the module-conditional labels and survival
    are complements of the failure ones, under which the squared error and
    the binary cross entropy are invariant.

    The reduction is a mean over all informative (sample, time, cause)
    triples, not an average of per-time or per-cause means. An empty mask
    can produce NaN.

    Event codes must not exceed the number of model causes K. This is not
    checked here, since it needs a device-to-host readback per batch, but
    once on the CPU by :meth:`survcraft.adapters.SurvivalPredictor.train`;
    out-of-range codes are otherwise treated as uninformative under
    ``"module_conditional"`` and as events of no cause under ``"cif"``.

    With gpu_mode=True, predictions and labels keep their full (n, T, K)
    shape during reduction; excluded predictions are replaced with safe
    values before evaluating the criterion. With gpu_mode=False, informative
    triples are selected by boolean indexing. Both
    paths use labels with the prediction dtype and compute the same
    objective up to floating-point rounding. Neither repairs invalid
    upstream gradients. Grid selection can still synchronize CUDA even in
    the masked path.

    Subclasses select times with get_times and a classification criterion
    with get_classification_loss. The indexed path requires a scalar mean;
    the masked path requires reduction="none" and one loss per triple.
    """
    # arguments shown in history_key when not at their defaults
    objective_params = ("target",)

    def __init__(self, gpu_mode: bool = False, target: str = "module_conditional"):
        r"""Initialize the reduction path and target; see ClassificationLoss."""
        super().__init__()
        if target not in TARGET_MODES:
            raise ValueError(f"target must be one of {sorted(TARGET_MODES)}, got {target!r}")
        self.gpu = gpu_mode
        self.target = target

    @abc.abstractmethod
    def get_times(self, event: torch.BoolTensor, time: Tensor) -> Tensor:
        r"""Choose the shared classification evaluation grid.

        Parameters
        ----------
        event : torch.Tensor of bool, shape (n_samples,)
            All-cause observed-event indicators, for every target.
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
            Callable ``model(mode, x, times=None, *, check_divergence="raise")`` following the prediction
            contract of survcraft.adapters.TorchModel, supporting the mode
            required by the target (``module_conditional_survival``, ``cif`` or ``failure``).
        x : torch.Tensor, shape (n_samples, n_features)
            Floating feature matrix on the model device.
        events : torch.Tensor of bool or int, shape (n_samples,)
            Cause codes, 0 for right censoring and k >= 1 for cause k; a
            boolean tensor is read as codes 0/1. For ``"all_cause"`` any
            positive code is an event.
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
        # validate outcomes: booleans for "all_cause", int64 cause codes otherwise
        events = check_survival_outcomes(events, times, self.target)
        # the evaluation grid always depends on events of any cause
        observed = events if events.dtype is torch.bool else events > 0

        # get predictions at appropriate times
        pred_times = self.get_times(observed, times)

        preds = model(TARGET_MODES[self.target], x, pred_times, check_divergence=check_divergence)
        if preds.ndim == 2:
            # "failure" has no cause axis: add one of length 1, so that every
            # target shares the (n, T, K) layout below
            preds = preds.unsqueeze(-1)
        n_causes = preds.shape[-1]

        if self.gpu:
            # Keep masks on-device instead of extracting variable-length triples.
            mask, y = build_classification_targets(self.target, pred_times, events, times, n_causes)

            # Mask before the criterion: NaNs and invalid BCE probabilities in
            # excluded triples must never enter its forward/backward calculation.
            safe_preds = preds.masked_fill(~mask, 0.5)
            pair_losses = self.get_classification_loss()(
                safe_preds, y.to(preds.dtype), reduction="none")
            return pair_losses.masked_fill(~mask, 0.0).sum() / mask.sum()
        else:
            # informative triples and their binary outcomes
            mask, y = build_classification_targets(self.target, pred_times, events, times, n_causes)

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
    gpu_mode, target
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
    objective_params = ("max_times", "only_event_times", "unique_times", "random_sampling", "target")

    def __init__(self, max_times=100, only_event_times=True, unique_times=False, random_sampling=False, *, gpu_mode=False, target="module_conditional"):
        r"""Initialize objective options and registered state.

        See Also
        --------
        ClassificationBatchTimesLoss : Constructor parameters and objective definition.
        """
        super().__init__(gpu_mode=gpu_mode, target=target)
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
    gpu_mode, target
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
    objective_params = ("times", "target")

    def __init__(self, times=None, *, gpu_mode=False, target="module_conditional"):
        r"""Initialize objective options and registered state.

        See Also
        --------
        ClassificationFixedTimesLoss : Constructor parameters and objective definition.
        """
        super().__init__(gpu_mode=gpu_mode, target=target)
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
    Computes :math:`L=\sum_{ijk}M_{ijk}(p_{ijk}-y_{ijk})^2/\sum_{ijk}M_{ijk}`.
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

        L=-\frac{\sum_{ijk}M_{ijk}[y_{ijk}\log p_{ijk}
           +(1-y_{ijk})\log(1-p_{ijk})]}{\sum_{ijk}M_{ijk}}.

    With ``"module_conditional"`` the logarithms act on :math:`S_k` (label 1 while at
    risk) and on :math:`1-S_k` (label 0 after an event of cause k).
    PyTorch binary_cross_entropy clamps log terms to at least -100.
    """
    @staticmethod
    def get_classification_loss():
        r"""Return the mean classification criterion.

        Returns
        -------
        callable
            PyTorch binary cross entropy, supporting reduction="none".
        """
        return torch.nn.functional.binary_cross_entropy


class BrierLoss(BrierBatchTimesLoss):
    r"""Evaluate unweighted Brier error at all unique observed event times.

    Parameters
    ----------
    target : {"all_cause", "module_conditional", "cif"}, default="all_cause"
        Classified probability; see :class:`ClassificationLoss`. Unlike
        the parent classes, the default is ``"all_cause"``.
    gpu_mode
        See :class:`ClassificationLoss`.

    Notes
    -----
    Shortcut for ``BrierBatchTimesLoss(max_times=None, unique_times=True)``:
    evaluation times are all unique event times of any cause, or all unique
    observed times when no events occur, without truncation or sampling.
    With ``target="module_conditional"`` a sample contributes at time :math:`u_j`

    .. math::

        \sum_k\bigl(1-S_{ik}(u_j)\bigr)^2\ \text{if}\ t_i>u_j,\qquad
        S_{id_i}(u_j)^2\ \text{if}\ t_i\leq u_j\ \text{and}\ d_i>0,

    and nothing after censoring.

    See Also
    --------
    BrierBatchTimesLoss : Configurable batch time selection.
    FullLikelihoodLoss : Likelihood, with the same targets.
    """
    # arguments shown in history_key when not at their defaults
    objective_params = ("target",)

    def __init__(self, target="all_cause", *, gpu_mode=False):
        r"""Initialize objective options; see BrierLoss."""
        # all unique event times, without cap or sampling
        super().__init__(max_times=None, only_event_times=True, unique_times=True,
                         random_sampling=False, gpu_mode=gpu_mode, target=target)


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
        events : torch.Tensor of bool, shape (n_samples,)
            True for an observed event, False for right censoring.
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
            If event indicators are not boolean.
        ValueError
            If outcome shapes are invalid.

        See Also
        --------
        SquaredLoss : Implemented formula and reduction.
        BaseSurvivalLoss : Shared model, tensor, and device contracts.
        """
        events = check_survival_outcomes(events, times)  #replace integer cause codes with boolean indicators for observed events
        preds = model("expected_time", x, check_divergence=check_divergence)
        return compute_squared_loss(preds, events, times)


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
    Experimental loop implementation using unprotected log hazard ratios.
    Includes singleton risk sets. May return the Python value -0.0 when
    there are no events; does not enforce the scalar tensor contract.
    """
    hazards = model(
        "hazard", x, times
    )  # inefficient, computing hazard also for censoring times and multiple times for repeated event times

    acc = 0.0
    for i, t in enumerate(times):
        if events[i]:
            risk_set = times >= t
            if torch.any(risk_set):
                acc += torch.log(hazards[i, i] / torch.sum(hazards[risk_set, i]))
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
    Experimental vectorized implementation. Drops singleton risk sets,
    adds epsilon to denominators, and takes unprotected log ratios. Uses
    a sum reduction; may produce infinities for zero numerator hazards.
    """
    event_time = time[event]
    risk_sets = time.unsqueeze(-1) >= event_time
    # remove eventual risk set with 1 element, since if the hazard is zero then the likelihood is nan
    keep = risk_sets.sum(dim=0) > 1
    hazard = model("hazard", x, event_time)
    top = torch.diag(hazard[event])[keep]
    bot = torch.sum(hazard * risk_sets, dim=-2)[keep]
    lh = top / (bot + epsilon)

    return -torch.sum(torch.log(lh))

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
    The single logarithm used by the likelihood objectives. Values below the
    floor, zero included, give ``log(epsilon)`` (a large finite penalty) with
    zero gradient; the floor also keeps 1/x finite, so subnormal values
    cannot produce infinite gradients. NaN stays NaN and positive infinity
    stays infinite, so invalid predictions yield a non-finite loss that the
    divergence policy reports.
    """
    if isinstance(epsilon, Tensor):
        # a registered buffer may live on another device than the predictions
        epsilon = epsilon.to(x.device)
    return torch.log(torch.clamp(x, min=epsilon))


def compute_partial_likelihood_vec_safe(model, x, event, time, epsilon, check_divergence="raise"):
    r"""Compute a stable summed hazard partial likelihood.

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
    For each event i, the risk set is R(ti) = {j : tj >= ti}.
    The implemented time-dependent hazard partial likelihood is

    .. math::

        L=-\sum_{i:e_i=1}\left[\log\max(h_i(t_i),\epsilon)
           -\log\sum_{j\in R(t_i)}\max(h_j(t_i),\epsilon)\right].

    Uses logsumexp for denominators. Tied events share the same full risk
    set (a Breslow-style product); there is no Efron correction. This is a
    sum over events, not a mean, and uses batch risk sets during training.
    Event-free batches return a device-local scalar zero without gradients;
    non-finite log terms are replaced by zero.
    """
    if not event.any():
        return torch.zeros((), dtype=time.dtype, device=time.device)

    event_times = time[event]
    hazard = model("hazard", x, event_times, check_divergence=check_divergence)
    risk_sets = time.unsqueeze(-1) >= event_times
    log_hazard = safe_log(hazard, epsilon)

    top = torch.diag(log_hazard[event])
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
    log_hazard = safe_log(model("hazard", x, time), epsilon)

    event = event[idx]
    log_hazard = log_hazard[idx]
    gamma = log_hazard.max()

    log_cumsum_h = log_hazard.sub(gamma).exp().cumsum(0).add(epsilon).log().add(gamma)
    return - log_hazard.sub(log_cumsum_h).mul(event).sum().div(event.sum())


class PartialLikelihoodLoss(BaseSurvivalLoss):
    r"""Minimize the summed hazard partial likelihood over observed events.

    Parameters
    ----------
    epsilon : float, default=1e-12
        Lower bound for hazard values before logarithms; should be positive.

    Attributes
    ----------
    epsilon : torch.Tensor
        Registered float32 numerical-floor buffer.

    Notes
    -----
    For each event i, the risk set is R(ti) = {j : tj >= ti}.
    The implemented time-dependent hazard partial likelihood is

    .. math::

        L=-\sum_{i:e_i=1}\left[\log\max(h_i(t_i),\epsilon)
           -\log\sum_{j\in R(t_i)}\max(h_j(t_i),\epsilon)\right].

    Uses logsumexp for denominators. Tied events share the same full risk
    set (a Breslow-style product); there is no Efron correction. This is a
    sum over events, not a mean, and uses batch risk sets during training.
    Event-free batches return a device-local scalar zero without gradients;
    non-finite log terms are replaced by zero.

    Requests hazard.
    The positive epsilon contract is not validated by the constructor.
    """
    # arguments shown in history_key when not at their defaults
    objective_params = ("epsilon",)

    def __init__(self, epsilon=1e-12):
        r"""Initialize objective options and registered state.

        See Also
        --------
        PartialLikelihoodLoss : Constructor parameters and objective definition.
        """
        super().__init__()
        self.register_buffer("epsilon", torch.tensor(epsilon, dtype=torch.float32))

    def forward(self, model, x, events, times, *, check_divergence="raise"):
        r"""Compute the scalar objective defined by this loss.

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
            If event indicators are not boolean.
        ValueError
            If outcome shapes are invalid.

        See Also
        --------
        PartialLikelihoodLoss : Implemented formula and reduction.
        BaseSurvivalLoss : Shared model, tensor, and device contracts.
        """
        events = check_survival_outcomes(events, times)  #replace integer cause codes with boolean indicators for observed events
        return compute_partial_likelihood_vec_safe(model, x, events, times, epsilon=self.epsilon, check_divergence=check_divergence)
