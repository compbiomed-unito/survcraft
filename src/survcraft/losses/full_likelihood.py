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
