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
