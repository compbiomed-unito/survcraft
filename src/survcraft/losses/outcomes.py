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
