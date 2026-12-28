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
