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
