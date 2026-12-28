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
