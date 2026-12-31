r"""Composable scalar objectives for right-censored survival models.

Notes
-----
Losses receive the model itself and request the prediction modes they
need. See :class:`BaseSurvivalLoss` for tensor, device, and composition
contracts. Classification objectives omit uninformative censored pairs;
they do not implement inverse-probability-of-censoring weighting (IPCW).
"""

from .base import BaseSurvivalLoss, LinearCombinationLoss
from .bce import BCEBatchTimesLoss
from .brier import BrierBatchTimesLoss, BrierLoss
from .classification import ClassificationBatchTimesLoss, ClassificationFixedTimesLoss, ClassificationLoss
from .full_likelihood import FullLikelihoodLoss
from .partial_likelihood import PartialLikelihoodLoss
from .squared import SquaredLoss


__all__ = [
    "BrierLoss",
    "SquaredLoss",
    "PartialLikelihoodLoss",
    "FullLikelihoodLoss",
    "BrierBatchTimesLoss",
    "BCEBatchTimesLoss",
]
