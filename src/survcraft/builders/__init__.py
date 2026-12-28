r"""Builders: scikit-learn-style factories for input and survival modules.

Notes
-----
A builder holds constructor options and creates a fresh PyTorch module for
each fit. Input builders map feature counts to :mod:`survcraft.inputs`
modules; survival builders may preprocess observed outcomes before
constructing :mod:`survcraft.survival` modules.
"""

from .inputs import BaseInputAdapter, FeedForwardNetAdapter, LinearFunctionInputAdapter
from .survival import (
    AcceleratedFailureTimeSurvivalAdapter,
    BaseSurvivalAdapter,
    CompetingRisksSurvivalAdapter,
    DerivedSurvivalAdapter,
    ExponentialSurvivalAdapter,
    FractalNoiseSurvivalAdapter,
    InverseGaussianSurvivalAdapter,
    LevySurvivalAdapter,
    LogNormalSurvivalAdapter,
    MixtureSurvivalAdapter,
    ProportionalHazardSurvivalAdapter,
    StepExpSurvivalAdapter,
    WeibullSurvivalAdapter,
)

__all__ = [
    "BaseInputAdapter", "LinearFunctionInputAdapter", "FeedForwardNetAdapter",
    "BaseSurvivalAdapter", "DerivedSurvivalAdapter",
    "ExponentialSurvivalAdapter", "WeibullSurvivalAdapter", "LogNormalSurvivalAdapter",
    "LevySurvivalAdapter", "InverseGaussianSurvivalAdapter", "StepExpSurvivalAdapter",
    "ProportionalHazardSurvivalAdapter", "AcceleratedFailureTimeSurvivalAdapter",
    "MixtureSurvivalAdapter", "CompetingRisksSurvivalAdapter", "FractalNoiseSurvivalAdapter",
]
