r"""Builders: scikit-learn-style factories for input and survival modules.

Notes
-----
A builder holds constructor options and creates a fresh PyTorch module for
each fit. Input builders map feature counts to :mod:`survcraft.inputs`
modules; survival builders may preprocess observed outcomes before
constructing :mod:`survcraft.survival` modules.
"""

from .inputs import BaseInputBuilder, FeedForwardNetBuilder, LinearFunctionInputBuilder
from .survival import (
    AcceleratedFailureTimeSurvivalBuilder,
    BaseSurvivalBuilder,
    CompetingRisksSurvivalBuilder,
    DerivedSurvivalBuilder,
    ExponentialSurvivalBuilder,
    FractalNoiseSurvivalBuilder,
    InverseGaussianSurvivalBuilder,
    LevySurvivalBuilder,
    LogNormalSurvivalBuilder,
    MixtureSurvivalBuilder,
    ProportionalHazardSurvivalBuilder,
    StepExpSurvivalBuilder,
    WeibullSurvivalBuilder,
)

__all__ = [
    "BaseInputBuilder", "LinearFunctionInputBuilder", "FeedForwardNetBuilder",
    "BaseSurvivalBuilder", "DerivedSurvivalBuilder",
    "ExponentialSurvivalBuilder", "WeibullSurvivalBuilder", "LogNormalSurvivalBuilder",
    "LevySurvivalBuilder", "InverseGaussianSurvivalBuilder", "StepExpSurvivalBuilder",
    "ProportionalHazardSurvivalBuilder", "AcceleratedFailureTimeSurvivalBuilder",
    "MixtureSurvivalBuilder", "CompetingRisksSurvivalBuilder", "FractalNoiseSurvivalBuilder",
]
