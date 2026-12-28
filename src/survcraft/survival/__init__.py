r"""Differentiable survival distributions and parameter transformations.

Notes
-----
A survival module maps unconstrained raw parameters to named distribution
parameters and evaluates a selected quantity. See :class:`BaseSurvivalModule`
for mode, shape, and device contracts. For nonnegative event time T,
:math:`F(t)=P(T\leq t)`, :math:`S(t)=1-F(t)`, :math:`f(t)=F'(t)`, and
:math:`h(t)=f(t)/S(t)`. Concrete docstrings describe numerical departures
from these identities. Risk is a ranking score, with larger values
indicating earlier events; it is implemented only by selected modules.
"""

from .accelerated_failure_time import AcceleratedFailureTimeSurvivalModule
from .base import BaseSurvivalModule
from .competing_risks import CompetingRisksSurvivalModule
from .derivations import derivation
from .exponential import ExponentialSurvivalModule
from .fractal_noise import FractalNoiseSurvivalModule, fractal_noise_generator
from .inverse_gaussian import InverseGaussianSurvivalModule
from .levy import LevySurvivalModule
from .log_normal import LogNormalSurvivalModule
from .mixture import MixtureSurvivalModule
from .parameters import FreeParameter, PositiveParameter, SoftmaxParameter, SurvivalParameter
from .proportional_hazard import ProportionalHazardSurvivalModule
from .step_exp import StepExpSurvivalModule
from .weibull import WeibullSurvivalModule

__all__ = [
    "SurvivalParameter", "FreeParameter", "PositiveParameter", "SoftmaxParameter",
    "BaseSurvivalModule", "derivation",
    "ExponentialSurvivalModule", "WeibullSurvivalModule", "LogNormalSurvivalModule",
    "LevySurvivalModule", "InverseGaussianSurvivalModule", "StepExpSurvivalModule",
    "ProportionalHazardSurvivalModule", "AcceleratedFailureTimeSurvivalModule",
    "MixtureSurvivalModule", "CompetingRisksSurvivalModule",
    "FractalNoiseSurvivalModule", "fractal_noise_generator",
]


_BASE_SURVIVAL_MODULES = {
    m.__name__: m
    for m in [
        ExponentialSurvivalModule,
        WeibullSurvivalModule,
        LogNormalSurvivalModule,
        LevySurvivalModule,
        InverseGaussianSurvivalModule,
        StepExpSurvivalModule,
    ]
}
_COMPOSITE_SURVIVAL_MODULES = {
    m.__name__: m
    for m in [
        ProportionalHazardSurvivalModule,
        AcceleratedFailureTimeSurvivalModule,
        MixtureSurvivalModule,
        CompetingRisksSurvivalModule,
    ]
}
