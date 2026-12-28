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

import functools
import math
from typing import Callable, NamedTuple
import torch
from warnings import warn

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
