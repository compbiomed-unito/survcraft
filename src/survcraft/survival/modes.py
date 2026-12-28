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


# TODO explore if we can in someway automate batch handling, maybe with functorch or torch.vmap?
# Modes evaluated at times. With per-sample times of shape (n_samples, m),
# each sample is evaluated only at its own m times (see BaseSurvivalModule).
TIME_MODES = frozenset({
    "failure", "survival", "density", "hazard", "survival_and_density",
    "log_failure", "log_survival", "log_density", "log_hazard",
})

# natural logarithms of the modes of the same name without the prefix
LOG_MODES = frozenset({"log_failure", "log_survival", "log_density", "log_hazard"})

# survival_and_density returns this triple of quantities, each shaped, checked
# and clamped like the mode of the same name
JOINT_OUTPUTS = ("survival", "density", "hazard")

# outputs carrying a trailing cause axis of length n_causes in forward;
# the all-cause survival has none
CAUSE_MODES = frozenset({
    "failure", "density", "hazard", "log_failure", "log_density", "log_hazard",
})
# all time quantities, in a fixed order
QUANTITIES = ("failure", "survival", "density", "hazard",
              "log_failure", "log_survival", "log_density", "log_hazard")
