r"""Scikit-learn estimators and factories for composable survival models.

Notes
-----
Adapters build fresh PyTorch modules from estimator parameters. See
:class:`SurvivalEstimator` for data, prediction, device, and fitted-state
contracts; :class:`SurvivalPredictor` trains models and
:class:`SurvivalSimulator` samples from fixed models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .inputs.feed_forward import FeedForwardNet
from .inputs.linear_function import LinearFunctionInputModule
from .survival.accelerated_failure_time import AcceleratedFailureTimeSurvivalModule
from .survival.base import BaseSurvivalModule
from .survival.competing_risks import CompetingRisksSurvivalModule
from .survival.exponential import ExponentialSurvivalModule
from .survival.fractal_noise import FractalNoiseSurvivalModule
from .survival.inverse_gaussian import InverseGaussianSurvivalModule
from .survival.levy import LevySurvivalModule
from .survival.log_normal import LogNormalSurvivalModule
from .survival.mixture import MixtureSurvivalModule
from .survival.modes import CAUSE_MODES, JOINT_OUTPUTS
from .survival.proportional_hazard import ProportionalHazardSurvivalModule
from .survival.step_exp import StepExpSurvivalModule
from .survival.weibull import WeibullSurvivalModule
from sklearn.base import BaseEstimator
from .losses.base import BaseSurvivalLoss
from .losses.brier import BrierLoss
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Literal, Mapping, TypeVar, cast
from torch import Tensor
from torch.nn import Module
from typing import Union, Optional, Sequence
from numpy.typing import ArrayLike
from sklearn.model_selection import train_test_split
import copy
import numpy
import torch
import random
import warnings
import math
import functools


CheckDivergence = Literal["warn", "raise", "no"]
TensorPrediction = Union[Tensor, dict[str, Tensor]]
ArrayPrediction = Union[numpy.ndarray, dict[str, numpy.ndarray]]
Method = TypeVar("Method", bound=Callable[..., Any])


__all__ = [
    "BaseInputAdapter",
    "LinearFunctionInputAdapter",
    "FeedForwardNetAdapter",
    "BaseSurvivalAdapter",
    "ExponentialSurvivalAdapter",
    "WeibullSurvivalAdapter",
    "LogNormalSurvivalAdapter",
    "LevySurvivalAdapter",
    "InverseGaussianSurvivalAdapter",
    "StepExpSurvivalAdapter",
    "ProportionalHazardSurvivalAdapter",
    "AcceleratedFailureTimeSurvivalAdapter",
    "MixtureSurvivalAdapter",
    "CompetingRisksSurvivalAdapter",
    "FractalNoiseSurvivalAdapter",
    "SurvivalEstimator",
    "SurvivalPredictor",
    "SurvivalSimulator",
    "FailedConvergence",
]


def _validate_time_grid(values: ArrayLike, *, name: str) -> numpy.ndarray:
    r"""Validate a zero-based increasing grid in model float32 precision.

    Parameters
    ----------
    values : array-like
        One-dimensional numeric time grid with at least two points.
    name : str
        Argument name used in diagnostics.

    Returns
    -------
    numpy.ndarray of float32
        Finite nonnegative grid starting at zero and strictly increasing.

    Raises
    ------
    ValueError
        If the grid violates these conditions, including after conversion.
    """

    try:
        grid = numpy.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional numeric grid") from exc
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError(f"{name} must be one-dimensional with at least two points")
    if (
        grid.dtype.kind not in "iuf"
        or not numpy.isfinite(grid).all()
        or (grid < 0).any()
    ):
        raise ValueError(f"{name} must contain finite nonnegative numeric values")
    if grid[0] != 0:
        raise ValueError(f"{name} must start at zero")
    if not (grid[1:] > grid[:-1]).all():
        raise ValueError(f"{name} must be strictly increasing")
    with numpy.errstate(over="ignore", under="ignore", invalid="ignore"):
        grid = grid.astype(numpy.float32)
    if not numpy.isfinite(grid).all():
        raise ValueError(f"{name} must remain finite after float32 conversion")
    if not (grid[1:] > grid[:-1]).all():
        raise ValueError(f"{name} must remain strictly increasing after float32 conversion")
    return grid


def _is_valid_event(event: numpy.ndarray) -> bool:
    r"""Check that events are boolean indicators or nonnegative integer cause codes.

    Parameters
    ----------
    event : numpy.ndarray
        Event vector to check.

    Returns
    -------
    bool
        True for a boolean array (True = event, False = censored), or for an
        integer array with values >= 0 (0 = censored, k >= 1 = event of cause k).
    """
    return event.dtype == numpy.bool_ or (
        event.dtype.kind in "iu" and bool((event >= 0).all())
    )
