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

