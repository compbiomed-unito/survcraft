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


# Input modules
class BaseInputAdapter(BaseEstimator, ABC):
    r"""Construct input modules from scikit-learn estimator parameters.

    Attributes
    ----------
    module_class : type of torch.nn.Module
        Constructor supplied by each concrete adapter.
    simulation_only : bool, default=False
        Class attribute. If True, the adapter is intended for simulation and
        is rejected by :class:`SurvivalPredictor` when training.

    Notes
    -----
    ``get_module(d, p)`` constructs a fresh module using ``input_size=d``,
    ``output_size=p``, and the adapter parameters from ``get_params()``. Its
    forward method maps float32 features of shape ``(n_samples, d)`` to
    unconstrained distribution parameters of shape ``(n_samples, p)``.
    Construction does not fit the module or move it to an estimator device;
    :class:`SurvivalEstimator` moves the assembled model. Adapter instances
    expose scikit-learn ``get_params`` and ``set_params``.
    """
    @property
    @abstractmethod
    def module_class(self) -> type[Module]:
        r"""Return the module constructor.

        Returns
        -------
        type of torch.nn.Module
            Constructor accepting feature and parameter widths and adapter options.
        """
        raise NotImplementedError
    simulation_only: ClassVar[bool] = False

    def get_module(self, input_size: int, output_size: int) -> Module:
        r"""Build a fresh feature-to-parameter module.

        Parameters
        ----------
        input_size : int
            Number of input features.
        output_size : int
            Number of raw survival parameters.

        Returns
        -------
        torch.nn.Module
            Newly constructed module following the :class:`BaseInputAdapter` contract.
        """
        return self.module_class(
            input_size=input_size, output_size=output_size, **self.get_params()
        )


@dataclass
class LinearFunctionInputAdapter(BaseInputAdapter):
    r"""Build a fixed affine feature map.

    Parameters
    ----------
    mode : {'identity', 'random'}, default='identity'
        Use a rectangular identity matrix or uniform random weights.
    multiplier : float, default=1.0
        Multiply the weight matrix by this value.
    shift : float, default=0.0
        Add this scalar to every output.
    use_first_n_feats : int, optional
        Set weight rows after this many features to zero.
    seed : int, optional
        Seed the local PyTorch generator in random mode.

    Attributes
    ----------
    simulation_only : bool
        True; this adapter supports simulation with :class:`SurvivalSimulator`
        and cannot be used to train a :class:`SurvivalPredictor`.

    Notes
    -----
    Uses the construction contract in :class:`BaseInputAdapter`. The output
    is ``X @ W + shift``; weights are buffers, not trainable parameters.

    See Also
    --------
    survcraft.inputs.LinearFunctionInputModule : Affine implementation.
    """
    module_class = LinearFunctionInputModule
    simulation_only: ClassVar[bool] = True

    mode: Literal["identity", "random"] = "identity"
    multiplier: float = 1.0
    shift: float = 0.0
    use_first_n_feats: Optional[int] = None
    seed: Optional[int] = None


@dataclass
class FeedForwardNetAdapter(BaseInputAdapter):
    r"""Build a trainable feed-forward feature map.

    Parameters
    ----------
    hidden_sizes : sequence of int, default=[]
        Hidden layer widths; the default has no hidden layers.
    hidden_activation : callable, default=torch.nn.ReLU
        Zero-argument constructor called for each hidden activation.
    output_activation : callable, optional
        Zero-argument constructor for an optional output activation.
    batch_norm : bool, default=False
        Add batch normalization before each hidden activation.
    dropout : float, default=0.0
        Dropout probability after each hidden activation.

    Notes
    -----
    Uses the construction contract in :class:`BaseInputAdapter`. Output
    values are raw parameters; distribution constraints are applied later
    by the survival module.

    See Also
    --------
    survcraft.inputs.FeedForwardNet : Network implementation.
    """
    module_class = FeedForwardNet

    hidden_sizes: Sequence[int] = field(default_factory=list)
    #shape: Optional[(Literal['barrel'], Literal['input'] | int, int)] = None
    hidden_activation: Callable[[], Module] = torch.nn.ReLU
    output_activation: Optional[Callable[[], Module]] = None
    batch_norm: bool = False
    dropout: float = 0.0

    # this cannot work because here we do not know the input size...
    #def __post_init__(self):
    #    if self.shape is not None:
    #        assert self.hidden_sizes == []
    #        shape, width, layers = self.shape
    #        if width == 'input':
