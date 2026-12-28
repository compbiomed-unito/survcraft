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

#####################
# Survival adapters #
#####################


class BaseSurvivalAdapter(BaseEstimator, ABC):
    r"""Construct survival modules, optionally using observed outcomes.

    Attributes
    ----------
    module_class : type of survcraft.survival.BaseSurvivalModule
        Constructor supplied by concrete adapters.
    simulation_only : bool, default=False
        Class attribute. If True, the adapter is intended for simulation and
        is rejected by :class:`SurvivalPredictor` when training, including
        when used as a nested baseline or mixture component.
    param_funcs : dict of str to callable
        Parameter transformations called as ``func(value, event, time)``.

    Notes
    -----
    ``get_module`` validates paired outcome vectors, transforms constructor
    parameters from ``get_params(deep=False)``, and creates a fresh module.
    The input adapter uses its ``get_param_number()`` as the output width.
    See :class:`survcraft.survival.BaseSurvivalModule` for raw and
    processed parameter shapes and prediction modes. Construction neither
    fits the module nor moves it to a device. Outcomes are boolean event
    indicators or nonnegative integer cause codes (0 = censored, k >= 1 =
    event of cause k), and finite nonnegative times; both may be omitted for
    simulation. Unless ``competing_events`` is True, integer codes are
    collapsed to the all-cause indicator ``event > 0`` before preprocessing.
    Outcome-dependent adapters then use their documented fallbacks. Nested
    adapters are recursively constructed by ``param_funcs``.
    """
    @property
    @abstractmethod
    def module_class(self) -> type[BaseSurvivalModule]:
        r"""Return the survival module constructor.

        Returns
        -------
        type of survcraft.survival.BaseSurvivalModule
            Constructor accepting transformed adapter parameters.
        """
        raise NotImplementedError

    simulation_only: ClassVar[bool] = False

    # if True, param_funcs receive integer cause codes unchanged; otherwise
    # they receive the boolean all-cause indicator
    competing_events: ClassVar[bool] = False

    # functions to be applied to parameters for preprocessing before passing it to the torch module (for instance for arrays that needs to be converted to tensors or for derived modules that need to initialized their submodules)
    param_funcs: ClassVar[
        dict[str, Callable[[Any, Optional[numpy.ndarray], Optional[numpy.ndarray]], Any]]
    ] = {}

    def get_module(
        self, event: Optional[ArrayLike], time: Optional[ArrayLike]
    ) -> BaseSurvivalModule:
        r"""Build a fresh survival module using optional outcomes.

        Parameters
        ----------
        event : array-like of bool or int, shape (n_samples,), or None
            True for observed events, False for right censoring; or integer
            cause codes, 0 for right censoring and k >= 1 for cause k.
        time : array-like, shape (n_samples,), or None
            Finite nonnegative observed event or censoring times.

        Returns
        -------
        survcraft.survival.BaseSurvivalModule
            Module following the :class:`BaseSurvivalAdapter` construction contract.

        Raises
        ------
        ValueError
            If only one outcome vector is supplied, their shapes or dtypes are
            invalid, or parameter preprocessing rejects an option.
        """
        if (event is None) != (time is None):
            raise ValueError("event and time must both be supplied or both be None")
        if event is not None:
            event, time = numpy.asarray(event), numpy.asarray(time)
            if event.ndim != 1 or time.ndim != 1 or event.shape != time.shape:
                raise ValueError("event and time must be matching one-dimensional arrays")
            if not _is_valid_event(event):
                raise ValueError("event must be a boolean array or nonnegative integer cause codes")
            if not self.competing_events:
                # single-risk adapters see any cause as an event
                event = event > 0
            if (
                time.dtype.kind not in "iuf"
                or not numpy.isfinite(time).all()
                or (time < 0).any()
            ):
                raise ValueError("time must contain finite nonnegative numbers")
        params = {
            k: self.param_funcs.get(k, lambda x, event, time: x)(v, event, time)
            for k, v in self.get_params(deep=False).items()
        }
        return self.module_class(**params)


class ExponentialSurvivalAdapter(BaseSurvivalAdapter):
    r"""Build a rate-parameterized exponential survival module.

    Notes
    -----
    Uses the construction contract in :class:`BaseSurvivalAdapter` and the
    parameterization and formulas in
    :class:`survcraft.survival.ExponentialSurvivalModule`.
    """
    module_class = ExponentialSurvivalModule


class WeibullSurvivalAdapter(BaseSurvivalAdapter):
    r"""Build a Weibull survival module.

    Notes
    -----
    Uses the construction contract in :class:`BaseSurvivalAdapter` and the
    parameterization and formulas in
    :class:`survcraft.survival.WeibullSurvivalModule`.
    """
    module_class = WeibullSurvivalModule


class LogNormalSurvivalAdapter(BaseSurvivalAdapter):
    r"""Build a log-normal survival module.

    Notes
    -----
    Uses the construction contract in :class:`BaseSurvivalAdapter` and the
    parameterization and formulas in
    :class:`survcraft.survival.LogNormalSurvivalModule`.
    """
    module_class = LogNormalSurvivalModule

class LevySurvivalAdapter(BaseSurvivalAdapter):
    r"""Build a Lévy first-passage survival module.

    Notes
    -----
    Uses the construction contract in :class:`BaseSurvivalAdapter` and the
    parameterization and formulas in
    :class:`survcraft.survival.LevySurvivalModule`.
    """
    module_class = LevySurvivalModule
    
class InverseGaussianSurvivalAdapter(BaseSurvivalAdapter):
    r"""Build a inverse-Gaussian first-passage survival module.

    Notes
    -----
    Uses the construction contract in :class:`BaseSurvivalAdapter` and the
    parameterization and formulas in
    :class:`survcraft.survival.InverseGaussianSurvivalModule`.
    """
    module_class = InverseGaussianSurvivalModule


@dataclass
class FractalNoiseSurvivalAdapter(BaseSurvivalAdapter):
    r"""Build a random interpolated survival profile for simulation.

    Parameters
    ----------
    max_time : float, default=1.0
        End of the interpolation grid; should be positive.
    backbone_length : int, default=1
        Number of random backbone points before the terminal zero.
    seed : int, optional
        Seed for Python's global random generator during construction.

    Attributes
    ----------
    simulation_only : bool
        True; this adapter supports simulation with :class:`SurvivalSimulator`
        and cannot be used to train a :class:`SurvivalPredictor`.

    Notes
    -----
    Uses :class:`BaseSurvivalAdapter`. This module has no trainable raw
    parameters and uses NumPy interpolation; see the numerical and device
    limitations in :class:`survcraft.survival.FractalNoiseSurvivalModule`.
    """
    max_time: float = 1.0
    backbone_length: int = 1
    seed: Optional[int] = None

    module_class = FractalNoiseSurvivalModule
    simulation_only: ClassVar[bool] = True


@dataclass
class StepExpSurvivalAdapter(BaseSurvivalAdapter):
    r"""Build a piecewise constant density with an exponential tail.

    Parameters
    ----------
    breaks : int or array-like, default=10
        Number of quantile breakpoints or an explicit zero-based, finite,
        strictly increasing grid with at least two float32-distinct points.
    trainable_breaks : bool, default=False
        Optimize the positive interval lengths during training.

    Raises
    ------
    ValueError
        If the grid is invalid or fewer than two breaks can be derived.

    Warnings
    --------
    UserWarning
        If fewer unique quantile breaks are available than requested.

    Notes
    -----
    Uses :class:`BaseSurvivalAdapter`. An integer ``b`` requests quantiles
    ``arange(b) / b`` of observed event times; the first break is set to zero
    and duplicates are removed. Without outcomes the grid is ``arange(b)/b``.
    This describes a piecewise constant *density*, not a piecewise constant
    hazard. See :class:`survcraft.survival.StepExpSurvivalModule`
    for formulas.
    """
    breaks: Union[int, ArrayLike] = 10
    trainable_breaks: bool = False

    @staticmethod
    def preprocess_breaks(
        breaks: Union[int, ArrayLike],
        event: Optional[numpy.ndarray],
        time: Optional[numpy.ndarray],
    ) -> Tensor:
        r"""Convert an explicit grid or event quantiles to float32 breaks.

        Parameters
        ----------
        breaks : int or array-like
            Break specification described in :class:`StepExpSurvivalAdapter`.
        event : numpy.ndarray of bool or None
            Validated event indicators.
        time : numpy.ndarray or None
            Matching observed times.

        Returns
        -------
        torch.Tensor, shape (n_breaks,)
            Zero-based, finite, strictly increasing grid on the CPU.

        Raises
        ------
        ValueError
            If breaks are invalid or observed events cannot provide two breaks.

        Notes
        -----
        When outcomes are supplied, ``event`` and ``time`` must both be present.
        Duplicate quantiles are removed with a warning if the count decreases.
        """
        if isinstance(breaks, (int, numpy.integer)):
            if breaks < 2:
                raise ValueError("breaks count must be at least two")
            time_breaks = numpy.arange(breaks, dtype=float) / breaks
            if event is not None:
                event_times = time[event]
                if event_times.size == 0:
                    raise ValueError("cannot derive breaks without observed event times")
                time_breaks = numpy.unique(numpy.quantile(event_times, time_breaks))
                time_breaks[0] = 0.0
                if len(time_breaks) < 2:
                    raise ValueError("cannot derive at least two unique breaks from observed event times; provide explicit breaks")
                if len(time_breaks) < breaks:
                    warnings.warn(f'only {len(time_breaks)} unique breaks were obtained instead of the {breaks} breaks requested in the argument for the StepExpSurvivalAdapter', stacklevel=2)
        else:
            time_breaks = breaks
        return torch.tensor(_validate_time_grid(time_breaks, name="breaks"))
 

    module_class = StepExpSurvivalModule
    param_funcs = {
        "breaks": preprocess_breaks,
    }


@dataclass
class DerivedSurvivalAdapter(BaseSurvivalAdapter):
    # abstract class for common behaviour between PH and AFT adapters
    r"""Share baseline construction for transformed survival models.

    Parameters
    ----------
    baseline : BaseSurvivalAdapter, optional
        Baseline distribution factory; defaults to a new StepExpSurvivalAdapter.
    baseline_params : array-like, shape (n_baseline_params,), optional
        Fixed raw baseline parameters, converted to a float32 tensor. If None,
        the module creates trainable baseline parameters.

    Notes
    -----
    Abstract factory using :class:`BaseSurvivalAdapter`. Its concrete
    subclasses supply ``module_class``; nested baselines receive the same
    outcome vectors.
    """
    baseline: BaseSurvivalAdapter = field(default_factory=StepExpSurvivalAdapter)
    baseline_params: Optional[ArrayLike] = None

    param_funcs = {
        "baseline": lambda baseline, event, time: baseline.get_module(event, time),
        "baseline_params": lambda x, event, time: (
            None if x is None else torch.tensor(x, dtype=torch.float32)
        ),
    }

@dataclass
class ProportionalHazardSurvivalAdapter(DerivedSurvivalAdapter):
    r"""Build a proportional hazards survival module.

    Parameters
    ----------
    baseline : BaseSurvivalAdapter, optional
        Baseline distribution factory; defaults to a new StepExpSurvivalAdapter.
    baseline_params : array-like, shape (n_baseline_params,), optional
        Fixed raw baseline parameters, converted to a float32 tensor. If None,
        the module creates trainable baseline parameters.

    Notes
    -----
    Includes the inherited :class:`DerivedSurvivalAdapter` options and
    uses :class:`BaseSurvivalAdapter` construction. See
    :class:`survcraft.survival.ProportionalHazardSurvivalModule` for
    formulas and the handling of fixed baseline tensors.
    """
    module_class = ProportionalHazardSurvivalModule

@dataclass
class AcceleratedFailureTimeSurvivalAdapter(DerivedSurvivalAdapter):
    r"""Build a time-scaled survival module.

    Parameters
    ----------
    baseline : BaseSurvivalAdapter, optional
        Baseline distribution factory; defaults to a new StepExpSurvivalAdapter.
    baseline_params : array-like, shape (n_baseline_params,), optional
        Fixed raw baseline parameters, converted to a float32 tensor. If None,
        the module creates trainable baseline parameters.

    Notes
    -----
    Includes the inherited :class:`DerivedSurvivalAdapter` options and
    uses :class:`BaseSurvivalAdapter` construction. See
    :class:`survcraft.survival.AcceleratedFailureTimeSurvivalModule` for
    formulas and the handling of fixed baseline tensors.
    """
    module_class = AcceleratedFailureTimeSurvivalModule


@dataclass
class MixtureSurvivalAdapter(BaseSurvivalAdapter):
    r"""Build a mixture with feature-dependent weights and component parameters.

    Parameters
    ----------
    baselines : sequence of BaseSurvivalAdapter, optional
        At least two component factories; defaults to three independent
        StepExpSurvivalAdapter instances.

    Raises
    ------
    ValueError
        If fewer than two baselines are supplied.

    Notes
    -----
    Uses :class:`BaseSurvivalAdapter`. Every component receives the same
    outcomes. See :class:`survcraft.survival.MixtureSurvivalModule`
    for formulas and raw parameter ordering.
    """
    baselines: Sequence[BaseSurvivalAdapter] = field(
        default_factory=lambda: [StepExpSurvivalAdapter() for _ in range(3)]
    )
    # TODO add baseline_parameters like ProportionalHazards and AFT

    @staticmethod
    def preprocess_baselines(
        baselines: Sequence[BaseSurvivalAdapter],
        event: Optional[numpy.ndarray],
        time: Optional[numpy.ndarray],
    ) -> list[BaseSurvivalModule]:
        r"""Construct each mixture component from the shared outcomes.

        Parameters
        ----------
        baselines : sequence of BaseSurvivalAdapter
            At least two component factories.
        event : numpy.ndarray of bool or None
            Event indicators supplied to every factory.
        time : numpy.ndarray or None
            Matching observed times.

        Returns
        -------
        list of survcraft.survival.BaseSurvivalModule
            Fresh component modules in the supplied order.

        Raises
        ------
        ValueError
            If fewer than two baselines are supplied or construction fails.
        """
        if len(baselines) < 2:
            raise ValueError("baselines must be a sequence of at least two survival adapter instances")
        return [
            b.get_module(event, time) for b in baselines
        ]

    module_class = MixtureSurvivalModule
    param_funcs = {
        "baselines": preprocess_baselines,
    }


@dataclass
class CompetingRisksSurvivalAdapter(BaseSurvivalAdapter):
    r"""Build a competing-risks model from independent cause modules.

    Parameters
    ----------
    cause_modules : sequence of BaseSurvivalAdapter, optional
        At least two cause-module factories in cause order: ``cause_modules[k]`` models
        event code ``k + 1``. Defaults to two WeibullSurvivalAdapter instances.
    time_grid : int, array-like or None, default=100
        Grid used to integrate the cumulative incidence functions. An integer
        ``n`` requests the quantiles ``linspace(0, 1, n)`` of all observed
        times (events of every cause and censoring), with zero added and
        duplicates removed. An array is used as an explicit zero-based,
        strictly increasing grid. None, or an integer without outcomes, lets
        the module build an equally spaced grid up to the requested times at
        each call.

    Raises
    ------
    ValueError
        If fewer than two cause modules are supplied, an event code exceeds the
        number of cause modules, or a valid grid cannot be built.

    Notes
    -----
    Uses :class:`BaseSurvivalAdapter` with ``competing_events = True``:
    outcomes are integer cause codes (0 = censored, k >= 1 = cause k), and a
    boolean indicator is read as codes 0/1. Each cause module is constructed with
    the boolean indicator ``event == k + 1``, so outcome-dependent cause modules
    such as StepExpSurvivalAdapter use the event times of their own cause,
    with censoring and the other causes treated as censored. Such cause modules
    fail to build if their cause has no observed events.

    The integration grid only affects the ``failure`` mode (the cumulative
    incidence functions), which is not used by the likelihood loss. Requested times outside the grid are still handled,
    since they are added to the integration nodes, but with coarser steps.
    See :class:`survcraft.survival.CompetingRisksSurvivalModule` for
    formulas and raw parameter ordering.
    """
    cause_modules: Sequence[BaseSurvivalAdapter] = field(
        default_factory=lambda: [WeibullSurvivalAdapter() for _ in range(2)]
    )
    time_grid: Union[int, ArrayLike, None] = 100

    competing_events: ClassVar[bool] = True

    @staticmethod
    def preprocess_cause_modules(
        cause_modules: Sequence[BaseSurvivalAdapter],
        event: Optional[numpy.ndarray],
        time: Optional[numpy.ndarray],
    ) -> list[BaseSurvivalModule]:
        r"""Construct each cause module from the outcomes of its own cause.

        Parameters
        ----------
        cause_modules : sequence of BaseSurvivalAdapter
            At least two cause-module factories in cause order.
        event : numpy.ndarray of bool or int, or None
            Validated cause codes; module k receives ``event == k + 1``.
        time : numpy.ndarray or None
            Matching observed times, shared by all cause modules.

        Returns
        -------
        list of survcraft.survival.BaseSurvivalModule
            Fresh cause modules in cause order.

        Raises
        ------
        ValueError
            If fewer than two cause modules are supplied, an event code exceeds the
            number of cause modules, or a cause module fails to build.
        """
        if len(cause_modules) < 2:
            raise ValueError("cause_modules must be a sequence of at least two survival adapter instances")
        if event is not None and event.max(initial=0) > len(cause_modules):
            raise ValueError(f"event codes go up to {event.max()} but only {len(cause_modules)} cause modules are defined")
        return [
            cause_module.get_module(None if event is None else event == k + 1, time)
            for k, cause_module in enumerate(cause_modules)
        ]

    @staticmethod
    def preprocess_time_grid(
        time_grid: Union[int, ArrayLike, None],
        event: Optional[numpy.ndarray],
        time: Optional[numpy.ndarray],
    ) -> Optional[Tensor]:
        r"""Convert an explicit grid or observed-time quantiles to a float32 grid.

        Parameters
        ----------
        time_grid : int, array-like or None
            Grid specification described in :class:`CompetingRisksSurvivalAdapter`.
        event : numpy.ndarray or None
            Validated cause codes; unused, since every observed time counts.
        time : numpy.ndarray or None
            Observed times whose quantiles define the grid.

        Returns
        -------
        torch.Tensor, shape (n_grid,), or None
            Zero-based, finite, strictly increasing grid on the CPU, or None
            for the per-call grid of the module.

        Raises
        ------
        ValueError
            If the specification is invalid or yields fewer than two points.
        """
        if time_grid is None:
            return None
        if isinstance(time_grid, (int, numpy.integer)):
            if time_grid < 2:
                raise ValueError("time_grid count must be at least two")
            if time is None:
                return None  # no data scale: the module adapts the grid to each call
            # quantiles concentrate nodes where data are; zero is the integration origin
            quantiles = numpy.linspace(0.0, 1.0, time_grid)
            grid = numpy.unique(numpy.concatenate([[0.0], numpy.quantile(time, quantiles)]))
        else:
            grid = time_grid
        return torch.tensor(_validate_time_grid(grid, name="time_grid"))

    module_class = CompetingRisksSurvivalModule
    param_funcs = {
        "cause_modules": preprocess_cause_modules,
        "time_grid": preprocess_time_grid,
    }
