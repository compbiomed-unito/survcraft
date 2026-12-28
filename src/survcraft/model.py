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
def shape2str(x: Union[Tensor, numpy.ndarray]) -> str:
    r"""Format tensor or array dimensions for diagnostics.

    Parameters
    ----------
    x : torch.Tensor or numpy.ndarray
        Object whose shape is formatted.

    Returns
    -------
    str
        Dimensions separated by ``x``; empty for a scalar.
    """
    return 'x'.join(map(str, x.shape))


check_divergence_values: tuple[CheckDivergence, ...] = "warn", "raise", "no"
class TorchModel(torch.nn.Module):
    r"""Compose a feature map and a survival distribution module.

    Parameters
    ----------
    input_module : torch.nn.Module
        Feature-to-raw-parameter map following :class:`BaseInputAdapter`.
    survival_module : survcraft.survival.BaseSurvivalModule
        Distribution module following :class:`BaseSurvivalAdapter`.

    Attributes
    ----------
    input_module : torch.nn.Module
        Registered feature map.
    survival_module : survcraft.survival.BaseSurvivalModule
        Registered distribution module.

    Notes
    -----
    Calling the model uses the prediction modes and shapes documented in
    :class:`SurvivalEstimator`, returning tensors on the model device.
    """

    def __init__(
        self,
        input_module: Module,
        survival_module: BaseSurvivalModule,
    ) -> None:
        r"""Initialize the two registered modules.

        See Also
        --------
        TorchModel : Constructor parameters and module contracts.
        """
        super().__init__()
        self.input_module = input_module
        self.survival_module = survival_module

    def get_raw_params(self, x: Tensor) -> Tensor:
        r"""Compute unconstrained distribution parameters.

        Parameters
        ----------
        x : torch.Tensor, shape (n_samples, n_features)
            Features on the model device.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_raw_params)
            Feature-map output; gradients remain enabled by the caller.
        """
        return self.input_module(x)

    def get_processed_params(self, x: Tensor) -> dict[str, Tensor]:
        r"""Compute named, transformed distribution parameters.

        Parameters
        ----------
        x : torch.Tensor, shape (n_samples, n_features)
            Features on the model device.

        Returns
        -------
        dict of str to torch.Tensor
            Parameter groups with shape ``(n_samples, group_width)``.

        Notes
        -----
        This inspection method bypasses the divergence checks in ``forward``.
        """
        return self.survival_module.preprocess_params(self.input_module(x))

    def _check_tensor(
        self,
        x: Tensor,
        name: str,
        times: Optional[Tensor] = None,
        context: Mapping[str, Any] = {},
        check_divergence: CheckDivergence = "raise",
    ) -> None:
        r"""Apply the per-call policy to non-finite tensor values.

        Parameters
        ----------
        x : torch.Tensor
            Tensor to check.
        name : str
            Tensor description for diagnostics.
        times : torch.Tensor, optional
            Scalar, vector, or (n_samples, m) per-sample prediction times.
        context : mapping, optional
            Additional diagnostic values attached to a raised exception.
        check_divergence : {"raise", "warn", "no"}, default="raise"
            Policy to apply during this call.

        Returns
        -------
        None
            Returns after checking or when checks are disabled.

        Raises
        ------
        ValueError
            If non-finite values occur under the raise policy.

        Notes
        -----
        The warn policy emits a warning. Raised exceptions include a dict
        of tensor values and context as their second argument.
        """
        if check_divergence in {"warn", "raise"}:
            x_fail = ~x.isfinite()
            if x_fail.any():
                desc = f"non-finite value(s) in {name}: {x.isinf().sum()}inf+{x.isnan().sum()}nan/{shape2str(x)}tot"
                if times is not None:
                    if times.ndim == 0:
                        bad_sample_num = x_fail.sum()
                        bad_times = times.reshape(1)
                    elif times.ndim == 2:
                        # per-sample times: reduce any cause axis, then read
                        # the times of the failing (sample, time) pairs
                        pair_fail = x_fail.reshape(times.shape + (-1,)).any(dim=-1)
                        bad_sample_num = pair_fail.any(dim=1).sum()
                        bad_times = times[pair_fail].unique()
                    else:
                        # reduce any cause axis to the failing (sample, time) pairs
                        pair_fail = x_fail.reshape(x_fail.shape[0], len(times), -1).any(dim=-1)
                        bad_sample_num = pair_fail.any(dim=1).sum()
                        bad_times = times[pair_fail.any(dim=0)]
                    bad_time_head = ', '.join(map(str, bad_times[:5].tolist()))
                    if len(bad_times) > 5: bad_time_head += '...'
                    desc += f", for {bad_sample_num} samples at {len(bad_times)} times ({bad_time_head})"
                if check_divergence == "raise":
                    ctx = {"tensor_name": name, "tensor_values": x.detach().cpu(), "times": times}
                    ctx.update(context)
                    raise ValueError(desc, ctx)
                elif check_divergence == "warn":
                    warnings.warn(desc)

    def forward(
        self, mode: str, x: Tensor, times: Optional[Tensor] = None,
        *, check_divergence: CheckDivergence = "raise"
    ) -> TensorPrediction:
        r"""Predict a distribution quantity and check for non-finite values.

        Parameters
        ----------
        mode : str
            Prediction mode from :class:`SurvivalEstimator`.
        x : torch.Tensor, shape (n_samples, n_features)
            Features on the model device.
        times : torch.Tensor, scalar, shape (n_times,) or (n_samples, m), optional
            Shared evaluation times for time-dependent modes, or per-sample
            times (row i for sample i); see
            :class:`survcraft.survival.BaseSurvivalModule`.
        check_divergence : {"raise", "warn", "no"}, default="raise"
            Per-call policy for non-finite raw parameters and predictions.

        Returns
        -------
        torch.Tensor or dict of str to torch.Tensor
            Output shapes follow :meth:`SurvivalEstimator.predict`.

        Raises
        ------
        ValueError
            If a value is non-finite and ``check_divergence="raise"``, or the
            survival module rejects the mode or parameter width.

        See Also
        --------
        survcraft.survival.BaseSurvivalModule.forward : Mode validation.
        """
        if check_divergence not in check_divergence_values:
            raise ValueError(f"unknown check_divergence policy: {check_divergence}")

        # run the input and survival modules
        params = self.input_module(x)
        preds = self.survival_module(mode, params, times)

        # do checks if needed
        if check_divergence in {"warn", "raise"}:
            self._check_tensor(params, name="raw params", check_divergence=check_divergence) # times not needed since params are not indexed by times
            if mode == "params":
                for name, values in preds.items():
                    self._check_tensor(values, name=f"params[{name}]", context={"raw_params": params}, check_divergence=check_divergence)
            elif mode == "survival_and_density":
                # a (survival, density, hazard) triple: check each element
                for name, values in zip(JOINT_OUTPUTS, preds):
                    self._check_tensor(values, name=f"{mode}[{name}]", times=times, context={"raw_params": params}, check_divergence=check_divergence)
            else:
                self._check_tensor(preds, name=mode, times=times, context={"raw_params": params}, check_divergence=check_divergence)

        return preds
