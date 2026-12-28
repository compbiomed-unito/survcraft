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

class WeibullSurvivalModule(BaseSurvivalModule):
    r"""Model a Weibull distribution with positive time scale and shape.

    Parameters
    ----------
    pp_func : callable, default=PositiveParameter
        Constructor called with each positive parameter name. The default
        maps unconstrained values using softplus.
    *args : tuple
        Positional BaseSurvivalModule options after params: epsilon, enable_checks.
    **kwargs : dict
        Keyword BaseSurvivalModule options: epsilon, enable_checks.

    Notes
    -----
    Parameter order is ``scale`` :math:`\lambda`, then ``shape`` :math:`k`.
    For t > 0, the implementation uses

    .. math::

        H(t)=\exp\left(\min\left[k(\log t-\log\lambda),\log 20\right]\right),
        \quad S(t)=e^{-H(t)},

        f(t)=(k/\lambda)(t/\lambda)^{k-1}S(t),\quad
        h(t)=(k/\lambda)(t/\lambda)^{k-1},

        E[T]=\lambda\Gamma(1+1/k),\quad
        \operatorname{median}(T)=\lambda(\log 2)^{1/k}.

    This is equivalent to capping :math:`(t/\lambda)^k` at 20, but applies
    the cap in log space to avoid overflowing powers and NaN gradients.
    Survival is exactly one at t=0, with zero parameter gradients. Scales
    below the dtype's smallest positive normal value are floored to that
    value before taking logs, including softplus outputs that underflow to zero.

    At t=0, hazard uses its analytic limit: infinity for k < 1, 1/lambda
    for k = 1, and zero for k > 1. The singular limit is treated as a
    constant for differentiation.

    Density is forced to zero at t=0, even when the mathematical limit is
    nonzero or infinite. Survival clipping imposes a positive tail floor;
    the density above is then not the derivative of the clipped CDF.
    Failure is exp(log_failure), where :meth:`log_failure` is exact and
    finite for every t > 0, even where S rounds to one; risk is
    unimplemented.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """

    name = "Weibull"
    # closed-form formulas, elementwise in (parameter, time)
    per_sample_modes = TIME_MODES

    def __init__(self, pp_func=PositiveParameter, *args, **kwargs):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        WeibullSurvivalModule : Constructor parameters, inherited options, and formulas.
        """
        super().__init__(
            [
                pp_func("scale"),
                pp_func("shape"),
            ],
            *args,
            **kwargs,
        )
        self.register_buffer("ln2", torch.tensor(math.log(2.0), dtype=torch.float64))
        self.register_buffer("zero", torch.tensor(0.0))

    def survival(self, params, times):
        r"""Return survival probabilities S(t).

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Transformed groups from preprocess_params, normally with shape
            (n_samples, group_width); see BaseSurvivalModule.
        times : torch.Tensor, shape (n_times,)
            Shared nonnegative evaluation times on the module device.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times)
            Values from the class formula, before forward output clamping.

        See Also
        --------
        WeibullSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return self._survival(params, times)

    def density(self, params, times):
        r"""Return the event-time probability density f(t).

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Transformed groups from preprocess_params, normally with shape
            (n_samples, group_width); see BaseSurvivalModule.
        times : torch.Tensor, shape (n_times,)
            Shared nonnegative evaluation times on the module device.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times)
            Values from the class formula, before forward output clamping.

        See Also
        --------
        WeibullSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        # Do not evaluate the singular hazard at times whose density is
        # defined to be zero: masking the product afterwards is too late.
        positive_times = times > 0.0
        safe_times = times.masked_fill(~positive_times, 1.0)
        density = self._hazard(params, safe_times) * self._survival(params, safe_times)
        return density.masked_fill(~positive_times, 0.0)

    def hazard(self, params, times):
        r"""Return the instantaneous hazard h(t).

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Transformed groups from preprocess_params, normally with shape
            (n_samples, group_width); see BaseSurvivalModule.
        times : torch.Tensor, shape (n_times,)
            Shared nonnegative evaluation times on the module device.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times)
            Values from the class formula, before forward output clamping.

        See Also
        --------
        WeibullSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return self._hazard(params, times)

    # Formulas shared by survival, hazard and density: density calls them
    # instead of the quantity methods, which the module tracks as direct.
    def _survival(self, params, times):
        l, k = params["scale"], params["shape"]
        l = l.clamp_min(torch.finfo(l.dtype).tiny)
        zero_times = times == 0
        safe_times = torch.where(zero_times, torch.ones_like(times), times)
        # Clamp before exponentiation: clamping an overflowing power afterwards
        # leaves inf * 0 in its backward pass, even with finite predictions.
        log_power = k * (torch.log(safe_times) - torch.log(l))
        
        # Keep the inner exponential finite, with margin for rounding.
        max_log_power = math.log(torch.finfo(log_power.dtype).max) - 1.0
        power = torch.exp(log_power.clamp(max=max_log_power))
        #power = torch.exp(log_power.clamp(max=math.log(20.0)))
        return torch.where(zero_times, torch.ones_like(power), torch.exp(-power))

    def _hazard(self, params, times):
        l, k = params["scale"], params["shape"]
        zero_times = times == 0
        safe_times = times.masked_fill(zero_times, 1.0)
        hazard = (k / l) * torch.pow(safe_times / l, k - 1)
        # Use the analytic t=0 limits without differentiating 0**(k-1).
        # The singular/infinite limit has zero parameter gradients; at
        # k=1 the scale derivative of 1/l is retained.
        unit_shape_scale = l.masked_fill(k != 1, 1.0)
        zero_limit = torch.where(k == 1, 1.0 / unit_shape_scale, torch.zeros_like(l))
        zero_limit = zero_limit.masked_fill(k < 1, float("inf"))
        return torch.where(zero_times, zero_limit, hazard)

    def expected_time(self, params):
        r"""Return the expected event time.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Transformed groups from preprocess_params, normally with shape
            (n_samples, group_width); see BaseSurvivalModule.

        Returns
        -------
        torch.Tensor, shape (n_samples,)
            One value per sample.

        See Also
        --------
        WeibullSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        l, k = params["scale"].squeeze(-1), params["shape"].squeeze(-1)
        return l * torch.exp(torch.lgamma(1 + 1 / k))

    def median_time(self, params):
        r"""Return the median event time.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Transformed groups from preprocess_params, normally with shape
            (n_samples, group_width); see BaseSurvivalModule.

        Returns
        -------
        torch.Tensor, shape (n_samples,)
            One value per sample.

        See Also
        --------
        WeibullSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        l, k = params["scale"].squeeze(-1), params["shape"].squeeze(-1)
        return l * torch.pow(self.ln2, 1 / k)

    def _log_scaled_times(self, params, times):
        r"""Return log(t / scale), with safe values at t = 0, and the zero-time mask."""
        l = params["scale"].clamp_min(torch.finfo(params["scale"].dtype).tiny)
        zero_times = times == 0
        safe_times = torch.where(zero_times, torch.ones_like(times), times)
        return torch.log(safe_times) - torch.log(l), zero_times

    def log_survival(self, params, times):
        r"""Return the exact log survival -(t / scale)^shape.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Transformed groups from preprocess_params, normally with shape
            (n_samples, group_width); see BaseSurvivalModule.
        times : torch.Tensor, shape (n_times,) or (n_samples, m)
            Shared or per-sample nonnegative evaluation times.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times)
            Values before forward applies output clamping.
        """
        k = params["shape"]
        log_scaled, zero_times = self._log_scaled_times(params, times)
        log_power = k * log_scaled
        # same overflow guard as survival
        max_log_power = math.log(torch.finfo(log_power.dtype).max) - 1.0
        log_survival = -torch.exp(log_power.clamp(max=max_log_power))
        return log_survival.masked_fill(zero_times, 0.0)

    def log_failure(self, params, times):
        r"""Return the exact log failure log(1 - exp(-(t / scale)^shape)).

        With :math:`a = k \log(t / \lambda)`, it is
        :math:`\operatorname{log1mexp}(-e^{a})` while :math:`e^{a}` is at
        least the dtype's machine epsilon, and :math:`a - e^{a} / 2` below,
        with absolute error under :math:`e^{2a} / 24`. The second branch
        stays finite where the power, and log1mexp(log_survival) with it,
        underflows to zero, so log_failure is finite for every t > 0. At
        t = 0 it is -inf with zero gradient.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Transformed groups from preprocess_params, normally with shape
            (n_samples, group_width); see BaseSurvivalModule.
        times : torch.Tensor, shape (n_times,) or (n_samples, m)
            Shared or per-sample nonnegative evaluation times.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times)
            Values before forward applies output clamping.
        """
        k = params["shape"]
        log_scaled, zero_times = self._log_scaled_times(params, times)
        # same overflow guard as survival
        max_log_power = math.log(torch.finfo(log_scaled.dtype).max) - 1.0
        log_power = (k * log_scaled).clamp(max=max_log_power)
        threshold = math.log(torch.finfo(log_power.dtype).eps)
        small = log_power < threshold
        # Each branch receives inputs valid for it, as in log1mexp, so the
        # unselected one cannot produce -inf or NaN gradients.
        log_small = log_power.clamp(max=threshold)
        log_large = log_power.clamp(min=threshold)
        log_failure = torch.where(small, log_small - 0.5 * torch.exp(log_small), log1mexp(-torch.exp(log_large)))
        return log_failure.masked_fill(zero_times, float("-inf"))

    def log_hazard(self, params, times):
        r"""Return the exact log hazard log(shape / scale) + (shape - 1) log(t / scale).

        At t = 0 it is the exact limit: +inf for shape < 1, -log(scale) for
        shape = 1 and -inf for shape > 1.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Transformed groups from preprocess_params, normally with shape
            (n_samples, group_width); see BaseSurvivalModule.
        times : torch.Tensor, shape (n_times,) or (n_samples, m)
            Shared or per-sample nonnegative evaluation times.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times)
            Values before forward applies output clamping.
        """
        l, k = params["scale"], params["shape"]
        log_scaled, zero_times = self._log_scaled_times(params, times)
        log_hazard = torch.log(k) - torch.log(l) + (k - 1) * log_scaled
        zero_limit = torch.where(k == 1, -torch.log(l), torch.full_like(l, float("-inf")))
        zero_limit = zero_limit.masked_fill(k < 1, float("inf"))
        return torch.where(zero_times, zero_limit, log_hazard)

