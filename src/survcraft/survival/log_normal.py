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

class LogNormalSurvivalModule(BaseSurvivalModule):
    r"""Model a log-normal distribution with a free log mean.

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
    Parameter order is ``log_mean`` :math:`\mu`, then positive
    ``log_stddev`` :math:`\sigma`. With :math:`u=t+\epsilon` and
    :math:`z=(\log u-\mu)/(\sigma\sqrt{2})`,

    .. math::

        S(t)=\tfrac12\operatorname{erfc}(z),\quad
        F(t)=\tfrac12(1+\operatorname{erf}(z)),

        f(t)=\frac{\exp[-(\log u-\mu)^2/(2\sigma^2)]}
                     {u\sigma\sqrt{2\pi}}\quad(t>0),

        E[T]=e^{\mu+\sigma^2/2},\quad \operatorname{median}(T)=e^\mu.

    Density is zero at t=0. The epsilon shift also applies to the CDF,
    so F(0) can be positive. Hazard uses the base numerical floor;
    risk is unimplemented.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """
    name = "LogNormal"
    # closed-form formulas, elementwise in (parameter, time)
    per_sample_modes = TIME_MODES

    def __init__(self, pp_func=PositiveParameter, *args, **kwargs):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        LogNormalSurvivalModule : Constructor parameters, inherited options, and formulas.
        """
        super().__init__(
            [
                FreeParameter("log_mean"),
                pp_func("log_stddev"),
            ],
            *args,
            **kwargs,
        )

        self.register_buffer("sqrt2", torch.tensor(math.sqrt(2.0), dtype=torch.float64))
        self.register_buffer("sqrt2pi", torch.tensor(math.sqrt(2.0 * math.pi), dtype=torch.float64))
        self.register_buffer("zero", torch.tensor(0.0))

    def _normal(self, params, times):
        r"""Compute the epsilon-shifted standardized log time.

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
            ``(log(times + epsilon) - log_mean) / (log_stddev * sqrt(2))``.
        """
        mu, sigma = params["log_mean"], params["log_stddev"]
        return (torch.log(times + self.epsilon) - mu) / (sigma * self.sqrt2)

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
        LogNormalSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return 0.5 * torch.erfc(self._normal(params, times))

    def failure(self, params, times):
        # Log-normal CDF
        r"""Return cumulative failure probabilities F(t).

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
        LogNormalSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return 0.5 * (1.0 + torch.erf(self._normal(params, times)))

    def density(self, params, times):
        # Log-normal PDF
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
        LogNormalSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        mu, sigma = params["log_mean"], params["log_stddev"]
        etimes = times + self.epsilon

        d = torch.exp(
            -0.5 * torch.square(torch.log(etimes) - mu) / torch.square(sigma)
        ) / (etimes * sigma * self.sqrt2pi)
        # for time zero the density is nan, by solving the limit it should be zero
        return torch.where(times > 0.0, d, self.zero)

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
        LogNormalSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        mu, sigma = params["log_mean"].squeeze(-1), params["log_stddev"].squeeze(-1)
        return torch.exp(mu + torch.square(sigma) / 2.0)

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
        LogNormalSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        mu = params["log_mean"].squeeze(-1)
        return torch.exp(mu)

    def _standardized(self, params, times):
        r"""Return the standardized log time w = (log(t + epsilon) - log_mean) / log_stddev."""
        mu, sigma = params["log_mean"], params["log_stddev"]
        return (torch.log(times + self.epsilon) - mu) / sigma

    def log_survival(self, params, times):
        r"""Return the exact log survival log Phi(-w).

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
        return torch.special.log_ndtr(-self._standardized(params, times))

    def log_failure(self, params, times):
        r"""Return the exact log failure log Phi(w).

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
        return torch.special.log_ndtr(self._standardized(params, times))

    def log_density(self, params, times):
        r"""Return the exact log density of the epsilon-shifted log-normal.

        Finite at t = 0, where density reports zero by convention.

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
        sigma = params["log_stddev"]
        w = self._standardized(params, times)
        return -0.5 * torch.square(w) - torch.log(times + self.epsilon) - torch.log(sigma * self.sqrt2pi)

