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

class LevySurvivalModule(BaseSurvivalModule):
    r"""Model a zero-location Lévy first-passage distribution.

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
    Parameter order is positive ``D`` (diffusion coefficient), then
    positive ``x0`` (distance). For t > 0,

    .. math::

        S(t)=\operatorname{erf}\left(\frac{x_0}{\sqrt{4Dt}}\right),\quad
        F(t)=\operatorname{erfc}\left(\frac{x_0}{\sqrt{4Dt}}\right),

        f(t)=\frac{Dx_0 e^{-x_0^2/(4Dt)}}{2\sqrt{\pi}(Dt)^{3/2}},\quad
        \operatorname{median}(T)=\frac{x_0^2}{4D[\operatorname{erfc}^{-1}(1/2)]^2}.

    The mean is infinite, so expected_time raises NotImplementedError rather
    than returning infinity. Density at t=0 is numerically undefined in
    the formula, so it returns the limit 0. Hazard uses the base floor; risk is unimplemented.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """
    name = "Levy"
    # closed-form formulas, elementwise in (parameter, time)
    per_sample_modes = TIME_MODES

    def __init__(self, pp_func=PositiveParameter, *args, **kwargs):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        LevySurvivalModule : Constructor parameters, inherited options, and formulas.
        """
        super().__init__(
            [
                pp_func("D"),  # Diffusion coefficient
                pp_func("x0"),  # Distance parameter
            ],
            *args,
            **kwargs
        )
        self.register_buffer("sqrt_pi", torch.tensor(math.sqrt(math.pi), dtype=torch.float64))
        self.register_buffer("gamma_squared", torch.tensor(0.4769362762044699**2, dtype=torch.float64))  # (erfcinv(1/2))^2

    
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
        LevySurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        D, x0 = params["D"], params["x0"]
        positive = times > 0
        safe_times = torch.where(positive, times, torch.ones_like(times))
        s = torch.erf(x0 / torch.sqrt(4 * D * safe_times))
        return torch.where(positive, s, torch.ones_like(s))

    def failure(self, params, times):
        # CDF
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
        LevySurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        D, x0 = params["D"], params["x0"]
        positive = times > 0
        safe_times = torch.where(positive, times, torch.ones_like(times))
        f = torch.erfc(x0 / torch.sqrt(4 * D * safe_times))
        return torch.where(positive, f, torch.zeros_like(f))

    def density(self, params, times):
        # PDF (It is a Levy distribution with mu=0 and c = x0^2 * 1/(2D))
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
        LevySurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        D, x0 = params["D"], params["x0"]
        # The formula is 0/0 at t=0; its analytic limit is 0. Evaluate on safe
        # times so neither the value nor its gradient becomes NaN.
        positive = times > 0
        safe_times = torch.where(positive, times, torch.ones_like(times))
        numerator = D * x0 * torch.exp(-x0**2 / (4 * D * safe_times))
        denominator = 2 * self.sqrt_pi * (D * safe_times)**(3/2)
        return torch.where(positive, numerator / denominator, torch.zeros_like(numerator))

    def expected_time(self, params):
        # The mean is infinite
        r"""Return the expected event time.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Transformed groups from preprocess_params, normally with shape
            (n_samples, group_width); see BaseSurvivalModule.

        Raises
        ------
        NotImplementedError
            This distribution does not provide this summary.

        See Also
        --------
        LevySurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        raise NotImplementedError("Expected time not implemented for this module")
    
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
        LevySurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        D, x0 = params["D"].squeeze(-1), params["x0"].squeeze(-1)
        return (x0.pow(2) / (4 * D * self.gamma_squared)).to(x0.device)

    def _levy_argument(self, params, times):
        r"""Return a = x0 / sqrt(4 D t), with safe values at t = 0, and the positive-time mask."""
        D, x0 = params["D"], params["x0"]
        positive = times > 0
        safe_times = torch.where(positive, times, torch.ones_like(times))
        return x0 / torch.sqrt(4 * D * safe_times), positive, safe_times

    def log_survival(self, params, times):
        r"""Return the exact log survival log erf(a); 0 at t = 0.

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
        a, positive, _ = self._levy_argument(params, times)
        # erf(a) is close to 1 for large a: log1p(-erfc(a)) keeps its precision
        large = a > 1
        a_large = torch.where(large, a, torch.full_like(a, 2.0))
        a_small = torch.where(large, torch.full_like(a, 0.5), a)
        log_survival = torch.where(large, torch.log1p(-torch.erfc(a_large)), torch.log(torch.erf(a_small)))
        return log_survival.masked_fill(~positive, 0.0)

    def log_failure(self, params, times):
        r"""Return the exact log failure log erfc(a) = log erfcx(a) - a^2; -inf at t = 0.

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
        a, positive, _ = self._levy_argument(params, times)
        log_failure = torch.log(torch.special.erfcx(a)) - torch.square(a)
        return log_failure.masked_fill(~positive, float("-inf"))

    def log_density(self, params, times):
        r"""Return the exact log density; -inf at t = 0.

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
        D, x0 = params["D"], params["x0"]
        a, positive, safe_times = self._levy_argument(params, times)
        log_density = (torch.log(D * x0) - torch.square(a) - torch.log(2 * self.sqrt_pi)
                       - 1.5 * torch.log(D * safe_times))
        return log_density.masked_fill(~positive, float("-inf"))

