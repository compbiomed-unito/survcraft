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

class InverseGaussianSurvivalModule(BaseSurvivalModule):
    r"""Model a unit-diffusion first-passage time with negative drift.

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
    Raw parameter order is positive ``mu`` (drift magnitude), then positive
    ``x0`` (distance). The effective drift is
    :math:`v=-\operatorname{clamp}(\mu,0.01,5)`. For t > 0, define
    :math:`a_\pm=(vt\pm x_0)/\sqrt{t}` and standard normal CDF :math:`\Phi`.
    The implementation evaluates

    .. math::

        S(t)=\operatorname{clamp}\left[
          \Phi(a_+) - e^{\min(-2x_0v,50)}\Phi(a_-),0,1\right],

        F(t)=1-S(t),\quad
        f(t)=\frac{x_0}{\sqrt{2\pi t^3}}
             e^{-(x_0+vt)^2/(2t)},\quad E[T]=-x_0/v.

    Clamping changes the ideal inverse-Gaussian tail, and the product in S
    can lose precision. Parameter inspection reports the positive ``mu``
    before drift clipping and sign conversion. Density at t=0
    returns its limit 0. Median and risk are unimplemented; hazard uses the
    base numerical floor.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """
    name = "InverseGaussian"
    # closed-form formulas, elementwise in (parameter, time)
    per_sample_modes = TIME_MODES
    """
    In this implementation drift mu must be negative and x0>0.
    """

    def __init__(self, pp_func=PositiveParameter, *args, **kwargs):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        InverseGaussianSurvivalModule : Constructor parameters, inherited options, and formulas.
        """
        super().__init__(
            [
                pp_func("mu"),  # Drift coefficient
                pp_func("x0"),  # Distance parameter
            ],
            *args,
            **kwargs
        )
        self.register_buffer("sqrt_pi", torch.tensor(math.sqrt(math.pi), dtype=torch.float64))
        self.register_buffer("sqrt2pi", torch.tensor(math.sqrt(2.0 * math.pi), dtype=torch.float64))

    def _get_params(self, params):
        r"""Convert positive drift magnitude to the clipped negative drift.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Transformed groups from preprocess_params, normally with shape
            (n_samples, group_width); see BaseSurvivalModule.

        Returns
        -------
        tuple of torch.Tensor
            Distance x0 and effective drift -clamp(mu, 0.01, 5).
        """
        x0 = params['x0']
        mu = -torch.clamp(params['mu'], min=1e-2, max=5)
        return x0, mu
    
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
        InverseGaussianSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        x0, mu = self._get_params(params)
        
        # Add diagnostic prints
        #print(f"x0 range: [{x0.min().item():.4f}, {x0.max().item():.4f}]")
        #print(f"mu range: [{mu.min().item():.4f}, {mu.max().item():.4f}]")
        #print(f"times range: [{times.min().item():.4f}, {times.max().item():.4f}]")
        
        # S(0) = 1; evaluate on safe times so t=0 gives no NaN gradients.
        positive = times > 0
        times = torch.where(positive, times, torch.ones_like(times))
        # Compute the arguments for the normal CDF
        arg1 = (mu * times + x0) / torch.sqrt(times)
        arg2 = (mu * times - x0) / torch.sqrt(times)
        
        # Add more diagnostic prints
        #print(f"arg1 range: [{arg1.min().item():.4f}, {arg1.max().item():.4f}]")
        #print(f"arg2 range: [{arg2.min().item():.4f}, {arg2.max().item():.4f}]")
        
        # Use torch.special.ndtr for numerical stability
        term1 = torch.special.ndtr(arg1)
        term2 = torch.exp(torch.clamp(-2 * x0 * mu, max=50)) * torch.special.ndtr(arg2)
        
        result = torch.clamp(term1 - term2, min=0, max=1)
        result = torch.where(positive, result, torch.ones_like(result))

        # Final diagnostic print
        #print(f"survival result range: [{result.min().item():.4f}, {result.max().item():.4f}]")
        
        return result
    
    #def survival(self, params, times):
    #    x0, mu = params['x0'], -params['mu']
    #    # Standard Normal CDF
    #    Phi = torch.distributions.Normal(0, 1).cdf
    #    #print('mu: ', mu[:3])
    #    #print('x0: ', x0[:3])
    #    term1 = Phi((mu * times + x0) / torch.sqrt(times))
    #    term2 = torch.exp(-2 * x0 * mu) * Phi((mu * times - x0) / torch.sqrt(times))
    #    return term1 - term2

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
        InverseGaussianSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        x0, mu = self._get_params(params)
        # The formula is 0/0 at t=0; its analytic limit is 0 (x0 > 0).
        positive = times > 0
        times = torch.where(positive, times, torch.ones_like(times))
        denominator = self.sqrt2pi * torch.sqrt(times**3)
        exponent = -((x0 + mu * times)**2) / (2 * times)
        #print(f"Density: denominator range: [{denominator.min().item():.4e}, {denominator.max().item():.4e}]")
        #print(f"Density: exponent range: [{exponent.min().item():.4f}, {exponent.max().item():.4f}]")

        result = (x0 / denominator) * torch.exp(exponent)
        #print(f"Density: result range: [{result.min().item():.4e}, {result.max().item():.4e}]")

        return torch.where(positive, result, torch.zeros_like(result))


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
        InverseGaussianSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        x0, mu = self._get_params(params)
        return (-x0 / mu).squeeze(dim=-1)

    def median_time(self, params):
        r"""Return the median event time.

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
        InverseGaussianSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        raise NotImplementedError("Median time not implemented for this module")
        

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
        x0, mu = self._get_params(params)
        positive = times > 0
        safe_times = torch.where(positive, times, torch.ones_like(times))
        log_density = (torch.log(x0) - torch.log(self.sqrt2pi) - 1.5 * torch.log(safe_times)
                       - torch.square(x0 + mu * safe_times) / (2 * safe_times))
        return log_density.masked_fill(~positive, float("-inf"))


