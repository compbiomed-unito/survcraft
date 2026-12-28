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

class ExponentialSurvivalModule(BaseSurvivalModule):
    r"""Model an exponential distribution with a positive rate.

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
    The single parameter named ``scale`` is a rate :math:`\lambda`,
    not a time scale. The implemented formulas are

    .. math::

        S(t)=e^{-\lambda t},\quad f(t)=\lambda e^{-\lambda t},
        \quad h(t)=\lambda,

        E[T]=1/\lambda,\quad \operatorname{median}(T)=\log(2)/\lambda.

    Risk is the rate itself. Failure uses 1 - S. If the rate underflows
    to zero, mean and median remain infinite but their parameter gradients
    are set to zero, allowing losses to discard those summaries safely.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """

    name = "Exponential"
    # closed-form formulas, elementwise in (parameter, time)
    per_sample_modes = TIME_MODES

    def __init__(self, pp_func=PositiveParameter, *args, **kwargs):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        ExponentialSurvivalModule : Constructor parameters, inherited options, and formulas.
        """
        super().__init__([pp_func("scale")], *args, **kwargs)
        self.register_buffer("ln2", torch.tensor(math.log(2.0), dtype=torch.float64))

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
        ExponentialSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        l = params["scale"]
        return l * torch.exp(-times * l)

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
        ExponentialSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        l = params["scale"]
        return torch.exp(-times * l)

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
        ExponentialSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        l = params["scale"]
        # constant hazard: broadcast the rate (n, 1) to the time layout,
        # (n, n_times) for shared times or (n, m) for per-sample times
        return l.expand(torch.broadcast_shapes(l.shape, times.shape)) if len(times.shape) > 0 else l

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
        ExponentialSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        # Preserve the infinite summary at an underflowed rate without
        # recording a division by zero in the backward graph.
        l = params["scale"].squeeze(-1)
        zero_rate = l == 0
        safe_rate = l.masked_fill(zero_rate, 1.0)
        return (1.0 / safe_rate).masked_fill(zero_rate, float("inf"))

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
        ExponentialSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        # Preserve the infinite summary at an underflowed rate without
        # recording a division by zero in the backward graph.
        l = params["scale"].squeeze(-1)
        zero_rate = l == 0
        safe_rate = l.masked_fill(zero_rate, 1.0)
        return (self.ln2 / safe_rate).masked_fill(zero_rate, float("inf"))

    def risk(self, params):
        r"""Return a score whose larger values indicate earlier events.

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
        ExponentialSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        l = params["scale"]
        return l.squeeze(dim=1)

    def log_survival(self, params, times):
        r"""Return the exact log survival -scale * t.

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
        return -times * params["scale"]

    def log_hazard(self, params, times):
        r"""Return the exact log hazard log(scale), constant in time.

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
        log_l = torch.log(params["scale"])
        return log_l.expand(torch.broadcast_shapes(log_l.shape, times.shape)) if len(times.shape) > 0 else log_l

    def log_density(self, params, times):
        r"""Return the exact log density log(scale) - scale * t.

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
        l = params["scale"]
        return torch.log(l) - times * l

