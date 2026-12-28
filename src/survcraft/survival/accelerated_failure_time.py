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

class AcceleratedFailureTimeSurvivalModule(BaseSurvivalModule):
    r"""Rescale a shared baseline time by a positive relative risk.

    Parameters
    ----------
    baseline : BaseSurvivalModule
        Registered baseline distribution module.
    baseline_params : torch.Tensor, shape (n_baseline_params,), optional
        Raw shared baseline parameters. None creates a trainable Parameter
        initialized from a normal distribution with standard deviation 0.1.
        A supplied Parameter remains trainable; an ordinary tensor is kept
        as an unregistered fixed attribute and does not follow module.to().
    *args : tuple
        Positional BaseSurvivalModule options after params: epsilon, enable_checks.
    **kwargs : dict
        Keyword BaseSurvivalModule options: epsilon, enable_checks.

    Attributes
    ----------
    baseline : BaseSurvivalModule
        Registered shared baseline.
    baseline_params : torch.Tensor or torch.nn.Parameter
        Shared raw baseline values.

    Raises
    ------
    ValueError
        If baseline_params has an incorrect shape.

    Notes
    -----
    The only individual parameter is positive ``relative_risk`` r.
    This implementation uses inverse time scale: larger r means earlier
    events. With baseline functions F0, S0, f0, h0,

    .. math::

        F(t)=F_0(rt),\quad S(t)=S_0(rt),\quad
        f(t)=r f_0(rt),\quad h(t)=r h_0(rt),

        E[T]=E[T_0]/r,\quad \operatorname{median}(T)=\operatorname{median}(T_0)/r.

    Risk is r. Summary modes depend on baseline support.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """
    name = "accelerated_failure_time"
    # own formulas are elementwise; the shared baseline sees flattened times
    per_sample_modes = TIME_MODES

    def __init__(
        self,
        baseline: BaseSurvivalModule,
        baseline_params: torch.Tensor | None = None,
        *args,
        **kwargs,
    ):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        AcceleratedFailureTimeSurvivalModule : Constructor parameters, inherited options, and formulas.
        """
        super().__init__([PositiveParameter("relative_risk")], *args, **kwargs)
        if baseline.n_causes != 1:
            raise ValueError("the baseline must be a single-risk module")
        self.baseline = baseline

        # if not given, create a vector of trainable parameters for the baseline
        param_num = self.baseline.get_param_number()
        if baseline_params is None:
            baseline_params = torch.nn.Parameter(torch.empty(param_num))
            torch.nn.init.normal_(baseline_params, std=0.1)
        elif baseline_params.shape != (param_num,):
            raise ValueError(
                f"bad baseline_params shape, should be a vector of length {param_num}, got {baseline_params.shape}"
            )
        self.baseline_params = baseline_params

    def _baseline(self, mode, times=None):
        r"""Evaluate shared baseline quantities at flattened individual times.

        Parameters
        ----------
        mode : str
            Baseline prediction mode.
        times : torch.Tensor, optional
            Individual scaled time matrix or None for a summary.

        Returns
        -------
        torch.Tensor
            Baseline prediction reshaped to times.shape when times is supplied.
        """
        if times is None:
            return self.baseline._evaluate(mode, self.baseline_params)
        else:
            # flatten individual multiplied times, compute baseline, unflatten results
            return self.baseline._evaluate(mode, self.baseline_params, times.view(-1)).reshape_as(times)

    def failure(self, params, times):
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
        AcceleratedFailureTimeSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        rr = params["relative_risk"]
        return self._baseline("failure", rr * times)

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
        AcceleratedFailureTimeSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        rr = params["relative_risk"]
        return self._baseline("survival", rr * times)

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
        AcceleratedFailureTimeSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        rr = params["relative_risk"]
        return rr * self._baseline("hazard", rr * times)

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
        AcceleratedFailureTimeSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        rr = params["relative_risk"]
        return rr * self._baseline("density", rr * times)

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
        AcceleratedFailureTimeSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        rr = params["relative_risk"]
        return rr.squeeze(dim=1)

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
        AcceleratedFailureTimeSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        rr = params["relative_risk"]
        return (self._baseline("expected_time") / rr).squeeze(dim=-1)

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
        AcceleratedFailureTimeSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        rr = params["relative_risk"]
        return (self._baseline("median_time") / rr).squeeze(dim=-1)

    def log_failure(self, params, times):
        r"""Return log F0(relative_risk * t) from the baseline.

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
        return self._baseline("log_failure", params["relative_risk"] * times)

    def log_survival(self, params, times):
        r"""Return log S0(relative_risk * t) from the baseline.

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
        return self._baseline("log_survival", params["relative_risk"] * times)

    def log_hazard(self, params, times):
        r"""Return log(relative_risk) + log h0(relative_risk * t) from the baseline.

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
        rr = params["relative_risk"]
        return torch.log(rr) + self._baseline("log_hazard", rr * times)

    def log_density(self, params, times):
        r"""Return log(relative_risk) + log f0(relative_risk * t) from the baseline.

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
        rr = params["relative_risk"]
        return torch.log(rr) + self._baseline("log_density", rr * times)


