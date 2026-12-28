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

class ProportionalHazardSurvivalModule(BaseSurvivalModule):
    r"""Scale a shared baseline hazard by a positive relative risk.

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
    With baseline functions S0 and h0,

    .. math::

        h(t)=r h_0(t),\quad S(t)=S_0(t)^r,\quad f(t)=h(t)S(t).

    In training mode, survival uses :math:`(S_0(t)+\epsilon)^r` to avoid
    zero-base power gradients. Evaluation uses the formula above. Failure
    is 1 - S and risk is r; expected time and median are unimplemented.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """
    name = "proportional_hazard"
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
        ProportionalHazardSurvivalModule : Constructor parameters, inherited options, and formulas.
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

    def _baseline(self, mode, times):
        r"""Evaluate the shared baseline at any layout of times.

        Parameters
        ----------
        mode : str
            Baseline time mode.
        times : torch.Tensor, shape (n_times,) or (n_samples, m)
            Shared or per-sample times.

        Returns
        -------
        torch.Tensor, shape of ``times``
            Baseline values. The baseline has one parameter vector shared by
            all samples, so it is evaluated on the flattened times and the
            result takes back their shape.
        """
        return self.baseline._evaluate(mode, self.baseline_params, times.reshape(-1)).reshape(times.shape)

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
        ProportionalHazardSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        baseline_survival = self._baseline("survival", times)

        if self.training:
            # avoid null gradient with zero bases in the power operation
            baseline_survival = baseline_survival + self.epsilon
        return torch.pow(baseline_survival, params["relative_risk"])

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
        ProportionalHazardSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        baseline_hazard = self._baseline("hazard", times)
        return params["relative_risk"] * baseline_hazard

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
        ProportionalHazardSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return params["relative_risk"].squeeze(dim=1)

    def log_survival(self, params, times):
        r"""Return relative_risk * log S0(t) from the baseline's log survival.

        Unlike survival, no epsilon is added in training mode: the
        logarithm has no singular gradient to protect.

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
        return params["relative_risk"] * self._baseline("log_survival", times)

    def log_hazard(self, params, times):
        r"""Return log(relative_risk) + log h0(t) from the baseline's log hazard.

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
        return torch.log(params["relative_risk"]) + self._baseline("log_hazard", times)

