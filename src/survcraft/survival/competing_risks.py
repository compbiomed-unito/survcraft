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

class CompetingRisksSurvivalModule(BaseSurvivalModule):
    r"""Combine independent cause modules into competing risks.

    Parameters
    ----------
    cause_modules : sequence of BaseSurvivalModule
        At least two single-risk modules in cause order: ``cause_modules[k]``
        models the event with integer code ``k + 1``.
    time_grid : torch.Tensor, shape (n_grid,), optional
        Finite, strictly increasing floating grid starting at zero, used to
        integrate the cumulative incidence functions. When omitted, each call
        uses ``n_grid`` equally spaced points on [0, max(times)].
    n_grid : int, default=100
        Size of the per-call grid used when time_grid is omitted.
    *args : tuple
        Positional BaseSurvivalModule options after params: epsilon, enable_checks.
    **kwargs : dict
        Keyword BaseSurvivalModule options: epsilon, enable_checks.

    Attributes
    ----------
    cause_modules : torch.nn.ModuleDict
        Cause modules keyed by class name followed by the cause index.
    time_grid : torch.Tensor or None
        Registered buffer holding the integration grid, if given.
    n_grid : int
        Size of the per-call integration grid.
    n_causes : int
        Number of competing causes, ``len(cause_modules)``.

    Raises
    ------
    ValueError
        If fewer than two cause modules are supplied, a cause module is not
        single-risk, or the grid is invalid.

    Notes
    -----
    For cause k let :math:`S_k`, :math:`f_k`, :math:`h_k=f_k/S_k`, and
    :math:`H_k=-\log S_k` be the survival, density, hazard, and cumulative
    hazard of the k-th cause module: the distribution the event time of
    cause k would have if no other cause existed. The cumulative incidence
    functions solve

    .. math::

        \frac{dF_k(t)}{dt}=h_k(t)\Bigl(1-\sum_j F_j(t)\Bigr),\qquad F_k(0)=0.

    Summing over k gives the all-cause survival in closed form,

    .. math::

        S(t)=1-\sum_k F_k(t)=\exp\Bigl(-\sum_k H_k(t)\Bigr)=\prod_k S_k(t),

    which is the independent latent failure time model of the literature.
    Hence the following modes are exact and need no integration: ``survival``
    :math:`=\prod_k S_k`, ``hazard`` :math:`=h_k` (the cause-specific
    hazards), and ``density`` :math:`=h_kS=f_k\prod_{j\neq k}S_j` (the
    subdensities). Training with
    :class:`survcraft.loss_modules.FullLikelihoodLoss` therefore never
    integrates. ``log_survival`` :math:`=\sum_k\log S_k` and ``log_hazard``
    :math:`=\log h_k` are built from the log modes of the cause modules, so
    log-space formulas of those are used; ``log_density``
    :math:`=\log h_k+\log S` and ``log_failure`` (the safe logarithm of
    ``failure``) are derived from them (see :class:`BaseSurvivalModule`).

    Only ``failure``, the cumulative incidence functions :math:`F_k`,
    requires a quadrature. It is evaluated on the sorted union of zero, the
    integration grid and the requested times, :math:`0=u_0<\dots<u_L`,
    assuming the hazards of the cause modules are constant within each
    interval. With :math:`\Delta H_{k,m}=H_k(u_{m+1})-H_k(u_m)` and
    :math:`\Delta H_m=\sum_k\Delta H_{k,m}`, each step integrates the ODE
    exactly under that assumption:

    .. math::

        F_k(u_{m+1})-F_k(u_m)=\Delta H_{k,m}\,S(u_m)\,
            \frac{1-e^{-\Delta H_m}}{\Delta H_m}.

    The increments of all causes sum to :math:`S(u_m)-S(u_{m+1})`, so
    :math:`\sum_kF_k=1-S` holds up to rounding at every node and each
    :math:`F_k` is non-decreasing. The step is exact when the hazards of
    the cause modules are proportional within each interval (for instance
    piecewise-constant hazards with breaks on the grid, or a single cause);
    otherwise the error shrinks with the grid spacing. Only survival values
    are used, so densities that are singular at zero do not affect the
    integral. Cause modules are assumed to satisfy :math:`S_k(0)=1`.

    The distributions of the cause modules are identifiable from
    competing-risks data only through the independence assumption built
    into this model.

    Raw parameters are the raw parameters of each cause module concatenated in
    cause order, with keys ``ClassName_#k``; the groups stay raw until each
    cause module preprocesses them. Cause modules are evaluated through their
    own ``_evaluate``, so their outputs are clamped to valid ranges. Expected
    time, median time, and risk are unimplemented.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """
    name = "competing_risks"
    # products of the cause modules route per-sample times to them; failure
    # integrates on a grid and uses the shared-vector fallback
    per_sample_modes = TIME_MODES - {"failure", "log_failure"}

    def __init__(self, cause_modules, time_grid=None, n_grid=100, *args, **kwargs):
        r"""Initialize cause modules, parameter groups, and the integration grid.

        See Also
        --------
        CompetingRisksSurvivalModule : Constructor parameters and formulas.
        """
        if len(cause_modules) < 2:
            raise ValueError("cause_modules must contain at least two survival modules")
        if any(cause_module.n_causes != 1 for cause_module in cause_modules):
            raise ValueError("cause_modules must be single-risk modules")
        if time_grid is not None and (
            time_grid.ndim != 1 or time_grid.numel() < 2 or time_grid[0] != 0
            or not torch.isfinite(time_grid).all()
            or not (time_grid[1:] > time_grid[:-1]).all()
        ):
            raise ValueError("time_grid must be a finite, strictly increasing vector starting at zero with at least two points")

        module_names = [
            cause_module.__class__.__name__ + f"_#{k}" for k, cause_module in enumerate(cause_modules)
        ]
        # each cause module consumes its own block of raw parameters, kept raw here
        super().__init__(
            [
                FreeParameter(name, n=cause_module.get_param_number())
                for name, cause_module in zip(module_names, cause_modules)
            ],
            *args,
            **kwargs,
        )
        self.cause_modules = torch.nn.ModuleDict(zip(module_names, cause_modules))
        self.n_causes = len(cause_modules)
        self.n_grid = n_grid
        self.register_buffer("time_grid", time_grid)  # None registers no buffer

    def _stack_module_conditionals(self, mode, params, times):
        r"""Evaluate one mode for every cause module, stacking causes on the last axis.

        Parameters
        ----------
        mode : str
            Single-risk mode understood by every cause module.
        params : dict of str to torch.Tensor
            Raw parameter group of each cause module.
        times : torch.Tensor, shape (n_times,) or (n_samples, m)
            Shared or per-sample evaluation times.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times, n_causes)
            Predictions of the cause modules in cause order; a triple of such
            tensors for ``survival_and_density``.
        """
        preds = [cause_module._evaluate(mode, params[name], times) for name, cause_module in self.cause_modules.items()]
        if mode == "survival_and_density":
            return tuple(torch.stack(r, dim=-1) for r in zip(*preds))
        return torch.stack(preds, dim=-1)

    @staticmethod
    def _prod_others(x):
        r"""Multiply over the last axis, leaving out each position in turn.

        Used to compute the subdensities :math:`f_k\prod_{j\neq k}S_j=h_kS`
        from the survivals and densities of the cause modules.

        Parameters
        ----------
        x : torch.Tensor, shape (..., n_causes)
            Factors to multiply, the survivals :math:`S_k` of the cause modules.

        Returns
        -------
        torch.Tensor, shape (..., n_causes)
            ``out[..., k]`` equals the product of ``x[..., j]`` for j != k.

        Notes
        -----
        Uses exclusive prefix and suffix cumulative products instead of
        dividing the full product by ``x[..., k]``, so it stays exact and
        differentiable when some factors are zero.
        """
        ones = torch.ones_like(x[..., :1])
        # prefix[k] = prod_{j<k} x_j
        prefix = torch.cumprod(torch.cat([ones, x[..., :-1]], dim=-1), dim=-1)
        # suffix[k] = prod_{j>k} x_j, built as a prefix product of the reversed factors
        suffix = torch.cumprod(torch.cat([ones, x.flip(-1)[..., :-1]], dim=-1), dim=-1).flip(-1)
        return prefix * suffix

    def survival_and_density(self, params, times):
        r"""Return all-cause survival, subdensities and cause-specific hazards in one call.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Raw parameter group of each cause module.
        times : torch.Tensor, shape (n_times,) or (n_samples, m)
            Shared or per-sample nonnegative evaluation times on the module
            device.

        Returns
        -------
        tuple of torch.Tensor
            ``prod_k S_k`` of shape (n_samples, n_times), and
            ``f_k prod_{j != k} S_j`` and ``h_k``, each of shape
            (n_samples, n_times, n_causes), from one joint call per cause module.
        """
        survivals, densities, hazards = self._stack_module_conditionals("survival_and_density", params, times)
        return survivals.prod(dim=-1), densities * self._prod_others(survivals), hazards

    def survival(self, params, times):
        r"""Return the all-cause survival prod_k S_k(t).

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Raw parameter group of each cause module.
        times : torch.Tensor, shape (n_times,)
            Shared nonnegative evaluation times on the module device.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times)
            Probability that no event of any cause occurred by each time.
        """
        return self._stack_module_conditionals("survival", params, times).prod(dim=-1)

    def density(self, params, times):
        r"""Return the subdensities f_k(t) prod_{j != k} S_j(t) = h_k(t) S(t).

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Raw parameter group of each cause module.
        times : torch.Tensor, shape (n_times,)
            Shared nonnegative evaluation times on the module device.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times, n_causes)
            Density of observing cause k first at each time.
        """
        # the product form avoids dividing by a possibly vanishing S_k
        survivals = self._stack_module_conditionals("survival", params, times)
        densities = self._stack_module_conditionals("density", params, times)
        return densities * self._prod_others(survivals)

    def hazard(self, params, times):
        r"""Return the cause-specific hazards, equal to the hazards h_k(t) of the cause modules.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Raw parameter group of each cause module.
        times : torch.Tensor, shape (n_times,)
            Shared nonnegative evaluation times on the module device.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times, n_causes)
            Hazard of each cause module.
        """
        return self._stack_module_conditionals("hazard", params, times)

    def log_survival(self, params, times):
        r"""Return the log all-cause survival sum_k log S_k(t).

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Raw parameter group of each cause module.
        times : torch.Tensor, shape (n_times,) or (n_samples, m)
            Shared or per-sample nonnegative evaluation times on the module
            device.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times)
            Sum of the log survivals of the cause modules.
        """
        return self._stack_module_conditionals("log_survival", params, times).sum(dim=-1)

    def log_hazard(self, params, times):
        r"""Return the log cause-specific hazards log h_k(t) of the cause modules.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Raw parameter group of each cause module.
        times : torch.Tensor, shape (n_times,) or (n_samples, m)
            Shared or per-sample nonnegative evaluation times on the module
            device.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times, n_causes)
            Log hazard of each cause module.
        """
        return self._stack_module_conditionals("log_hazard", params, times)

    def failure(self, params, times):
        r"""Return the cumulative incidence functions F_k(t) by product integration.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Raw parameter group of each cause module.
        times : torch.Tensor, shape (n_times,)
            Shared nonnegative evaluation times on the module device; they need
            not be sorted or unique.

        Returns
        -------
        torch.Tensor, shape (n_samples, n_times, n_causes)
            Probability that cause k occurs first by each time.

        See Also
        --------
        CompetingRisksSurvivalModule : Integration scheme and its accuracy.
        """
        # Integration nodes: sorted union of zero, the grid and the requested times.
        # The inverse indices of the requested times locate them among the nodes,
        # so they are returned exactly at a node instead of being interpolated.
        if self.time_grid is not None:
            grid = self.time_grid.to(times.dtype)
        else:
            t_max = times.max() if times.numel() > 0 else times.new_zeros(())
            grid = torch.linspace(0.0, 1.0, self.n_grid, dtype=times.dtype, device=times.device) * t_max
        grid = torch.cat([grid.new_zeros(1), grid])
        nodes, inverse = torch.unique(torch.cat([grid, times]), sorted=True, return_inverse=True)
        times_idx = inverse[len(grid):]

        # Cumulative hazards H_k = -log S_k at the nodes, (n, L, K).
        # The floor keeps the log finite if a survival underflows to zero.
        survivals = self._stack_module_conditionals("survival", params, nodes)
        cum_hazard = -torch.log(survivals.clamp_min(torch.finfo(survivals.dtype).tiny))

        # Hazard mass of each cause on each interval [u_m, u_{m+1}], (n, L-1, K),
        # floored at zero against rounding, and its total over causes.
        d_cum_hazard = (cum_hazard[..., 1:, :] - cum_hazard[..., :-1, :]).clamp_min(0.0)
        d_total = d_cum_hazard.sum(dim=-1, keepdim=True)

        # All-cause survival at the start of each interval, S(u_m) = exp(-sum_k H_k(u_m)).
        survival_start = torch.exp(-cum_hazard[..., :-1, :].sum(dim=-1, keepdim=True))

        # (1 - exp(-x)) / x, replaced by its Taylor expansion near x = 0 where
        # the ratio is 0/0; the safe denominator keeps both branches' gradients finite.
        small = d_total < 1e-6
        d_total_safe = torch.where(small, torch.ones_like(d_total), d_total)
        ratio = torch.where(small, 1.0 - 0.5 * d_total, -torch.expm1(-d_total_safe) / d_total_safe)

        # Exact ODE step under constant hazards on the interval: cause k takes the
        # share d_cum_hazard_k / d_total of the all-cause mass S(u_m) (1 - exp(-d_total)).
        d_cif = d_cum_hazard * survival_start * ratio

        # F_k(u_0 = 0) = 0, then accumulate the increments along the time axis
        # (built explicitly: with a single node there is no increment to copy).
        start = d_cif.new_zeros(d_cif.shape[:-2] + (1, d_cif.shape[-1]))
        cif = torch.cat([start, torch.cumsum(d_cif, dim=-2)], dim=-2)
        return cif[..., times_idx, :]


