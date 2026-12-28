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

class MixtureSurvivalModule(BaseSurvivalModule):
    r"""Mix component distributions with feature-dependent softmax weights.

    Parameters
    ----------
    baselines : sequence of BaseSurvivalModule
        At least two component distributions, registered in supplied order.
    *args : tuple
        Positional BaseSurvivalModule options after params: epsilon, enable_checks.
    **kwargs : dict
        Keyword BaseSurvivalModule options: epsilon, enable_checks.

    Attributes
    ----------
    baselines : torch.nn.ModuleDict
        Components keyed by class name followed by an index.

    Raises
    ------
    AssertionError
        If fewer than two components are supplied.

    Notes
    -----
    Raw parameters consist of the softmax ``weights`` logits followed by
    the raw parameters of each component in order. For weights wj,

    .. math::

        F(t)=\sum_j w_jF_j(t),\quad S(t)=\sum_j w_jS_j(t),\quad
        f(t)=\sum_j w_jf_j(t),\quad E[T]=\sum_j w_jE[T_j].

    The parameter dictionary uses keys ``weights`` and ``ClassName_#j``;
    component groups remain raw until each component preprocesses them.
    Hazard is the ratio of mixture density and floored mixture survival,
    not a weighted average of hazards. Expected time requires all component
    means; median and risk are unimplemented.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """
    name = "mixture"
    # weighted sum of components, each routing per-sample times itself
    per_sample_modes = TIME_MODES

    def __init__(self, baselines, *args, **kwargs):
        # assign names to baselines
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        MixtureSurvivalModule : Constructor parameters, inherited options, and formulas.
        """
        if any(baseline.n_causes != 1 for baseline in baselines):
            raise ValueError("mixture components must be single-risk modules")
        baseline_names = [
            baseline.__class__.__name__ + f"_#{i}"
            for i, baseline in enumerate(baselines)
        ]

        super().__init__(
            [
                SoftmaxParameter("weights", n=len(baselines)),
            ]
            + [
                FreeParameter(name, n=baseline.get_param_number())
                for name, baseline in zip(baseline_names, baselines)
            ],
            *args,
            **kwargs,
        )
        self.baselines = torch.nn.ModuleDict(zip(baseline_names, baselines))

    def _average_baselines(self, mode, params, times=None):
        r"""Compute a probability-weighted sum of component predictions.

        Parameters
        ----------
        mode : str
            Component prediction mode.
        params : dict of str to torch.Tensor
            Mixture weights and raw component parameter groups.
        times : torch.Tensor, optional
            Shared evaluation time vector, omitted for summaries.

        Returns
        -------
        torch.Tensor
            Weighted prediction with the shared BaseSurvivalModule output shape.
        """
        baselines = torch.stack(
            [
                baseline._evaluate(mode, params[name], times)
                for name, baseline in self.baselines.items()
            ],
            dim=0,
        )
        weights = torch.transpose(params["weights"], 0, -1)
        if times is not None:
            weights = torch.transpose(params["weights"], 0, -1).unsqueeze(-1)

        return torch.sum(weights * baselines, dim=0)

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
        MixtureSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return self._average_baselines("failure", params, times)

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
        MixtureSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return self._average_baselines("survival", params, times)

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
        MixtureSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return self._average_baselines("density", params, times)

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
        MixtureSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return self._average_baselines("expected_time", params)

    def _logsumexp_baselines(self, mode, params, times):
        r"""Compute log sum_k w_k exp(x_k) for a log mode x of the components.

        Parameters
        ----------
        mode : str
            Component log mode.
        params : dict of str to torch.Tensor
            Mixture weights and raw component parameter groups.
        times : torch.Tensor
            Shared or per-sample evaluation times.

        Returns
        -------
        torch.Tensor
            Log of the weighted sum of the component quantities.
        """
        log_components = torch.stack(
            [baseline._evaluate(mode, params[name], times) for name, baseline in self.baselines.items()],
            dim=0,
        )
        log_weights = safe_log(torch.transpose(params["weights"], 0, -1)).unsqueeze(-1)
        return torch.logsumexp(log_weights + log_components, dim=0)

    def log_failure(self, params, times):
        r"""Return log sum_k w_k F_k(t) from the components' log failures.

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
        return self._logsumexp_baselines("log_failure", params, times)

    def log_survival(self, params, times):
        r"""Return log sum_k w_k S_k(t) from the components' log survivals.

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
        return self._logsumexp_baselines("log_survival", params, times)

    def log_density(self, params, times):
        r"""Return log sum_k w_k f_k(t) from the components' log densities.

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
        return self._logsumexp_baselines("log_density", params, times)

    # def median_time(self, params):
    # FIXME check if this is correct, I do not think that the mixture median is the average of the medians!
    #    return self._average_baselines("median_time", params)


