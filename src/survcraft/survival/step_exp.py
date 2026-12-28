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

class StepExpSurvivalModule(BaseSurvivalModule):
    r"""Combine uniform interval densities with a shifted exponential tail.

    Parameters
    ----------
    breaks : torch.Tensor, shape (n_breaks,)
        Finite strictly increasing floating grid starting at zero, with
        at least two points.
    trainable_breaks : bool, default=False
        Optimize interval lengths through a positive softplus transform.
    *args : tuple
        Positional BaseSurvivalModule options after params: epsilon, enable_checks.
    **kwargs : dict
        Keyword BaseSurvivalModule options: epsilon, enable_checks.

    Attributes
    ----------
    interval_size : torch.nn.Parameter
        Unconstrained interval lengths; gradients follow trainable_breaks.

    Raises
    ------
    ValueError
        If breaks are not a finite, increasing, zero-based vector of length >= 2.
    AssertionError
        If inverse-softplus reconstruction exceeds the relative tolerance.

    Notes
    -----
    There is one softmax group ``p`` with one mass per breakpoint.
    For breaks :math:`0=b_0<\cdots<b_{K-1}=B`, let
    :math:`\Delta_j=b_{j+1}-b_j`. Then

    .. math::

        F(t)=\sum_{j=0}^{K-2}p_j
          \operatorname{clamp}\left(\frac{t-b_j}{\Delta_j},0,1\right)
          +p_{K-1}\left[1-e^{-\max(t/B-1,0)}\right],

        f(t)=p_j/\Delta_j\quad(b_j\leq t<b_{j+1}),\qquad
        f(t)=\frac{p_{K-1}}{B}e^{-(t/B-1)}\quad(t\geq B),

        E[T]=\sum_{j=0}^{K-2}p_j(b_j+b_{j+1})/2+2Bp_{K-1}.

    Survival is 1 - F; hazard uses the base numerical floor. Median and risk
    are unimplemented. The finite intervals have constant density, not
    constant hazard. Negative evaluation times are outside the contract.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """
    name = "step_density"

    def __init__(
        self, breaks: torch.Tensor, trainable_breaks: bool = False, *args, **kwargs
    ):
        # check that is a sorted vector
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        StepExpSurvivalModule : Constructor parameters, inherited options, and formulas.
        """
        if len(breaks.shape) != 1:
            raise ValueError(f"breaks must be a vector, instead found {breaks.shape=}")
        if breaks.numel() < 2:
            raise ValueError("breaks must contain at least two entries")
        if not torch.isfinite(breaks).all():
            raise ValueError("breaks must contain finite values")
        if breaks[0] != 0:
            raise ValueError(f"breaks must start with zero, instead found {breaks}")
        time_lengths = breaks[1:] - breaks[:-1]
        if any(time_lengths <= 0):
            raise ValueError(f"breaks must be strictly increasing, instead found {breaks}")

        super().__init__([SoftmaxParameter("p", n=len(breaks))], *args, **kwargs)

        self.register_buffer("zero", torch.zeros(1))
        interval_lengths_inv = self._softplus_inverse(time_lengths)

        self.interval_size = torch.nn.Parameter(
            interval_lengths_inv, requires_grad=trainable_breaks
        )

        # check relative error in break reconstruction, there can be some little deviation for large numbers
        maxrelerr = torch.max(torch.abs((self._get_time_breaks()[0][1:] - breaks[1:]) / breaks[1:]))
        assert (
            maxrelerr < 1e-4
        ), f"{maxrelerr=} -> {self._get_time_breaks()[0]} != {breaks}"

    @staticmethod
    def _softplus_inverse(x, threshold=20):
        r"""Invert softplus for positive interval lengths.

        Parameters
        ----------
        x : torch.Tensor
            Positive interval lengths.
        threshold : float, default=20
            Use the identity approximation at or above this value.

        Returns
        -------
        torch.Tensor
            ``log(expm1(x))`` below threshold and x otherwise.
        """
        return torch.where(x < threshold, torch.log(torch.expm1(x)), x)

    def _get_time_breaks(self):
        r"""Recover increasing breaks from positive interval lengths.

        Returns
        -------
        tuple of torch.Tensor
            The zero-based breakpoint vector and its softplus interval lengths.
        """
        interval_length = torch.nn.functional.softplus(self.interval_size)
        return torch.cat([self.zero, torch.cumsum(interval_length, 0)]), interval_length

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
        StepExpSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        params = params["p"]
        time_breaks0, interval_lengths = self._get_time_breaks()

        # compute the ratio of each finite interval that is smaller than times
        fin_weights = torch.clamp(
            (times.unsqueeze(-1) - time_breaks0[:-1]) / interval_lengths, 0.0, 1.0
        )
        # compute the ``ratio'' of the last interval (from the last break to +inf)
        inf_weigths = 1 - torch.exp(-torch.clamp(times / time_breaks0[-1] - 1, 0))
        # concatenate the weights for all intervals
        weights = torch.cat([fin_weights, inf_weigths.reshape(-1, 1)], dim=-1)
        
        return torch.matmul(params, weights.T)

    def density(self, params, times):
        # find the interval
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
        StepExpSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        params = params["p"]
        time_breaks0, interval_length = self._get_time_breaks()
        # times x finite intervals: boolean if in that interval
        fin_intervals = (times.unsqueeze(-1) >= time_breaks0[:-1]) & (
            times.unsqueeze(-1) < time_breaks0[1:]
        )
        # Cumulative nonnegative interval lengths make these intervals disjoint.
        interval_density = (
            params[..., :-1] / interval_length
        )  # (time_breaks0[1:] - time_breaks0[:-1])
        density = torch.matmul(
            interval_density, fin_intervals.T.to(interval_density.dtype)
        )
        # if no interval is true then we are in the infinite interval where density is not constant
        inf_intervals = torch.logical_not(torch.any(fin_intervals, dim=-1))
        # Evaluate the tail at its start for inactive entries, avoiding unused
        # exponentials (and their gradients) outside the tail's domain.
        tail_times = torch.where(inf_intervals, times, time_breaks0[-1])
        tail_density = (
            params[..., -1:]
            * torch.exp(-(tail_times / time_breaks0[-1] - 1.0))
            / time_breaks0[-1]
        )
        return torch.where(inf_intervals, tail_density, density)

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
        StepExpSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        params = params["p"]
        time_breaks0, _ = self._get_time_breaks()
        fin_interval_part = (
            torch.sum(params[..., :-1] * (time_breaks0[:-1] + time_breaks0[1:]), dim=-1)
            / 2.0
        )
        inf_interval_part = 2.0 * params[..., -1] * time_breaks0[-1]
        return fin_interval_part + inf_interval_part


if False:

    def median_time(self, raw_params):
        params = self.preprocess_parameters(raw_params)

        time_breaks0 = torch.cat([self.zero, self.time_breaks])
        cs = torch.cumsum(params, dim=-1)
        first_over = torch.argmax((cs > 0.5) + 0.0, dim=-1)
        print(
            params,
            time_breaks0,
            first_over,
        )
        # time_breaks0[]
        cs[first_over - 1]

        return cs
        # return cs, torch.argany(torch.clamp(cs - 0.5))


