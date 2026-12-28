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

def fractal_noise_generator(steps, backbone=2):
    r"""Refine random backbone values by noisy midpoint interpolation.

    Parameters
    ----------
    steps : int
        Number of doubling refinements.
    backbone : int or sequence of float, default=2
        Number of random initial points or explicit backbone values.

    Returns
    -------
    list of float
        Refined values, with length ``(len(backbone) - 1) * 2**steps + 1``
        for a sequence backbone.

    Notes
    -----
    At refinement s, insert :math:`(b_i+b_{i+1})/2+2^{-s}(U-1/2)`
    with U uniform on [0, 1). Uses Python's global random generator.
    """
    try:
        b = [random.random() for _ in range(backbone)]
    except TypeError:
        b = backbone

    for s in range(steps):
        c = 1 / 2 ** (s)
        bb = []
        for i in range(2 * len(b) - 1):
            i2 = int(i / 2)
            bb.append(
                b[i2]
                if i % 2 == 0
                else (b[i2] + b[i2 + 1]) / 2 + c * (random.random() - 0.5)
            )
        b = bb
    return b

class FractalNoiseSurvivalModule(BaseSurvivalModule):
    r"""Interpolate a random failure curve and a separate density profile.

    Parameters
    ----------
    max_time : float, default=1.0
        End of the interpolation grid; should be positive.
    backbone_length : int, default=1
        Number of random backbone points before the terminal zero.
    seed : int, optional
        Seed for Python's global random generator during construction.
    *args : tuple
        Positional BaseSurvivalModule options after params: epsilon, enable_checks.
    **kwargs : dict
        Keyword BaseSurvivalModule options: epsilon, enable_checks.

    Attributes
    ----------
    times_ : numpy.ndarray
        Uniform grid from zero to max_time.
    density_distr_ : numpy.ndarray
        Nonnegative profile normalized by its sum, not its time integral.
    failure_distr_ : numpy.ndarray
        Normalized cumulative shifted density profile.

    Notes
    -----
    Six midpoint refinements produce noise values nj. For N grid points,
    :math:`q_j=|n_j|(1-j/(N-1))`, :math:`d_j=q_j/\sum_kq_k`, and
    :math:`F_j=\sum_{k<j}d_k`, normalized to F at the final point equal to 1.
    Failure and density are independently linearly interpolated from Fj
    and dj. Failure is zero left of the grid and one to its right; density
    is zero outside the grid. These interpolants do not satisfy f=F'.

    The raw group ``none`` has width zero. No individual parameters or
    summary modes are implemented. Interpolation uses NumPy on CPU and
    does not preserve autograd; accelerator evaluation is not supported
    reliably. Setting seed resets Python's global random state. This module
    is intended for simulation; its density is not a normalized continuous
    PDF.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """
    name = "FractalNoise"

    def __init__(
        self, max_time=1.0, backbone_length=1, seed=None, *args, **kwargs
    ):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        FractalNoiseSurvivalModule : Constructor parameters, inherited options, and formulas.
        """
        super().__init__([SurvivalParameter("none", n=0)], *args, **kwargs)

        if seed is not None:
            random.seed(seed)

        noise = numpy.array(
            fractal_noise_generator(
                6, [random.random() for _ in range(backbone_length)] + [0.0]
            )
        )
        # times =
        # pos_noise = numpy.abs(noise) * numpy.exp(-times * 1e3 / max_time)
        pos_noise = numpy.abs(noise) * numpy.linspace(1, 0, len(noise))

        density = pos_noise / pos_noise.sum()
        assert density[-1] == 0

        failure = numpy.roll(density, 1).cumsum()
        failure = failure / failure.max()
        assert (
            failure[0] == 0 and failure[-1] == 1
        ), f"bad failure {failure[0]} and {failure[-1]}"

        # survival = numpy.clip(1.0 - failure, a_min=1e-8, a_max=1)
        # survival = 1.0 - failure
        # assert survival[0] == 1 and survival[-1] == 0, f'bad survival {survival[0]} and {survival[-1]}'
        self.times_ = numpy.linspace(0, max_time, len(noise))
        self.density_distr_ = density
        self.failure_distr_ = failure

    @staticmethod
    def _expand(params, x):
        r"""Expand a shared profile to the requested sample count.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Empty none parameter group carrying sample dimensions.
        x : torch.Tensor
            Shared interpolated time profile.

        Returns
        -------
        torch.Tensor
            Sample-expanded view for batched parameters, otherwise x.
        """
        s = params["none"].shape
        if len(s) == 2:
            return x.expand(s[0], -1)
        else:
            return x

    def _interp(self, params, x, fp, left=None, right=None):
        r"""Interpolate a stored profile through NumPy on CPU.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Empty none group carrying sample dimensions.
        x : torch.Tensor
            Evaluation time vector, copied to CPU.
        fp : numpy.ndarray
            Stored profile values.
        left : float, optional
            Extrapolation value left of the grid.
        right : float, optional
            Extrapolation value right of the grid.

        Returns
        -------
        torch.Tensor
            Float32 CPU interpolation, expanded over samples when needed.

        Notes
        -----
        This operation does not preserve input gradients or device placement.
        """
        try:
            x = x.cpu()
        except AttributeError:
            pass

        return self._expand(
            params,
            torch.tensor(
                numpy.interp(
                    x, self.times_, fp, left=left, right=right,
                ),
                dtype=torch.float, device=x.device,
            ),
        )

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
        FractalNoiseSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return self._interp(params, times, self.failure_distr_, left=0.0, right=1.0)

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
        FractalNoiseSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return self._interp(params, times, self.density_distr_, left=0.0, right=0.0)


