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

# for compatibility with older torch version (e.g. 1.4)
if not hasattr(torch, "pi"):
    import math

    torch.pi = math.pi
if not hasattr(torch, "square"):
    torch.square = lambda x: x * x


class SurvivalParameter(torch.nn.Module):
    r"""Transform a named group of unconstrained distribution parameters.

    Parameters
    ----------
    name : str
        Dictionary key for the transformed parameter group.
    n : int, default=1
        Number of raw values in the group; zero is used for parameter-free models.
    func : callable, optional
        Tensor transformation applied after optional soft bounding.
    bound : float or array-like, optional
        Soft bound b applied as ``b * tanh(x / b)`` before transformation;
        should be positive and broadcastable to x.

    Attributes
    ----------
    name : str
        Parameter key used by BaseSurvivalModule.preprocess_params.
    n : int
        Raw group width.
    func : callable or None
        Optional transformation.
    bound : torch.Tensor or None
        Registered soft-bound buffer when supplied.

    Notes
    -----
    For raw input x, the output is :math:`g(b\tanh(x/b))` when a bound
    and transformation g are supplied. Either operation may be omitted.
    Input and output keep the same shape.
    """

    # FIXME bound is currently never used, remove if not needed
    def __init__(self, name, n=1, func=None, bound=None):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        SurvivalParameter : Constructor parameters, inherited options, and formulas.
        """
        super().__init__()
        self.name = name
        self.n = n
        self.func = func
        if bound is None:
            self.bound = None
        else:
            self.register_buffer("bound", torch.tensor(bound))

    def forward(self, x):
        r"""Apply optional soft bounding followed by the parameter transform.

        Parameters
        ----------
        x : torch.Tensor
            Unconstrained parameter values, typically shape (n_samples, n).

        Returns
        -------
        torch.Tensor
            Transformed values with the same shape as x.
        """
        y = x
        # soft clamp if any bound
        if self.bound is not None:
            y = torch.tanh(y / self.bound) * self.bound
        # apply trasformation if any
        if self.func is not None:
            y = self.func(y)
        return y


class FreeParameter(SurvivalParameter):
    r"""Keep raw parameter values unconstrained by default.

    Parameters
    ----------
    name : str
        Dictionary key for the transformed parameter group.
    n : int, default=1
        Number of raw values in the group; zero is used for parameter-free models.
    func : callable, optional
        Tensor transformation applied after optional soft bounding.
    bound : float or array-like, optional
        Soft bound b applied as ``b * tanh(x / b)`` before transformation;
        should be positive and broadcastable to x.

    Notes
    -----
    Inherits :class:`SurvivalParameter`, including optional func and bound.
    With defaults, the transformation is the identity.
    """
    pass


class PositiveParameter(SurvivalParameter):
    r"""Map raw values to positive parameters with softplus.

    Parameters
    ----------
    name : str
        Dictionary key for the transformed parameter group.
    n : int, default=1
        Number of raw values in the group; zero is used for parameter-free models.
    func : callable, optional
        Transformation after soft bounding; defaults to torch.nn.Softplus().
    bound : float or array-like, optional
        Soft bound b applied as ``b * tanh(x / b)`` before transformation;
        should be positive and broadcastable to x.

    Notes
    -----
    Default transformation: :math:`g(x)=\log(1+\exp(x))`, using
    PyTorch's stable softplus implementation. Custom functions are not
    checked for positivity. Inherits the :class:`SurvivalParameter` contract.
    """

    def __init__(self, name, n=1, func=torch.nn.Softplus(), bound=None):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        PositiveParameter : Constructor parameters, inherited options, and formulas.
        """
        super().__init__(name, n, func=func, bound=bound)


class SoftmaxParameter(SurvivalParameter):
    r"""Map a raw vector to normalized probability weights.

    Parameters
    ----------
    name : str
        Dictionary key for the transformed parameter group.
    n : int
        Number of weights; must exceed one.
    func : callable, optional
        Transformation after soft bounding; defaults to softmax over the last axis.
    bound : float or array-like, optional
        Soft bound b applied as ``b * tanh(x / b)`` before transformation;
        should be positive and broadcastable to x.

    Raises
    ------
    AssertionError
        If n is not greater than one.

    Notes
    -----
    Default transformation: :math:`p_j=\exp(x_j)/\sum_k\exp(x_k)`.
    Inherits the :class:`SurvivalParameter` shape and bounding contract.
    """
    def __init__(self, name, n, func=torch.nn.Softmax(dim=-1), bound=None):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        SoftmaxParameter : Constructor parameters, inherited options, and formulas.
        """
        assert (
            n > 1
        ), f"softmax with {n} parameter(s), must be greater than 1!"  # FIXME make this a warning
        super().__init__(name, n, func=func, bound=bound)



# TODO explore if we can in someway automate batch handling, maybe with functorch or torch.vmap?
# Modes evaluated at times. With per-sample times of shape (n_samples, m),
# each sample is evaluated only at its own m times (see BaseSurvivalModule).
TIME_MODES = frozenset({
    "failure", "survival", "density", "hazard", "survival_and_density",
    "log_failure", "log_survival", "log_density", "log_hazard",
})

# natural logarithms of the modes of the same name without the prefix
LOG_MODES = frozenset({"log_failure", "log_survival", "log_density", "log_hazard"})

# survival_and_density returns this triple of quantities, each shaped, checked
# and clamped like the mode of the same name
JOINT_OUTPUTS = ("survival", "density", "hazard")

# outputs carrying a trailing cause axis of length n_causes in forward;
# the all-cause survival has none
CAUSE_MODES = frozenset({
    "failure", "density", "hazard", "log_failure", "log_density", "log_hazard",
})


def _map_outputs(fn, ret):
    r"""Apply fn to a prediction, or to each element of a joint prediction."""
    return tuple(fn(r) for r in ret) if isinstance(ret, tuple) else fn(ret)

_is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)
# (class, calling method, called quantity) already warned about
_WARNED_CALLS = set()


def _guard_direct(name, method):
    r"""Wrap a direct quantity method with the call tracking of BaseSurvivalModule."""
    @functools.wraps(method)
    def guarded(self, params, times):
        return self._track_quantity(name, True, lambda: method(self, params, times))
    guarded._survcraft_guarded = True
    return guarded


class BaseSurvivalModule(torch.nn.Module):
    r"""Define parameter preprocessing and survival prediction contracts.

    Parameters
    ----------
    params : sequence of SurvivalParameter
        Ordered named groups consuming the final raw parameter axis.
    epsilon : float, default=1e-8
        Numerical floor used by selected formulas and the default hazard.
    enable_checks : bool, default=False
        Check output ranges before clamping; warn on small violations and
        raise RuntimeError on violations of magnitude at least 1e6.

    Attributes
    ----------
    params : torch.nn.ModuleList
        Registered ordered parameter transforms.
    epsilon : torch.Tensor
        Scalar numerical floor registered as a buffer.
    enable_checks : bool
        Whether to check value ranges.
    modes : set of str
        Accepted output modes; acceptance does not imply implementation.
    routes : dict of str to tuple of str
        Class attribute, empty by default: for a derived quantity, the
        inputs of the shared rule to use instead of the default choice.

    Notes
    -----
    Raw parameters normally have shape ``(n_samples, n_raw_params)``.
    ``preprocess_params`` splits the last axis in declared order and returns
    groups of shape ``(n_samples, group_width)``. A single raw vector is used
    internally by composite baselines; arbitrary batch axes are not uniformly
    supported by concrete modules.

    ``failure``, ``survival``, ``density``, and ``hazard``, and their
    logarithms ``log_failure``, ``log_survival``, ``log_density``, and
    ``log_hazard``, require a shared
    scalar or one-dimensional time tensor, returning ``(n_samples,)`` or
    ``(n_samples, n_times)`` respectively, or **per-sample times** of shape
    ``(n_samples, m)``, returning ``(n_samples, m)``: row i holds the times
    at which sample i alone is evaluated. Per-sample times avoid the
    ``(n_samples, n_samples * m)`` matrix of a shared vector, e.g. when each
    sample is needed only at its own observed time (likelihoods, m = 1). ``expected_time``, ``median_time``,
    and ``risk`` require times=None and return ``(n_samples,)``. ``params``
    returns the transformed parameter dictionary. All tensors should have
    compatible floating dtypes and devices; this module performs no automatic
    input conversion or device transfer. Use ``module.to(device)`` to move
    registered parameters and buffers.

    Per-sample times are served in one of two ways. Modes listed in the
    class attribute ``per_sample_modes`` receive the ``(n_samples, m)`` times
    directly, so their methods must broadcast parameter groups of shape
    ``(n_samples, w)`` against them; this holds for formulas written
    elementwise in (parameter, time), which then serve both layouts with the
    same code. Other modes fall back to evaluating the shared vector of all
    ``n_samples * m`` times and gathering each sample's own entries: always
    correct, as costly as the matrix. Subclasses opt in per mode, which a
    contract test checks against the fallback. A derived quantity (see
    below) accepts per-sample times exactly when the direct quantities it
    is computed from do, whatever ``per_sample_modes`` says about it.

    Direct and derived quantities. Overriding a time quantity method
    (``failure``, ``survival``, ``density``, ``hazard`` or a log mode)
    declares it **direct**: an analytic formula of the module. The others
    are **derived** from them by the pointwise rules of ``DERIVATIONS``,
    without integration or differentiation. Each derived quantity uses the
    rule with the fewest derivation steps from direct quantities, ties going
    to the more stable rule, e.g. :math:`S=1-\sum_kF_k` from a direct F,
    :math:`\log F=\operatorname{log1mexp}(\log S)` from a direct log S, and
    :math:`\log h=\log f-\log S`. Logarithms of plain quantities are taken
    with :func:`safe_log` and :func:`safe_log1m` (floored at :math:`\log
    10^{-12}`); the hazard from plain f and S is
    :math:`f/\operatorname{clamp}(S,\epsilon,1)`. A module must implement,
    for each cause, one of ``failure`` and ``log_failure`` (``survival`` or
    ``log_survival`` suffices with a single cause) and one of ``density``,
    ``log_density``, ``hazard`` and ``log_hazard``; a quantity that cannot
    be derived raises NotImplementedError. :meth:`explain_derivations`
    shows the resulting choices.

    To change how a quantity is derived, do not override its method with
    a formula calling other quantities: the module would take it as direct.
    Choose another rule of the table with the class attribute ``routes``,
    e.g. ``routes = {"log_failure": ("failure",)}``, or supply a formula
    with :func:`derivation`. Both are checked when the class is created. A
    direct method calling another quantity method of the same module emits
    a warning, and a call cycle raises RuntimeError.

    Unimplemented summary modes raise NotImplementedError.
    ``forward`` clamps F and S to [0, 1], log F and log S to nonpositive
    values, other quantities except risk, log f and log h to nonnegative
    values, and leaves NaNs unchanged. Range checks do not check
    finiteness or monotonicity; the estimator's TorchModel checks finiteness.

    Competing risks. ``forward`` appends a trailing cause axis of length
    ``n_causes`` to ``failure``, ``density``, and ``hazard`` and their log
    modes, and to the
    density and hazard of ``survival_and_density``: ``(n_samples, n_times,
    n_causes)`` for a time vector, ``(n_samples, n_causes)`` for a scalar
    time and ``(n_samples, m, n_causes)`` for per-sample times. With K
    causes these are the cumulative incidence functions :math:`F_k`, the
    subdensities :math:`f_k=dF_k/dt`, and the cause-specific hazards
    :math:`h_k=f_k/S`. ``survival`` is the all-cause survival
    :math:`S=1-\sum_kF_k` and has no cause axis, nor have ``log_survival``
    and summary modes.
    Single-risk modules have ``n_causes = 1``: their methods return the
    all-cause quantities without a cause axis and ``forward`` adds a unit
    one, so losses handle every module through the same layout. Methods of
    modules with ``n_causes > 1`` return the cause axis themselves; see
    :class:`CompetingRisksSurvivalModule`. The derivation rules are shared:
    sums over causes become identities with a single cause. Composite
    modules evaluate their components with ``_evaluate``, i.e. ``forward``
    without the unit axis.

    See Also
    --------
    survcraft.adapters.BaseSurvivalAdapter : Construction from estimator options.
    survcraft.adapters.SurvivalEstimator : Array prediction interface.
    """

    modes = {
        "failure",
        "survival",
        "density",
        "hazard",
        "survival_and_density",
        "log_failure",
        "log_survival",
        "log_density",
        "log_hazard",
        "expected_time",
        "median_time",
        "risk",
        "params",
    }
    # number of competing causes; single-risk modules are one-cause models
    n_causes = 1
    # modes whose methods accept per-sample times (n_samples, m) directly;
    # the others are evaluated through the shared-vector fallback
    per_sample_modes = frozenset()
    # derived quantity -> inputs of the shared rule to use instead of the default
    routes = {}
    # set for each subclass by __init_subclass__: the direct quantities, the
    # derivation plan and the per-sample modes, for one cause (True) or more
    _direct = frozenset()
    _plans = {True: {}, False: {}}
    _per_sample = {True: frozenset(), False: frozenset()}

    def __init_subclass__(cls, **kwargs):
        r"""Detect the direct quantities of a subclass and plan the derivation of the others.

        Raises
        ------
        ValueError
            If ``routes`` or :func:`derivation` are invalid: unknown rule,
            direct target, or target that its inputs cannot reach.
        """
        super().__init_subclass__(**kwargs)
        for name in QUANTITIES:
            method = vars(cls).get(name)
            if callable(method) and not getattr(method, "_survcraft_guarded", False):
                setattr(cls, name, _guard_direct(name, method))
        cls._direct = frozenset(q for q in QUANTITIES if getattr(cls, q) is not getattr(BaseSurvivalModule, q))
        pinned = _pinned_rules(cls, cls._direct)
        cls._plans = {single: _resolve(cls._direct, pinned, single) for single in (True, False)}
        unreachable = [t for t in pinned if not any(t in plan for plan in cls._plans.values())]
        if unreachable:
            raise ValueError(f"{cls.__name__} routes or derives {unreachable} from quantities it cannot compute")
        joint_override = cls.survival_and_density is not BaseSurvivalModule.survival_and_density
        cls._per_sample = {single: _per_sample_modes(cls._direct, plan, cls.per_sample_modes, joint_override)
                           for single, plan in cls._plans.items()}

    @classmethod
    def explain_derivations(cls, n_causes=1):
        r"""Describe how each time quantity is obtained.

        Parameters
        ----------
        n_causes : int, default=1
            Number of causes; some rules hold only for a single cause.

        Returns
        -------
        str
            One line per quantity: ``direct``, the formula deriving it, or
            ``unavailable``.

        Examples
        --------
        >>> print(WeibullSurvivalModule.explain_derivations())  # doctest: +ELLIPSIS
        failure <- -expm1(log_survival)
        ...
        """
        plan = cls._plans[n_causes == 1]
        return "\n".join(
            f"{q}: direct" if q in cls._direct else f"{q} <- {plan[q].doc}" if q in plan else f"{q}: unavailable"
            for q in QUANTITIES
        )

    def _track_quantity(self, name, direct, compute):
        r"""Run compute() as the evaluation of a quantity, checking calls between quantities.

        A direct method calling another quantity method of the same module
        gets a one-time warning: its dependency is hidden from the
        derivation plan. A quantity re-entered while being evaluated raises
        RuntimeError instead of recursing forever. Skipped while compiling.
        """
        if _is_compiling():
            return compute()
        stack = self.__dict__.setdefault("_quantity_stack", [])
        if any(active == name for active, _ in stack):
            chain = " -> ".join([active for active, _ in stack] + [name])
            raise RuntimeError(
                f"{type(self).__name__} evaluates {name} while computing it ({chain}): an override that calls "
                "other quantities must declare them, with the class attribute routes or with @derivation"
            )
        if stack and stack[-1][1] and (type(self), stack[-1][0], name) not in _WARNED_CALLS:
            _WARNED_CALLS.add((type(self), stack[-1][0], name))
            warn(f"{type(self).__name__}.{stack[-1][0]} calls {name}: overriding {stack[-1][0]} declares it "
                 "direct (analytic); if it is computed from other quantities, declare it with the class "
                 "attribute routes or with @derivation instead")
        stack.append((name, direct))
        try:
            return compute()
        finally:
            stack.pop()

    def _derive(self, target, params, times, cache):
        r"""Evaluate a quantity from the direct methods and the derivation plan, memoized in cache.

        Per-cause quantities keep a trailing cause axis, of length one for
        single-risk modules.
        """
        if target not in cache:
            if target in self._direct:
                out = getattr(self, target)(params, times)
                if self.n_causes == 1 and target in CAUSE_MODES:
                    out = out.unsqueeze(-1)
            else:
                rule = self._plans[self.n_causes == 1].get(target)
                if rule is None:
                    alternative = " (or one of survival, log_survival with a single cause)" if self.n_causes == 1 else ""
                    raise NotImplementedError(
                        f"{type(self).__name__} cannot compute {target}: implement one of failure, log_failure"
                        f"{alternative} and one of density, log_density, hazard, log_hazard"
                    )
                inputs = [self._derive(name, params, times, cache) for name in rule.inputs]
                out = rule.fn(self, *inputs) if rule.takes_module else rule.fn(*inputs)
            cache[target] = out
        return cache[target]

    def _strip_cause_axis(self, name, value):
        r"""Return a value of _derive in the layout of the methods, without the unit cause axis."""
        return value.squeeze(-1) if self.n_causes == 1 and name in CAUSE_MODES else value

    def _derived(self, target, params, times):
        r"""Evaluate a derived quantity for its default method."""
        return self._track_quantity(
            target, False, lambda: self._strip_cause_axis(target, self._derive(target, params, times, {})))

    def __init__(self, params, epsilon: float = 1e-8, enable_checks: bool = False):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        BaseSurvivalModule : Constructor parameters, inherited options, and formulas.
        """
        super().__init__()
        self.params = torch.nn.ModuleList(params)
        self.register_buffer("epsilon", torch.tensor(epsilon))
        self.enable_checks = enable_checks

    def get_param_number(self):
        r"""Return the total number of unconstrained parameter values.

        Returns
        -------
        int
            Sum of the declared parameter group widths.
        """
        return sum(p.n for p in self.params)

    def preprocess_params(self, raw_params):
        r"""Split raw parameters into named transformed groups.

        Parameters
        ----------
        raw_params : torch.Tensor, shape (..., n_raw_params)
            Unconstrained output values with the required final-axis width.

        Returns
        -------
        dict of str to torch.Tensor
            Named groups with shape ``(..., group_width)``.

        Raises
        ------
        ValueError
            If the final axis does not match get_param_number().
        """
        expected_params = self.get_param_number()
        if expected_params != raw_params.shape[-1]:
            raise ValueError(
                f"expected {expected_params} params in {type(self)}, found {raw_params.shape[-1]}"
            )
        return {
            m.name: m(p)
            for m, p in zip(
                self.params, torch.split(raw_params, [p.n for p in self.params], dim=-1)
            )
        }

    def forward(self, mode: str, raw_params, times=None):
        r"""Transform raw parameters and evaluate one distribution quantity.

        Parameters
        ----------
        mode : str
            Mode from the class contract, including params for parameter inspection.
        raw_params : torch.Tensor, shape (n_samples, n_raw_params)
            Unconstrained distribution parameters.
        times : torch.Tensor, scalar, shape (n_times,) or (n_samples, m), optional
            Shared evaluation times, or per-sample times (row i for sample i),
            required for time-dependent modes.

        Returns
        -------
        torch.Tensor or dict of str to torch.Tensor
            Shapes and clamping follow the :class:`BaseSurvivalModule` contract.

        Raises
        ------
        TypeError
            If mode is not a string.
        ValueError
            If mode, parameter width, or returned shape is invalid, or
            per-sample times do not have one row per sample.
        AssertionError
            If required times are absent, times have more than two dimensions,
            or summary modes receive times.
        NotImplementedError
            If the requested method is unavailable.
        RuntimeError
            If range checks are enabled and a severe range violation occurs.

        Notes
        -----
        The params mode returns before value and output-shape checks. Concrete
        methods receive transformed parameters and a one-dimensional time vector.
        Single-risk modules get a unit cause axis appended to the outputs listed
        in ``CAUSE_MODES`` (see the :class:`BaseSurvivalModule` contract).
        """
        ret = self._evaluate(mode, raw_params, times)
        if self.n_causes > 1 or mode not in TIME_MODES:
            return ret
        if mode == "survival_and_density":
            return tuple(r.unsqueeze(-1) if name in CAUSE_MODES else r
                         for name, r in zip(JOINT_OUTPUTS, ret))
        return ret.unsqueeze(-1) if mode in CAUSE_MODES else ret

    def _evaluate(self, mode: str, raw_params, times=None):
        r"""Evaluate one quantity like ``forward``, without the unit cause axis.

        Used by composite modules on their single-risk components, whose
        outputs then keep the method shapes ``(n_samples, n_times)``.
        """
        # check mode
        if not isinstance(mode, str):
            raise TypeError(
                f"survival output mode must be a string, got a {type(mode)} instead"
            )
        if mode not in self.modes:
            modes_str = '"' + '", "'.join(self.modes) + '"'
            raise ValueError(
                f'unknown survival output mode "{mode}", must be one of {modes_str}'
            )

        if not hasattr(self, mode):
            raise NotImplementedError(
                f"Survival model {type(self).__name__} does not implement mode {mode}"
            )

        params = self.preprocess_params(raw_params)
        if mode == "params":
            return params

        if mode in {"expected_time", "median_time", "risk"}:
            assert times is None
            ret = getattr(self, mode)(params)
            expected_shape = raw_params.shape[:-1]
        else:
            assert times is not None
            assert (
                len(times.shape) <= 2
            ), f"times must be a scalar, a vector or a (n_samples, m) matrix, has shape {times.shape} instead"

            if times.ndim == 2:
                # per-sample times: row i holds the times of sample i only
                if raw_params.ndim != 2 or times.shape[0] != raw_params.shape[0]:
                    raise ValueError(
                        f"per-sample times need one row per sample: got times {tuple(times.shape)} "
                        f"for raw params {tuple(raw_params.shape)}"
                    )
                ret = self.evaluate_at_per_sample_times(mode, params, times)
                expected_shape = times.shape
            else:
                # if times is scalar, transform to vector
                if times.shape == ():
                    times_ = times.reshape(1)
                else:
                    times_ = times
                assert len(times_.shape) == 1

                ret = getattr(self, mode)(params, times_)

                # if times is scalar remove its dimension
                if times.shape == ():  # scalar time
                    ret = _map_outputs(lambda r: r[:, 0], ret)

                expected_shape = raw_params.shape[:-1] + times.shape

        def shape_of(name):
            # multi-cause methods return a last axis indexing the causes; keeping
            # it last makes the scalar-time squeeze above valid for them too
            if self.n_causes > 1 and name in CAUSE_MODES:
                return tuple(expected_shape) + (self.n_causes,)
            return expected_shape

        if mode == "survival_and_density":
            # a triple: each element is checked and clamped like its own mode
            return tuple(
                self._check_and_clamp(name, r, shape_of(name), times)
                for name, r in zip(JOINT_OUTPUTS, ret)
            )
        return self._check_and_clamp(mode, ret, shape_of(mode), times)

    def _check_and_clamp(self, mode, ret, expected_shape, times):
        r"""Check the shape and range of one prediction and clamp it to its domain.

        Parameters
        ----------
        mode : str
            Mode whose domain applies (an element name for joint modes).
        ret : torch.Tensor
            Raw prediction.
        expected_shape : torch.Size or tuple
            Shape required by the contract.
        times : torch.Tensor or None
            Evaluation times, for diagnostics.

        Returns
        -------
        torch.Tensor
            ``ret`` clamped to [0, 1] for probabilities, to nonpositive values
            for their logarithms, and to nonnegative values otherwise, except
            risk, log_density and log_hazard.

        Raises
        ------
        ValueError
            If the shape differs from expected_shape.
        RuntimeError
            If range checks are enabled and a severe range violation occurs.
        """
        if ret.shape != expected_shape:
            raise ValueError(
                f'Expected {expected_shape} for {mode} with {"no" if times is None else times.shape} times in {self.name}, got: {ret.shape}'
            )

        if ret.numel() == 0:
            # skip value checks when ret is an empty tensor
            return ret

        if self.enable_checks:
            # check for negative values
            ret_min = ret.min().item()
            if mode != "risk" and mode not in LOG_MODES and ret_min < 0:
                msg = f"Found {(ret < 0).sum().item()} negative values in {mode} survival output of {self.__class__.__name__} with minimum value {ret_min}"
                if ret_min > -1e6:
                    warn(msg)
                else:
                    raise RuntimeError(msg)

            # check for values above 1
            ret_max = ret.max().item()
            if mode in {"failure", "survival"} and ret_max > 1:
                msg = f"Found {(ret > 1).sum().item()} values greater than 1.0 in {mode} survival output  of {self.__class__.__name__} with maximum value {ret_max} (exceeding 1.0 by {ret_max - 1.0})"
                if ret_max - 1.0 < 1e6:
                    warn(msg)
                else:
                    raise RuntimeError(msg)

        # clamping results to correct mistakes due to numerical instability
        if mode in {"failure", "survival"}:
            ret = ret.clamp(min=0.0, max=1.0)
        elif mode in {"log_failure", "log_survival"}:
            # logarithms of probabilities
            ret = ret.clamp(max=0.0)
        elif mode not in LOG_MODES and mode != "risk":
            ret = ret.clamp(min=0.0)

        return ret

    def evaluate_at_per_sample_times(self, mode, params, times):
        r"""Evaluate a mode with per-sample times: each sample only at its own times.

        Parameters
        ----------
        mode : str
            Time-dependent mode.
        params : dict of str to torch.Tensor
            Transformed groups of shape (n_samples, group_width).
        times : torch.Tensor, shape (n_samples, m)
            Row i holds the times of sample i.

        Returns
        -------
        torch.Tensor, shape (n_samples, m) or (n_samples, m, n_causes)
            Prediction of sample i at ``times[i]``, before output clamping;
            a triple of such tensors for ``survival_and_density``.

        Notes
        -----
        Modes accepting per-sample times (see the :class:`BaseSurvivalModule`
        notes) receive the matrix directly: O(n m).
        Otherwise the shared vector of all n m times is evaluated, giving an
        (n, n m) matrix, and each sample's own block is read off its
        diagonal: O(n^2 m), the cost of the shared-time layout.
        """
        method = getattr(self, mode)
        if mode in self._per_sample[self.n_causes == 1]:
            return method(params, times)
        n, m = times.shape

        def own_block(full):
            full = full.reshape(n, n, m, *full.shape[2:])   # (n, n, m[, K])
            # diagonal over the two sample axes puts it last: (m[, K], n) -> (n, m[, K])
            return torch.diagonal(full, dim1=0, dim2=1).movedim(-1, 0)

        # shared vector of all n*m times: (n, n*m[, K]), or a triple of them
        return _map_outputs(own_block, method(params, times.reshape(-1)))

    # Default time quantities: derived from the direct ones through the
    # shared DERIVATIONS table (see the BaseSurvivalModule notes). Overriding
    # one of them declares it direct.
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
            Values before forward applies output clamping.

        Notes
        -----
        Derived from the direct quantities unless overridden, e.g.
        ``-expm1(log_survival)`` or ``1 - survival`` with a single cause; see
        :meth:`explain_derivations`.
        """
        return self._derived("failure", params, times)

    def survival_and_density(self, params, times):
        r"""Return survival S(t), density f(t) and hazard h(t) in one call.

        Parameters
        ----------
        params : dict of str to torch.Tensor
            Transformed groups from preprocess_params, normally with shape
            (n_samples, group_width); see BaseSurvivalModule.
        times : torch.Tensor, shape (n_times,) or (n_samples, m)
            Shared or per-sample nonnegative evaluation times.

        Returns
        -------
        tuple of torch.Tensor
            Survival, density and hazard, each shaped like the corresponding mode.

        Notes
        -----
        The default evaluates the three quantities together, so direct and
        derived intermediate results, e.g. a log survival, are computed once.
        Override it when the three share other intermediate results, e.g.
        the same component evaluations. Per-sample times reach the override
        only if the class lists ``survival_and_density`` in ``per_sample_modes``.
        """
        cache = {}
        return tuple(self._strip_cause_axis(name, self._derive(name, params, times, cache))
                     for name in JOINT_OUTPUTS)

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
            Values before forward applies output clamping.

        Notes
        -----
        Derived from the direct quantities unless overridden, e.g.
        ``1 - sum(failure)`` or ``exp(log_survival)``; see
        :meth:`explain_derivations`.
        """
        return self._derived("survival", params, times)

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
            Values before forward applies output clamping.

        Notes
        -----
        Derived from the direct quantities unless overridden, e.g.
        ``density / clamp(survival, epsilon, 1)`` or
        ``exp(log_density - log_survival)``; see :meth:`explain_derivations`.
        """
        return self._derived("hazard", params, times)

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
            Values before forward applies output clamping.

        Raises
        ------
        NotImplementedError
            If the module implements no density, hazard or log of either.

        Notes
        -----
        Derived from the direct quantities unless overridden, e.g.
        ``hazard * survival``; see :meth:`explain_derivations`.
        """
        return self._derived("density", params, times)

    def log_failure(self, params, times):
        r"""Return the natural logarithm of the cumulative failure probabilities F(t).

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
            Values before forward applies output clamping.

        Notes
        -----
        Derived from the direct quantities unless overridden, e.g.
        ``log1mexp(log_survival)`` or ``safe_log(failure)``, floored at
        log(1e-12); see :meth:`explain_derivations`.
        """
        return self._derived("log_failure", params, times)

    def log_survival(self, params, times):
        r"""Return the natural logarithm of the survival probabilities S(t).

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
            Values before forward applies output clamping.

        Notes
        -----
        Derived from the direct quantities unless overridden, e.g.
        ``log1mexp(logsumexp(log_failure))`` or ``safe_log1m(sum(failure))``,
        floored at log(1e-12); see :meth:`explain_derivations`.
        """
        return self._derived("log_survival", params, times)

    def log_density(self, params, times):
        r"""Return the natural logarithm of the event-time probability density f(t).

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
            Values before forward applies output clamping.

        Notes
        -----
        Derived from the direct quantities unless overridden, e.g.
        ``log_hazard + log_survival`` or ``safe_log(density)``; see
        :meth:`explain_derivations`.
        """
        return self._derived("log_density", params, times)

    def log_hazard(self, params, times):
        r"""Return the natural logarithm of the instantaneous hazard h(t).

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
            Values before forward applies output clamping.

        Notes
        -----
        Derived from the direct quantities unless overridden, e.g.
        ``log_density - log_survival`` or ``safe_log(hazard)``; see
        :meth:`explain_derivations`.
        """
        return self._derived("log_hazard", params, times)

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
            One summary value per sample.

        Raises
        ------
        NotImplementedError
            If the subclass does not implement this quantity.

        Notes
        -----
        The base implementation raises NotImplementedError.
        """
        raise NotImplementedError(
            f"expected_time method not implemented in {type(self).__name__}"
        )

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
            One summary value per sample.

        Raises
        ------
        NotImplementedError
            If the subclass does not implement this quantity.

        Notes
        -----
        The base implementation raises NotImplementedError.
        """
        raise NotImplementedError(
            f"median_time method not implemented in {type(self).__name__}"
        )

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
            One summary value per sample.

        Raises
        ------
        NotImplementedError
            If the subclass does not implement this quantity.

        Notes
        -----
        The base implementation raises NotImplementedError; risk is not a probability.
        """
        raise NotImplementedError(
            f"risk method not implemented in {type(self).__name__}"
        )

