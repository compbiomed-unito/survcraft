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


_LN2 = math.log(2.0)


def log1mexp(x):
    r"""Compute log(1 - exp(x)) for x <= 0 without cancellation.

    Parameters
    ----------
    x : torch.Tensor
        Nonpositive values, e.g. a log survival.

    Returns
    -------
    torch.Tensor
        ``log(1 - exp(x))``, -inf at x = 0.

    Notes
    -----
    Uses ``log(-expm1(x))`` near zero and ``log1p(-exp(x))`` below
    ``-log 2`` (Maechler, 2012). Each branch receives inputs valid for it, so
    the unselected branch cannot produce NaN gradients; x = 0 gives -inf
    with zero gradient instead of an infinite one.
    """
    near_zero = x > -_LN2
    zero = x == 0
    x_near = torch.where(near_zero & ~zero, x, -_LN2)
    x_far = torch.where(near_zero, -_LN2, x)
    out = torch.where(near_zero, torch.log(-torch.expm1(x_near)), torch.log1p(-torch.exp(x_far)))
    return out.masked_fill(zero, float("-inf"))


def safe_log(x, epsilon=1e-12):
    r"""Take a logarithm after clamping to a numerical floor.

    Parameters
    ----------
    x : torch.Tensor
        Values to transform.
    epsilon : float or torch.Tensor, default=1e-12
        Lower bound, moved to x.device if needed; should be positive.

    Returns
    -------
    torch.Tensor
        ``log(clamp(x, min=epsilon))`` with the same shape as x.

    Notes
    -----
    The logarithm used by the default log modes. Values below the
    floor, zero included, give ``log(epsilon)`` (a large finite penalty) with
    zero gradient; the floor also keeps 1/x finite, so subnormal values
    cannot produce infinite gradients. NaN stays NaN and positive infinity
    stays infinite, so invalid predictions yield a non-finite loss that the
    divergence policy reports.
    """
    if isinstance(epsilon, torch.Tensor):
        # a registered buffer may live on another device than the predictions
        epsilon = epsilon.to(x.device)
    return torch.log(torch.clamp(x, min=epsilon))


def safe_log1m(x, epsilon=1e-12):
    r"""Take log(1 - x) with log1p, floored like :func:`safe_log`.

    Parameters
    ----------
    x : torch.Tensor
        Values to transform, e.g. a failure probability.
    epsilon : float, default=1e-12
        Lower bound of 1 - x; should be positive.

    Returns
    -------
    torch.Tensor
        ``log1p(-x)``, at least ``log(epsilon)``.

    Notes
    -----
    Accurate for small x, where ``log(1 - x)`` loses its relative precision.
    Values with 1 - x below the floor, x >= 1 included, give
    ``log(epsilon)`` with zero gradient; the branch x >= 1 is masked before
    log1p, so it cannot produce NaN gradients. NaN stays NaN.
    """
    at_least_one = x >= 1.0
    out = torch.log1p(-x.masked_fill(at_least_one, 0.0)).masked_fill(at_least_one, -math.inf)
    return out.clamp(min=math.log(epsilon))


# Derivation of the quantities a module does not implement directly.
#
# Per-cause quantities carry a trailing cause axis inside the rules, of length
# one for single-risk modules; survival and log_survival are all-cause and have
# none. Each rule computes a target from its inputs, and the rules of a target
# are listed from the most to the least numerically stable.

# all time quantities, in a fixed order
QUANTITIES = ("failure", "survival", "density", "hazard",
              "log_failure", "log_survival", "log_density", "log_hazard")


class Rule(NamedTuple):
    r"""One way of computing a quantity from others.

    Attributes
    ----------
    inputs : tuple of str
        Quantities passed to fn, in order.
    fn : callable
        Pointwise function of the inputs; receives the module first if
        takes_module is true.
    doc : str
        Formula shown by :meth:`BaseSurvivalModule.explain_derivations`.
    single_cause : bool, default=False
        Valid only for single-risk modules, e.g. F = 1 - S.
    takes_module : bool, default=False
        Whether fn needs the module, e.g. its epsilon.
    """
    inputs: tuple
    fn: Callable
    doc: str
    single_cause: bool = False
    takes_module: bool = False


def _log_survival_from_both(survival, failure):
    r"""Log S from whichever of S and F is smaller, hence accurate in relative terms."""
    use_survival = survival < 0.5
    return torch.where(use_survival,
                       safe_log(survival.masked_fill(~use_survival, 1.0)),
                       safe_log1m(failure.sum(-1).masked_fill(use_survival, 0.0)))


def _hazard_from_plain(module, density, survival):
    r"""Hazard as density over survival, with the survival floored at the module epsilon."""
    return density / torch.clamp(survival, module.epsilon, 1.0).unsqueeze(-1)


DERIVATIONS = {
    "failure": (
        Rule(("log_failure",), torch.exp, "exp(log_failure)"),
        Rule(("log_survival",), lambda ls: -torch.expm1(ls).unsqueeze(-1), "-expm1(log_survival)", single_cause=True),
        Rule(("survival",), lambda s: (1.0 - s).unsqueeze(-1), "1 - survival", single_cause=True),
    ),
    "log_failure": (
        Rule(("log_survival",), lambda ls: log1mexp(ls).unsqueeze(-1), "log1mexp(log_survival)", single_cause=True),
        Rule(("failure",), safe_log, "safe_log(failure)"),
        Rule(("survival",), lambda s: safe_log1m(s).unsqueeze(-1), "safe_log1m(survival)", single_cause=True),
    ),
    "survival": (
        Rule(("log_survival",), torch.exp, "exp(log_survival)"),
        Rule(("log_failure",), lambda lf: -torch.expm1(torch.logsumexp(lf, -1)), "-expm1(logsumexp(log_failure))"),
        Rule(("failure",), lambda f: 1.0 - f.sum(-1), "1 - sum(failure)"),
    ),
    "log_survival": (
        Rule(("survival", "failure"), _log_survival_from_both,
             "safe_log(survival) where survival < 1/2, else safe_log1m(sum(failure))"),
        Rule(("log_failure",), lambda lf: log1mexp(torch.logsumexp(lf, -1)), "log1mexp(logsumexp(log_failure))"),
        Rule(("survival",), safe_log, "safe_log(survival)"),
        Rule(("failure",), lambda f: safe_log1m(f.sum(-1)), "safe_log1m(sum(failure))"),
    ),
    "density": (
        Rule(("log_density",), torch.exp, "exp(log_density)"),
        Rule(("hazard", "survival"), lambda h, s: h * s.unsqueeze(-1), "hazard * survival"),
        Rule(("log_hazard", "log_survival"), lambda lh, ls: torch.exp(lh + ls.unsqueeze(-1)),
             "exp(log_hazard + log_survival)"),
    ),
    "log_density": (
        Rule(("log_hazard", "log_survival"), lambda lh, ls: lh + ls.unsqueeze(-1), "log_hazard + log_survival"),
        Rule(("density",), safe_log, "safe_log(density)"),
    ),
    "hazard": (
        Rule(("log_hazard",), torch.exp, "exp(log_hazard)"),
        Rule(("log_density", "log_survival"), lambda lf, ls: torch.exp(lf - ls.unsqueeze(-1)),
             "exp(log_density - log_survival)"),
        Rule(("density", "survival"), _hazard_from_plain, "density / clamp(survival, epsilon, 1)", takes_module=True),
    ),
    "log_hazard": (
        Rule(("log_density", "log_survival"), lambda lf, ls: lf - ls.unsqueeze(-1), "log_density - log_survival"),
        Rule(("hazard",), safe_log, "safe_log(hazard)"),
    ),
}


def derivation(target, inputs):
    r"""Declare a method as the way a module derives one quantity from others.

    Parameters
    ----------
    target : str
        Quantity computed by the method, one of ``QUANTITIES``.
    inputs : sequence of str
        Quantities the method receives, in order, after self.

    Returns
    -------
    callable
        Decorator registering the method; the method itself is unchanged.

    Raises
    ------
    ValueError
        If target or inputs are not quantities, or target is among inputs.

    Notes
    -----
    The method must compute the target only from its arguments, without
    calling quantity methods of the module, so the dependency is known.
    Per-cause arguments carry a trailing cause axis (of length one for
    single-risk modules), survival and log_survival have none, and the
    result must follow the same layout. The rule replaces every rule of
    the shared table for the target, for the class and its subclasses.

    Examples
    --------
    >>> class MyWeibull(WeibullSurvivalModule):
    ...     @derivation("log_failure", inputs=("failure",))
    ...     def _log_failure(self, failure):
    ...         return torch.log(failure)
    """
    inputs = tuple(inputs)
    if target not in QUANTITIES or not set(inputs) <= set(QUANTITIES) or target in inputs:
        raise ValueError(f"cannot derive {target!r} from {inputs}: both must be among {QUANTITIES}, "
                         "and the target cannot be one of its inputs")

    def decorate(method):
        method._survcraft_derivation = (target, inputs)
        return method
    return decorate


def _routed_rule(target, inputs):
    r"""Return the shared rule computing target from exactly the given inputs."""
    for rule in DERIVATIONS.get(target, ()):
        if set(rule.inputs) == set(inputs):
            return rule
    options = [rule.inputs for rule in DERIVATIONS.get(target, ())]
    raise ValueError(f"no rule computes {target!r} from {tuple(inputs)}; available inputs: {options}")


def _pinned_rules(cls, direct):
    r"""Collect the rules fixed by ``routes`` and ``@derivation`` along the class hierarchy."""
    pinned = {}
    for klass in reversed(cls.__mro__):
        own = {target: _routed_rule(target, inputs) for target, inputs in vars(klass).get("routes", {}).items()}
        for method in vars(klass).values():
            spec = getattr(method, "_survcraft_derivation", None)
            if spec is None:
                continue
            target, inputs = spec
            if target in own:
                raise ValueError(f"{klass.__name__} declares both a route and a derivation for {target!r}")
            own[target] = Rule(inputs, method, f"{method.__name__}({', '.join(inputs)})", takes_module=True)
        pinned.update(own)
    implemented = set(pinned) & direct
    if implemented:
        raise ValueError(f"{cls.__name__} implements {sorted(implemented)} directly, so they cannot be routed or derived")
    return pinned


def _resolve(direct, pinned, single_cause):
    r"""Choose the rule of every reachable quantity that is not direct.

    Each derived quantity costs one plus the cost of its inputs, direct ones
    costing nothing: the cheapest rule wins, the table order breaking ties.
    A pinned target uses its pinned rule only. Every chosen rule costs more
    than its inputs, so the plan is acyclic.
    """
    best, plan = {q: (0, 0) for q in direct}, {}
    changed = True
    while changed:
        changed = False
        for target, rules in DERIVATIONS.items():
            if target in direct:
                continue
            for index, rule in enumerate((pinned[target],) if target in pinned else rules):
                if (rule.single_cause and not single_cause) or not all(i in best for i in rule.inputs):
                    continue
                candidate = (1 + sum(best[i][0] for i in rule.inputs), index)
                if candidate < best.get(target, (math.inf, 0)):
                    best[target], plan[target] = candidate, rule
                    changed = True
    return plan


def _per_sample_modes(direct, plan, declared, joint_override):
    r"""Modes accepting per-sample times: declared direct ones and those derived only from them."""
    def leaves(q):
        return {q} if q in direct else set().union(*(leaves(i) for i in plan[q].inputs))

    modes = {q for q in direct | plan.keys() if leaves(q) <= declared}
    if ("survival_and_density" in declared) if joint_override else set(JOINT_OUTPUTS) <= modes:
        modes.add("survival_and_density")
    return frozenset(modes)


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


"""### New survival models"""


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

class WeibullSurvivalModule(BaseSurvivalModule):
    r"""Model a Weibull distribution with positive time scale and shape.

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
    Parameter order is ``scale`` :math:`\lambda`, then ``shape`` :math:`k`.
    For t > 0, the implementation uses

    .. math::

        H(t)=\exp\left(\min\left[k(\log t-\log\lambda),\log 20\right]\right),
        \quad S(t)=e^{-H(t)},

        f(t)=(k/\lambda)(t/\lambda)^{k-1}S(t),\quad
        h(t)=(k/\lambda)(t/\lambda)^{k-1},

        E[T]=\lambda\Gamma(1+1/k),\quad
        \operatorname{median}(T)=\lambda(\log 2)^{1/k}.

    This is equivalent to capping :math:`(t/\lambda)^k` at 20, but applies
    the cap in log space to avoid overflowing powers and NaN gradients.
    Survival is exactly one at t=0, with zero parameter gradients. Scales
    below the dtype's smallest positive normal value are floored to that
    value before taking logs, including softplus outputs that underflow to zero.

    At t=0, hazard uses its analytic limit: infinity for k < 1, 1/lambda
    for k = 1, and zero for k > 1. The singular limit is treated as a
    constant for differentiation.

    Density is forced to zero at t=0, even when the mathematical limit is
    nonzero or infinite. Survival clipping imposes a positive tail floor;
    the density above is then not the derivative of the clipped CDF.
    Failure is exp(log_failure), where :meth:`log_failure` is exact and
    finite for every t > 0, even where S rounds to one; risk is
    unimplemented.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """

    name = "Weibull"
    # closed-form formulas, elementwise in (parameter, time)
    per_sample_modes = TIME_MODES

    def __init__(self, pp_func=PositiveParameter, *args, **kwargs):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        WeibullSurvivalModule : Constructor parameters, inherited options, and formulas.
        """
        super().__init__(
            [
                pp_func("scale"),
                pp_func("shape"),
            ],
            *args,
            **kwargs,
        )
        self.register_buffer("ln2", torch.tensor(math.log(2.0), dtype=torch.float64))
        self.register_buffer("zero", torch.tensor(0.0))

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
        WeibullSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return self._survival(params, times)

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
        WeibullSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        # Do not evaluate the singular hazard at times whose density is
        # defined to be zero: masking the product afterwards is too late.
        positive_times = times > 0.0
        safe_times = times.masked_fill(~positive_times, 1.0)
        density = self._hazard(params, safe_times) * self._survival(params, safe_times)
        return density.masked_fill(~positive_times, 0.0)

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
        WeibullSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return self._hazard(params, times)

    # Formulas shared by survival, hazard and density: density calls them
    # instead of the quantity methods, which the module tracks as direct.
    def _survival(self, params, times):
        l, k = params["scale"], params["shape"]
        l = l.clamp_min(torch.finfo(l.dtype).tiny)
        zero_times = times == 0
        safe_times = torch.where(zero_times, torch.ones_like(times), times)
        # Clamp before exponentiation: clamping an overflowing power afterwards
        # leaves inf * 0 in its backward pass, even with finite predictions.
        log_power = k * (torch.log(safe_times) - torch.log(l))
        
        # Keep the inner exponential finite, with margin for rounding.
        max_log_power = math.log(torch.finfo(log_power.dtype).max) - 1.0
        power = torch.exp(log_power.clamp(max=max_log_power))
        #power = torch.exp(log_power.clamp(max=math.log(20.0)))
        return torch.where(zero_times, torch.ones_like(power), torch.exp(-power))

    def _hazard(self, params, times):
        l, k = params["scale"], params["shape"]
        zero_times = times == 0
        safe_times = times.masked_fill(zero_times, 1.0)
        hazard = (k / l) * torch.pow(safe_times / l, k - 1)
        # Use the analytic t=0 limits without differentiating 0**(k-1).
        # The singular/infinite limit has zero parameter gradients; at
        # k=1 the scale derivative of 1/l is retained.
        unit_shape_scale = l.masked_fill(k != 1, 1.0)
        zero_limit = torch.where(k == 1, 1.0 / unit_shape_scale, torch.zeros_like(l))
        zero_limit = zero_limit.masked_fill(k < 1, float("inf"))
        return torch.where(zero_times, zero_limit, hazard)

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
        WeibullSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        l, k = params["scale"].squeeze(-1), params["shape"].squeeze(-1)
        return l * torch.exp(torch.lgamma(1 + 1 / k))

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
        WeibullSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        l, k = params["scale"].squeeze(-1), params["shape"].squeeze(-1)
        return l * torch.pow(self.ln2, 1 / k)

    def _log_scaled_times(self, params, times):
        r"""Return log(t / scale), with safe values at t = 0, and the zero-time mask."""
        l = params["scale"].clamp_min(torch.finfo(params["scale"].dtype).tiny)
        zero_times = times == 0
        safe_times = torch.where(zero_times, torch.ones_like(times), times)
        return torch.log(safe_times) - torch.log(l), zero_times

    def log_survival(self, params, times):
        r"""Return the exact log survival -(t / scale)^shape.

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
        k = params["shape"]
        log_scaled, zero_times = self._log_scaled_times(params, times)
        log_power = k * log_scaled
        # same overflow guard as survival
        max_log_power = math.log(torch.finfo(log_power.dtype).max) - 1.0
        log_survival = -torch.exp(log_power.clamp(max=max_log_power))
        return log_survival.masked_fill(zero_times, 0.0)

    def log_failure(self, params, times):
        r"""Return the exact log failure log(1 - exp(-(t / scale)^shape)).

        With :math:`a = k \log(t / \lambda)`, it is
        :math:`\operatorname{log1mexp}(-e^{a})` while :math:`e^{a}` is at
        least the dtype's machine epsilon, and :math:`a - e^{a} / 2` below,
        with absolute error under :math:`e^{2a} / 24`. The second branch
        stays finite where the power, and log1mexp(log_survival) with it,
        underflows to zero, so log_failure is finite for every t > 0. At
        t = 0 it is -inf with zero gradient.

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
        k = params["shape"]
        log_scaled, zero_times = self._log_scaled_times(params, times)
        # same overflow guard as survival
        max_log_power = math.log(torch.finfo(log_scaled.dtype).max) - 1.0
        log_power = (k * log_scaled).clamp(max=max_log_power)
        threshold = math.log(torch.finfo(log_power.dtype).eps)
        small = log_power < threshold
        # Each branch receives inputs valid for it, as in log1mexp, so the
        # unselected one cannot produce -inf or NaN gradients.
        log_small = log_power.clamp(max=threshold)
        log_large = log_power.clamp(min=threshold)
        log_failure = torch.where(small, log_small - 0.5 * torch.exp(log_small), log1mexp(-torch.exp(log_large)))
        return log_failure.masked_fill(zero_times, float("-inf"))

    def log_hazard(self, params, times):
        r"""Return the exact log hazard log(shape / scale) + (shape - 1) log(t / scale).

        At t = 0 it is the exact limit: +inf for shape < 1, -log(scale) for
        shape = 1 and -inf for shape > 1.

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
        l, k = params["scale"], params["shape"]
        log_scaled, zero_times = self._log_scaled_times(params, times)
        log_hazard = torch.log(k) - torch.log(l) + (k - 1) * log_scaled
        zero_limit = torch.where(k == 1, -torch.log(l), torch.full_like(l, float("-inf")))
        zero_limit = zero_limit.masked_fill(k < 1, float("inf"))
        return torch.where(zero_times, zero_limit, log_hazard)

class LogNormalSurvivalModule(BaseSurvivalModule):
    r"""Model a log-normal distribution with a free log mean.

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
    Parameter order is ``log_mean`` :math:`\mu`, then positive
    ``log_stddev`` :math:`\sigma`. With :math:`u=t+\epsilon` and
    :math:`z=(\log u-\mu)/(\sigma\sqrt{2})`,

    .. math::

        S(t)=\tfrac12\operatorname{erfc}(z),\quad
        F(t)=\tfrac12(1+\operatorname{erf}(z)),

        f(t)=\frac{\exp[-(\log u-\mu)^2/(2\sigma^2)]}
                     {u\sigma\sqrt{2\pi}}\quad(t>0),

        E[T]=e^{\mu+\sigma^2/2},\quad \operatorname{median}(T)=e^\mu.

    Density is zero at t=0. The epsilon shift also applies to the CDF,
    so F(0) can be positive. Hazard uses the base numerical floor;
    risk is unimplemented.

    Uses the shapes, modes, and device contract in :class:`BaseSurvivalModule`.
    Inherited epsilon and enable_checks options are forwarded to that class.
    """
    name = "LogNormal"
    # closed-form formulas, elementwise in (parameter, time)
    per_sample_modes = TIME_MODES

    def __init__(self, pp_func=PositiveParameter, *args, **kwargs):
        r"""Initialize parameter groups and registered distribution state.

        See Also
        --------
        LogNormalSurvivalModule : Constructor parameters, inherited options, and formulas.
        """
        super().__init__(
            [
                FreeParameter("log_mean"),
                pp_func("log_stddev"),
            ],
            *args,
            **kwargs,
        )

        self.register_buffer("sqrt2", torch.tensor(math.sqrt(2.0), dtype=torch.float64))
        self.register_buffer("sqrt2pi", torch.tensor(math.sqrt(2.0 * math.pi), dtype=torch.float64))
        self.register_buffer("zero", torch.tensor(0.0))

    def _normal(self, params, times):
        r"""Compute the epsilon-shifted standardized log time.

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
            ``(log(times + epsilon) - log_mean) / (log_stddev * sqrt(2))``.
        """
        mu, sigma = params["log_mean"], params["log_stddev"]
        return (torch.log(times + self.epsilon) - mu) / (sigma * self.sqrt2)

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
        LogNormalSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return 0.5 * torch.erfc(self._normal(params, times))

    def failure(self, params, times):
        # Log-normal CDF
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
        LogNormalSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        return 0.5 * (1.0 + torch.erf(self._normal(params, times)))

    def density(self, params, times):
        # Log-normal PDF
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
        LogNormalSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        mu, sigma = params["log_mean"], params["log_stddev"]
        etimes = times + self.epsilon

        d = torch.exp(
            -0.5 * torch.square(torch.log(etimes) - mu) / torch.square(sigma)
        ) / (etimes * sigma * self.sqrt2pi)
        # for time zero the density is nan, by solving the limit it should be zero
        return torch.where(times > 0.0, d, self.zero)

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
        LogNormalSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        mu, sigma = params["log_mean"].squeeze(-1), params["log_stddev"].squeeze(-1)
        return torch.exp(mu + torch.square(sigma) / 2.0)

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
        LogNormalSurvivalModule : Parameterization and implemented formulas.
        BaseSurvivalModule : Shared tensor and device contract.
        """
        mu = params["log_mean"].squeeze(-1)
        return torch.exp(mu)

    def _standardized(self, params, times):
        r"""Return the standardized log time w = (log(t + epsilon) - log_mean) / log_stddev."""
        mu, sigma = params["log_mean"], params["log_stddev"]
        return (torch.log(times + self.epsilon) - mu) / sigma

    def log_survival(self, params, times):
        r"""Return the exact log survival log Phi(-w).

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
        return torch.special.log_ndtr(-self._standardized(params, times))

    def log_failure(self, params, times):
        r"""Return the exact log failure log Phi(w).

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
        return torch.special.log_ndtr(self._standardized(params, times))

    def log_density(self, params, times):
        r"""Return the exact log density of the epsilon-shifted log-normal.

        Finite at t = 0, where density reports zero by convention.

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
        sigma = params["log_stddev"]
        w = self._standardized(params, times)
        return -0.5 * torch.square(w) - torch.log(times + self.epsilon) - torch.log(sigma * self.sqrt2pi)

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


import random  # FIXME use maybe torch and a generator for random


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


import numpy  # FIXME can we just use torch?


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


_BASE_SURVIVAL_MODULES = {
    m.__name__: m
    for m in [
        ExponentialSurvivalModule,
        WeibullSurvivalModule,
        LogNormalSurvivalModule,
        LevySurvivalModule,
        InverseGaussianSurvivalModule,
        StepExpSurvivalModule,
    ]
}
_COMPOSITE_SURVIVAL_MODULES = {
    m.__name__: m
    for m in [
        ProportionalHazardSurvivalModule,
        AcceleratedFailureTimeSurvivalModule,
        MixtureSurvivalModule,
        CompetingRisksSurvivalModule,
    ]
}
