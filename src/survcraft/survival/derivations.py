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
