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



# Derivation of the quantities a module does not implement directly.
#
# Per-cause quantities carry a trailing cause axis inside the rules, of length
# one for single-risk modules; survival and log_survival are all-cause and have
# none. Each rule computes a target from its inputs, and the rules of a target
# are listed from the most to the least numerically stable.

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
