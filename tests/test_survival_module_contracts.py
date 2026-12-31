import itertools
import math
import warnings

import pytest
import torch

from survcraft import survival as sm
from survcraft.numerics import log1mexp, safe_log
from survcraft.survival.derivations import DERIVATIONS, _resolve
from survcraft.survival.modes import CAUSE_MODES, JOINT_OUTPUTS, QUANTITIES
from survcraft.survival.modes import TIME_MODES as MODULE_TIME_MODES
from survcraft.util import get_subclasses_in_module


TIME_MODES = (
    "failure", "survival", "density", "hazard",
    "log_failure", "log_survival", "log_density", "log_hazard",
)
FIXED_MODES = ("expected_time", "median_time", "risk")
SCALAR_TIME = torch.tensor(0.5, dtype=torch.float32)
VECTOR_TIMES = torch.tensor([0.25, 0.5, 1.0], dtype=torch.float32)
STEP_EXP_BREAKS = torch.tensor([0.0, 0.5, 1.0, 2.0], dtype=torch.float32)


MODULE_DEFAULTS = {
    sm.StepExpSurvivalModule: {
        "breaks": STEP_EXP_BREAKS,
    },
    sm.ProportionalHazardSurvivalModule: {
        "baseline": sm.ExponentialSurvivalModule(),
    },
    sm.AcceleratedFailureTimeSurvivalModule: {
        "baseline": sm.ExponentialSurvivalModule(),
    },
    sm.MixtureSurvivalModule: {
        "baselines": [sm.ExponentialSurvivalModule(), sm.WeibullSurvivalModule()],
    },
    sm.CompetingRisksSurvivalModule: {
        "cause_modules": [sm.ExponentialSurvivalModule(), sm.WeibullSurvivalModule()],
        "time_grid": STEP_EXP_BREAKS,
    },
}


MANUAL_MODULE_CLASSES = sorted(
    [
        sm.ExponentialSurvivalModule,
        sm.WeibullSurvivalModule,
        sm.LogNormalSurvivalModule,
        sm.LevySurvivalModule,
        sm.InverseGaussianSurvivalModule,
        sm.StepExpSurvivalModule,
        sm.ProportionalHazardSurvivalModule,
        sm.AcceleratedFailureTimeSurvivalModule,
        sm.MixtureSurvivalModule,
        sm.CompetingRisksSurvivalModule,
        sm.FractalNoiseSurvivalModule,
    ],
    key=lambda module_cls: module_cls.name,
)


DISCOVERED_MODULE_CLASSES = sorted(
    get_subclasses_in_module(sm, sm.BaseSurvivalModule),
    key=lambda module_cls: module_cls.name,
)


def module_id(module_cls):
    return module_cls.name


def build_module(module_cls):
    return module_cls(**MODULE_DEFAULTS.get(module_cls, {}))


def cause_axis(module, mode):
    # failure, density and hazard carry a trailing cause axis, unit for single-risk modules
    return (module.n_causes,) if mode in CAUSE_MODES else ()


def assert_time_mode_contract(module, mode):
    raw_params = torch.zeros((3, module.get_param_number()), dtype=torch.float32)

    scalar = module(mode, raw_params, SCALAR_TIME)
    vector = module(mode, raw_params, VECTOR_TIMES)

    assert scalar.shape == (3,) + cause_axis(module, mode)
    assert vector.shape == (3, len(VECTOR_TIMES)) + cause_axis(module, mode)
    assert torch.isfinite(scalar).all()
    assert torch.isfinite(vector).all()


def assert_fixed_mode_contract(module, mode):
    raw_params = torch.zeros((4, module.get_param_number()), dtype=torch.float32)

    try:
        out = module(mode, raw_params)
    except NotImplementedError:
        return

    assert out.shape == (4,)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("module_cls", MANUAL_MODULE_CLASSES, ids=module_id)
@pytest.mark.parametrize("mode", TIME_MODES)
def test_time_modes_support_scalar_and_vector_times(module_cls, mode):
    assert_time_mode_contract(build_module(module_cls), mode)


@pytest.mark.parametrize("module_cls", MANUAL_MODULE_CLASSES, ids=module_id)
@pytest.mark.parametrize("mode", FIXED_MODES)
def test_fixed_modes_return_batch_vectors_or_raise_not_implemented(module_cls, mode):
    assert_fixed_mode_contract(build_module(module_cls), mode)


def test_automatic_discovery_matches_manual_module_list():
    assert [module_cls.name for module_cls in DISCOVERED_MODULE_CLASSES] == [
        module_cls.name for module_cls in MANUAL_MODULE_CLASSES
    ]


@pytest.mark.parametrize("module_cls", DISCOVERED_MODULE_CLASSES, ids=module_id)
@pytest.mark.parametrize("mode", TIME_MODES)
def test_discovered_modules_support_time_mode_contracts(module_cls, mode):
    assert_time_mode_contract(build_module(module_cls), mode)


@pytest.mark.parametrize("module_cls", DISCOVERED_MODULE_CLASSES, ids=module_id)
@pytest.mark.parametrize("mode", FIXED_MODES)
def test_discovered_modules_handle_fixed_modes_gracefully(module_cls, mode):
    assert_fixed_mode_contract(build_module(module_cls), mode)


@pytest.mark.parametrize(
    "module_cls",
    [
        sm.ExponentialSurvivalModule,
        sm.ProportionalHazardSurvivalModule,
        sm.AcceleratedFailureTimeSurvivalModule,
    ],
    ids=module_id,
)
def test_larger_risk_predicts_earlier_events(module_cls):
    rates = torch.tensor([0.5, 1.0, 2.0])
    raw_params = torch.log(torch.expm1(rates)).unsqueeze(-1)
    if module_cls is sm.ExponentialSurvivalModule:
        module = module_cls()
    else:
        module = module_cls(
            baseline=sm.ExponentialSurvivalModule(),
            baseline_params=torch.log(torch.expm1(torch.ones(1))),
        )
    module.eval()

    risk = module("risk", raw_params)
    survival = module("survival", raw_params, VECTOR_TIMES)

    # These models all give S(t) = exp(-rate * t) for this baseline.
    torch.testing.assert_close(survival, torch.exp(-rates[:, None] * VECTOR_TIMES))
    assert torch.all(survival[1:] < survival[:-1])
    assert torch.all(risk[1:] > risk[:-1])


PER_SAMPLE_TIMES = torch.tensor([[0.3, 1.2], [0.7, 0.1], [1.9, 0.5], [0.05, 2.5]], dtype=torch.float64)


@pytest.mark.parametrize("module_cls", MANUAL_MODULE_CLASSES, ids=module_id)
@pytest.mark.parametrize("mode", sorted(MODULE_TIME_MODES))
def test_per_sample_times_match_shared_time_matrix(module_cls, mode):
    # Row i of per-sample times evaluates sample i only: it must equal the
    # (sample i, own times) entries of the shared-vector matrix, whether the
    # module serves the mode natively (per_sample_modes) or by the fallback.
    module = build_module(module_cls).double()
    n, m = PER_SAMPLE_TIMES.shape
    torch.manual_seed(0)
    raw = torch.randn(n, module.get_param_number(), dtype=torch.float64) * 0.5
    shared = module(mode, raw, PER_SAMPLE_TIMES.reshape(-1))
    actual = module(mode, raw, PER_SAMPLE_TIMES)
    # "survival_and_density" returns a triple: compare each element
    if mode == "survival_and_density":
        assert isinstance(actual, tuple) and len(actual) == len(JOINT_OUTPUTS)
        names = JOINT_OUTPUTS
    else:
        shared, actual, names = (shared,), (actual,), (mode,)
    for s, a, name in zip(shared, actual, names):
        expected = torch.diagonal(s.reshape(n, n, m, *s.shape[2:]), dim1=0, dim2=1).movedim(-1, 0)
        assert a.shape == (n, m) + cause_axis(module, name)
        torch.testing.assert_close(a, expected, equal_nan=True)


@pytest.mark.parametrize("module_cls", MANUAL_MODULE_CLASSES, ids=module_id)
def test_survival_and_density_matches_separate_modes(module_cls):
    # the joint mode returns the same values and shapes as the three separate
    # modes, for shared, scalar and per-sample times
    module = build_module(module_cls).double()
    n, m = PER_SAMPLE_TIMES.shape
    torch.manual_seed(1)
    raw = torch.randn(n, module.get_param_number(), dtype=torch.float64) * 0.5
    for times in (PER_SAMPLE_TIMES.reshape(-1), PER_SAMPLE_TIMES, torch.tensor(0.8, dtype=torch.float64)):
        joint = module("survival_and_density", raw, times)
        for name, value in zip(JOINT_OUTPUTS, joint):
            torch.testing.assert_close(value, module(name, raw, times), equal_nan=True)


@pytest.mark.parametrize("module_cls", MANUAL_MODULE_CLASSES, ids=module_id)
def test_forward_adds_the_unit_cause_axis_of_single_risk_modules(module_cls):
    module = build_module(module_cls)
    raw = torch.zeros(3, module.get_param_number())
    for mode in TIME_MODES:
        native = module._evaluate(mode, raw, VECTOR_TIMES)
        if module.n_causes == 1 and mode in CAUSE_MODES:
            assert native.shape == (3, len(VECTOR_TIMES))
            torch.testing.assert_close(module(mode, raw, VECTOR_TIMES), native.unsqueeze(-1), equal_nan=True)
        else:
            torch.testing.assert_close(module(mode, raw, VECTOR_TIMES), native, equal_nan=True)


@pytest.mark.parametrize("module_cls", MANUAL_MODULE_CLASSES, ids=module_id)
def test_log_modes_are_logarithms_of_their_modes(module_cls):
    # log modes match their modes above the floor; a log mode derived as the
    # safe log of its mode is the floored log, and a derived log hazard
    # log f - log S is exactly that difference
    module = build_module(module_cls).double()
    plan = module._plans[module.n_causes == 1]
    torch.manual_seed(2)
    raw = torch.randn(4, module.get_param_number(), dtype=torch.float64) * 0.5
    for times in (VECTOR_TIMES.double(), PER_SAMPLE_TIMES):
        for mode in ("failure", "survival", "density", "hazard"):
            plain = module(mode, raw, times)
            log = module("log_" + mode, raw, times)
            assert log.shape == plain.shape
            above_floor = plain > 1e-12
            torch.testing.assert_close(torch.exp(log[above_floor]), plain[above_floor])
            if plan.get("log_" + mode) is not None and plan["log_" + mode].inputs == (mode,):
                torch.testing.assert_close(log, safe_log(plain))
        if plan.get("log_hazard") is not None and plan["log_hazard"].inputs == ("log_density", "log_survival"):
            log_survival = module("log_survival", raw, times).unsqueeze(-1)
            torch.testing.assert_close(module("log_hazard", raw, times),
                                       module("log_density", raw, times) - log_survival)


def test_log_probability_modes_are_clamped_to_nonpositive_values(monkeypatch):
    monkeypatch.setattr(sm.WeibullSurvivalModule, "log_survival", lambda self, p, t: torch.ones(len(p["scale"]), len(t)))
    monkeypatch.setattr(sm.WeibullSurvivalModule, "log_hazard", lambda self, p, t: torch.ones(len(p["scale"]), len(t)))
    module = sm.WeibullSurvivalModule()
    raw = torch.zeros(2, 2)
    assert torch.all(module("log_survival", raw, VECTOR_TIMES) == 0)
    # log densities and log hazards are not clamped
    assert torch.all(module("log_hazard", raw, VECTOR_TIMES) == 1)


def test_per_sample_modes_receive_the_time_matrix(monkeypatch):
    # native modes must not build the (n, n m) matrix; others must use the fallback
    seen = []
    original = sm.WeibullSurvivalModule.survival
    monkeypatch.setattr(sm.WeibullSurvivalModule, "survival",
                        lambda self, p, t: seen.append(tuple(t.shape)) or original(self, p, t))
    raw = torch.zeros(3, 2)
    sm.WeibullSurvivalModule()("survival", raw, torch.ones(3, 2))
    assert seen == [(3, 2)]

    seen.clear()
    original_step = sm.StepExpSurvivalModule.failure
    monkeypatch.setattr(sm.StepExpSurvivalModule, "failure",
                        lambda self, p, t: seen.append(tuple(t.shape)) or original_step(self, p, t))
    module = sm.StepExpSurvivalModule(breaks=STEP_EXP_BREAKS)
    module("failure", torch.zeros(3, module.get_param_number()), torch.ones(3, 2))
    assert seen == [(6,)]  # shared vector of all 3 * 2 times


def test_per_sample_times_need_one_row_per_sample():
    with pytest.raises(ValueError, match="one row per sample"):
        sm.WeibullSurvivalModule()("survival", torch.zeros(3, 2), torch.ones(4, 1))


def test_log1mexp_matches_the_direct_formula_and_keeps_gradients_finite():
    x = torch.tensor([-1e-10, -1e-3, -0.5, -0.7, -5.0, -50.0], dtype=torch.float64, requires_grad=True)
    out = log1mexp(x)
    torch.testing.assert_close(out, torch.log(-torch.expm1(x)))
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    zero = torch.tensor(0.0, requires_grad=True)
    out = log1mexp(zero)
    assert out == -torch.inf
    out.backward()
    assert zero.grad == 0


def raw_for(module, **values):
    # raw parameters giving the requested positive (softplus) or free values
    raw = []
    for group in module.params:
        v = torch.tensor(values[group.name], dtype=torch.float64)
        raw.append(v if isinstance(group, sm.FreeParameter) and not isinstance(group, sm.PositiveParameter)
                   else torch.log(torch.expm1(v)))
    return torch.stack(raw).reshape(1, -1)


def test_exact_log_modes_in_the_tails_where_plain_modes_underflow():
    # exponential: log S = -rate t far beyond float32 underflow
    module = sm.ExponentialSurvivalModule()
    raw = raw_for(module, scale=2.0).float()
    t = torch.tensor([100.0])
    torch.testing.assert_close(module("log_survival", raw, t), torch.tensor([[-200.0]]))
    torch.testing.assert_close(module("log_hazard", raw, t), torch.tensor([[[math.log(2.0)]]]))

    # log-normal: hazard where S ~ 1e-30, against the float64 exact value
    module = sm.LogNormalSurvivalModule()
    raw = raw_for(module, log_mean=-0.6, log_stddev=0.12)
    t = torch.tensor([3.0], dtype=torch.float64)
    w = (math.log(3.0) + 0.6) / 0.12
    log_f = -0.5 * w * w - math.log(3.0 * 0.12 * math.sqrt(2 * math.pi))
    log_s = math.log(0.5 * math.erfc(w / math.sqrt(2)))
    out = module.double()("log_hazard", raw, t)
    torch.testing.assert_close(out, torch.tensor([[[log_f - log_s]]], dtype=torch.float64))
    assert module("log_survival", raw, t).item() < math.log(1e-12)
    # float32 too: no floor, no clamp artifact
    torch.testing.assert_close(module.float()("log_hazard", raw.float(), t.float()),
                               torch.tensor([[[log_f - log_s]]], dtype=torch.float32))

    # weibull: finite log hazard where the float32 hazard overflows
    module = sm.WeibullSurvivalModule()
    raw = raw_for(module, scale=0.01, shape=12.0).float()
    t = torch.tensor([1e4])
    assert torch.isinf(module("hazard", raw, t)).all()
    expected = math.log(12.0 / 0.01) + 11.0 * math.log(1e4 / 0.01)
    torch.testing.assert_close(module("log_hazard", raw, t), torch.tensor([[[expected]]]))


def test_weibull_log_hazard_at_zero_is_the_exact_limit():
    module = sm.WeibullSurvivalModule().double()
    t = torch.tensor([0.0], dtype=torch.float64)
    for shape, expected in [(0.5, math.inf), (1.0, -math.log(2.0)), (2.0, -math.inf)]:
        raw = raw_for(module, scale=2.0, shape=shape)
        assert module("log_hazard", raw, t).item() == expected
        assert module("log_survival", raw, t).item() == 0.0


@pytest.mark.parametrize("make", [
    lambda child: sm.ProportionalHazardSurvivalModule(child),
    lambda child: sm.AcceleratedFailureTimeSurvivalModule(child),
    lambda child: sm.MixtureSurvivalModule([child, sm.ExponentialSurvivalModule()]),
], ids=["ph", "aft", "mixture"])
def test_composites_use_the_log_modes_of_their_components(make):
    # a component far in its tail: plain modes underflow, the composite's log modes do not
    child = sm.ExponentialSurvivalModule()
    module = make(child).double().eval()
    raw = torch.zeros(2, module.get_param_number(), dtype=torch.float64)
    if isinstance(module, sm.MixtureSurvivalModule):
        raw[:, 2] = 3.0  # first component faster: the second dominates the tail
    else:
        module.baseline_params.data.fill_(3.0)
    t = torch.tensor([5000.0], dtype=torch.float64)
    assert (module("survival", raw, t) == 0).all()
    log_s = module("log_survival", raw, t)
    assert torch.isfinite(log_s).all() and (log_s < -100).all()
    # and log h = log f - log S stays exact
    torch.testing.assert_close(module("log_hazard", raw, t)[..., 0],
                               module("log_density", raw, t)[..., 0] - log_s)


# --- Derivation of quantities that a module does not implement directly ---

# exponential distribution with rate l, each quantity written analytically
EXPONENTIAL_FORMULAS = {
    "failure": lambda l, t: -torch.expm1(-l * t),
    "survival": lambda l, t: torch.exp(-l * t),
    "density": lambda l, t: l * torch.exp(-l * t),
    "hazard": lambda l, t: l * torch.ones_like(t),
    "log_failure": lambda l, t: log1mexp(-l * t),
    "log_survival": lambda l, t: -l * t,
    "log_density": lambda l, t: torch.log(l) - l * t,
    "log_hazard": lambda l, t: torch.log(l) * torch.ones_like(t),
}


def exponential_from(*direct, **class_attributes):
    """An exponential module implementing only the given quantities directly."""
    def method(name):
        return lambda self, params, times: EXPONENTIAL_FORMULAS[name](params["rate"], times)

    namespace = {name: method(name) for name in direct}
    namespace["__init__"] = lambda self: sm.BaseSurvivalModule.__init__(self, [sm.PositiveParameter("rate")])
    namespace.update(class_attributes)
    return type("Exponential_" + "_".join(direct), (sm.BaseSurvivalModule,), namespace)


def test_derivation_plans_for_representative_direct_sets():
    both = DERIVATIONS["log_survival"][0].doc
    cases = [
        ({"failure", "density"}, True, {
            "survival": "1 - sum(failure)", "log_survival": "safe_log1m(sum(failure))",
            "hazard": "density / clamp(survival, epsilon, 1)", "log_hazard": "log_density - log_survival"}),
        ({"log_failure", "log_hazard"}, False, {
            "survival": "-expm1(logsumexp(log_failure))", "log_survival": "log1mexp(logsumexp(log_failure))",
            "log_density": "log_hazard + log_survival", "density": "exp(log_hazard + log_survival)"}),
        ({"survival", "log_survival", "hazard", "log_hazard"}, True, {
            "failure": "-expm1(log_survival)", "log_failure": "log1mexp(log_survival)",
            "density": "hazard * survival", "log_density": "log_hazard + log_survival"}),
        ({"survival", "failure", "density"}, True, {"log_survival": both}),
    ]
    for direct, single_cause, expected in cases:
        plan = _resolve(frozenset(direct), {}, single_cause)
        assert {target: plan[target].doc for target in expected} == expected
    # the survival family identifies the failure only with a single cause
    assert "failure" not in _resolve(frozenset({"survival", "log_survival", "hazard", "log_hazard"}), {}, False)
    plan = sm.CompetingRisksSurvivalModule._plans[False]
    assert plan["log_failure"].doc == "safe_log(failure)"
    assert plan["log_density"].doc == "log_hazard + log_survival"


@pytest.mark.parametrize("direct", [
    ("failure", "density"), ("log_failure", "log_hazard"), ("survival", "log_survival", "hazard", "log_hazard"),
    ("survival", "density"), ("log_survival", "log_density"), ("failure", "survival", "density"),
], ids="-".join)
def test_derived_quantities_match_their_analytic_values(direct):
    module = exponential_from(*direct)().double()
    raw = torch.tensor([[0.3], [1.2]], dtype=torch.float64)
    rate = module("params", raw)["rate"]
    times = torch.tensor([0.1, 1.0, 5.0], dtype=torch.float64)
    for mode in QUANTITIES:
        torch.testing.assert_close(module._evaluate(mode, raw, times), EXPONENTIAL_FORMULAS[mode](rate, times))


def test_plans_are_acyclic_and_complete_for_every_direct_set():
    failures, survivals = {"failure", "log_failure"}, {"survival", "log_survival"}
    densities = {"density", "log_density", "hazard", "log_hazard"}
    for size in range(len(QUANTITIES) + 1):
        for direct in map(frozenset, itertools.combinations(QUANTITIES, size)):
            for single_cause in (True, False):
                plan = _resolve(direct, {}, single_cause)

                def depth(q, chain=()):
                    assert q not in chain, f"cycle {chain + (q,)} for {sorted(direct)}"
                    return 0 if q in direct else 1 + max(depth(i, chain + (q,)) for i in plan[q].inputs)

                for target in plan:
                    depth(target)
                identified = direct & failures or (single_cause and direct & survivals)
                if identified and direct & densities:
                    assert direct | plan.keys() == set(QUANTITIES)


def test_unreachable_quantities_raise_not_implemented():
    module_cls = exponential_from("survival")
    with pytest.raises(NotImplementedError, match="one of density, log_density, hazard, log_hazard"):
        module_cls()("density", torch.zeros(2, 1), VECTOR_TIMES)
    assert "density: unavailable" in module_cls.explain_derivations()
    assert "failure <- 1 - survival" in module_cls.explain_derivations()


def test_derived_modes_accept_per_sample_times_exactly_when_their_direct_inputs_do():
    modes = exponential_from("failure", "density", per_sample_modes=frozenset({"failure"}))._per_sample[True]
    assert {"failure", "survival", "log_failure", "log_survival"} <= modes
    assert not modes & {"density", "hazard", "log_density", "log_hazard", "survival_and_density"}
    assert sm.StepExpSurvivalModule._per_sample[True] == frozenset()
    assert sm.CompetingRisksSurvivalModule._per_sample[False] == MODULE_TIME_MODES - {"failure", "log_failure"}


def test_routes_choose_another_rule_of_the_table():
    # Exponential derives log_failure (Weibull implements it directly)
    class Routed(sm.ExponentialSurvivalModule):
        routes = {"log_failure": ("failure",)}

    class Child(Routed):
        pass

    assert "log_failure <- safe_log(failure)" in Routed.explain_derivations()
    assert Child._plans[True]["log_failure"].doc == "safe_log(failure)"
    module, raw, times = Routed().double(), torch.randn(3, 1, dtype=torch.float64), VECTOR_TIMES.double()
    torch.testing.assert_close(module("log_failure", raw, times), safe_log(module("failure", raw, times)))


def test_invalid_routes_raise_when_the_class_is_created():
    with pytest.raises(ValueError, match="no rule computes"):
        class NoRule(sm.ExponentialSurvivalModule):
            routes = {"log_failure": ("density",)}
    with pytest.raises(ValueError, match="directly"):
        class Direct(sm.WeibullSurvivalModule):
            routes = {"survival": ("failure",)}
    with pytest.raises(ValueError, match="cannot compute"):
        exponential_from("log_density", routes={"log_survival": ("log_failure",)})


def test_derivation_methods_receive_their_inputs():
    seen = []

    class Derived(sm.ExponentialSurvivalModule):
        @sm.derivation("log_failure", inputs=("failure",))
        def _log_failure(self, failure):
            seen.append(tuple(failure.shape))
            return 2 * torch.log(failure)

    assert "log_failure <- _log_failure(failure)" in Derived.explain_derivations()
    module, raw, times = Derived().double(), torch.randn(3, 1, dtype=torch.float64), VECTOR_TIMES.double()
    torch.testing.assert_close(module("log_failure", raw, times), 2 * torch.log(module("failure", raw, times)))
    assert seen == [(3, len(times), 1)]  # per-cause inputs carry the unit cause axis


def test_invalid_derivations_raise():
    with pytest.raises(ValueError, match="cannot derive"):
        sm.derivation("log_failure", inputs=("log_failure",))
    with pytest.raises(ValueError, match="both a route and a derivation"):
        class Both(sm.ExponentialSurvivalModule):
            routes = {"log_failure": ("failure",)}

            @sm.derivation("log_failure", inputs=("failure",))
            def _log_failure(self, failure):
                return torch.log(failure)


def test_undeclared_derived_overrides_warn_once():
    class Undeclared(sm.StepExpSurvivalModule):
        def log_survival(self, params, times):
            return torch.log1p(-self.failure(params, times))

    module = Undeclared(breaks=STEP_EXP_BREAKS)
    raw = torch.zeros(2, module.get_param_number())
    with pytest.warns(UserWarning, match="Undeclared.log_survival calls failure"):
        module("log_survival", raw, VECTOR_TIMES)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        module("log_survival", raw, VECTOR_TIMES)


def test_override_cycles_raise_a_clear_error():
    class Cycle(sm.StepExpSurvivalModule):
        def log_survival(self, params, times):
            return torch.log(self.survival(params, times))  # survival is derived from log_survival

    module = Cycle(breaks=STEP_EXP_BREAKS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="while computing it"):
            module("log_survival", torch.zeros(2, module.get_param_number()), VECTOR_TIMES)


def test_log_native_modules_keep_both_tails_in_float32():
    # from log F alone, log S is exact near zero (log S ~ -F) and in the tail
    module = exponential_from("log_failure", "log_hazard")()
    raw = torch.log(torch.expm1(torch.ones(1, 1)))  # rate 1
    times = torch.tensor([1e-6, 30.0])
    torch.testing.assert_close(module("log_survival", raw, times), -times[None])
    torch.testing.assert_close(module("failure", raw, times)[0, 0, 0], torch.tensor(1e-6))


GRADIENT_TIMES = torch.tensor([0.0, 1e-6, 0.5, 3.0, 50.0, 1e4])


@pytest.mark.parametrize("module_cls", [
    pytest.param(module_cls, id=module_cls.name, marks=pytest.mark.xfail(
        reason="the direct log modes take a logsumexp over components with infinite values at t = 0"))
    if module_cls is sm.MixtureSurvivalModule else pytest.param(module_cls, id=module_cls.name)
    for module_cls in MANUAL_MODULE_CLASSES if module_cls is not sm.FractalNoiseSurvivalModule  # no parameters
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_derived_modes_have_finite_gradients_at_zero_and_in_the_tails(module_cls, dtype):
    module = build_module(module_cls).to(dtype)
    for mode in set(QUANTITIES) - module._direct:
        raw = (torch.randn(3, module.get_param_number(), generator=torch.Generator().manual_seed(0)) * 0.5)
        raw = raw.to(dtype).requires_grad_()
        out = module(mode, raw, GRADIENT_TIMES.to(dtype))
        out.masked_fill(~out.isfinite(), 0.0).sum().backward()
        assert raw.grad.isfinite().all(), mode
