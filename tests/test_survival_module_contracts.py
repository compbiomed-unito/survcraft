import math

import pytest
import torch

from survcraft import survival_modules as sm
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
    return (module.n_causes,) if mode in sm.CAUSE_MODES else ()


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
@pytest.mark.parametrize("mode", sorted(sm.TIME_MODES))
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
        assert isinstance(actual, tuple) and len(actual) == len(sm.JOINT_OUTPUTS)
        names = sm.JOINT_OUTPUTS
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
        for name, value in zip(sm.JOINT_OUTPUTS, joint):
            torch.testing.assert_close(value, module(name, raw, times), equal_nan=True)


@pytest.mark.parametrize("module_cls", MANUAL_MODULE_CLASSES, ids=module_id)
def test_forward_adds_the_unit_cause_axis_of_single_risk_modules(module_cls):
    module = build_module(module_cls)
    raw = torch.zeros(3, module.get_param_number())
    for mode in TIME_MODES:
        native = module._evaluate(mode, raw, VECTOR_TIMES)
        if module.n_causes == 1 and mode in sm.CAUSE_MODES:
            assert native.shape == (3, len(VECTOR_TIMES))
            torch.testing.assert_close(module(mode, raw, VECTOR_TIMES), native.unsqueeze(-1), equal_nan=True)
        else:
            torch.testing.assert_close(module(mode, raw, VECTOR_TIMES), native, equal_nan=True)


def overrides(module, name):
    return getattr(type(module), name) is not getattr(sm.BaseSurvivalModule, name)


@pytest.mark.parametrize("module_cls", MANUAL_MODULE_CLASSES, ids=module_id)
def test_log_modes_are_logarithms_of_their_modes(module_cls):
    # log modes match their modes above the floor; the defaults are the floored
    # logs, and the default log hazard is the log of an analytic hazard, else log f - log S
    module = build_module(module_cls).double()
    torch.manual_seed(2)
    raw = torch.randn(4, module.get_param_number(), dtype=torch.float64) * 0.5
    for times in (VECTOR_TIMES.double(), PER_SAMPLE_TIMES):
        for mode in ("failure", "survival", "density", "hazard"):
            plain = module(mode, raw, times)
            log = module("log_" + mode, raw, times)
            assert log.shape == plain.shape
            above_floor = plain > 1e-12
            torch.testing.assert_close(torch.exp(log[above_floor]), plain[above_floor])
            if mode != "hazard" and not overrides(module, "log_" + mode):
                torch.testing.assert_close(log, sm.safe_log(plain))
        log_hazard = module("log_hazard", raw, times)
        if overrides(module, "log_hazard"):
            continue
        if type(module).hazard is not sm.BaseSurvivalModule.hazard:
            torch.testing.assert_close(log_hazard, sm.safe_log(module("hazard", raw, times)))
        if type(module).hazard is sm.BaseSurvivalModule.hazard or module.n_causes > 1:
            log_survival = module("log_survival", raw, times).unsqueeze(-1)
            torch.testing.assert_close(log_hazard, module("log_density", raw, times) - log_survival)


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
    out = sm.log1mexp(x)
    torch.testing.assert_close(out, torch.log(-torch.expm1(x)))
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    zero = torch.tensor(0.0, requires_grad=True)
    out = sm.log1mexp(zero)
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
