import numpy as np
import pytest
import torch

from survcraft.builders import (
    CompetingRisksSurvivalBuilder,
    ExponentialSurvivalBuilder,
    FeedForwardNetBuilder,
    StepExpSurvivalBuilder,
    WeibullSurvivalBuilder,
)
from survcraft.estimators import SurvivalPredictor, SurvivalSimulator
from survcraft.model import TorchModel
from survcraft import losses as lm
from survcraft.losses.outcomes import _select_cause, check_survival_outcomes
from survcraft import survival as sm
from survcraft.survival.modes import CAUSE_MODES


DEFAULT_GRID = object()


def competing_module(cause_modules=None, grid=DEFAULT_GRID):
    cause_modules = cause_modules or [sm.WeibullSurvivalModule(), sm.LogNormalSurvivalModule(), sm.ExponentialSurvivalModule()]
    grid = torch.linspace(0.0, 5.0, 40) if grid is DEFAULT_GRID else grid
    return sm.CompetingRisksSurvivalModule(cause_modules, grid)


def random_raw(module, n=6, dtype=torch.float32):
    return torch.randn(n, module.get_param_number(), dtype=dtype)


def cause_module_outputs(module, mode, raw, times):
    # (n, T, K): the given mode of each cause module, evaluated on its own
    params = module.preprocess_params(raw)
    return torch.stack([m(mode, params[name], times)[..., 0] if mode in CAUSE_MODES else m(mode, params[name], times)
                        for name, m in module.cause_modules.items()], dim=-1)


def test_cause_modes_have_trailing_cause_axis():
    module = competing_module()
    raw = random_raw(module)
    times = torch.tensor([0.5, 1.0, 2.0, 4.0])
    for mode in ["failure", "density", "hazard"]:
        assert module(mode, raw, times).shape == (6, 4, 3)
        assert module(mode, raw, torch.tensor(1.5)).shape == (6, 3)
    # the all-cause survival has no cause axis
    assert module("survival", raw, times).shape == (6, 4)
    assert module("survival", raw, torch.tensor(1.5)).shape == (6,)
    survival, density, hazard = module("survival_and_density", raw, times)
    assert survival.shape == (6, 4) and density.shape == hazard.shape == (6, 4, 3)


def test_single_risk_modules_are_one_cause_models():
    module = sm.WeibullSurvivalModule()
    raw = random_raw(module)
    times = torch.tensor([0.5, 1.0, 2.0])
    for mode in ["failure", "density", "hazard"]:
        out = module(mode, raw, times)
        assert out.shape == (6, 3, 1)
        torch.testing.assert_close(out[..., 0], module._evaluate(mode, raw, times))
    assert module("survival", raw, times).shape == (6, 3)


def test_log_modes_are_logarithms_of_competing_modes():
    torch.manual_seed(3)
    module = competing_module().double()
    raw = random_raw(module, dtype=torch.float64)
    times = torch.tensor([0.3, 1.0, 2.5, 4.0], dtype=torch.float64)
    for mode in ["failure", "survival", "density", "hazard"]:
        plain = module(mode, raw, times)
        log = module("log_" + mode, raw, times)
        assert log.shape == plain.shape
        torch.testing.assert_close(torch.exp(log), plain)
    # all-cause log survival is the sum of the cause modules' log survivals
    torch.testing.assert_close(module("log_survival", raw, times),
                               cause_module_outputs(module, "log_survival", raw, times).sum(-1))
    assert torch.all(module("log_survival", raw, times) <= 0)
    assert torch.all(module("log_failure", raw, times) <= 0)


def test_log_modes_use_the_log_overrides_of_the_cause_modules(monkeypatch):
    # a cause module's own log_hazard reaches the competing log hazard and log subdensity
    monkeypatch.setattr(sm.LogNormalSurvivalModule, "log_hazard",
                        lambda self, p, t: torch.full(p["log_mean"].shape[:1] + t.shape[-1:], 7.0, dtype=t.dtype))
    module = competing_module()
    raw = random_raw(module)
    times = torch.tensor([0.5, 1.0])
    log_hazard = module("log_hazard", raw, times)
    assert torch.all(log_hazard[..., 1] == 7.0)
    torch.testing.assert_close(module("log_density", raw, times)[..., 1], 7.0 + module("log_survival", raw, times))
    # the plain hazard does not go through the log override
    assert not torch.allclose(module("hazard", raw, times)[..., 1], torch.exp(torch.tensor(7.0)))


def test_competing_identities():
    module = competing_module()
    raw = random_raw(module)
    times = torch.linspace(0.0, 6.0, 25)  # extends beyond the grid
    cif = module("failure", raw, times)
    survival = module("survival", raw, times)

    # all probability mass is either still at risk or assigned to one cause
    torch.testing.assert_close(cif.sum(-1) + survival, torch.ones_like(survival))
    assert (cif.diff(dim=1) >= -1e-7).all()
    # S = prod_k S_k, h_k = hazard of cause module k, f_k = h_k S
    torch.testing.assert_close(survival, cause_module_outputs(module, "survival", raw, times).prod(-1))
    hazard = module("hazard", raw, times[1:])
    torch.testing.assert_close(hazard, cause_module_outputs(module, "hazard", raw, times[1:]))
    torch.testing.assert_close(module("density", raw, times[1:]), hazard * survival[:, 1:, None])


def test_cif_handles_unsorted_and_duplicate_times():
    module = competing_module()
    raw = random_raw(module)
    times = torch.tensor([3.0, 0.0, 1.0, 3.0, 1.0])
    cif = module("failure", raw, times)
    order = torch.tensor([1, 2, 0])  # sorted unique: 0, 1, 3
    torch.testing.assert_close(cif[:, [1, 2, 0]], module("failure", raw, times[order]))
    torch.testing.assert_close(cif[:, 0], cif[:, 3])
    assert (cif[:, 1] == 0).all()


@pytest.mark.parametrize("grid", [torch.tensor([0.0, 1.0]), None], ids=["coarse-grid", "default-grid"])
def test_cif_is_exact_for_constant_hazards(grid):
    # with exponential cause modules F_k(t) = h_k / h (1 - exp(-h t)), even on a coarse grid
    module = competing_module([sm.ExponentialSurvivalModule() for _ in range(3)], grid)
    raw = random_raw(module, dtype=torch.float64)
    times = torch.tensor([0.3, 1.7, 4.0], dtype=torch.float64)
    rates = module("hazard", raw, times)  # constant in time
    total = rates.sum(-1, keepdim=True)
    expected = rates / total * (1 - torch.exp(-total * times[:, None]))
    torch.testing.assert_close(module("failure", raw.double(), times), expected)


def test_cif_solves_the_ode():
    # dF_k/dt = h_k(t) (1 - sum_j F_j(t)) = density, checked by finite differences
    module = competing_module(grid=torch.linspace(0.0, 4.0, 4000, dtype=torch.float64)).double()
    raw = random_raw(module, dtype=torch.float64)
    times = torch.linspace(0.5, 3.5, 7, dtype=torch.float64)
    step = 1e-3
    cif_up = module("failure", raw, times + step)
    cif_down = module("failure", raw, times - step)
    derivative = (cif_up - cif_down) / (2 * step)
    torch.testing.assert_close(derivative, module("density", raw, times), rtol=1e-3, atol=1e-4)


def test_default_grid_adapts_to_the_requested_times():
    # without time_grid, n_grid points up to max(times) are added at each call;
    # the error shrinks with the spacing max(times) / n_grid
    torch.manual_seed(0)
    fine = competing_module(grid=torch.linspace(0.0, 30.0, 20000, dtype=torch.float64)).double()
    cause_modules = list(fine.cause_modules.values())
    adaptive = sm.CompetingRisksSurvivalModule(cause_modules, n_grid=400).double()
    assert adaptive.time_grid is None
    raw = random_raw(fine, dtype=torch.float64)
    times = torch.tensor([0.5, 2.0], dtype=torch.float64)
    torch.testing.assert_close(adaptive("failure", raw, times), fine("failure", raw, times), rtol=0, atol=2e-3)
    far = torch.tensor([3.0, 30.0], dtype=torch.float64)
    errors = [(sm.CompetingRisksSurvivalModule(cause_modules, n_grid=n).double()("failure", raw, far)
               - fine("failure", raw, far)).abs().max() for n in (100, 400, 2000)]
    assert errors[0] > errors[1] > errors[2]
    for t in (times, far):
        torch.testing.assert_close(adaptive("failure", raw, t).sum(-1) + adaptive("survival", raw, t),
                                   torch.ones(6, 2, dtype=torch.float64))
    # scalar zero time and empty times
    assert (adaptive("failure", raw, torch.tensor(0.0, dtype=torch.float64)) == 0).all()
    assert adaptive("failure", raw, torch.zeros(0, dtype=torch.float64)).shape == (6, 0, 3)


def test_cif_gradients_are_finite():
    module = competing_module()
    raw = random_raw(module).requires_grad_()
    module("failure", raw, torch.tensor([0.0, 0.0, 1.0, 10.0])).sum().backward()
    assert torch.isfinite(raw.grad).all()


def test_module_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="at least two"):
        sm.CompetingRisksSurvivalModule([sm.WeibullSurvivalModule()], torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError, match="time_grid"):
        sm.CompetingRisksSurvivalModule([sm.WeibullSurvivalModule()] * 2, torch.tensor([0.5, 1.0]))
    # composites only accept single-risk components
    nested = competing_module()
    with pytest.raises(ValueError, match="single-risk"):
        sm.CompetingRisksSurvivalModule([nested, sm.WeibullSurvivalModule()])
    with pytest.raises(ValueError, match="single-risk"):
        sm.MixtureSurvivalModule([nested, sm.WeibullSurvivalModule()])
    with pytest.raises(ValueError, match="single-risk"):
        sm.ProportionalHazardSurvivalModule(baseline=nested)


def test_select_cause():
    x = torch.arange(24.).reshape(4, 2, 3)  # (n, T, K)
    codes = torch.tensor([0, 1, 3, 2])
    expected = torch.stack([x[0, :, 0], x[1, :, 0], x[2, :, 2], x[3, :, 1]])  # censored read cause 1
    torch.testing.assert_close(_select_cause(x, codes), expected)
    torch.testing.assert_close(_select_cause(x[:, 0], codes), expected[:, 0])
    # a single cause absorbs every code
    torch.testing.assert_close(_select_cause(x[..., :1], codes), x[..., 0])


def torch_model(survival_module, n_features=3):
    return TorchModel(torch.nn.Linear(n_features, survival_module.get_param_number()), survival_module)


@pytest.mark.parametrize("gpu_mode", [False, True])
def test_likelihood_of_one_cause_is_the_standard_likelihood(gpu_mode):
    model = torch_model(sm.WeibullSurvivalModule())
    x = torch.randn(20, 3)
    times = torch.rand(20) * 3 + 0.01
    events = torch.rand(20) < 0.6
    idx = torch.arange(20)
    density = model("density", x, times)[idx, idx, 0]
    survival = model("survival", x, times)[idx, idx]
    expected = -torch.where(events, torch.log(density), 0.7 * torch.log(survival)).mean()
    loss = lm.FullLikelihoodLoss(censoring_alpha=0.7, gpu_mode=gpu_mode)
    torch.testing.assert_close(loss(model, x, events, times), expected)
    torch.testing.assert_close(loss(model, x, events.long(), times), expected)


@pytest.mark.parametrize("gpu_mode", [False, True])
def test_competing_loss_matches_manual_likelihood(gpu_mode):
    model = torch_model(competing_module())
    x = torch.randn(30, 3)
    times = torch.rand(30) * 3
    events = torch.randint(0, 4, (30,))

    idx = torch.arange(30)
    density = model("density", x, times)[idx, idx]  # (n, K) subdensities
    survival = model("survival", x, times)[idx, idx]
    observed = events > 0
    log_lik = torch.where(
        observed,
        torch.log(density[idx, (events - 1).clamp_min(0)]),
        0.5 * torch.log(survival),
    )
    expected = -log_lik.mean()
    loss = lm.FullLikelihoodLoss(censoring_alpha=0.5, gpu_mode=gpu_mode)
    torch.testing.assert_close(loss(model, x, events, times), expected)


def test_partial_likelihood_is_cause_specific():
    model = torch_model(competing_module())
    x, times = torch.randn(25, 3), torch.rand(25) * 3
    events = torch.randint(0, 4, (25,))
    hazard = model("hazard", x, times)  # (n, n, K): sample j at the time of sample i
    expected = 0.0
    for i in range(25):
        if events[i] > 0:
            k = events[i] - 1
            risk_set = times >= times[i]
            expected = expected - (torch.log(hazard[i, i, k]) - torch.log(hazard[risk_set, i, k].sum()))
    torch.testing.assert_close(lm.PartialLikelihoodLoss()(model, x, events, times), expected)


def competing_target(event, time):
    return np.array(list(zip(event, time)), dtype=[("event", "i8"), ("time", "f8")])


def test_predictor_rejects_codes_beyond_causes():
    # the losses do not check codes (it would need a readback per batch): the
    # predictor checks them once, also on warm starts and on test data
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 2)).astype(np.float32)
    time = rng.exponential(size=40)
    predictor = SurvivalPredictor(
        input=FeedForwardNetBuilder(hidden_sizes=[4]),
        survival=CompetingRisksSurvivalBuilder(
            cause_modules=[ExponentialSurvivalBuilder(), ExponentialSurvivalBuilder()]
        ),
        loss=lm.FullLikelihoodLoss(),
        epochs=1,
        warm_start=True,
    )
    predictor.fit(X, competing_target(rng.integers(0, 3, size=40), time))
    bad = competing_target(np.array([0, 1, 3, 2] * 10), time)
    with pytest.raises(ValueError, match="2 causes"):
        predictor.fit(X, bad)  # warm start: the model is not rebuilt
    with pytest.raises(ValueError, match="2 causes"):
        predictor.fit(X, competing_target(rng.integers(0, 3, size=40), time), X, bad)


def reference_brier(model, x, events, times):
    # the single-risk Brier: failure probabilities at unique event times
    grid = torch.unique(times[events] if events.any() else times)
    preds = model("failure", x, grid)[..., 0]
    informative = (times[:, None] > grid) | events[:, None]
    positive = (times[:, None] <= grid) & events[:, None]
    return torch.nn.functional.mse_loss(preds[informative], positive[informative].float())


@pytest.mark.parametrize("gpu_mode", [False, True])
def test_brier_keeps_single_risk_objective(gpu_mode):
    model = torch_model(sm.WeibullSurvivalModule())
    x = torch.randn(20, 3)
    times = torch.rand(20) * 3
    events = torch.rand(20) < 0.6
    expected = reference_brier(model, x, events, times)
    loss = lm.BrierLoss(gpu_mode=gpu_mode)
    torch.testing.assert_close(loss(model, x, events, times), expected)
    torch.testing.assert_close(loss(model, x, events.long(), times), expected)
    # without events the grid falls back to all unique observed times
    none = torch.zeros(20, dtype=torch.bool)
    torch.testing.assert_close(loss(model, x, none, times), reference_brier(model, x, none, times))


def competing_batch(n=30, seed=0):
    torch.manual_seed(seed)
    return torch.randn(n, 3), torch.rand(n) * 3, torch.randint(0, 4, (n,))


def test_check_survival_outcomes_returns_cause_codes():
    times = torch.rand(4)
    codes = torch.tensor([0, 2, 1, 0], dtype=torch.int32)
    flags = torch.tensor([False, True, True, False])
    assert torch.equal(check_survival_outcomes(codes, times), codes.long())
    assert torch.equal(check_survival_outcomes(flags, times), flags.long())
    with pytest.raises(TypeError):
        check_survival_outcomes(codes.float(), times)


@pytest.mark.parametrize("criterion", ["brier", "bce"])
@pytest.mark.parametrize("gpu_mode", [False, True])
def test_competing_classification_matches_manual_loop(criterion, gpu_mode):
    model = torch_model(competing_module())
    x, times, events = competing_batch()
    grid = torch.tensor([0.3, 1.0, 1.7, 2.5])
    cif = model("failure", x, grid)  # (n, T, K)

    def term(prob, label):
        if criterion == "brier":
            return (prob - label) ** 2
        # torch's BCE, which clamps the log terms at -100
        return torch.nn.functional.binary_cross_entropy(prob, torch.tensor(float(label)))

    terms = []
    for i in range(len(times)):
        d = events[i].item()
        for j, u in enumerate(grid):
            if times[i] > u:  # still at risk: no event of any cause yet
                terms.append(term(cif[i, j].sum(), 0))  # all-cause failure, = 1 - S
            elif d > 0:  # event of cause d by u
                terms.append(term(cif[i, j, d - 1], 1))
    expected = torch.stack(terms).mean()

    base = lm.BrierBatchTimesLoss if criterion == "brier" else lm.BCEBatchTimesLoss

    class Fixed(lm.ClassificationFixedTimesLoss):
        get_classification_loss = staticmethod(base.get_classification_loss)

    loss = Fixed(grid, gpu_mode=gpu_mode)
    torch.testing.assert_close(loss(model, x, events, times), expected)


def test_competing_classification_paths_match():
    model = torch_model(competing_module())
    x, times, events = competing_batch()
    values, grads = [], []
    for gpu_mode in [False, True]:
        loss = lm.BCEBatchTimesLoss(max_times=10, gpu_mode=gpu_mode)
        value = loss(model, x, events, times)
        values.append(value)
        grads.append(torch.autograd.grad(value, tuple(model.parameters())))
    torch.testing.assert_close(values[0], values[1])
    for a, b in zip(*grads):
        assert a.isfinite().all()
        torch.testing.assert_close(a, b)


class ProbabilityBCE(lm.ClassificationBatchTimesLoss):
    """BCEBatchTimesLoss objective evaluated from probabilities, by torch's BCE."""
    get_classification_loss = staticmethod(lm.BCEBatchTimesLoss.get_classification_loss)


@pytest.mark.parametrize("gpu_mode", [False, True])
def test_log_space_bce_matches_probability_bce_when_unsaturated(gpu_mode):
    # float64 and short times keep 1 - p accurate, so torch's BCE is a
    # faithful reference; saturated pairs are tested separately below.
    model = torch_model(competing_module()).double()
    x, times, events = competing_batch()
    x, times = x.double(), times.double() / 3
    loss = lm.BCEBatchTimesLoss(max_times=10, gpu_mode=gpu_mode)
    assert model("survival", x, loss.get_times(events > 0, times)).min() > 1e-6
    torch.testing.assert_close(loss(model, x, events, times),
                               ProbabilityBCE(max_times=10)(model, x, events, times))


def saturated_case():
    # Times far beyond the scale of the untrained causes: S underflows the
    # float32 resolution of 1 - p, as on datasets measured in days.
    torch.manual_seed(1)
    module = sm.CompetingRisksSurvivalModule([sm.WeibullSurvivalModule(), sm.WeibullSurvivalModule()])
    x, times, events = competing_batch()
    return torch_model(module), x, times * 1000, events.clamp(max=2)


def test_probability_bce_rejects_rounded_competing_failure():
    # Documents why BCEBatchTimesLoss works in log space: the summed CIFs
    # round above one, which torch's binary_cross_entropy rejects.
    model, x, times, events = saturated_case()
    assert (model("failure", x, times).sum(-1) > 1).any()
    with pytest.raises(RuntimeError, match="between 0 and 1"):
        ProbabilityBCE()(model, x, events, times)


@pytest.mark.parametrize("gpu_mode", [False, True])
def test_log_space_bce_keeps_saturated_terms_and_gradients(gpu_mode):
    model, x, times, events = saturated_case()
    loss = lm.BCEBatchTimesLoss(gpu_mode=gpu_mode)
    value = loss(model, x, events, times)
    grads = torch.autograd.grad(value, tuple(model.parameters()))
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads)

    # Reference: mean of -log S over at-risk pairs and -log F_k after events.
    grid = loss.get_times(events > 0, times)
    log_survival = model("log_survival", x, grid)
    log_cif = model("log_failure", x, grid)
    at_risk = times[:, None] > grid
    after_event = ~at_risk & (events > 0)[:, None]
    event_terms = log_cif.gather(-1, (events - 1).clamp_min(0)[:, None, None].expand(-1, len(grid), 1))[..., 0]
    expected = -torch.cat([log_survival[at_risk], event_terms[after_event]]).mean()
    torch.testing.assert_close(value, expected)
    # uncapped: saturated at-risk terms exceed torch's clamp of log terms at -100
    assert (-log_survival[at_risk]).max() > 100


@pytest.mark.parametrize("gpu_mode", [False, True])
def test_log_space_bce_accepts_zero_event_times(gpu_mode):
    # log F(0) = -inf for a Weibull, which the default divergence check rejects;
    # shape ~3 also makes (t / scale)^shape underflow at the smallest normal time
    model = torch_model(sm.WeibullSurvivalModule())
    with torch.no_grad():
        model.input_module.weight.mul_(0.1)
        model.input_module.bias.copy_(torch.tensor([0.0, 3.0]))
    x, times = torch.randn(6, 3), torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    events = torch.tensor([True, True, False, True, False, True])
    value = lm.BCEBatchTimesLoss(gpu_mode=gpu_mode)(model, x, events, times)
    grads = torch.autograd.grad(value, tuple(model.parameters()))
    assert value.isfinite() and all(g.isfinite().all() for g in grads)


@pytest.mark.xfail(raises=ValueError, strict=True,
                   reason="log1mexp(log_survival) is -inf where the baseline survival rounds to one")
def test_log_space_bce_zero_event_time_with_a_steep_proportional_hazard():
    module = sm.ProportionalHazardSurvivalModule(sm.WeibullSurvivalModule())
    with torch.no_grad():
        module.baseline_params.fill_(3.0)  # baseline shape ~3
    model = torch_model(module)
    x, times = torch.randn(6, 3), torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    events = torch.tensor([True, True, False, True, False, True])
    lm.BCEBatchTimesLoss()(model, x, events, times)


def test_competing_brier_gradients():
    model = torch_model(competing_module())
    x, times, events = competing_batch()
    lm.BrierLoss()(model, x, events, times).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_brier_is_an_uncapped_batch_times_brier():
    model = torch_model(competing_module())
    x, times, events = competing_batch()
    expected = lm.BrierBatchTimesLoss(max_times=None, unique_times=True)(model, x, events, times)
    torch.testing.assert_close(lm.BrierLoss()(model, x, events, times), expected)
    # max_times=None keeps every candidate time
    assert len(lm.BrierBatchTimesLoss(max_times=None).get_times(events > 0, times)) == int((events > 0).sum())


def test_competing_masked_path_has_no_dynamic_indexing():
    model = torch_model(competing_module())
    x, times, events = competing_batch()
    loss = lm.BrierBatchTimesLoss(max_times=10, only_event_times=False, gpu_mode=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        loss(model, x, events, times, check_divergence="no").backward()
    assert "aten::nonzero" not in {e.key for e in prof.key_averages()}


@pytest.mark.parametrize("gpu_mode", [False, True])
def test_single_risk_losses_read_any_code_as_the_event_of_the_single_cause(gpu_mode):
    # direct calls bypass the builder: codes > 1 on a one-cause model must not index past it
    model = torch_model(sm.WeibullSurvivalModule())
    x, times = torch.randn(20, 3), torch.rand(20) * 3
    codes = torch.randint(0, 3, (20,))
    for loss in [lm.FullLikelihoodLoss(gpu_mode=gpu_mode), lm.BrierLoss(gpu_mode=gpu_mode),
                 lm.BCEBatchTimesLoss(gpu_mode=gpu_mode), lm.PartialLikelihoodLoss()]:
        torch.testing.assert_close(loss(model, x, codes, times), loss(model, x, codes > 0, times))


def test_predictor_collapses_codes_for_single_cause_models():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 2)).astype(np.float32)
    event, time = rng.integers(0, 3, size=40), rng.exponential(size=40)
    predictor = SurvivalPredictor(
        input=FeedForwardNetBuilder(hidden_sizes=[4]),
        survival=WeibullSurvivalBuilder(),
        loss=lm.FullLikelihoodLoss() + lm.BrierLoss(),
        epochs=1,
    )
    predictor.fit(X, competing_target(event, time), X, competing_target(event, time))
    assert predictor._prepare_cause_codes(event, "event").dtype == np.bool_
    np.testing.assert_array_equal(predictor._prepare_cause_codes(event, "event"), event > 0)


def test_history_keys_describe_non_default_objective_arguments():
    assert lm.BrierLoss().history_key() == "BrierLoss"
    assert lm.BrierLoss(gpu_mode=True).history_key() == "BrierLoss"  # same value, same key
    assert lm.BrierBatchTimesLoss(max_times=8).history_key() == "BrierBatchTimesLoss(max_times=8)"
    assert lm.FullLikelihoodLoss(0.5).history_key() == "FullLikelihoodLoss(censoring_alpha=0.5)"
    assert lm.PartialLikelihoodLoss().history_key() == "PartialLikelihoodLoss"
    combination = lm.FullLikelihoodLoss() + 0.1 * lm.BrierBatchTimesLoss(max_times=8)
    assert combination.history_key() == "1 * FullLikelihoodLoss + 0.1 * BrierBatchTimesLoss(max_times=8)"


def test_history_keeps_losses_with_different_arguments():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 2)).astype(np.float32)
    event, time = rng.integers(0, 3, size=60), rng.exponential(size=60)
    test_losses = [lm.BrierLoss(), lm.BrierBatchTimesLoss(max_times=5), lm.FullLikelihoodLoss(0.5)]
    predictor = SurvivalPredictor(
        input=FeedForwardNetBuilder(hidden_sizes=[4]),
        survival=CompetingRisksSurvivalBuilder(
            cause_modules=[ExponentialSurvivalBuilder(), ExponentialSurvivalBuilder()]
        ),
        loss=lm.FullLikelihoodLoss(),
        epochs=2,
        history=True,
    )
    predictor.train(X, event, time, test_data=(X, event, time), test_losses=test_losses)
    for _, test in predictor.train_history_:
        assert set(test) == {"BrierLoss", "BrierBatchTimesLoss(max_times=5)", "FullLikelihoodLoss(censoring_alpha=0.5)"}


def test_losses_have_no_target_argument():
    for loss_cls in [lm.FullLikelihoodLoss, lm.BrierLoss, lm.BrierBatchTimesLoss, lm.BCEBatchTimesLoss]:
        with pytest.raises(TypeError):
            loss_cls(target="all_cause")
    with pytest.raises(ValueError, match="legacy"):
        lm.FullLikelihoodLoss(gpu_mode=None)


def test_builder_builds_cause_modules_from_their_own_cause():
    rng = np.random.default_rng(0)
    time = rng.exponential(size=200)
    event = rng.integers(0, 3, size=200)
    module = CompetingRisksSurvivalBuilder(
        cause_modules=[StepExpSurvivalBuilder(breaks=4), StepExpSurvivalBuilder(breaks=4)],
        time_grid=20,
    ).get_module(event, time)

    assert module.n_causes == 2
    for k, cause_module in enumerate(module.cause_modules.values()):
        expected = StepExpSurvivalBuilder(breaks=4).get_module(event == k + 1, time)
        torch.testing.assert_close(cause_module._get_time_breaks()[0], expected._get_time_breaks()[0])
    assert module.time_grid[0] == 0 and module.time_grid[-1] == pytest.approx(time.max())


def test_builder_validation():
    time = np.ones(4)
    with pytest.raises(ValueError, match="cause modules are defined"):
        CompetingRisksSurvivalBuilder().get_module(np.array([0, 1, 2, 3]), time)
    with pytest.raises(ValueError, match="at least two"):
        CompetingRisksSurvivalBuilder(cause_modules=[WeibullSurvivalBuilder()]).get_module(None, None)
    with pytest.raises(ValueError, match="nonnegative integer"):
        WeibullSurvivalBuilder().get_module(np.array([0, -1, 1, 0]), time)
    # without outcomes, or with time_grid=None, the module builds its grid at each call
    assert CompetingRisksSurvivalBuilder(time_grid=5).get_module(None, None).time_grid is None
    assert CompetingRisksSurvivalBuilder(time_grid=None).get_module(np.array([0, 1, 2, 0]), time).time_grid is None


def test_predict_drops_the_unit_cause_axis_of_single_risk_models():
    X = np.zeros((5, 2), dtype=np.float32)
    times = np.array([0.5, 1.0, 2.0], dtype=np.float32)
    single = SurvivalSimulator(survival=WeibullSurvivalBuilder())
    competing = SurvivalSimulator(survival=CompetingRisksSurvivalBuilder())
    for mode in ["failure", "density", "hazard", "survival"]:
        assert single.predict(mode, X, times).shape == (5, 3)
        assert single.predict(mode, X, times[0]).shape == (5,)
        assert competing.predict(mode, X, times).shape == ((5, 3) if mode == "survival" else (5, 3, 2))
    assert [p.shape for p in single.predict("survival_and_density", X, times)] == [(5, 3)] * 3
    assert [p.shape for p in competing.predict("survival_and_density", X, times)] == [(5, 3), (5, 3, 2), (5, 3, 2)]


def test_predictor_fits_competing_risks_targets():
    # exponential cause modules with rates 1.0 and 0.5: cause 1 occurs first with probability 2/3
    rng = np.random.default_rng(0)
    n = 512
    X = rng.normal(size=(n, 2)).astype(np.float32)
    t1, t2 = rng.exponential(1.0, n), rng.exponential(2.0, n)
    time = np.minimum(np.minimum(t1, t2), 3.0)
    event = np.where(time == 3.0, 0, np.where(t1 < t2, 1, 2))
    y = np.array(list(zip(event, time)), dtype=[("event", "i8"), ("time", "f8")])

    predictor = SurvivalPredictor(
        input=FeedForwardNetBuilder(hidden_sizes=[8]),
        survival=CompetingRisksSurvivalBuilder(
            cause_modules=[ExponentialSurvivalBuilder(), ExponentialSurvivalBuilder()]
        ),
        loss=lm.FullLikelihoodLoss(),
        epochs=60,
        batch_size=128,
        learning_rate=0.01,
    ).fit(X, y)

    times = np.array([0.5, 1.0, 20.0], dtype=np.float32)
    cif = predictor.predict("failure", X, times)
    survival = predictor.predict("survival", X, times)
    assert cif.shape == (n, 3, 2)
    np.testing.assert_allclose(cif.sum(-1) + survival, 1.0, atol=1e-5)
    # at a large time nearly all mass is assigned, split according to the hazard ratio
    assert cif[:, -1, 0].mean() == pytest.approx(2 / 3, abs=0.07)
