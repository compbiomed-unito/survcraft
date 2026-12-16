import numpy as np
import pytest
import torch

from survcraft import adapters as ad
from survcraft import loss_modules as lm
from survcraft import survival_modules as sm


def competing_module(cause_modules=None, grid=None):
    cause_modules = cause_modules or [sm.WeibullSurvivalModule(), sm.LogNormalSurvivalModule(), sm.ExponentialSurvivalModule()]
    grid = torch.linspace(0.0, 5.0, 40) if grid is None else grid
    return sm.CompetingRisksSurvivalModule(cause_modules, grid)


def random_raw(module, n=6, dtype=torch.float32):
    return torch.randn(n, module.get_param_number(), dtype=dtype)


def test_cause_modes_have_trailing_cause_axis():
    module = competing_module()
    raw = random_raw(module)
    times = torch.tensor([0.5, 1.0, 2.0, 4.0])
    for mode in ["cif", "cs_density", "cs_hazard", "module_conditional_survival"]:
        assert module(mode, raw, times).shape == (6, 4, 3)
        assert module(mode, raw, torch.tensor(1.5)).shape == (6, 3)
    for mode in ["failure", "survival", "density", "hazard"]:
        assert module(mode, raw, times).shape == (6, 4)


def test_single_risk_modules_are_one_cause_models():
    module = sm.WeibullSurvivalModule()
    raw = random_raw(module)
    times = torch.tensor([0.5, 1.0, 2.0])
    for cause_mode, mode in [("cif", "failure"), ("cs_density", "density"),
                             ("cs_hazard", "hazard"), ("module_conditional_survival", "survival")]:
        out = module(cause_mode, raw, times)
        assert out.shape == (6, 3, 1)
        torch.testing.assert_close(out[..., 0], module(mode, raw, times))


def test_competing_identities():
    module = competing_module()
    raw = random_raw(module)
    times = torch.linspace(0.0, 6.0, 25)  # extends beyond the grid
    cif = module("cif", raw, times)
    survival = module("survival", raw, times)

    # all probability mass is either still at risk or assigned to one cause
    torch.testing.assert_close(cif.sum(-1) + survival, torch.ones_like(survival))
    assert (cif.diff(dim=1) >= -1e-7).all()
    torch.testing.assert_close(survival, module("module_conditional_survival", raw, times).prod(-1))
    torch.testing.assert_close(module("density", raw, times), module("cs_density", raw, times).sum(-1))
    torch.testing.assert_close(module("hazard", raw, times), module("cs_hazard", raw, times).sum(-1))


def test_cif_handles_unsorted_and_duplicate_times():
    module = competing_module()
    raw = random_raw(module)
    times = torch.tensor([3.0, 0.0, 1.0, 3.0, 1.0])
    cif = module("cif", raw, times)
    order = torch.tensor([1, 2, 0])  # sorted unique: 0, 1, 3
    torch.testing.assert_close(cif[:, [1, 2, 0]], module("cif", raw, times[order]))
    torch.testing.assert_close(cif[:, 0], cif[:, 3])
    assert (cif[:, 1] == 0).all()


def test_cif_is_exact_for_constant_hazards():
    # with exponential cause modules F_k(t) = h_k / h (1 - exp(-h t)), even on a coarse grid
    module = competing_module([sm.ExponentialSurvivalModule() for _ in range(3)], torch.tensor([0.0, 1.0]))
    raw = random_raw(module, dtype=torch.float64)
    times = torch.tensor([0.3, 1.7, 4.0], dtype=torch.float64)
    rates = module("cs_hazard", raw, times)  # constant in time
    total = rates.sum(-1, keepdim=True)
    expected = rates / total * (1 - torch.exp(-total * times[:, None]))
    torch.testing.assert_close(module("cif", raw.double(), times), expected)


def test_cif_solves_the_ode():
    # dF_k/dt = h_k(t) (1 - sum_j F_j(t)) = cs_density, checked by finite differences
    module = competing_module(grid=torch.linspace(0.0, 4.0, 4000, dtype=torch.float64)).double()
    raw = random_raw(module, dtype=torch.float64)
    times = torch.linspace(0.5, 3.5, 7, dtype=torch.float64)
    step = 1e-3
    cif_up = module("cif", raw, times + step)
    cif_down = module("cif", raw, times - step)
    derivative = (cif_up - cif_down) / (2 * step)
    torch.testing.assert_close(derivative, module("cs_density", raw, times), rtol=1e-3, atol=1e-4)


def test_cif_gradients_are_finite():
    module = competing_module()
    raw = random_raw(module).requires_grad_()
    module("cif", raw, torch.tensor([0.0, 0.0, 1.0, 10.0])).sum().backward()
    assert torch.isfinite(raw.grad).all()


def test_module_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="at least two"):
        sm.CompetingRisksSurvivalModule([sm.WeibullSurvivalModule()], torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError, match="time_grid"):
        sm.CompetingRisksSurvivalModule([sm.WeibullSurvivalModule()] * 2, torch.tensor([0.5, 1.0]))


def torch_model(survival_module, n_features=3):
    return ad.TorchModel(torch.nn.Linear(n_features, survival_module.get_param_number()), survival_module)


@pytest.mark.parametrize("gpu_mode", [False, True])
def test_competing_loss_equals_full_likelihood_for_one_cause(gpu_mode):
    model = torch_model(sm.WeibullSurvivalModule())
    x = torch.randn(20, 3)
    times = torch.rand(20) * 3
    events = torch.rand(20) < 0.6
    expected = lm.FullLikelihoodLoss(censoring_alpha=0.7, gpu_mode=gpu_mode)(model, x, events, times)
    loss = lm.FullLikelihoodLoss(target="module_conditional", censoring_alpha=0.7, gpu_mode=gpu_mode)
    torch.testing.assert_close(loss(model, x, events, times), expected)
    torch.testing.assert_close(loss(model, x, events.long(), times), expected)


@pytest.mark.parametrize("gpu_mode", [False, True])
def test_competing_loss_matches_manual_likelihood(gpu_mode):
    model = torch_model(competing_module())
    x = torch.randn(30, 3)
    times = torch.rand(30) * 3
    events = torch.randint(0, 4, (30,))

    idx = torch.arange(30)
    cs_density = model("cs_density", x, times)[idx, idx]  # (n, K)
    survival = model("survival", x, times)[idx, idx]
    observed = events > 0
    log_lik = torch.where(
        observed,
        torch.log(cs_density[idx, (events - 1).clamp_min(0)]),
        0.5 * torch.log(survival),
    )
    expected = -log_lik.mean()
    loss = lm.FullLikelihoodLoss(target="module_conditional", censoring_alpha=0.5, gpu_mode=gpu_mode)
    torch.testing.assert_close(loss(model, x, events, times), expected)


def competing_target(event, time):
    return np.array(list(zip(event, time)), dtype=[("event", "i8"), ("time", "f8")])


def test_predictor_rejects_codes_beyond_causes():
    # the losses do not check codes (it would need a readback per batch): the
    # predictor checks them once, also on warm starts and on test data
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 2)).astype(np.float32)
    time = rng.exponential(size=40)
    predictor = ad.SurvivalPredictor(
        input=ad.FeedForwardNetAdapter(hidden_sizes=[4]),
        survival=ad.CompetingRisksSurvivalAdapter(
            cause_modules=[ad.ExponentialSurvivalAdapter(), ad.ExponentialSurvivalAdapter()]
        ),
        loss=lm.FullLikelihoodLoss(target="module_conditional"),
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
    # the former single-risk BrierLoss: failure probabilities at unique event times
    grid = torch.unique(times[events] if events.any() else times)
    preds = model("failure", x, grid)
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
    torch.testing.assert_close(lm.BrierLoss(gpu_mode=gpu_mode)(model, x, events, times), expected)
    # with one cause the module_conditional target reads any code as the event
    loss = lm.BrierLoss("module_conditional", gpu_mode=gpu_mode)
    torch.testing.assert_close(loss(model, x, events, times), expected)
    torch.testing.assert_close(loss(model, x, events.long(), times), expected)
    # without events the grid falls back to all unique observed times
    none = torch.zeros(20, dtype=torch.bool)
    torch.testing.assert_close(lm.BrierLoss(gpu_mode=gpu_mode)(model, x, none, times),
                               reference_brier(model, x, none, times))


def test_competing_brier_matches_manual_loop():
    model = torch_model(competing_module())
    x = torch.randn(25, 3)
    times = torch.rand(25) * 3
    events = torch.randint(0, 4, (25,))
    utimes = torch.unique(times[events > 0])
    S = model("module_conditional_survival", x, utimes)  # (n, T, K)

    total, count = 0.0, 0
    for i in range(len(times)):
        for j, t in enumerate(utimes):
            if times[i] > t:  # still at risk: every module-conditional survival should be 1
                total += ((1 - S[i, j]) ** 2).sum()
                count += S.shape[-1]
            elif events[i] > 0:  # event of cause k: only S_k should be 0
                total += S[i, j, events[i] - 1] ** 2
                count += 1
    expected = total / count
    torch.testing.assert_close(lm.BrierLoss("module_conditional")(model, x, events, times), expected)


def test_competing_brier_gradients():
    model = torch_model(competing_module())
    x, times = torch.randn(30, 3), torch.rand(30) * 3
    events = torch.randint(0, 4, (30,))
    loss = lm.BrierLoss("module_conditional")(model, x, events, times)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def competing_batch(n=30, seed=0):
    torch.manual_seed(seed)
    return torch.randn(n, 3), torch.rand(n) * 3, torch.randint(0, 4, (n,))


def test_check_survival_outcomes_targets():
    times = torch.rand(4)
    codes = torch.tensor([0, 2, 1, 0], dtype=torch.int32)
    flags = torch.tensor([False, True, True, False])
    assert lm.check_survival_outcomes(codes, times).dtype is torch.bool
    for target in ["cif", "module_conditional"]:
        assert torch.equal(lm.check_survival_outcomes(codes, times, target), codes.long())
        assert torch.equal(lm.check_survival_outcomes(flags, times, target), flags.long())
    with pytest.raises(ValueError, match="target"):
        lm.check_survival_outcomes(codes, times, "foo")
    with pytest.raises(ValueError, match="target"):
        lm.BrierBatchTimesLoss(target="foo")


@pytest.mark.parametrize("criterion", ["brier", "bce"])
@pytest.mark.parametrize("target", ["module_conditional", "cif"])
@pytest.mark.parametrize("gpu_mode", [False, True])
def test_competing_classification_matches_manual_loop(criterion, target, gpu_mode):
    model = torch_model(competing_module())
    x, times, events = competing_batch()
    grid = torch.tensor([0.3, 1.0, 1.7, 2.5])
    mode = "module_conditional_survival" if target == "module_conditional" else "cif"
    p = model(mode, x, grid)  # (n, T, K)

    def term(prob, label):
        if criterion == "brier":
            return (prob - label) ** 2
        return -torch.log(prob) if label else -torch.log(1 - prob)

    terms = []
    for i in range(len(times)):
        for j, u in enumerate(grid):
            for k in range(p.shape[-1]):
                d = events[i].item()
                if target == "module_conditional":
                    # survives every cause module while at risk, only cause d is observed afterwards
                    if times[i] > u:
                        terms.append(term(p[i, j, k], 1))
                    elif d == k + 1:
                        terms.append(term(p[i, j, k], 0))
                else:
                    # the CIF of cause k is 1 after an event of cause k, 0 after any other event
                    if times[i] > u:
                        terms.append(term(p[i, j, k], 0))
                    elif d > 0:
                        terms.append(term(p[i, j, k], int(d == k + 1)))
    expected = torch.stack(terms).mean()

    base = lm.BrierBatchTimesLoss if criterion == "brier" else lm.BCEBatchTimesLoss

    class Fixed(lm.ClassificationFixedTimesLoss):
        get_classification_loss = staticmethod(base.get_classification_loss)

    loss = Fixed(grid, gpu_mode=gpu_mode, target=target)
    torch.testing.assert_close(loss(model, x, events, times), expected)


@pytest.mark.parametrize("target", ["module_conditional", "cif"])
def test_competing_classification_paths_match(target):
    model = torch_model(competing_module())
    x, times, events = competing_batch()
    values, grads = [], []
    for gpu_mode in [False, True]:
        loss = lm.BCEBatchTimesLoss(max_times=10, gpu_mode=gpu_mode, target=target)
        value = loss(model, x, events, times)
        values.append(value)
        grads.append(torch.autograd.grad(value, tuple(model.parameters())))
    torch.testing.assert_close(values[0], values[1])
    for a, b in zip(*grads):
        assert a.isfinite().all()
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("target", ["module_conditional", "cif", "all_cause"])
def test_single_cause_targets_reproduce_all_cause_objective(target):
    model = torch_model(sm.WeibullSurvivalModule())
    x, times = torch.randn(20, 3), torch.rand(20) * 3
    codes = torch.randint(0, 3, (20,))  # several codes on a one-cause model: any event
    for loss_cls in [lm.BrierBatchTimesLoss, lm.BCEBatchTimesLoss]:
        expected = loss_cls(target="all_cause")(model, x, codes > 0, times)
        torch.testing.assert_close(loss_cls(target=target)(model, x, codes, times), expected)
    torch.testing.assert_close(
        lm.BrierLoss(target)(model, x, codes, times), lm.BrierLoss()(model, x, codes, times))


def test_brier_is_an_uncapped_batch_times_brier():
    model = torch_model(competing_module())
    x, times, events = competing_batch()
    for target in ["module_conditional", "cif", "all_cause"]:
        expected = lm.BrierBatchTimesLoss(max_times=None, unique_times=True, target=target)(model, x, events, times)
        torch.testing.assert_close(lm.BrierLoss(target)(model, x, events, times), expected)
    # max_times=None keeps every candidate time
    assert len(lm.BrierBatchTimesLoss(max_times=None).get_times(events > 0, times)) == int((events > 0).sum())


def test_module_conditional_masked_path_has_no_dynamic_indexing():
    model = torch_model(competing_module())
    x, times, events = competing_batch()
    loss = lm.BrierBatchTimesLoss(max_times=10, only_event_times=False, gpu_mode=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        loss(model, x, events, times, check_divergence="no").backward()
    assert "aten::nonzero" not in {e.key for e in prof.key_averages()}


@pytest.mark.parametrize("gpu_mode", [False, True])
def test_competing_likelihood_reads_any_code_as_the_event_of_a_single_cause(gpu_mode):
    # direct calls bypass the adapter: codes > 1 on a one-cause model must not index past it
    model = torch_model(sm.WeibullSurvivalModule())
    x, times = torch.randn(20, 3), torch.rand(20) * 3
    codes = torch.randint(0, 3, (20,))
    loss = lm.FullLikelihoodLoss(target="module_conditional", gpu_mode=gpu_mode)
    torch.testing.assert_close(loss(model, x, codes, times), loss(model, x, codes > 0, times))


def test_predictor_collapses_codes_for_single_cause_models():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 2)).astype(np.float32)
    event, time = rng.integers(0, 3, size=40), rng.exponential(size=40)
    predictor = ad.SurvivalPredictor(
        input=ad.FeedForwardNetAdapter(hidden_sizes=[4]),
        survival=ad.WeibullSurvivalAdapter(),
        loss=lm.FullLikelihoodLoss(target="module_conditional") + lm.BrierLoss("module_conditional"),
        epochs=1,
    )
    predictor.fit(X, competing_target(event, time), X, competing_target(event, time))
    assert predictor._prepare_cause_codes(event, "event").dtype == np.bool_
    np.testing.assert_array_equal(predictor._prepare_cause_codes(event, "event"), event > 0)


def test_history_keys_describe_non_default_objective_arguments():
    assert lm.BrierLoss().history_key() == "BrierLoss"
    assert lm.BrierLoss(gpu_mode=True).history_key() == "BrierLoss"  # same value, same key
    assert lm.BrierLoss("module_conditional").history_key() == "BrierLoss(target='module_conditional')"
    assert lm.BrierBatchTimesLoss(max_times=8, target="all_cause").history_key() == \
        "BrierBatchTimesLoss(max_times=8, target='all_cause')"
    assert lm.FullLikelihoodLoss(0.5).history_key() == "FullLikelihoodLoss(censoring_alpha=0.5)"
    assert lm.PartialLikelihoodLoss().history_key() == "PartialLikelihoodLoss"  # float32 buffer at default
    combination = lm.FullLikelihoodLoss(target="module_conditional") + 0.1 * lm.BrierLoss("cif")
    assert combination.history_key() == "1 * FullLikelihoodLoss(target='module_conditional') + 0.1 * BrierLoss(target='cif')"


def test_history_keeps_losses_with_different_targets():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 2)).astype(np.float32)
    event, time = rng.integers(0, 3, size=60), rng.exponential(size=60)
    test_losses = [lm.BrierLoss(), lm.BrierLoss("module_conditional"), lm.BrierLoss("cif")]
    predictor = ad.SurvivalPredictor(
        input=ad.FeedForwardNetAdapter(hidden_sizes=[4]),
        survival=ad.CompetingRisksSurvivalAdapter(
            cause_modules=[ad.ExponentialSurvivalAdapter(), ad.ExponentialSurvivalAdapter()]
        ),
        loss=lm.FullLikelihoodLoss(target="module_conditional"),
        epochs=2,
        history=True,
    )
    predictor.train(X, event, time, test_data=(X, event, time), test_losses=test_losses)
    for _, test in predictor.train_history_:
        assert set(test) == {"BrierLoss", "BrierLoss(target='module_conditional')", "BrierLoss(target='cif')"}


def test_likelihood_targets_are_validated():
    with pytest.raises(ValueError, match="'module_conditional' target"):
        lm.FullLikelihoodLoss(target="cif")  # same likelihood as "module_conditional"
    with pytest.raises(ValueError, match="target"):
        lm.FullLikelihoodLoss(target="foo")
    with pytest.raises(ValueError, match="legacy"):
        lm.FullLikelihoodLoss(gpu_mode=None, target="module_conditional")
    assert lm.FullLikelihoodLoss().target == "all_cause"


def test_single_risk_losses_use_all_cause_indicator():
    model = torch_model(sm.WeibullSurvivalModule())
    x, times = torch.randn(20, 3), torch.rand(20) * 3
    codes = torch.randint(0, 3, (20,))
    for loss in [lm.FullLikelihoodLoss(), lm.PartialLikelihoodLoss(), lm.BrierLoss()]:
        torch.testing.assert_close(loss(model, x, codes, times), loss(model, x, codes > 0, times))


def test_adapter_builds_cause_modules_from_their_own_cause():
    rng = np.random.default_rng(0)
    time = rng.exponential(size=200)
    event = rng.integers(0, 3, size=200)
    module = ad.CompetingRisksSurvivalAdapter(
        cause_modules=[ad.StepExpSurvivalAdapter(breaks=4), ad.StepExpSurvivalAdapter(breaks=4)],
        time_grid=20,
    ).get_module(event, time)

    assert module.n_causes == 2
    for k, cause_module in enumerate(module.cause_modules.values()):
        expected = ad.StepExpSurvivalAdapter(breaks=4).get_module(event == k + 1, time)
        torch.testing.assert_close(cause_module._get_time_breaks()[0], expected._get_time_breaks()[0])
    assert module.time_grid[0] == 0 and module.time_grid[-1] == pytest.approx(time.max())


def test_adapter_validation():
    time = np.ones(4)
    with pytest.raises(ValueError, match="cause modules are defined"):
        ad.CompetingRisksSurvivalAdapter().get_module(np.array([0, 1, 2, 3]), time)
    with pytest.raises(ValueError, match="at least two"):
        ad.CompetingRisksSurvivalAdapter(cause_modules=[ad.WeibullSurvivalAdapter()]).get_module(None, None)
    with pytest.raises(ValueError, match="nonnegative integer"):
        ad.WeibullSurvivalAdapter().get_module(np.array([0, -1, 1, 0]), time)
    # without outcomes the grid falls back to linspace(0, 1, n)
    module = ad.CompetingRisksSurvivalAdapter(time_grid=5).get_module(None, None)
    torch.testing.assert_close(module.time_grid, torch.linspace(0, 1, 5))


def test_predictor_fits_competing_risks_targets():
    # module-conditional exponential rates 1.0 and 0.5: cause 1 occurs first with probability 2/3
    rng = np.random.default_rng(0)
    n = 512
    X = rng.normal(size=(n, 2)).astype(np.float32)
    t1, t2 = rng.exponential(1.0, n), rng.exponential(2.0, n)
    time = np.minimum(np.minimum(t1, t2), 3.0)
    event = np.where(time == 3.0, 0, np.where(t1 < t2, 1, 2))
    y = np.array(list(zip(event, time)), dtype=[("event", "i8"), ("time", "f8")])

    predictor = ad.SurvivalPredictor(
        input=ad.FeedForwardNetAdapter(hidden_sizes=[8]),
        survival=ad.CompetingRisksSurvivalAdapter(
            cause_modules=[ad.ExponentialSurvivalAdapter(), ad.ExponentialSurvivalAdapter()]
        ),
        loss=lm.FullLikelihoodLoss(target="module_conditional"),
        epochs=60,
        batch_size=128,
        learning_rate=0.01,
    ).fit(X, y)

    times = np.array([0.5, 1.0, 20.0], dtype=np.float32)
    cif = predictor.predict("cif", X, times)
    survival = predictor.predict("survival", X, times)
    assert cif.shape == (n, 3, 2)
    np.testing.assert_allclose(cif.sum(-1) + survival, 1.0, atol=1e-5)
    # at a large time nearly all mass is assigned, split according to the hazard ratio
    assert cif[:, -1, 0].mean() == pytest.approx(2 / 3, abs=0.07)
