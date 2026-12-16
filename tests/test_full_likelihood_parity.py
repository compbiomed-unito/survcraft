"""Compare the two FullLikelihoodLoss paths with an explicit formula, and their log edge cases."""
import math

import pytest
import torch

from survcraft import adapters as ad, loss_modules as lm, survival_modules as sm


PATHS = {"cpu": False, "gpu": True}


def evaluate_paths(model, x, events, times, censoring_alpha=1.0):
    return {
        name: lm.FullLikelihoodLoss(censoring_alpha, gpu_mode=mode)(
            model, x, events, times, check_divergence="no")
        for name, mode in PATHS.items()
    }


def explicit_likelihood(model, x, events, times, censoring_alpha=1.0):
    """Independent oracle: groups evaluated separately, plain logs, mean over the batch."""
    density = torch.diagonal(model("density", x[events], times[events]))
    survival = torch.diagonal(model("survival", x[~events], times[~events]))
    return -(density.log().sum() + censoring_alpha * survival.log().sum()) / len(x)


@pytest.mark.parametrize("module_cls", [
    sm.ExponentialSurvivalModule, sm.WeibullSurvivalModule, sm.LogNormalSurvivalModule,
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("event_values", [
    [True, False, True, False, True, False, False],
    [True] * 7,
    [False] * 7,
], ids=["mixed", "all-events", "all-censored"])
@pytest.mark.parametrize("censoring_alpha", [0.0, 0.7, 1.0])
def test_full_likelihood_paths_agree_for_regular_predictions(module_cls, dtype, event_values, censoring_alpha):
    module = module_cls().to(dtype)
    x = torch.linspace(-0.4, 0.4, 7 * module.get_param_number(), dtype=dtype).reshape(7, -1)
    events = torch.tensor(event_values)
    times = torch.linspace(0.5, 2.0, 7, dtype=dtype)
    model = ad.TorchModel(torch.nn.Identity(), module)
    # Stay above the log floor, where safe_log is the plain logarithm.
    for mode, mask in [("density", events), ("survival", ~events)]:
        probs = torch.diagonal(model(mode, x[mask], times[mask]))
        assert (probs >= 1e-12).all() and probs.isfinite().all()
    expected = explicit_likelihood(model, x, events, times, censoring_alpha)
    for value in evaluate_paths(model, x, events, times, censoring_alpha).values():
        assert value.isfinite()
        torch.testing.assert_close(value, expected)


def fixed_probabilities(mode, x, times, *, check_divergence):
    """Return specified probabilities, independent of prediction mode/time.

    Serves shared times (n_times,) and per-sample times (n, m) alike."""
    return x.expand(-1, times.shape[-1])


@pytest.mark.parametrize("probabilities,expected", [
    # zero and below-floor probabilities are penalized at the floor
    ([0.0] * 4, -math.log(1e-12)),
    ([1e-20] * 4, -math.log(1e-12)),
    # NaN is not hidden: the loss is non-finite and the divergence policy reports it
    ([float("nan"), 0.5, 0.25, 0.5], float("nan")),
], ids=["zero", "below-floor", "nan-in-event-group"])
def test_full_likelihood_log_edge_cases(probabilities, expected):
    x = torch.tensor(probabilities, dtype=torch.float64).reshape(-1, 1)
    values = evaluate_paths(fixed_probabilities, x, torch.tensor([True, False, True, False]),
                            torch.arange(1., 5., dtype=x.dtype))
    for value in values.values():
        torch.testing.assert_close(value, x.new_tensor(expected), equal_nan=True)


def test_full_likelihood_whole_batch_path_changes_training_batch_norm_values():
    # Separate event/censor groups have different statistics from the full batch.
    model = ad.TorchModel(torch.nn.BatchNorm1d(1, affine=False, track_running_stats=False),
                          sm.ExponentialSurvivalModule()).train()
    x = torch.arange(-3., 4.).reshape(-1, 1)
    events = torch.tensor([True, True, True, False, False, False, False])
    times = torch.linspace(0.5, 2., 7)
    values = evaluate_paths(model, x, events, times)
    expected = explicit_likelihood(model, x, events, times)  # groups evaluated separately
    torch.testing.assert_close(values["cpu"], expected)
    assert not torch.isclose(values["gpu"], expected)


def test_gpu_mode_must_be_boolean():
    with pytest.raises(ValueError, match="legacy reference path"):
        lm.FullLikelihoodLoss(gpu_mode=None)
    with pytest.raises(ValueError, match="True or False"):
        lm.FullLikelihoodLoss(gpu_mode="yes")


@pytest.mark.parametrize("target", ["all_cause", "module_conditional"])
def test_gpu_path_has_no_dynamic_indexing(target):
    model = ad.TorchModel(torch.nn.Linear(3, 2), sm.WeibullSurvivalModule())
    x, times = torch.randn(16, 3), torch.rand(16) + 0.1
    events = torch.arange(16) % 3 > 0
    loss = lm.FullLikelihoodLoss(gpu_mode=True, target=target)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        loss(model, x, events, times, check_divergence="no").backward()
    assert "aten::nonzero" not in {e.key for e in prof.key_averages()}


@pytest.mark.parametrize("module_cls", [
    sm.ExponentialSurvivalModule, sm.WeibullSurvivalModule, sm.StepExpSurvivalModule,
], ids=lambda c: c.__name__)
@pytest.mark.parametrize("gpu", [False, True], ids=["cpu", "gpu"])
@pytest.mark.parametrize("censoring_alpha", [0.0, 0.7])
def test_parallelized_matches_standard_fll(module_cls, gpu, censoring_alpha):
    # One joint call gives the same loss and the same gradients as two calls.
    torch.manual_seed(0)
    module = (module_cls(breaks=torch.tensor([0.0, 0.5, 1.0, 2.0])) if module_cls is sm.StepExpSurvivalModule
              else module_cls()).double()
    net = torch.nn.Linear(3, module.get_param_number()).double()
    model = ad.TorchModel(net, module)
    x = torch.randn(9, 3, dtype=torch.float64)
    events = torch.arange(9) % 3 > 0
    times = torch.rand(9, dtype=torch.float64) * 2 + 0.1

    values, grads = [], []
    for fn in (lm.compute_standard_fll, lm.compute_standard_fll_parallelized):
        net.zero_grad()
        value = fn(model, x, events, times, gpu, censoring_alpha)
        value.backward()
        values.append(value.detach())
        grads.append([p.grad.clone() for p in net.parameters()])
    torch.testing.assert_close(values[0], values[1])
    for g0, g1 in zip(*grads):
        torch.testing.assert_close(g0, g1)


class JointFixedProbabilities:
    """Joint-mode stand-in returning given probabilities as both outputs."""
    def __call__(self, mode, x, times, *, check_divergence):
        values = x.expand(-1, times.shape[-1])
        return (values, values) if mode == "survival_and_density" else values


def test_parallelized_non_finite_handling_matches():
    # a NaN prediction for sample 0 (event) propagates to the loss on both paths
    x = torch.tensor([[float("nan")], [0.5], [0.25], [0.5]], dtype=torch.float64)
    events = torch.tensor([True, False, True, False])
    times = torch.arange(1., 5., dtype=x.dtype)
    model = JointFixedProbabilities()
    expected = lm.compute_standard_fll(model, x, events, times, True, 1.0)
    actual = lm.compute_standard_fll_parallelized(model, x, events, times, True, 1.0)
    assert expected.isnan() and actual.isnan()


def test_torch_model_checks_each_joint_output():
    # the divergence report names the offending element of the pair
    class BadDensity(sm.ExponentialSurvivalModule):
        def survival_and_density(self, params, times):
            survival, density = super().survival_and_density(params, times)
            return survival, density.clone().fill_(float("nan"))

    model = ad.TorchModel(torch.nn.Identity(), BadDensity())
    with pytest.raises(Exception, match=r"survival_and_density\[density\]"):
        model("survival_and_density", torch.zeros(2, 1), torch.ones(2, 1), check_divergence="raise")


def competing_risks_module():
    return sm.CompetingRisksSurvivalModule(
        [sm.WeibullSurvivalModule(), sm.ExponentialSurvivalModule()], time_grid=torch.linspace(0, 3, 31))


@pytest.mark.parametrize("module_factory,gpu,expected", [
    (sm.WeibullSurvivalModule, True, True),       # one network pass instead of two
    (sm.WeibullSurvivalModule, False, False),     # no shared work: 2n vs n evaluations
    (lambda: sm.StepExpSurvivalModule(breaks=torch.tensor([0.0, 1.0, 2.0])), True, False),  # fallback
    (competing_risks_module, False, False),       # shared S_k does not pay for 2n rows
    (competing_risks_module, True, True),
    (lambda: type("GridSolve", (sm.WeibullSurvivalModule,), {"prefer_joint_call": True})(), False, True),
], ids=["weibull-gpu", "weibull-cpu", "stepexp-gpu", "cr-cpu", "cr-gpu", "flagged-cpu"])
def test_auto_joint_call_decision(module_factory, gpu, expected):
    model = ad.TorchModel(torch.nn.Identity(), module_factory())
    assert lm._use_parallelized_standard_fll(model, gpu) is expected


@pytest.mark.parametrize("gpu", [False, True])
def test_auto_joint_call_keeps_two_calls_for_plain_callables(gpu):
    assert lm._use_parallelized_standard_fll(fixed_probabilities, gpu) is False


@pytest.mark.parametrize("module_factory", [sm.WeibullSurvivalModule, competing_risks_module],
                         ids=["weibull", "competing-risks"])
@pytest.mark.parametrize("gpu", [False, True])
def test_full_likelihood_joint_call_options_agree(module_factory, gpu, monkeypatch):
    torch.manual_seed(0)
    module = module_factory().double()
    model = ad.TorchModel(torch.nn.Linear(3, module.get_param_number()).double(), module)
    x = torch.randn(10, 3, dtype=torch.float64)
    events = torch.arange(10) % 3 > 0
    times = torch.rand(10, dtype=torch.float64) * 2 + 0.1

    # record which path each option takes
    calls = []
    for name in ("compute_standard_fll", "compute_standard_fll_parallelized"):
        original = getattr(lm, name)
        monkeypatch.setattr(lm, name, lambda *a, _f=original, _n=name, **k: calls.append(_n) or _f(*a, **k))

    values = {}
    for option in ("auto", True, False):
        calls.clear()
        values[option] = lm.FullLikelihoodLoss(gpu_mode=gpu, joint_call=option)(model, x, events, times)
        expected_path = lm._use_parallelized_standard_fll(model, gpu) if option == "auto" else option
        assert calls == ["compute_standard_fll_parallelized" if expected_path else "compute_standard_fll"]
    torch.testing.assert_close(values[True], values[False])
    torch.testing.assert_close(values["auto"], values[False])


def test_joint_call_validation_and_history_key():
    for bad in (1, 0, None, "yes"):
        with pytest.raises(ValueError, match="joint_call"):
            lm.FullLikelihoodLoss(joint_call=bad)
    # an evaluation strategy, not part of the objective
    assert lm.FullLikelihoodLoss(joint_call=False).history_key() == lm.FullLikelihoodLoss().history_key()
