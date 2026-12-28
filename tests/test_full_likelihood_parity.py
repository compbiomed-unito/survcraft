"""Compare the two FullLikelihoodLoss paths with explicit formulas, and their log edge cases."""
import math

import pytest
import torch

from survcraft.model import TorchModel
from survcraft import losses as lm, survival as sm
from survcraft.survival.modes import TIME_MODES


PATHS = {"cpu": False, "gpu": True}


def evaluate_paths(model, x, events, times, censoring_alpha=1.0):
    return {
        name: lm.FullLikelihoodLoss(censoring_alpha, gpu_mode=mode)(
            model, x, events, times, check_divergence="no")
        for name, mode in PATHS.items()
    }


def explicit_likelihood(model, x, events, times, censoring_alpha=1.0):
    """Independent oracle in the density form f = h S: groups evaluated separately, plain logs."""
    density = torch.diagonal(model("density", x[events], times[events])[..., 0])
    survival = torch.diagonal(model("survival", x[~events], times[~events]))
    return -(density.log().sum() + censoring_alpha * survival.log().sum()) / len(x)


def explicit_hazard_likelihood(model, x, events, times, censoring_alpha=1.0):
    """Oracle evaluated like the cpu path: S on the whole batch, h on the event group."""
    survival = torch.diagonal(model("survival", x, times))
    hazard = torch.diagonal(model("hazard", x[events], times[events])[..., 0])
    weight = torch.where(events, 1.0, censoring_alpha)
    return -(hazard.log().sum() + (weight * survival.log()).sum()) / len(x)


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
    model = TorchModel(torch.nn.Identity(), module)
    # Stay above the log floor, where safe_log is the plain logarithm.
    for mode, mask in [("hazard", events), ("survival", torch.ones_like(events))]:
        probs = torch.diagonal(model(mode, x[mask], times[mask]).reshape(mask.sum(), mask.sum()))
        assert (probs >= 1e-12).all() and probs.isfinite().all()
    expected = explicit_likelihood(model, x, events, times, censoring_alpha)
    for value in evaluate_paths(model, x, events, times, censoring_alpha).values():
        assert value.isfinite()
        torch.testing.assert_close(value, expected)


class FixedProbabilities(sm.BaseSurvivalModule):
    """Use the raw parameter as survival and hazard, independent of time.

    Its log modes are the base defaults, so the loss sees their floor."""
    per_sample_modes = TIME_MODES

    def __init__(self):
        super().__init__([sm.FreeParameter("p")])

    def survival(self, params, times):
        return params["p"].expand(*params["p"].shape[:-1], times.shape[-1])

    hazard = survival


def fixed_probabilities(mode, x, times, *, check_divergence):
    """Evaluate FixedProbabilities, keeping NaN and out-of-range values as given."""
    return FixedProbabilities()(mode, x, times)


@pytest.mark.parametrize("probabilities,expected", [
    # zero and below-floor values are penalized at the floor of the default
    # log modes: twice (h and S)
    # for the two events, once (S) for the two censored samples
    ([0.0] * 4, -1.5 * math.log(1e-12)),
    ([1e-20] * 4, -1.5 * math.log(1e-12)),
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
    # The event group has different statistics from the full batch.
    model = TorchModel(torch.nn.BatchNorm1d(1, affine=False, track_running_stats=False),
                          sm.ExponentialSurvivalModule()).train()
    x = torch.arange(-3., 4.).reshape(-1, 1)
    events = torch.tensor([True, True, True, False, False, False, False])
    times = torch.linspace(0.5, 2., 7)
    values = evaluate_paths(model, x, events, times)
    expected = explicit_hazard_likelihood(model, x, events, times)  # hazard on the event group only
    torch.testing.assert_close(values["cpu"], expected)
    assert not torch.isclose(values["gpu"], expected)


def test_gpu_mode_must_be_boolean():
    with pytest.raises(ValueError, match="legacy reference path"):
        lm.FullLikelihoodLoss(gpu_mode=None)
    with pytest.raises(ValueError, match="True or False"):
        lm.FullLikelihoodLoss(gpu_mode="yes")


def competing_risks_module():
    return sm.CompetingRisksSurvivalModule(
        [sm.WeibullSurvivalModule(), sm.ExponentialSurvivalModule()], time_grid=torch.linspace(0, 3, 31))


@pytest.mark.parametrize("module_factory", [sm.WeibullSurvivalModule, competing_risks_module],
                         ids=["weibull", "competing-risks"])
def test_gpu_path_has_no_dynamic_indexing(module_factory):
    module = module_factory()
    model = TorchModel(torch.nn.Linear(3, module.get_param_number()), module)
    x, times = torch.randn(16, 3), torch.rand(16) + 0.1
    events = torch.arange(16) % 3
    loss = lm.FullLikelihoodLoss(gpu_mode=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        loss(model, x, events, times, check_divergence="no").backward()
    assert "aten::nonzero" not in {e.key for e in prof.key_averages()}


def test_torch_model_checks_each_joint_output():
    # the divergence report names the offending element of the triple
    class BadDensity(sm.ExponentialSurvivalModule):
        def survival_and_density(self, params, times):
            survival, density, hazard = super().survival_and_density(params, times)
            return survival, density.clone().fill_(float("nan")), hazard

    model = TorchModel(torch.nn.Identity(), BadDensity())
    with pytest.raises(Exception, match=r"survival_and_density\[density\]"):
        model("survival_and_density", torch.zeros(2, 1), torch.ones(2, 1), check_divergence="raise")
