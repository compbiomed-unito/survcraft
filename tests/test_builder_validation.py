import numpy as np
import pytest
import torch
from sklearn.base import clone

from survcraft.builders import (
    AcceleratedFailureTimeSurvivalBuilder,
    BaseInputBuilder,
    BaseSurvivalBuilder,
    ExponentialSurvivalBuilder,
    FeedForwardNetBuilder,
    FractalNoiseSurvivalBuilder,
    InverseGaussianSurvivalBuilder,
    LevySurvivalBuilder,
    LinearFunctionInputBuilder,
    LogNormalSurvivalBuilder,
    MixtureSurvivalBuilder,
    ProportionalHazardSurvivalBuilder,
    StepExpSurvivalBuilder,
    WeibullSurvivalBuilder,
)
from survcraft.estimators import SurvivalPredictor
from survcraft.model import TorchModel
from survcraft import survival as sm
from survcraft.survival.modes import CAUSE_MODES


COMPOSITE_BUILDERS = [
    ProportionalHazardSurvivalBuilder,
    AcceleratedFailureTimeSurvivalBuilder,
    MixtureSurvivalBuilder,
]


@pytest.mark.parametrize("base_class", [BaseInputBuilder, BaseSurvivalBuilder])
def test_base_builders_are_abstract(base_class):
    with pytest.raises(TypeError, match="abstract.*module_class"):
        base_class()

    class MissingModuleBuilder(base_class):
        pass

    with pytest.raises(TypeError, match="abstract.*module_class"):
        MissingModuleBuilder()


@pytest.mark.parametrize("builder_class", [
    LinearFunctionInputBuilder,
    FeedForwardNetBuilder,
    ExponentialSurvivalBuilder,
    StepExpSurvivalBuilder,
])
def test_module_class_attribute_satisfies_abstract_contract(builder_class):
    builder = clone(builder_class())
    assert isinstance(builder.module_class, type)
    assert issubclass(builder.module_class, torch.nn.Module)
    assert "module_class" not in builder.get_params()


@pytest.mark.parametrize("builder_class", COMPOSITE_BUILDERS)
@pytest.mark.parametrize("use_data", [False, True])
def test_default_baselines_construct_and_predict(builder_class, use_data):
    builder = builder_class()
    event = np.ones(20, dtype=bool) if use_data else None
    time = np.linspace(0.1, 2, 20) if use_data else None
    module = clone(builder).get_module(event, time).eval()
    raw = torch.zeros(3, module.get_param_number())
    survival = module("survival", raw, torch.tensor([0.0, 0.5, 2.0]))
    assert survival.shape == (3, 3)
    assert torch.isfinite(survival).all()
    assert torch.all(survival[:, 1:] <= survival[:, :-1])
    torch.testing.assert_close(survival[:, 0], torch.ones(3))


def test_default_baselines_are_independent():
    for builder_class in COMPOSITE_BUILDERS:
        first, second = builder_class(), builder_class()
        if builder_class is MixtureSurvivalBuilder:
            assert len(first.baselines) == 3
            assert len({id(b) for b in first.baselines + second.baselines}) == 6
        else:
            assert first.baseline is not second.baseline


@pytest.mark.parametrize("builder_class", COMPOSITE_BUILDERS[:2])
def test_default_baseline_parameters_are_trainable(builder_class):
    module = builder_class(baseline=ExponentialSurvivalBuilder()).get_module(None, None)
    assert isinstance(module.baseline_params, torch.nn.Parameter)
    raw = torch.zeros(2, module.get_param_number(), requires_grad=True)
    module("survival", raw, torch.tensor([0.5, 2.0])).sum().backward()
    assert torch.isfinite(module.baseline_params.grad).all()
    assert torch.isfinite(raw.grad).all()


@pytest.mark.parametrize("builder_class", COMPOSITE_BUILDERS[:2])
@pytest.mark.parametrize("baseline_params", [[0.5], np.array([0.5], dtype=np.float64)])
def test_fixed_baseline_parameters_control_predictions(builder_class, baseline_params):
    module = builder_class(
        baseline=ExponentialSurvivalBuilder(), baseline_params=baseline_params
    ).get_module(None, None).eval()
    torch.testing.assert_close(module.baseline_params, torch.tensor([0.5]))
    assert not module.baseline_params.requires_grad
    assert all(p is not module.baseline_params for p in module.parameters())
    raw = torch.tensor([[-1.0], [0.5]], requires_grad=True)
    times = torch.tensor([0.0, 0.5, 2.0])
    rate = torch.nn.functional.softplus(torch.tensor(0.5))
    relative_risk = torch.nn.functional.softplus(raw)
    survival = module("survival", raw, times)
    torch.testing.assert_close(survival, torch.exp(-rate * relative_risk * times))
    survival.sum().backward()
    assert torch.isfinite(raw.grad).all()


@pytest.mark.parametrize("builder_class", COMPOSITE_BUILDERS[:2])
@pytest.mark.parametrize("baseline_params", [0.5, [], [0.5, 1.0], [[0.5]]])
def test_invalid_baseline_parameter_shape_rejected(builder_class, baseline_params):
    with pytest.raises(ValueError, match="bad baseline_params shape"):
        builder_class(
            baseline=ExponentialSurvivalBuilder(), baseline_params=baseline_params
        ).get_module(None, None)


@pytest.mark.parametrize("baselines", [[], (), [ExponentialSurvivalBuilder()], (ExponentialSurvivalBuilder(),)])
def test_mixture_requires_at_least_two_components(baselines):
    with pytest.raises(ValueError, match="baselines.*at least two"):
        MixtureSurvivalBuilder(baselines=baselines).get_module(None, None)


@pytest.mark.parametrize("sequence_class", [list, tuple])
def test_two_component_mixture_matches_weighted_baselines(sequence_class):
    baseline = ExponentialSurvivalBuilder().get_module(None, None)
    mixture = MixtureSurvivalBuilder(baselines=sequence_class([
        ExponentialSurvivalBuilder(), ExponentialSurvivalBuilder()
    ])).get_module(None, None)
    times = torch.tensor([0.0, 0.5, 2.0])
    logits = torch.tensor([[-1.0, 0.5], [0.5, -1.0]])
    first_raw = torch.tensor([[-1.0], [0.5]])
    second_raw = torch.tensor([[0.5], [-1.0]])
    mixture_raw = torch.cat([logits, first_raw, second_raw], dim=1).requires_grad_()
    weights = logits.softmax(dim=-1)
    for mode in ["survival", "failure", "density", "expected_time"]:
        t = None if mode == "expected_time" else times
        first = baseline(mode, first_raw, t)
        second = baseline(mode, second_raw, t)
        w = weights if t is None else weights.unsqueeze(-1)
        if mode in CAUSE_MODES:
            w = w.unsqueeze(-1)  # unit cause axis of single-risk modules
        expected = w[:, 0] * first + w[:, 1] * second
        torch.testing.assert_close(mixture(mode, mixture_raw, t), expected)
    mixture("survival", mixture_raw, times).sum().backward()
    assert torch.isfinite(mixture_raw.grad).all()


@pytest.mark.parametrize("breaks, message", [
    (0, "at least two"), (1, "at least two"), (-2, "at least two"),
    (2.5, "one-dimensional"), (None, "one-dimensional"),
    ([], "at least two"), ([0], "at least two"), ([[0, 1]], "one-dimensional"),
    ([[0], [1, 2]], "one-dimensional"),
    ([False, True], "numeric"),
    ([0, np.nan], "finite"), ([0, np.inf], "finite"),
    ([0, "a"], "numeric"), ([0, 1j], "numeric"),
    ([1, 2], "start at zero"), ([-1, 0], "finite nonnegative"),
    ([0, 0], "strictly increasing"), ([0, 2, 1], "strictly increasing"),
    ([0, 1, 1 + 1e-10], "float32"), ([0, 1e40], "float32"),
    ([0, 1e-50], "float32"),
])
def test_invalid_step_breaks_rejected(breaks, message):
    with pytest.raises(ValueError, match=message):
        StepExpSurvivalBuilder(breaks=breaks).get_module(None, None)


@pytest.mark.parametrize("breaks", [2, np.int64(3), [0, 0.5, 1], np.array([0, 1]), [0, 1e-8]])
def test_valid_step_breaks_construct(breaks):
    module = StepExpSurvivalBuilder(breaks=breaks).get_module(None, None)
    result = module("survival", torch.zeros(2, module.get_param_number()), torch.tensor([0.0, 0.5, 2.0]))
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("event, time, message", [
    (None, [1, 2], "both"), ([True], None, "both"),
    ([True, False], [1], "matching"), ([[True]], [[1]], "one-dimensional"),
    ([1.0, 0.0], [1, 2], "boolean"), ([1, -1], [1, 2], "nonnegative integer"),
    ([True, True], [np.nan, 2], "finite nonnegative"),
    ([True, True], [np.inf, 2], "finite nonnegative"),
    ([True, True], [-1, 2], "finite nonnegative"),
    ([True, True], ["a", "b"], "finite nonnegative"),
    ([True, False], [1, np.nan], "finite nonnegative"),
    ([True, False], [1, np.inf], "finite nonnegative"),
    ([True, False], [1, -1], "finite nonnegative"),
    ([True, True], [1j, 2j], "finite nonnegative"),
    ([True, True], [True, False], "finite nonnegative"),
])
@pytest.mark.parametrize("builder", [
    ExponentialSurvivalBuilder(), WeibullSurvivalBuilder(),
    LogNormalSurvivalBuilder(), LevySurvivalBuilder(),
    InverseGaussianSurvivalBuilder(), FractalNoiseSurvivalBuilder(),
    StepExpSurvivalBuilder(), StepExpSurvivalBuilder(breaks=[0, 1]),
    *(cls() for cls in COMPOSITE_BUILDERS),
])
def test_shared_event_time_validation(builder, event, time, message):
    with pytest.raises(ValueError, match=message):
        builder.get_module(event, time)


@pytest.mark.parametrize("event, time, message", [
    (np.array([], dtype=bool), [], "without observed"),
    ([False, False], [1, 2], "without observed"),
    ([True, True], [0, 0], "two unique"),
    ([True, True], [2, 2], "two unique"),
])
def test_invalid_event_data_for_breaks_rejected(event, time, message):
    with pytest.raises(ValueError, match=message):
        StepExpSurvivalBuilder().get_module(event, time)


@pytest.mark.parametrize("builder", [
    ExponentialSurvivalBuilder(),
    StepExpSurvivalBuilder(breaks=[0, 1]),
    ProportionalHazardSurvivalBuilder(baseline=ExponentialSurvivalBuilder()),
    AcceleratedFailureTimeSurvivalBuilder(baseline=ExponentialSurvivalBuilder()),
    MixtureSurvivalBuilder(baselines=[
        ExponentialSurvivalBuilder(), ExponentialSurvivalBuilder()
    ]),
])
@pytest.mark.parametrize("event, time", [
    (None, None), (np.array([], dtype=bool), []), ([False, False], [0, 2]),
])
def test_builders_without_derived_breaks_accept_event_free_data(builder, event, time):
    assert isinstance(builder.get_module(event, time), sm.BaseSurvivalModule)


def test_duplicate_quantiles_warn_when_enough_breaks_remain():
    builder = StepExpSurvivalBuilder(breaks=4)
    with pytest.warns(UserWarning, match="only 2 unique breaks"):
        module = builder.get_module(np.ones(4, dtype=bool), np.array([1, 1, 1, 2]))
    actual, _ = module._get_time_breaks()
    torch.testing.assert_close(actual, torch.tensor([0.0, 1.25]))


def test_break_quantiles_use_only_observed_events():
    breaks = StepExpSurvivalBuilder.preprocess_breaks(
        3, np.array([True, False, True, True]), np.array([1, 100, 2, 3])
    )
    torch.testing.assert_close(breaks, torch.tensor([0, 5 / 3, 7 / 3]))


@pytest.mark.parametrize("breaks", [torch.tensor([]), torch.tensor([0.0]), torch.tensor([0.0, float("nan")])])
def test_direct_step_module_rejects_invalid_breaks(breaks):
    with pytest.raises(ValueError, match="breaks"):
        sm.StepExpSurvivalModule(breaks)


@pytest.mark.parametrize("builder_class, expected", [
    (FeedForwardNetBuilder, False),
    (ExponentialSurvivalBuilder, False),
    (LinearFunctionInputBuilder, True),
    (FractalNoiseSurvivalBuilder, True),
])
def test_simulation_only_is_class_attribute(builder_class, expected):
    builder = clone(builder_class())
    assert builder.simulation_only is expected
    assert "simulation_only" not in builder.get_params()


@pytest.mark.parametrize("options, path", [
    ({"input": LinearFunctionInputBuilder()}, "input"),
    ({"survival": FractalNoiseSurvivalBuilder()}, "survival"),
    ({"survival": ProportionalHazardSurvivalBuilder(
        baseline=FractalNoiseSurvivalBuilder())}, "survival.baseline"),
    ({"survival": AcceleratedFailureTimeSurvivalBuilder(
        baseline=FractalNoiseSurvivalBuilder())}, "survival.baseline"),
    ({"survival": MixtureSurvivalBuilder(baselines=[
        ExponentialSurvivalBuilder(),
        ProportionalHazardSurvivalBuilder(
            baseline=FractalNoiseSurvivalBuilder()),
    ])}, "survival.baselines[1].baseline"),
])
@pytest.mark.parametrize("entry_point", ["fit", "train", "warm_start"])
def test_predictor_rejects_simulation_only_builders(options, path, entry_point):
    predictor = SurvivalPredictor(**options)
    X = np.ones((4, 2), dtype=np.float32)
    event = np.ones(4, dtype=bool)
    time = np.arange(1, 5, dtype=np.float32)
    if entry_point == "warm_start":
        predictor.model_ = object()
    with pytest.raises(ValueError, match="simulation-only") as error:
        if entry_point == "fit":
            y = np.array(list(zip(event, time)), dtype=[("event", bool), ("time", float)])
            predictor.fit(X, y)
        else:
            predictor.train(X, event, time, warm_start=entry_point == "warm_start")
    assert path in str(error.value)
    if entry_point != "warm_start":
        assert not hasattr(predictor, "model_")


def test_divergence_report_with_per_sample_times():
    import torch
    from survcraft import survival as sm
    model = TorchModel(torch.nn.Identity(), sm.ExponentialSurvivalModule())
    times = torch.tensor([[0.5, 0.7], [1.5, 1.7], [2.5, 2.7]])
    preds = torch.ones(3, 2, 2)  # per-sample times with a cause axis
    preds[1, 0, 1] = float("nan")
    with pytest.raises(ValueError, match=r"for 1 samples at 1 times \(1.5\)"):
        model._check_tensor(preds, "hazard", times=times, check_divergence="raise")
