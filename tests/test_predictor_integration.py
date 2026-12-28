import numpy as np
import pytest
import torch

from survcraft.builders import (
    AcceleratedFailureTimeSurvivalAdapter,
    CompetingRisksSurvivalAdapter,
    ExponentialSurvivalAdapter,
    FeedForwardNetAdapter,
    LevySurvivalAdapter,
    MixtureSurvivalAdapter,
    ProportionalHazardSurvivalAdapter,
    StepExpSurvivalAdapter,
    WeibullSurvivalAdapter,
)
from survcraft.estimators import SurvivalPredictor
from survcraft import losses as lm
from survcraft.util import get_loss_modules, get_input_adapters, get_survival_adapters


def build_predictor(survival, loss):
    return SurvivalPredictor(
        input=FeedForwardNetAdapter(hidden_sizes=[16]),
        survival=survival,
        loss=loss,
        epochs=4,
        batch_size=32,
        verbose=0,
        check_divergence="raise",
    )


def test_predictor_fit_and_predict_core_modes_on_reference_data(whas500_data):
    predictor = build_predictor(
        survival=StepExpSurvivalAdapter(breaks=8),
        loss=lm.BrierLoss(),
    )
    predictor.fit(whas500_data["X_train"], whas500_data["y_train"])

    times = np.array([1.0, 3.0, 5.0], dtype=np.float32)
    for mode in ["failure", "survival", "density", "hazard"]:
        pred = predictor.predict(mode, whas500_data["X_test"], times)
        assert pred.shape == (len(whas500_data["X_test"]), len(times))
        assert np.isfinite(pred).all()
        if mode in {"failure", "survival"}:
            assert ((pred >= 0.0) & (pred <= 1.0)).all()
        else:
            assert (pred >= 0.0).all()


def test_simulated_targets_can_roundtrip_through_predictor(simulated_dataset):
    X, y, times = simulated_dataset
    assert y.dtype.names == ("event", "time")
    assert y["event"].any()
    assert (~y["event"]).any()

    predictor = build_predictor(
        survival=WeibullSurvivalAdapter(),
        loss=lm.BrierLoss(),
    )
    predictor.fit(X, y)

    pred = predictor.predict("failure", X[:12], times[:5])
    assert pred.shape == (12, 5)
    assert np.isfinite(pred).all()


def module_id(module_cls):
    return module_cls.__name__.removesuffix("Adapter").removesuffix("Loss")


def build_discovered_input(input_cls):
    if input_cls is FeedForwardNetAdapter:
        return input_cls(hidden_sizes=[4])
    return input_cls()


def build_discovered_survival(survival_cls):
    if survival_cls is ProportionalHazardSurvivalAdapter:
        return survival_cls(baseline=ExponentialSurvivalAdapter())
    if survival_cls is AcceleratedFailureTimeSurvivalAdapter:
        return survival_cls(baseline=ExponentialSurvivalAdapter())
    if survival_cls is MixtureSurvivalAdapter:
        return survival_cls(
            baselines=[
                ExponentialSurvivalAdapter(),
                WeibullSurvivalAdapter(),
            ]
        )
    if survival_cls is StepExpSurvivalAdapter:
        return survival_cls(breaks=3)
    return survival_cls()


def build_discovered_loss(loss_cls):
    if loss_cls is lm.LinearCombinationLoss:
        return loss_cls(
            [lm.BrierLoss(), lm.PartialLikelihoodLoss()],
            torch.tensor([1.0, 0.1]),
        )
    # BrierLoss fixes its grid options (all unique event times)
    if issubclass(loss_cls, lm.ClassificationBatchTimesLoss) and loss_cls is not lm.BrierLoss:
        return loss_cls(max_times=3, unique_times=True)
    return loss_cls()


EXPECTED_INCOMPATIBLE_COMBINATIONS = {
    (LevySurvivalAdapter, lm.SquaredLoss),
    (ProportionalHazardSurvivalAdapter, lm.SquaredLoss),
    (CompetingRisksSurvivalAdapter, lm.SquaredLoss),
}


@pytest.mark.parametrize("input_cls", get_input_adapters(include_simulation=False), ids=module_id)
@pytest.mark.parametrize("survival_cls", get_survival_adapters(include_simulation=False), ids=module_id)
@pytest.mark.parametrize("loss_cls", get_loss_modules(), ids=module_id)
def test_predictor_fit_and_predict_with_all_discovered_trainable_modules(
    input_cls,
    survival_cls,
    loss_cls,
    simulated_dataset,
):
    if (survival_cls, loss_cls) in EXPECTED_INCOMPATIBLE_COMBINATIONS:
        pytest.xfail(f"{survival_cls.__name__} does not implement expected_time")

    X, y, times = simulated_dataset
    predictor = SurvivalPredictor(
        input=build_discovered_input(input_cls),
        survival=build_discovered_survival(survival_cls),
        loss=build_discovered_loss(loss_cls),
        epochs=1,
        batch_size=len(X),
        learning_rate=0.001,
        verbose=0,
        check_divergence="raise",
    )

    predictor.fit(X, y)

    pred = predictor.predict("failure", X[:8], times[:4])
    n_causes = predictor.model_.survival_module.n_causes
    # competing-risks models return one cumulative incidence function per cause
    assert pred.shape == ((8, 4) if n_causes == 1 else (8, 4, n_causes))
    assert np.isfinite(pred).all()
    assert ((pred >= 0.0) & (pred <= 1.0)).all()
