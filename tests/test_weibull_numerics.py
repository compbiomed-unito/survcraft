import numpy as np
import pytest
import torch

from survcraft.builders import (
    FeedForwardNetAdapter,
    MixtureSurvivalAdapter,
    WeibullSurvivalAdapter,
)
from survcraft.estimators import SurvivalPredictor
from survcraft import survival as sm
from survcraft.numerics import log1mexp
from survcraft.losses import BCEBatchTimesLoss


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mode", ["survival", "failure"])
@pytest.mark.parametrize(
    "values,times",
    [
        ([-21.05615234375, 2.9237217903137207], [11179.0]),
        ([0.0, 0.0], [0.0, 0.5, 1.0]),
        ([-1000.0, 0.0], [0.0, 1.0]),
        ([0.0, 3.0], None),
    ],
    ids=["framingham-overflow", "zero-time", "scale-underflow", "large-time"],
)
def test_weibull_probabilities_have_finite_parameter_gradients(dtype, mode, values, times):
    module = sm.WeibullSurvivalModule().to(dtype=dtype)
    raw = torch.tensor([values], dtype=dtype, requires_grad=True)
    if times is None:
        times = [torch.finfo(dtype).max / 4]
    out = module(mode, raw, torch.tensor(times, dtype=dtype))
    out.sum().backward()

    assert torch.isfinite(out).all()
    assert torch.isfinite(raw.grad).all()
    assert ((out >= 0) & (out <= 1)).all()


@pytest.mark.parametrize("mode", ["survival", "failure"])
def test_weibull_zero_and_capped_tail_have_zero_parameter_gradients(mode):
    module = sm.WeibullSurvivalModule()
    raw = torch.zeros((1, 2), requires_grad=True)
    zero = module(mode, raw, torch.tensor(0.0)).reshape(1)  # failure has a unit cause axis
    zero.sum().backward()
    torch.testing.assert_close(zero, torch.tensor([1.0 if mode == "survival" else 0.0]))
    torch.testing.assert_close(raw.grad, torch.zeros_like(raw))

    raw.grad = None
    tail = module(mode, raw, torch.tensor(1e10)).reshape(1)
    tail.sum().backward()
    expected = torch.exp(torch.tensor(-20.0))
    if mode == "failure":
        expected = 1 - expected
    torch.testing.assert_close(tail, expected.reshape(1))
    torch.testing.assert_close(raw.grad, torch.zeros_like(raw))


def test_weibull_survival_preserves_values_and_gradients_without_overflow():
    module = sm.WeibullSurvivalModule().double()
    raw = torch.tensor([[0.3, -0.2], [-0.5, 0.8]], dtype=torch.float64, requires_grad=True)
    times = torch.tensor([0.1, 0.5, 1.0, 4.0, 100.0], dtype=torch.float64)
    scale, shape = torch.nn.functional.softplus(raw).split(1, dim=-1)
    reference = torch.exp(-((times / scale) ** shape).clamp(max=20.0))
    actual = module("survival", raw, times)

    torch.testing.assert_close(actual, reference)
    actual_grad = torch.autograd.grad(actual.sum(), raw)[0]
    reference_grad = torch.autograd.grad(reference.sum(), raw)[0]
    torch.testing.assert_close(actual_grad, reference_grad)


@pytest.mark.parametrize("mode", ["survival", "failure"])
def test_weibull_survival_passes_gradcheck(mode):
    module = sm.WeibullSurvivalModule().double()
    raw = torch.tensor([[0.3, -0.2]], dtype=torch.float64, requires_grad=True)
    times = torch.tensor([0.0, 0.1, 0.5, 1.0, 100.0], dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda p: module(mode, p, times), (raw,))


def test_weibull_log_failure_passes_gradcheck_across_its_branches():
    module = sm.WeibullSurvivalModule().double()
    raw = torch.tensor([[0.3, 2.0]], dtype=torch.float64, requires_grad=True)
    # shape ~2.1: the earliest times fall below the series threshold
    times = torch.tensor([1e-30, 1e-9, 1e-8, 1e-7, 0.1, 1.0, 5.0], dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda p: module("log_failure", p, times), (raw,))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_weibull_log_failure_is_exact_where_the_power_underflows(dtype):
    module = sm.WeibullSurvivalModule().to(dtype)
    raw = torch.tensor([[0.0, 3.0], [-2.0, 1.0], [2.0, -1.0]], dtype=dtype, requires_grad=True)
    times = torch.logspace(-37, 1, 200, dtype=dtype)
    out = module("log_failure", raw, times)[..., 0]
    params = module.preprocess_params(raw.detach().double())
    log_power = params["shape"] * (torch.log(times.double()) - torch.log(params["scale"]))
    # float64 reference: below -40 the series correction is under double resolution
    expected = torch.where(log_power < -40.0, log_power, torch.log(-torch.expm1(-torch.exp(log_power))))
    tolerance = {"rtol": 1e-4, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 1e-10, "atol": 1e-12}
    torch.testing.assert_close(out.double(), expected, **tolerance)
    if dtype == torch.float32:
        # log1mexp(log_survival), the generic derivation, is -inf there
        assert torch.isneginf(log1mexp(module("log_survival", raw, times))).any()
    out.sum().backward()
    assert torch.isfinite(raw.grad).all()

    raw.grad = None
    zero = module("log_failure", raw, torch.zeros(1, dtype=dtype))
    assert torch.isneginf(zero).all()
    zero.clamp_min(-1.0).sum().backward()
    torch.testing.assert_close(raw.grad, torch.zeros_like(raw))


def test_bce_training_with_an_overflowing_weibull_mixture_component():
    predictor = SurvivalPredictor(
        input=FeedForwardNetAdapter(hidden_sizes=[]),
        survival=MixtureSurvivalAdapter([WeibullSurvivalAdapter() for _ in range(3)]),
        loss=BCEBatchTimesLoss(max_times=8),
        epochs=2,
        batch_size=4,
        device="cpu",
        verbose=0,
        history=True,
    )
    X = np.zeros((4, 1), dtype=np.float32)
    events = np.array([True, False, True, False])
    times = np.array([11179.0, 8127.0, 3858.0, 10786.0], dtype=np.float32)
    predictor._init_model(X, events, times)
    predictor.train_history_ = []
    # One component reproduces the failing scale/shape; the others keep BCE
    # informative so this also exercises learning and a second optimizer step.
    linear = predictor.model_.input_module.layers[0]
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.copy_(torch.tensor([
            0.0, 0.0, 0.0, 8000.0, 0.0,
            -21.05615234375, 2.9237217903137207, 8000.0, 0.0,
        ]))
    before = linear.bias.detach().clone()

    predictor.train(X, events, times, warm_start=True)

    assert len(predictor.train_history_) == 2
    assert not torch.equal(linear.bias, before)
    for parameter in predictor.model_.parameters():
        assert torch.isfinite(parameter).all()
        assert torch.isfinite(parameter.grad).all()
    assert np.isfinite(predictor.predict("failure", X, times)).all()
