import pytest

matplotlib = pytest.importorskip("matplotlib")
pytest.importorskip("pandas")
pytest.importorskip("seaborn")

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from survcraft import plotting


class DummyPlotModel:
    def __init__(self, n_causes=1):
        self.n_causes = n_causes
        self.predict_calls = []
        self.train_history_ = [
            ([np.float32(4.0), np.float32(2.0)], {"brier": np.float32(3.0), "nll": np.float32(6.0)}),
            ([np.float32(2.0), np.float32(1.0)], {"brier": np.float32(1.5), "nll": np.float32(3.0)}),
            ([np.float32(1.0), np.float32(0.5)], {"brier": np.float32(0.75), "nll": np.float32(1.5)}),
        ]

    def predict(self, mode, X, times=None):
        X = np.asarray(X, dtype=np.float32)
        times = np.asarray(times, dtype=np.float32)
        self.predict_calls.append((mode, X.shape, times))
        n, K = len(X), self.n_causes
        # cause k fails at rate 0.1 * (k + 1), plus a small per-sample offset
        rates = 0.1 * (np.arange(K) + 1) + 0.01 * np.arange(n)[:, None]  # (n, K)
        mc_surv = np.exp(-rates[:, None, :] * times[None, :, None])  # (n, T, K)

        survival = mc_surv.prod(axis=-1)  # all-cause, (n, T)
        if mode == "survival":
            return survival
        if mode == "failure":  # cumulative incidence functions
            pred = (rates / rates.sum(axis=1, keepdims=True))[:, None, :] * (1.0 - survival)[..., None]
        elif mode == "hazard":  # cause-specific hazards
            pred = np.broadcast_to(rates[:, None, :], mc_surv.shape).copy()
        elif mode == "density":  # subdensities
            pred = rates[:, None, :] * survival[..., None]
        else:
            raise AssertionError(f"Unexpected prediction mode: {mode}")
        # like SurvivalEstimator.predict, drop the unit cause axis of single-risk models
        return pred[..., 0] if K == 1 else pred


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def test_plot_expected_survival_draws_one_panel_per_group_plus_overview():
    model = DummyPlotModel()
    X = np.arange(32, dtype=np.float32).reshape(8, 4)
    event = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    time = np.array([5.0, 12.0, 8.0, 15.0, 10.0, 20.0, 7.0, 18.0])
    partition = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    fig = plotting.plot_expected_survival(model, X, partition=partition, y=np.column_stack([time, event]))

    mode, shape, times_used = model.predict_calls[0]
    assert mode == "failure"
    assert shape == (8, 4)
    assert len(times_used) == 200
    assert times_used[-1] == pytest.approx(20.0)

    visible = [ax for ax in fig.axes if ax.get_visible()]
    assert [ax.get_title(loc="left") for ax in visible] == [
        "All groups  (n=8, events=4)",
        "Group 0  (n=4, events=2)",
        "Group 1  (n=4, events=2)",
    ]
    # each group panel: expected CIF line + Aalen-Johansen step
    assert all(len(ax.lines) == 2 for ax in visible[1:])


def test_plot_expected_survival_splits_causes_into_figures():
    model = DummyPlotModel(n_causes=2)
    X = np.zeros((6, 4), dtype=np.float32)
    y = np.column_stack([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [1, 2, 0, 1, 2, 0]])

    figs = plotting.plot_expected_survival(model, X, y=y)

    assert len(figs) == 2
    assert [fig.get_suptitle() for fig in figs] == ["Cause 1", "Cause 2"]

    with pytest.raises(ValueError, match="event codes go up to 3"):
        plotting.plot_expected_survival(model, X, y=np.column_stack([y[:, 0], [3, 0, 0, 0, 0, 0]]))


def test_plot_outputs_single_cause_uses_inferred_max_time_and_builds_expected_axes(monkeypatch, capsys):
    model = DummyPlotModel()
    X = np.arange(12, dtype=np.float32).reshape(3, 4)

    monkeypatch.setattr(plotting, "detect_max_survival_time", lambda model, X: 7.5)

    plotting.plot_outputs(model, X)
    captured = capsys.readouterr()

    assert "estimated max time:" in captured.out
    assert [call[0] for call in model.predict_calls] == ["failure", "density", "hazard"]

    first_times = model.predict_calls[0][2]
    assert len(first_times) == 101
    assert first_times[0] == pytest.approx(0.0)
    assert first_times[-1] == pytest.approx(7.5)
    # hazard skips t=0, where it may be infinite
    assert len(model.predict_calls[2][2]) == 100
    assert model.predict_calls[2][2][0] > 0

    fig = plt.gcf()
    assert [ax.get_title(loc="left") for ax in fig.axes] == [
        "Failure $F(t)$",
        "Density $f(t)$",
        "Hazard $h(t)$",
    ]
    assert all(len(ax.collections) == 2 for ax in fig.axes)  # grey and colored LineCollections


def test_plot_outputs_competing_risks_with_outcomes():
    model = DummyPlotModel(n_causes=2)
    X = np.zeros((5, 4), dtype=np.float32)
    y = np.column_stack([[1.0, 2.0, 3.0, 4.0, 5.0], [1, 2, 0, 1, 2]])

    plotting.plot_outputs(model, X, y=y, max_time=6.0)

    assert [call[0] for call in model.predict_calls] == ["failure", "density", "hazard"]
    fig = plt.gcf()
    assert [sf.get_suptitle() for sf in fig.subfigs] == ["Cause 1", "Cause 2"]
    for k, subfig in enumerate(fig.subfigs, start=1):
        panels = [ax for ax in subfig.axes if ax.get_title(loc="left")]
        assert len(panels) == 4  # 1 row x 4 columns, plus a colorbar axis not counted
        assert [ax.get_title(loc="left") for ax in panels] == [
            f"CIF $F_{k}(t)$", f"Subdensity $f_{k}(t)$",
            f"Cause-specific hazard $h_{k}(t)$", f"Subdistribution hazard of cause {k}",
        ]


def test_get_training_history_table_returns_train_and_test_metrics():
    model = DummyPlotModel()

    table = plotting.get_training_history_table(model)

    assert table.shape == (3, 4)
    assert table.columns.tolist() == [
        ("train", 0),
        ("train", 1),
        ("test", "brier"),
        ("test", "nll"),
    ]
    assert table.iloc[0].tolist() == [4.0, 2.0, 3.0, 6.0]


def test_plot_training_history_normalizes_metrics_and_uses_log_scale():
    model = DummyPlotModel()

    plotting.plot_training_history(model)

    fig = plt.gcf()
    assert len(fig.axes) == 1
    assert fig.axes[0].get_yscale() == "log"
    assert len(fig.axes[0].lines) >= 3
