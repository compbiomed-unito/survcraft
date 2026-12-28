import json
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("anywidget")

from survcraft.builders import (
    AcceleratedFailureTimeSurvivalBuilder,
    CompetingRisksSurvivalBuilder,
    ExponentialSurvivalBuilder,
    FeedForwardNetBuilder,
    LogNormalSurvivalBuilder,
    MixtureSurvivalBuilder,
    ProportionalHazardSurvivalBuilder,
    StepExpSurvivalBuilder,
    WeibullSurvivalBuilder,
)
from survcraft.estimators import SurvivalPredictor, SurvivalSimulator
from survcraft import editor
from survcraft import losses as lm
from survcraft import util


def same_config(a, b):
    return repr(a.get_params(deep=True)) == repr(b.get_params(deep=True))


MODELS = {
    "ph_weibull": SurvivalPredictor(
        survival=ProportionalHazardSurvivalBuilder(baseline=WeibullSurvivalBuilder()),
        loss=lm.FullLikelihoodLoss(),
    ),
    "mixture": SurvivalPredictor(
        input=FeedForwardNetBuilder(
            hidden_sizes=[16, 8], hidden_activation=torch.nn.Tanh,
            output_activation=torch.nn.Softplus, dropout=0.2,
        ),
        survival=MixtureSurvivalBuilder(baselines=[
            WeibullSurvivalBuilder(),
            AcceleratedFailureTimeSurvivalBuilder(baseline=StepExpSurvivalBuilder(breaks=[0.0, 1.0, 2.0])),
            LogNormalSurvivalBuilder(),
        ]),
        loss=lm.FullLikelihoodLoss(censoring_alpha=0.5) + 0.1 * lm.BrierLoss(),
        epochs=50, learning_rate=1e-3, check_divergence="warn",
    ),
    "competing": SurvivalPredictor(
        survival=CompetingRisksSurvivalBuilder(
            cause_modules=[WeibullSurvivalBuilder(), ExponentialSurvivalBuilder()], time_grid=None,
        ),
        loss=lm.FullLikelihoodLoss(),
    ),
    "batch_losses": SurvivalPredictor(
        loss=2 * lm.BCEBatchTimesLoss(max_times=None, random_sampling=True) + lm.PartialLikelihoodLoss(),
    ),
}


def test_catalog_lists_trainable_modules():
    catalog = editor.catalog()
    expected = {c.__name__ for c in util.get_input_builders() + util.get_survival_builders()}
    expected |= {c.__name__ for c in util.get_loss_modules()} - {"LinearCombinationLoss"}
    assert set(catalog) == expected | {"SurvivalPredictor"}
    assert "LinearFunctionInputBuilder" not in catalog  # simulation only
    json.dumps(catalog)  # sent to the page as JSON

    mixture = catalog["MixtureSurvivalBuilder"]
    assert mixture["slots"] == [{"name": "baselines", "accepts": "survival", "list": True, "min": 2}]
    ffn = {p["name"]: p for p in catalog["FeedForwardNetBuilder"]["params"]}
    assert ffn["hidden_sizes"]["type"] == "int_list"
    assert ffn["output_activation"]["nullable"] and "ReLU" in ffn["output_activation"]["choices"]
    assert ffn["dropout"]["doc"].startswith("Dropout probability")


@pytest.mark.parametrize("name", MODELS)
def test_spec_round_trip(name):
    model = MODELS[name]
    spec = editor.to_spec(model)
    assert json.loads(json.dumps(spec)) == spec
    rebuilt = editor.from_spec(spec)
    assert rebuilt is not model and same_config(rebuilt, model)
    assert editor.to_spec(rebuilt) == spec


@pytest.mark.parametrize("name", MODELS)
def test_generated_code_builds_the_same_model(name):
    spec = editor.to_spec(MODELS[name])
    namespace = {}
    exec(editor.to_code(spec), namespace)
    assert same_config(namespace["model"], editor.from_spec(spec))


def test_code_omits_defaults():
    code = editor.to_code(editor.to_spec(MODELS["mixture"]))
    assert "import torch" in code and "hidden_activation=torch.nn.Tanh" in code
    assert "0.1 * lm.BrierLoss()" in code
    assert "batch_size" not in code and "breaks=[0.0, 1.0, 2.0]" in code


def test_coefficients_are_tidied():
    terms = editor.to_spec(MODELS["mixture"])["slots"]["loss"]
    assert [t["coeff"] for t in terms] == [1.0, 0.1]


def test_arrays_become_lists():
    model = SurvivalPredictor(survival=ProportionalHazardSurvivalBuilder(baseline_params=np.zeros(3)))
    assert editor.to_spec(model)["slots"]["survival"]["params"]["baseline_params"] == [0.0, 0.0, 0.0]


def test_unrepresentable_models_are_rejected():
    with pytest.raises(TypeError):
        editor.to_spec(SurvivalSimulator())
    with pytest.raises(ValueError, match="activation"):
        editor.to_spec(SurvivalPredictor(input=FeedForwardNetBuilder(hidden_activation=lambda: torch.nn.ReLU())))

    class CustomBuilder(WeibullSurvivalBuilder):
        pass

    with pytest.raises(ValueError, match="not available"):
        editor.to_spec(SurvivalPredictor(survival=CustomBuilder()))


def test_editor_defaults_to_library_default():
    ed = editor.ModelEditor()
    assert same_config(ed.model, SurvivalPredictor())
    assert ed.spec == editor.to_spec(SurvivalPredictor())
    assert ed.code == editor.to_code(ed.spec)


def test_save_updates_model_and_calls_back():
    saved = []
    original = MODELS["ph_weibull"]
    ed = editor.ModelEditor(original, on_save=saved.append)
    assert ed.model is original

    spec = editor.to_spec(MODELS["mixture"])
    spec["params"]["epochs"] = 7  # as edited on the page, possibly with ints for floats
    spec["slots"]["input"]["params"]["dropout"] = 0
    ed._handle_message(ed, {"type": "save", "spec": spec}, [])

    assert ed.status.startswith("Saved")
    assert ed.model.epochs == 7 and ed.model.input.dropout == 0.0
    assert saved == [ed.model]
    assert ed.spec == editor.to_spec(ed.model)
    assert "epochs=7" in ed.code


def test_failed_save_keeps_previous_model():
    ed = editor.ModelEditor(MODELS["ph_weibull"])
    before = ed.model
    spec = editor.to_spec(MODELS["mixture"])
    spec["slots"]["survival"]["slots"]["baselines"] = spec["slots"]["survival"]["slots"]["baselines"][:1]
    assert not ed.save(spec)
    assert ed.status.startswith("Error") and "baselines" in ed.status
    assert ed.model is before


def test_front_end_is_self_contained():
    source = (Path(editor.__file__).parent / "editor.js").read_text()
    assert "import " not in source and "http" not in source.replace("http://www.w3.org/2000/svg", "")


def test_catalog_defaults_build():
    for name, entry in editor.catalog().items():
        if entry["kind"] != "predictor":
            assert type(editor.from_spec(entry["default"])).__name__ == name
    mixture = editor.catalog()["MixtureSurvivalBuilder"]["default"]
    assert [b["class"] for b in mixture["slots"]["baselines"]] == ["StepExpSurvivalBuilder"] * 3


NESTED = SurvivalPredictor(
    survival=CompetingRisksSurvivalBuilder(cause_modules=[
        MixtureSurvivalBuilder(),
        ProportionalHazardSurvivalBuilder(),
        WeibullSurvivalBuilder(),
    ]),
)


def test_interfaces_of_nested_model():
    dims = editor._interfaces(editor.to_spec(NESTED))
    assert dims["input"] == {"in": "d", "out": 33 + 1 + 2}
    root = dims["survival"]
    assert root["causes"] == 3 and root["own"] == []
    assert [f["width"] for f in root["feeds"].values()] == [33, 1, 2]
    mixture = dims["survival/cause_modules/0"]
    assert mixture["width"] == 33 and mixture["own"] == [["weights", 3]]
    assert dims["survival/cause_modules/0/baselines/2"]["own"] == [["p", 10]]
    ph = dims["survival/cause_modules/1"]
    assert ph["own"] == [["relative_risk", 1]]
    assert ph["feeds"] == {"survival/cause_modules/1/baseline": {"source": "trainable", "width": 10}}


def test_interfaces_with_fixed_baseline_and_empty_slot():
    spec = editor.to_spec(SurvivalPredictor(
        survival=ProportionalHazardSurvivalBuilder(baseline=WeibullSurvivalBuilder(), baseline_params=[0.0, 0.0]),
    ))
    assert editor._interfaces(spec)["survival"]["feeds"]["survival/baseline"]["source"] == "fixed"
    spec = editor.to_spec(NESTED)
    spec["slots"]["survival"]["slots"]["cause_modules"][0]["slots"]["baselines"][1] = None
    dims = editor._interfaces(spec, n_features=5)
    assert dims["input"] == {"in": 5, "out": None}
    assert dims["survival"]["width"] is None and dims["survival/cause_modules/0"]["width"] is None
    assert dims["survival/cause_modules/0/baselines/0"]["width"] == 10
    assert "survival/cause_modules/0/baselines/1" not in dims


def test_dims_message_reply():
    ed = editor.ModelEditor(NESTED, n_features=4)
    sent = []
    ed.send = sent.append
    ed._handle_message(ed, {"type": "dims", "id": 7, "spec": ed.spec}, [])
    assert sent[0]["type"] == "dims" and sent[0]["id"] == 7
    assert sent[0]["dims"]["input"] == {"in": 4, "out": 36}


def test_n_features_from_fitted_model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 3)).astype(np.float32)
    y = np.zeros(64, dtype=[("event", "?"), ("time", "f4")])
    y["event"], y["time"] = True, rng.uniform(0.1, 2.0, size=64)
    model = SurvivalPredictor(epochs=1).fit(X, y)
    assert editor.ModelEditor(model).n_features == 3
