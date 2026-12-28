# SurvCraft

SurvCraft is a Python library for building survival prediction models with
PyTorch. It provides composable neural network input modules, survival
distribution modules, loss functions, and scikit-learn-style estimators for
training models on right-censored time-to-event data.

The package is intended for research and experimentation where the model
architecture, survival distribution, and training loss need to be mixed,
matched, or extended.

## Documentation

The [documentation](https://compbiomed-unito.github.io/survcraft/) includes a
quick start, model and data conventions, and an API reference generated from
the docstrings. It describes the default branch and may include changes not yet
released on PyPI.

To build it locally with Python 3.11 or newer:

```bash
pip install -e ".[docs]"
python -m sphinx -b html -W --keep-going docs docs/_build/html
```

Open `docs/_build/html/index.html` to view the result. See
[the documentation maintenance guide](docs/contributing.md) for editing and
GitHub Pages setup.

## Features

- PyTorch modules for common survival distributions, including exponential,
  Weibull, log-normal, Levy, inverse Gaussian, proportional hazards, accelerated 
  failure time, and mixtures.
- Scikit-learn-compatible estimators that assemble survival predictors from
  builders and fit them.
- Loss modules for full likelihood, partial likelihood, Brier score,
  squared loss, and batch-time classification losses.
- A simple feed-forward input builder plus lower-level module APIs for custom
  input networks and custom survival modules.
- Optional plotting helpers for model outputs and training histories.

## Installation

SurvCraft requires Python 3.9 or newer.

The package is published on PyPI:

```bash
pip install survcraft
```

You can also install it directly from GitHub:

```bash
pip install git+https://github.com/compbiomed-unito/survcraft.git
```

Optional dependency groups are available for common workflows:

```bash
pip install "survcraft[plotting]"
pip install "survcraft[tutorials]"
pip install "survcraft[datasets]"
pip install "survcraft[test]"
```

The core package depends on PyTorch, NumPy, scikit-learn, and scikit-survival.
Scikit-survival itself requires pandas. The `datasets` extra adds optional
SurvSet datasets.

## Quick Start

The high-level API combines three parts:

1. an input builder that maps features to raw survival parameters,
2. a survival builder that turns parameters into a survival distribution, and
3. a loss module used during training.

```python
import numpy as np

from survcraft import builders as bd
from survcraft.estimators import SurvivalPredictor
from survcraft import losses as lm

rng = np.random.default_rng(0)

X = rng.normal(size=(128, 4)).astype(np.float32)
y = np.zeros(128, dtype=[("event", "?"), ("time", "f4")])
y["event"] = rng.random(128) < 0.7
y["time"] = rng.uniform(0.1, 5.0, size=128)

model = SurvivalPredictor(
    input=bd.FeedForwardNetBuilder(hidden_sizes=[16, 16]),
    survival=bd.WeibullSurvivalBuilder(),
    loss=lm.FullLikelihoodLoss(),
    epochs=50,
    batch_size=32,
    learning_rate=1e-3,
)

model.fit(X, y)

times = np.linspace(0.1, 5.0, 50, dtype=np.float32)
survival = model.predict("survival", X[:5], times)
failure = model.predict("failure", X[:5], times)
```

`y` and optional `y_test` must be one-dimensional NumPy structured arrays with
exactly two fields, in order: scalar boolean events (`True` means the event was
observed), then scalar real numeric times. Times must be finite and nonnegative.
Fields are selected by position; their names are arbitrary and may differ
between training and test targets. For example, both `[("event", "?"),
("time", "f4")]` and `[("status", "?"), ("duration", "f8")]` are supported.
This follows the common `scikit-survival` target convention.

## Core Concepts

### Input builders

Input builders construct PyTorch modules that map feature vectors to the raw
parameters required by a survival module.

- `FeedForwardNetBuilder` builds a configurable multilayer perceptron.
- `LinearFunctionInputBuilder` is useful for deterministic simulations and
  simple baseline models.

Custom input models can be integrated by following the builder pattern in
`survcraft.builders.BaseInputBuilder`.

### Survival builders

Survival builders construct the survival distribution module used by the model.
Available builders include:

- `ExponentialSurvivalBuilder`
- `WeibullSurvivalBuilder`
- `LogNormalSurvivalBuilder`
- `LevySurvivalBuilder`
- `InverseGaussianSurvivalBuilder`
- `StepExpSurvivalBuilder`
- `ProportionalHazardSurvivalBuilder`
- `AcceleratedFailureTimeSurvivalBuilder`
- `MixtureSurvivalBuilder`
- `FractalNoiseSurvivalBuilder`

The resulting model can predict distribution quantities such as survival,
failure, density, hazard, expected time, and median time when implemented by the
selected survival module.

### Loss modules

Training losses live in `survcraft.losses`. The main public losses are:

- `FullLikelihoodLoss`
- `PartialLikelihoodLoss`
- `BrierLoss`
- `SquaredLoss`
- `BrierBatchTimesLoss`
- `BCEBatchTimesLoss`

Loss modules can be combined arithmetically:

```python
loss = lm.FullLikelihoodLoss() + 0.1 * lm.BrierLoss()
```

## Plotting

Plotting helpers require the optional plotting dependencies:

```bash
pip install "survcraft[plotting]"
```

```python
from survcraft import plotting

plotting.plot_outputs(model, X[:20])
plotting.plot_training_history(model)
```

## Visual editor

Predictors can also be assembled visually in a Jupyter notebook (JupyterLab,
Notebook 7 or VS Code). Install the optional editor dependencies:

```bash
pip install "survcraft[editor]"
```

```python
from survcraft.editor import edit_model

editor = edit_model(model)  # or edit_model() for the default predictor
```

The predictor is drawn as a left-to-right data flow: features enter the input
builder, its raw parameters feed the survival builder, and the predicted
distribution feeds the losses, which are summed with their coefficients. Modules
are boxes; mixtures, competing risks, proportional hazards and accelerated
failure time models contain their components, and the lines carry the width of
the parameter vectors passed between modules (the feature width is shown as `d`
unless the model is fitted or `n_features=` is given). Click an empty slot or
the ⇄ button of a box to choose a module, ⚙ to edit its parameters and ✕ to
remove it; Undo and Redo are in the toolbar.

Each click on "Save changes" builds a new, unfitted predictor in
`editor.model` and the matching Python code in `editor.code`;
`edit_model(model, on_save=callback)` also calls `callback(model)`. A notebook
cannot pause a cell until a button is clicked, so read `editor.model` after
saving. The editor uses no external resources. User-defined builders are not
listed yet.

## Tutorials

Notebook tutorials are included in the repository under `tutorials/`:

- `Basic usage.ipynb`
- `Implementing custom layers.ipynb`

Install the tutorial dependencies with:

```bash
pip install "survcraft[tutorials]"
```

Scikit-survival is included with the core package. To add SurvSet datasets:

```bash
pip install "survcraft[datasets]"
```

## Load example datasets

List available datasets and load a normalized, event-stratified train/test split:

```python
from survcraft.datasets import list_datasets, load_dataset

print(list_datasets())
data = load_dataset("sksurv:gbsg2", seed=0, test_size=0.2)
model.fit(data["X_train"], data["y_train"])
```

Use this with a configured predictor such as `model` in the quick start.
Unambiguous short names such as `"gbsg2"` also work. Features are dense float32
arrays; targets have boolean `event` and float64 `time` fields. Numeric features
are median-imputed and quantile-normalized; categorical features are mode-imputed
and one-hot encoded. Constant features are removed. All preprocessing learns
from training rows only.

The returned dictionary also contains `y_test`, `y_eval`, original split indices,
and `metadata`. `y_eval` censors test follow-up beyond the largest training time
for evaluation. When source times include zero, all times are shifted by the
smallest positive time. Positive competing-event codes are treated as all-cause
events. Identifiers and known post-outcome features are excluded.

Install `survcraft[datasets]` to add SurvSet. If it is missing, listing and loading
warn and skip its datasets. Duplicate cohorts and time-varying datasets are
excluded; unsupported repeated-subject data can fail when loaded. See the
[dataset API reference](docs/api/datasets.rst) for the full return contract.

## Development

The [heavy model benchmark](benchmarks/README.md) tests default survival/loss
combinations across scikit-survival and SurvSet datasets, with two Cox baselines,
survmetr scores, fit timings, and resumable failure reports.

Clone the repository and install the package in editable mode:

```bash
git clone https://github.com/compbiomed-unito/survcraft.git
cd survcraft
pip install -e ".[test,plotting,datasets]"
```

Run the test suite:

```bash
python -m pytest -q
```

Build the distribution artifacts:

```bash
python -m build
```

Before publishing to PyPI, validate the artifacts with:

```bash
python -m twine check dist/*
```

## Project Status

SurvCraft is currently an alpha-stage research library. Public APIs may change
before a stable release.

## License

SurvCraft is distributed under the GNU Lesser General Public License v3.0. See `LICENSE` for the
full license text.
