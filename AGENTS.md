## Coding
Code should be readable and, when possibile, concise. In particular, some validation of input is good but there is no need for overly long chunks of validation code that will hide the functional code. Do not overengineer. If you believe a non-explicitly required feature or check would be a good idea, ask confirmation before starting to implement it.
Benchmarking should be done with the benchmark/benchmark_models.py if feasible.
Plotting should use the plot functions in SurvivalPredictor and SurvivalSimulator when feasible.
Test datasets can be retrieved with the survcraft/datasets.py submodule, preferring those from sksurv.

## Git
Do not perform any commit or other change to the git configuration. Especially do not push or change in any way the remote github repository.


## Package architecture

SurvCraft separates scikit-learn configuration and orchestration from differentiable PyTorch computation:

- **Estimators — `src/survcraft/estimators.py`:** `SurvivalEstimator` owns shared data validation, tensor/device handling, model construction, and prediction. `SurvivalPredictor` builds and trains a model on observed event/censoring outcomes using a configured loss, with batching and optional early stopping. `SurvivalSimulator` builds a model lazily without training and samples outcomes from its failure probabilities on a time grid, placing events at interval midpoints and censoring at the final grid point.
- **Input builders and modules — `src/survcraft/builders/inputs.py` and `src/survcraft/inputs/`:** `BaseInputBuilder` and its concrete builders hold scikit-learn-compatible constructor options; `get_module(input_size, output_size)` creates a fresh PyTorch feature map. The module maps features `(n_samples, n_features)` to raw survival parameters `(n_samples, n_params)`. `FeedForwardNet` provides trainable mappings; `LinearFunctionInputModule` provides fixed affine mappings for simulation.
- **Survival builders and modules — `src/survcraft/builders/survival.py` and `src/survcraft/survival/`:** `BaseSurvivalBuilder.get_module(event, time)` preprocesses configuration, optionally using observed outcomes, and constructs a fresh `BaseSurvivalModule`. Nested builders construct baseline/mixture modules recursively. Survival modules define parameter counts and constraints and implement distribution quantities such as survival, failure, density, hazard, and time summaries. The survival module's `get_param_number()` determines the input module's output width.
- **Composition — `TorchModel` in `src/survcraft/model.py`:** The estimator stores the assembled PyTorch model as `model_`. Its forward path is `features -> input module -> raw parameters -> survival module -> requested prediction`; the survival module transforms raw parameters into constrained, named parameters. Estimator prediction converts tensor results back to NumPy arrays (or a dictionary for parameter predictions).
- **Losses — `src/survcraft/losses/`:** `BaseSurvivalLoss` subclasses receive `(model, x, event, time)`, request the prediction modes needed by their objective, handle censoring, and return a scalar tensor to minimize. Objectives include full/partial likelihood, Brier, classification, and squared losses. Addition and scalar multiplication create `LinearCombinationLoss`; predictor training backpropagates through the composed model.
- **Layout and imports:** each input module, survival module and loss lives in its own file of `inputs/`, `survival/` or `losses/`; each package's `base.py` holds its base class, and code shared by several files sits in a file named for its responsibility (`survival/parameters.py`, `survival/modes.py`, `survival/derivations.py`, `losses/outcomes.py`, `numerics.py`, `_validation.py`). Internal code imports names from the module that defines them (`from .base import BaseSurvivalModule`), never from a package `__init__.py`, whose re-exports are for users and documentation. Dependencies point one way: `numerics`/`_validation` → `inputs`, `survival` → `losses` → `model` → `builders` → `estimators` → `util` → `editor`/`plotting`.

When extending the package, keep configuration/preprocessing in builders, tensor mathematics in modules, and optimization objectives in losses. Follow the shared base-class contracts for shapes, prediction modes, and devices; `event=True` means an observed event and `False` means right censoring. Add a matching builder for a new module so estimators can construct it through the same path.

## Documentation

### API documentation
API documentation should use consistent NumPy-style docstrings for public classes, functions, and methods. Include a short description and relevant Parameters, Returns, Attributes, Raises, and Warns sections; add Notes, Examples, and See Also where useful. Omit irrelevant or empty sections.
Document dataclass constructor parameters in class docstrings, including inherited options, effective defaults, and meaningful constraints. Document learned or initialized public attributes and when they become available.
Prioritize SurvivalPredictor, SurvivalSimulator, and the public survival and loss modules. Mathematical documentation should define notation and describe the implemented parameterization, censoring treatment, reductions, and relevant approximations or limitations.
Establish shared contracts in SurvivalEstimator, BaseInputBuilder, BaseSurvivalBuilder, BaseSurvivalModule, and BaseSurvivalLoss. Cover feature and target formats, event-indicator semantics, tensor shapes and dtypes, time handling, prediction modes and return types, device handling, module construction, fitted state, scalar loss outputs, and supported arithmetic loss composition.
Concrete classes should reference these contracts and document their specific behavior, overrides, and limitations without unnecessary duplication. Check documentation against the implementation and keep examples small and runnable.
