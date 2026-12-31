r"""Compose PyTorch survival models, train predictors, and simulate outcomes.

Notes
-----
The estimators submodule provides the scikit-learn interfaces, which
assemble a model (TorchModel, in model) through builders. The inputs and
survival packages implement feature maps and distributions, one module per
file; losses provides composable objectives. datasets provides discovery and
normalized train/test splits; plotting and util offer inspection and data
helpers.
"""

__version__ = "0.1.0"
