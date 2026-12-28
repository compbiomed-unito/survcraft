r"""Scikit-learn estimators and factories for composable survival models.

Notes
-----
Adapters build fresh PyTorch modules from estimator parameters. See
:class:`SurvivalEstimator` for data, prediction, device, and fitted-state
contracts; :class:`SurvivalPredictor` trains models and
:class:`SurvivalSimulator` samples from fixed models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .inputs.feed_forward import FeedForwardNet
from .inputs.linear_function import LinearFunctionInputModule
from .survival.accelerated_failure_time import AcceleratedFailureTimeSurvivalModule
from .survival.base import BaseSurvivalModule
from .survival.competing_risks import CompetingRisksSurvivalModule
from .survival.exponential import ExponentialSurvivalModule
from .survival.fractal_noise import FractalNoiseSurvivalModule
from .survival.inverse_gaussian import InverseGaussianSurvivalModule
from .survival.levy import LevySurvivalModule
from .survival.log_normal import LogNormalSurvivalModule
from .survival.mixture import MixtureSurvivalModule
from .survival.modes import CAUSE_MODES, JOINT_OUTPUTS
from .survival.proportional_hazard import ProportionalHazardSurvivalModule
from .survival.step_exp import StepExpSurvivalModule
from .survival.weibull import WeibullSurvivalModule
from sklearn.base import BaseEstimator
from .losses.base import BaseSurvivalLoss
from .losses.brier import BrierLoss
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Literal, Mapping, TypeVar, cast
from torch import Tensor
from torch.nn import Module
from typing import Union, Optional, Sequence
from numpy.typing import ArrayLike
from sklearn.model_selection import train_test_split
import copy
import numpy
import torch
import random
import warnings
import math
import functools


CheckDivergence = Literal["warn", "raise", "no"]
TensorPrediction = Union[Tensor, dict[str, Tensor]]
ArrayPrediction = Union[numpy.ndarray, dict[str, numpy.ndarray]]
Method = TypeVar("Method", bound=Callable[..., Any])

# decorator to add context to exceptions in SurvivalEstimator methods
def add_exception_context(method: Method) -> Method:
    r"""Annotate estimator exceptions with their method and estimator.

    Parameters
    ----------
    method : callable
        Estimator method to wrap.

    Returns
    -------
    callable
        Wrapped method preserving the original signature and docstring.

    Notes
    -----
    Exception notes are added on Python 3.11 and later.
    """
    @functools.wraps(method)
    def wrapper(self: SurvivalEstimator, *args: Any, **kwargs: Any) -> Any:
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            note = f"Raised in method {method.__name__} of {self}"
            try:
                exc.add_note(note)
            except AttributeError:
                pass # add_note was added in python 3.11
            raise
    return cast(Method, wrapper)
# TEST CODE
#import numpy as np
#import survcraft.adapters as ad
#y = np.array([(0.0, False),], dtype=[('time', 'f8'), ('event', '?')])
#ad.SurvivalPredictor().fit(np.array([0.0]), y)


@dataclass
class SurvivalEstimator(BaseEstimator):
    r"""Define shared data, prediction, device, and model-state contracts.

    Parameters
    ----------
    input : BaseInputAdapter, optional
        Feature-map factory; the base estimator defaults to None.
    survival : BaseSurvivalAdapter, optional
        Distribution factory; the base estimator defaults to None.
    loss : survcraft.losses.BaseSurvivalLoss, optional
        Training objective; the base estimator defaults to None.
    device : str or sequence of str, default='cpu'
        PyTorch device or nonempty list of candidate devices. One candidate
        is randomly chosen and cached on first use, not distributed across.
    verbose : int, default=0
        Training output level: 0 is quiet, 1 periodic, 2 per epoch, 3 per batch.
    check_divergence : {'raise', 'warn', 'no'}, default='raise'
        Policy passed to losses and model prediction calls: raise or warn on
        non-finite raw parameters, predictions and training losses, or
        disable the checks for no. Under warn, a training batch with a
        non-finite loss is dropped.

    Attributes
    ----------
    model_ : TorchModel
        Assembled model, present after predictor initialization or the first
        simulator prediction. Its presence alone does not prove successful training.
    device_ : str
        Cached device, created on first device use.

    Notes
    -----
    Features are dense numeric arrays of shape ``(n_samples, n_features)``.
    The caller encodes categories and handles missing values; no feature
    scaling or imputation is performed. Features and times are copied to
    float32 tensors; events use boolean tensors. Direct tensor callers must
    put model, losses, and data on compatible devices.

    Predictor targets are one-dimensional NumPy structured arrays with
    exactly two scalar fields: boolean event first, finite nonnegative time
    second. Field names are arbitrary. True means an observed event; False
    means right censoring. ``train`` accepts separate outcome vectors.
    For competing risks the event field holds nonnegative integer cause codes:
    0 means right censoring and k >= 1 an event of cause k. Boolean events
    become boolean tensors and integer codes int64 tensors. Single-risk
    adapters and losses use the all-cause indicator ``event > 0``.

    Time-dependent modes are ``failure``, ``survival``, ``density``, and
    ``hazard``. A shared time vector gives ``(n_samples, n_times)`` outputs;
    a scalar gives ``(n_samples,)``. ``expected_time``, ``median_time``, and
    ``risk`` take no times and give ``(n_samples,)``. Higher risk means
    earlier events. Not every distribution implements every summary mode.
    ``params`` takes no times and returns named transformed parameter arrays
    of shape ``(n_samples, group_width)``. All array predictions return to CPU.

    The base ``fit`` is a no-op and does not create ``model_``. Predictors
    require ``fit`` or ``train`` before prediction; simulators initialize
    lazily. Module construction creates fresh input and survival modules
    and moves the assembled model to ``device_``. Changing estimator options
    does not rebuild an existing model automatically.

    See Also
    --------
    SurvivalPredictor : Train a model from censored outcomes.
    SurvivalSimulator : Sample outcomes from a lazily constructed model.
    BaseInputAdapter : Feature-map construction.
    BaseSurvivalAdapter : Distribution construction.
    """
    input: Optional[BaseInputAdapter] = None
    survival: Optional[BaseSurvivalAdapter] = None
    loss: Optional[BaseSurvivalLoss] = None

    device: Union[str, Sequence[str]] = "cpu"
    verbose: int = 0
    check_divergence: CheckDivergence = "raise"
    # precision: torch.dtype = torch.float32

    def _get_device(self) -> str:
        r"""Select and cache one configured device.

        Returns
        -------
        str
            Existing ``device_`` or a newly selected device.

        Notes
        -----
        A sequence is sampled using Python random.choice once. Changing the
        device option later does not clear the cached choice.
        """
        try:
            return self.device_
        except AttributeError:
            # device_ not present, set it only once
            self.device_ = (
                self.device
                if isinstance(self.device, str) else
                # multiple devices, randomly pick one for multiprocessing purposes
                random.choice(self.device)
            )
        return self.device_

    def _tensor(
        self,
        a: ArrayLike,
        dtype: Optional[torch.dtype] = torch.float32,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Tensor:
        r"""Copy array-like values into a tensor on the requested device.

        Parameters
        ----------
        a : array-like
            Numeric values to copy.
        dtype : torch.dtype or None, default=torch.float32
            Requested dtype; None lets PyTorch infer it.
        device : str or torch.device, optional
            Target device; defaults to the cached estimator device.

        Returns
        -------
        torch.Tensor
            Tensor containing the copied values.

        Notes
        -----
        Retries a ValueError using a.copy(), accommodating structured-target
        field views whose strides PyTorch cannot convert directly.
        """
        # if dtype is None:
        #    dtype = self.precision
        if device is None:
            device = self._get_device()

        try:
            return torch.tensor(a, device=device, dtype=dtype)
        # while converting survival y in sksurv format:
        # ValueError: given numpy array strides not a multiple of the element byte size. Copy the numpy array to reallocate the memory.
        except ValueError:
            return torch.tensor(a.copy(), device=device, dtype=dtype)

    def _validate_dataset(
        self,
        X: numpy.ndarray,
        event: numpy.ndarray,
        time: Optional[numpy.ndarray] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        # sksurv seems to always put event before time, we follow the convention
        r"""Check basic dataset invariants and copy features and outcomes.

        Parameters
        ----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Numeric feature matrix.
        event : numpy.ndarray of bool or int, shape (n_samples,)
            Observed-event indicators or nonnegative integer cause codes.
        time : numpy.ndarray, shape (n_samples,), optional
            Required observed times; the None path is unimplemented.
        device : str or torch.device, optional
            Tensor device; defaults to the estimator device.

        Returns
        -------
        tuple of torch.Tensor
            Float32 features, boolean or int64 events, and float32 times.

        Raises
        ------
        ValueError
            If the minimum time is negative.
        AssertionError
            If counts differ, events are not boolean, time is omitted, or the
            nonnegative-time assertion fails.

        Notes
        -----
        Warns for zero times. This helper does not fully validate feature
        shape or time finiteness; fit performs separate structured-target checks.
        """
        assert X.shape[0] == event.shape[0]
        if time is None:
            assert False, "implement scikit-survival style structured array"
        else:
            min_time = time.min()
            if min_time < 0:
                raise ValueError('times cannot be negative')
            if min_time == 0:
                ztime = time == 0
                warnings.warn(f'Found {ztime.sum()} ({ztime.mean():.2%}) times equal to zero, these can cause problem in training for some survival modules (e.g. Weibull)')

            assert X.shape[0] == time.shape[0]
            assert _is_valid_event(event), (
                "event must be boolean or nonnegative integer cause codes, numpy.unique(event)="
                + str(numpy.unique(event))
            )
            assert all(time >= 0.0)
            # boolean indicators stay boolean; cause codes become int64 for indexing
            event_t = self._tensor(
                event, dtype=torch.bool if event.dtype == bool else torch.long, device=device
            )
            time_t = self._tensor(time, device=device)
        X_t = self._tensor(X, device=device)
        return X_t, event_t, time_t

    def _init_model(
        self,
        X: numpy.ndarray,
        event: Optional[ArrayLike] = None,
        time: Optional[ArrayLike] = None,
    ) -> None:
        r"""Construct and move a fresh model from adapter factories.

        Parameters
        ----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Features used to infer input width.
        event : array-like of bool, optional
            Observed events for outcome-dependent adapter construction.
        time : array-like, optional
            Matching observed times.

        Returns
        -------
        None
            Assigns ``model_`` and selects ``device_`` if needed.

        Notes
        -----
        The input output width comes from survival_module.get_param_number().
        Requires input and survival adapters to be configured.
        """
        if self.check_divergence not in check_divergence_values:
            raise ValueError(f"unknown check_divergence policy: {self.check_divergence}")
        survival_module = self.survival.get_module(
            event=event,
            time=time,
        )
        self.model_ = TorchModel(
            input_module=self.input.get_module(
                input_size=X.shape[1],
                output_size=survival_module.get_param_number(),
            ),
            survival_module=survival_module,
        ).to(self._get_device())

    def fit(self, X: numpy.ndarray, y: numpy.ndarray) -> SurvivalEstimator:
        # warnings.warn(f"Fit of {self.__class__.__name__} does nothing")
        # print(f"Fit of {self.__class__.__name__} does nothing") # maybe use a warning
        r"""Return this base estimator without constructing or training a model.

        Parameters
        ----------
        X : numpy.ndarray
            Unused feature data.
        y : numpy.ndarray
            Unused target data.

        Returns
        -------
        SurvivalEstimator
            This estimator unchanged.

        See Also
        --------
        SurvivalPredictor.fit : Training implementation.
        """
        return self

    def predict_survival(
        self, X: numpy.ndarray, times: Optional[ArrayLike] = None
    ) -> numpy.ndarray:
        r"""Evaluate survival probabilities at shared times.

        Parameters
        ----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Numeric feature matrix.
        times : array-like, scalar or shape (n_times,), optional
            Required evaluation times despite the default None.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_samples, n_times)`` for a vector or ``(n_samples,)`` for a
            scalar.

        See Also
        --------
        SurvivalEstimator.predict : Prediction contract and exceptions.
        """
        return cast(numpy.ndarray, self.predict(mode="survival", X=X, times=times))

    @add_exception_context
    def predict(
        self,
        mode: str,
        X: numpy.ndarray,
        times: Optional[ArrayLike] = None,
    ) -> ArrayPrediction:
        r"""Evaluate a distribution quantity without tracking gradients.

        Parameters
        ----------
        mode : {'failure', 'survival', 'density', 'hazard', 'survival_and_density', 'log_failure', 'log_survival', 'log_density', 'log_hazard', 'expected_time', 'median_time', 'risk', 'params'}
            Distribution quantity to evaluate; see :class:`SurvivalEstimator`.
        X : numpy.ndarray, shape (n_samples, n_features)
            Numeric features following the shared estimator contract.
        times : array-like, scalar or shape (n_times,), optional
            Shared nonnegative evaluation times; required for time-dependent
            modes and omitted for summaries and parameters.

        Returns
        -------
        numpy.ndarray, tuple or dict of str to numpy.ndarray
            A matrix ``(n_samples, n_times)`` for a time vector, a vector
            ``(n_samples,)`` for a scalar time or summary, or named parameter
            arrays ``(n_samples, group_width)`` for ``params``. For models with
            K > 1 causes, ``failure`` (the cumulative incidence functions),
            ``density`` (subdensities) and ``hazard`` (cause-specific hazards)
            have a trailing axis of length K, as do their log modes, while
            ``survival`` and ``log_survival`` are all-cause. ``survival_and_density`` returns the tuple
            (survival, density, hazard).

        Raises
        ------
        AttributeError
            If ``model_`` has not been initialized.
        TypeError
            If mode is not a string.
        ValueError
            If mode, parameter width, or output shape is invalid, or a non-finite
            output violates the divergence policy.
        AssertionError
            If times are missing, have more than one dimension, or are supplied
            for a summary mode.
        NotImplementedError
            If the selected distribution does not implement the mode.

        Notes
        -----
        Puts ``model_`` in evaluation mode and returns CPU NumPy arrays.
        See :class:`SurvivalEstimator` for precision and device handling.
        """
        self.model_.eval()
        with torch.no_grad():
            result = self.model_(
                    mode,
                    self._tensor(X),
                    None if times is None else self._tensor(times),
                    check_divergence=self.check_divergence,
                )
        if mode == 'params':
            return {k: p.detach().cpu().numpy() for k, p in result.items()}
        # single-risk models: drop the unit cause axis of the cause modes
        squeeze = getattr(self.model_.survival_module, "n_causes", 1) == 1
        def to_numpy(name, r):
            if squeeze and name in CAUSE_MODES:
                r = r.squeeze(-1)
            return r.detach().cpu().numpy()
        if mode == "survival_and_density":
            return tuple(to_numpy(name, r) for name, r in zip(JOINT_OUTPUTS, result))
        return to_numpy(mode, result)

    def plot(self, X: numpy.ndarray, max_time: Optional[float] = None) -> None:
        r"""Create plots of failure, survival, density, and hazard.

        Parameters
        ----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Samples whose distributions are plotted.
        max_time : float, optional
            Final evaluation time, inferred from survival curves when omitted.

        Returns
        -------
        None
            The figure is available through matplotlib.pyplot.

        Notes
        -----
        Requires the optional plotting dependencies. The model must support
        all four time-dependent modes.

        See Also
        --------
        survcraft.plotting.plot_outputs : Plot implementation.
        """
        from .plotting import plot_outputs

        plot_outputs(self, X, max_time=max_time)



@dataclass
class SurvivalPredictor(SurvivalEstimator):
    r"""Fit a neural survival model to right-censored outcomes with Adam.

    Parameters
    ----------
    input : BaseInputAdapter, optional
        Feature-map factory; defaults to a new FeedForwardNetAdapter.
        Must have simulation_only=False.
    survival : BaseSurvivalAdapter, optional
        Distribution factory; defaults to a new ExponentialSurvivalAdapter.
        This adapter and its nested adapters must have simulation_only=False.
    loss : survcraft.losses.BaseSurvivalLoss, optional
        Training objective; defaults to a new BrierLoss. Custom callables must
        accept ``(model, x, event, time, *, check_divergence="raise")``.
    device : str or sequence of str, default='cpu'
        PyTorch device or nonempty list of candidate devices. One candidate
        is randomly chosen and cached on first use, not distributed across.
    verbose : int, default=0
        Training output level: 0 is quiet, 1 periodic, 2 per epoch, 3 per batch.
    check_divergence : {'raise', 'warn', 'no'}, default='raise'
        Policy passed to losses and model prediction calls: raise or warn on
        non-finite raw parameters, predictions and training losses, or
        disable the checks for no. Under warn, a training batch with a
        non-finite loss is dropped.
    batch_size : int, default=256
        Training and validation mini-batch size.
    bulk_batching : bool, default=True
        Select whole batches directly from the dataset for training and
        validation. Set False to fetch individual samples and stack them
        using PyTorch's standard automatic batching.
    skip_event_free_batches : bool, default=False
        Skip training batches containing no observed events. When False,
        batches are passed to the loss without checking for events. This
        option does not affect validation batches or divergence checks.
    compile : bool, default=False
        Compile the training loss call, including its model computations.
        Compilation is lazy and its cost is paid during training. The
        optimizer, validation, and prediction remain eager. Start with
        check_divergence='no' for fewer graph breaks. Compiler errors propagate
        to the caller.
    compile_kwargs : dict, default={"mode": "reduce-overhead"}
        Options forwarded to ``torch.compile`` when compile=True. Each
        estimator receives its own dictionary. An empty dictionary selects
        PyTorch defaults. Ignored when compile=False.
    learning_rate : float, default=0.005
        Adam learning rate.
    weight_decay : float, default=0.0
        Adam weight decay.
    epochs : int, default=10
        Maximum epochs per training call.
    warm_start : bool, default=False
        Reuse model weights in fit; optimizer state is recreated each call.
    early_stopping : bool, default=False
        Hold out validation data and restore the best model state.
    validation_ratio : float, default=0.1
        Fraction held out when early stopping is enabled.
    early_stopping_patience : int, default=10
        Epochs without improvement before stopping.
    data_loader_num_workers : int, default=0
        Number of PyTorch data loader worker processes.
    preload_data : bool, default=False
        Store training tensors on the selected device before batching.
    gradient_clipping : bool, default=False
        Clip parameter gradient norm to 1.0 before each optimizer step.
    history : bool, default=False
        Record batch losses and optional test losses for each completed epoch.

    Attributes
    ----------
    model_ : TorchModel
        Assembled model, present after predictor initialization or the first
        simulator prediction. Its presence alone does not prove successful training.
    device_ : str
        Cached device, created on first device use.
    train_history_ : list of tuple
        Each recorded epoch contains a NumPy vector of usable batch losses
        and a dict of test loss values (Python floats) keyed by
        :meth:`survcraft.losses.BaseSurvivalLoss.history_key`: the class
        name, followed by the non-default objective arguments if any (e.g.
        ``"FullLikelihoodLoss(censoring_alpha=0.5)"``). Reset when the model is rebuilt;
        populated only when history=True.

    Notes
    -----
    Uses the shared :class:`SurvivalEstimator` contracts and all its
    inherited constructor options. For each usable batch :math:`B`, Adam
    minimizes :math:`L_B = L(M_\theta, X_B, e_B, t_B)`. The selected
    :class:`survcraft.losses.BaseSurvivalLoss` defines the objective
    and reduction. Risk sets and classification time grids use the current
    batch, so batch size can change the objective. Batches without observed
    events or with non-finite scalar losses are skipped; an epoch with no
    usable batches raises :class:`FailedConvergence`.
    Detached training losses are collected on-device and copied to NumPy once
    per epoch. Per-batch logging still reads each loss when verbose=3.

    Early stopping uses a random, unstratified split and the unweighted mean
    of validation batch losses. Test data are evaluated for history only;
    they do not supply the early-stopping validation set. Random network
    initialization, shuffling, and validation splitting are not seeded by
    this estimator. 

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)
    >>> y = np.array([(True, 1.0), (False, 2.0), (True, 3.0)],
    ...              dtype=[("event", "?"), ("time", "f4")])
    >>> predictor = SurvivalPredictor(epochs=1).fit(X, y)
    >>> predictor.predict_survival(X, [0.5, 1.0]).shape
    (3, 2)

    See Also
    --------
    survcraft.losses.BaseSurvivalLoss : Scalar objective contract and composition.
    """
    input: BaseInputAdapter = field(default_factory=FeedForwardNetAdapter)
    survival: BaseSurvivalAdapter = field(default_factory=ExponentialSurvivalAdapter)
    loss: BaseSurvivalLoss = field(default_factory=BrierLoss)

    batch_size: int = 256
    learning_rate: float = 0.005
    weight_decay: float = 0.
    epochs: int = 10
    warm_start: bool = False

    early_stopping: bool = False
    validation_ratio: float = 0.1
    early_stopping_patience: int = 10
    data_loader_num_workers: int = 0
    preload_data: bool = False # preload data on gpu (if device is gpu), maybe find better name
    gradient_clipping: bool = False

    # these options give convenience but may have speed impact, should evaluate with some tests
    history: bool = False # collect training history data
    bulk_batching: bool = True
    skip_event_free_batches: bool = False
    compile: bool = False
    compile_kwargs: dict = field(default_factory=lambda: {"mode": "reduce-overhead"})

    def _make_data_loader(
        self, dataset: torch.utils.data.Dataset, *, shuffle: bool = False
    ) -> torch.utils.data.DataLoader:
        r"""Build a loader for tensor data or a validation/training subset.

        Parameters
        ----------
        dataset : torch.utils.data.TensorDataset or torch.utils.data.Subset
            Dataset supporting whole-batch indexing by a list of indices.
        shuffle : bool, default=False
            Shuffle sample indices each epoch.

        Returns
        -------
        torch.utils.data.DataLoader
            Feature, event, and time batches, including the final partial batch.
        """
        if self.bulk_batching:
            sampler = (
                torch.utils.data.RandomSampler(dataset) if shuffle
                else torch.utils.data.SequentialSampler(dataset)
            )
            return torch.utils.data.DataLoader(
                dataset,
                batch_size=None,
                sampler=torch.utils.data.BatchSampler(
                    sampler, batch_size=self.batch_size, drop_last=False
                ),
                num_workers=self.data_loader_num_workers,
            )
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.data_loader_num_workers,
        )

    @staticmethod
    def _extract_target(
        y: numpy.ndarray, name: str
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        r"""Validate and copy a positional structured survival target.

        Parameters
        ----------
        y : numpy.ndarray, shape (n_samples,)
            Exactly two scalar fields: boolean event or nonnegative integer
            cause code, then real numeric time.
        name : str
            Argument name used in diagnostics.

        Returns
        -------
        tuple of numpy.ndarray
            Copies of the event and time fields.

        Raises
        ------
        ValueError
            If the target format is invalid or times are non-finite or negative.
        """
        if not isinstance(y, numpy.ndarray) or y.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional NumPy structured array")
        names = y.dtype.names
        if names is None or len(names) != 2:
            raise ValueError(f"{name} must have exactly two fields: event first, time second")
        event, time = y[names[0]], y[names[1]]
        if event.ndim != 1 or not _is_valid_event(event):
            raise ValueError(f"{name}'s first field must contain scalar boolean events or nonnegative integer cause codes")
        if time.ndim != 1 or time.dtype.kind not in "iuf":
            raise ValueError(f"{name}'s second field must contain scalar real numeric times")
        if not numpy.isfinite(time).all() or (time < 0).any():
            raise ValueError(f"{name}'s times must be finite nonnegative numbers")
        return event.copy(), time.copy()

    def _prepare_cause_codes(self, event: numpy.ndarray, name: str) -> numpy.ndarray:
        r"""Validate cause codes against the model and put them in canonical form.

        Parameters
        ----------
        event : numpy.ndarray of bool or int, shape (n_samples,)
            Observed-event indicators or nonnegative integer cause codes.
        name : str
            Argument name used in diagnostics.

        Returns
        -------
        numpy.ndarray of bool or int, shape (n_samples,)
            ``event`` unchanged for multi-cause models and boolean events;
            for single-cause models, the all-cause indicator ``event > 0``.

        Raises
        ------
        ValueError
            If the model has several causes and a code exceeds their number.

        Notes
        -----
        Runs on the host arrays before training, so that losses never need a
        device-to-host readback to validate codes. With one cause every event
        is an event of that cause, for any loss, so integer codes are
        collapsed here: the losses then never receive a code larger than the
        number of causes. The rule depends only on the model, not on the loss,
        which may be a combination or a custom callable.
        """
        n_causes = getattr(self.model_.survival_module, "n_causes", 1)
        event = numpy.asarray(event)
        if event.dtype == numpy.bool_:
            return event
        if n_causes == 1:
            # single cause: any positive code is the (only) event
            return event > 0
        if event.max(initial=0) > n_causes:
            raise ValueError(
                f"{name} codes go up to {event.max()} but the model has {n_causes} causes"
            )
        return event

    def fit(
        self,
        X: numpy.ndarray,
        y: numpy.ndarray,
        X_test: Optional[numpy.ndarray] = None,
        y_test: Optional[numpy.ndarray] = None,
    ) -> SurvivalPredictor:
        r"""Train using a structured array of event and censoring times.

        Parameters
        ----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Numeric features following :class:`SurvivalEstimator`.
        y : numpy.ndarray, shape (n_samples,)
            Structured target with boolean event (or integer cause code) first
            and numeric time second;
            field names are arbitrary. Times must be finite and nonnegative.
        X_test : numpy.ndarray, optional
            Features for optional test-loss history.
        y_test : numpy.ndarray, optional
            Matching structured test outcomes. Both test arguments are needed;
            supplying only one currently leaves test evaluation disabled.

        Returns
        -------
        SurvivalPredictor
            This estimator after training.

        Raises
        ------
        ValueError
            If a supplied structured target violates the target contract or
            an input or survival adapter is simulation-only.
        FailedConvergence
            If an epoch has no usable training batches.

        Notes
        -----
        Uses the constructor warm_start option. Test data do not control early
        stopping. See :meth:`train` for the lower-level training interface.
        """
        event, time = self._extract_target(y, "y")
        train_kwargs = {
            'X': X,
            'event': event,
            'time': time,
            'warm_start': self.warm_start,
        }
        
        if X_test is not None and y_test is not None:
            event_test, time_test = self._extract_target(y_test, "y_test")
            train_kwargs['test_data'] = (
                X_test,
                event_test,
                time_test,
            )
        
        self.train(**train_kwargs)
        return self

    @add_exception_context
    def train(
        self,
        X: numpy.ndarray,
        event: numpy.ndarray,
        time: numpy.ndarray,
        warm_start: bool = False,
        test_data: Optional[tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]] = None,
        test_losses: Optional[Sequence[BaseSurvivalLoss]] = None,
    ) -> None:
        r"""Train with separate event and time vectors.

        Parameters
        ----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Numeric feature matrix.
        event : numpy.ndarray of bool or int, shape (n_samples,)
            True for observed events, False for right censoring; or integer
            cause codes, 0 for right censoring and k >= 1 for cause k.
        time : numpy.ndarray, shape (n_samples,)
            Finite nonnegative event or censoring times. Zero times trigger a
            warning because some distributions are singular there.
        warm_start : bool, default=False
            Reuse existing model weights if present. Overrides the constructor
            option for this call; optimizer state is always recreated.
        test_data : tuple of numpy.ndarray, optional
            ``(X_test, event_test, time_test)`` for test-loss history.
        test_losses : sequence of survcraft.losses.BaseSurvivalLoss, optional
            Test objectives; defaults to the training loss. Recorded under
            their ``history_key()`` (class name plus non-default objective
            arguments; class name for custom callables), so only identically
            configured objectives overwrite each other.

        Returns
        -------
        None
            Updates ``model_`` and, if requested, ``train_history_``.

        Raises
        ------
        ValueError
            If an input or survival adapter (including nested adapters) is
            simulation-only, times are negative, module construction fails,
            or prediction divergence violates the policy.
        AssertionError
            If sample counts do not match or events are neither boolean nor
            nonnegative integer codes.
        FailedConvergence
            If every training batch in an epoch is skipped, or a non-finite
            training loss occurs with check_divergence="raise".

        Notes
        -----
        Uses the algorithm and batching behavior in :class:`SurvivalPredictor`.
        This lower-level entry point does not perform the full structured-target
        validation of :meth:`fit`. Non-finite validation losses are not filtered.
        """
        # check that input and survival adapters do not have the simulation_only flag
        adapters = [("input", self.input), ("survival", self.survival)]
        while adapters:
            name, adapter = adapters.pop()
            if adapter.simulation_only:
                raise ValueError(
                    f"{name} ({type(adapter).__name__}) is simulation-only "
                    "and cannot be used in SurvivalPredictor; use SurvivalSimulator instead"
                )
            for key, value in adapter.get_params(deep=False).items():
                if isinstance(value, (BaseInputAdapter, BaseSurvivalAdapter)):
                    adapters.append((f"{name}.{key}", value))
                elif isinstance(value, (list, tuple)):
                    adapters.extend(
                        (f"{name}.{key}[{i}]", item)
                        for i, item in enumerate(value)
                        if isinstance(item, (BaseInputAdapter, BaseSurvivalAdapter))
                    )

        if not hasattr(self, "model_") or not warm_start:
            self._init_model(X, event, time)
            self.train_history_ = []
            # TODO move here loss compilation and optimizer (into self.loss_ and self.optimizer_) so that in warm start we keep them
            # what about test losses?

        # Cause codes must not exceed the number of model causes, and are
        # collapsed to event > 0 for single-cause models. Doing it here, once
        # on the CPU arrays, spares the losses a device-to-host readback per
        # batch; it also covers warm starts, whose model was built from other data.
        event = self._prepare_cause_codes(event, "event")

        if isinstance(self.loss, Module):
            self.loss.to(self._get_device())

        data_device = self._get_device() if self.preload_data else 'cpu'
        dataset = torch.utils.data.TensorDataset(
            *self._validate_dataset(X, event, time, device=data_device)
        )
        if self.early_stopping:
            train_idx, val_idx = train_test_split(
                list(range(len(dataset))), test_size=self.validation_ratio
            )
            train_dataset = torch.utils.data.Subset(dataset, train_idx)
            val_dataset = torch.utils.data.Subset(dataset, val_idx)
        else:
            train_dataset = dataset
            val_dataset = None

        # Reshuffle event-free batches so the same samples are not skipped each epoch.
        train_dl = self._make_data_loader(train_dataset, shuffle=True)
        min_val_model_state = None
        if self.early_stopping:
            val_dl = self._make_data_loader(val_dataset, shuffle=False)
            min_val_loss = None

        # if test_data > 0 and test_data < 1: # could implement splitting
        if test_data is not None:
            assert len(test_data) == 3
            X_test, event_test, time_test = test_data
            event_test = self._prepare_cause_codes(event_test, "test event")
            X_test, event_test, time_test = self._validate_dataset(X_test, event_test, time_test)
            if test_losses is None:
                test_losses = [self.loss]
            for lf in test_losses:
                if isinstance(lf, Module):
                    lf.to(self._get_device())
            # History keys describe each objective, including its non-default
            # arguments (e.g. "FullLikelihoodLoss(censoring_alpha=0.5)"), so that losses of
            # the same class with different arguments do not overwrite each other.
            # Custom callables without history_key fall back to their class name.
            test_loss_keys = [
                lf.history_key() if hasattr(lf, "history_key") else lf.__class__.__name__
                for lf in test_losses
            ]

        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        training_loss = self.loss
        if self.compile:
            training_loss = torch.compile(training_loss, **self.compile_kwargs)
        epoch = -1
        transfer_batches_to = self._get_device() if self._get_device() != data_device else None
        
        for epoch in range(self.epochs):
            # TRAINING
            self.model_.train()
            
            train_losses = torch.empty(
                len(train_dl), dtype=torch.float64, device=self._get_device()
            )
            usable_batches = 0
            event_free_batches = 0
            nonfinite_loss_batches = 0
            for batch, (Xb, eb, tb) in enumerate(train_dl):
                if self.skip_event_free_batches and not eb.any():
                    event_free_batches += 1
                    continue
                if transfer_batches_to is not None:
                    Xb = Xb.to(transfer_batches_to)
                    eb = eb.to(transfer_batches_to)
                    tb = tb.to(transfer_batches_to)

                loss = training_loss(self.model_, Xb, eb, tb, check_divergence=self.check_divergence)
                if self.check_divergence != "no":
                    loss_num = loss.item()
                    if not math.isfinite(loss_num):
                        msg = f"Epoch {epoch}, batch {batch} produced non-finite loss: {loss_num}"
                        if self.check_divergence == "raise":
                            raise FailedConvergence(msg)
                        elif self.check_divergence == "warn":
                            warnings.warn(msg)

                        nonfinite_loss_batches += 1
                        continue  # ignore batch

                train_losses[usable_batches] = loss.detach()
                usable_batches += 1
                optimizer.zero_grad()
                loss.backward()
                if self.gradient_clipping:
                    torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                optimizer.step()

                if self.verbose >= 3:
                    if self.check_divergence == "no":
                        loss_num = loss.item()
                    print(f"Epoch {epoch}, training batch {batch}, loss = {loss_num}")
            if event_free_batches or nonfinite_loss_batches:
                reasons = []
                if event_free_batches:
                    reasons.append(f"batches without events: {event_free_batches}")
                if nonfinite_loss_batches:
                    reasons.append(f"batches with non-finite losses: {nonfinite_loss_batches}")
                msg = f"Skipped training batches in epoch {epoch} ({len(train_dl)} total): " + "; ".join(reasons)
                if not usable_batches:
                    msg += "; no usable training batches remain"
                warnings.warn(msg)
                if not usable_batches:
                    raise FailedConvergence(msg)

            train_losses = train_losses[:usable_batches].cpu().numpy()

            # VALIDATION
            if val_dataset is not None:
                self.model_.eval()
                epoch_val_losses = torch.zeros(
                    len(val_dl), dtype=torch.float32, device=self._get_device()
                )
                with torch.no_grad():
                    for batch, (Xb, eb, tb) in enumerate(val_dl):
                        if transfer_batches_to is not None:
                            Xb = Xb.to(transfer_batches_to)
                            eb = eb.to(transfer_batches_to)
                            tb = tb.to(transfer_batches_to)
                        val_loss = self.loss(self.model_, Xb, eb, tb, check_divergence=self.check_divergence)
                        epoch_val_losses[batch] = val_loss
                    mean_val_loss = torch.mean(epoch_val_losses).item()

                    # early stopping code
                    if (
                        min_val_loss is None or mean_val_loss < min_val_loss
                    ):  # first epoch or new min loss
                        min_val_model_state = copy.deepcopy(self.model_.state_dict())
                        min_val_loss = mean_val_loss
                        min_val_epoch = epoch
                    else:  # no improvement
                        if epoch - min_val_epoch >= self.early_stopping_patience:
                            if self.verbose > 0:
                                print(f"Early stop at epoch {epoch}")
                            break

            if self.verbose >= 1:
                if self.verbose == 2 or epoch % int(max(1, self.epochs / 20)) == 0:
                    print(
                        f"Epoch {epoch}, training loss = {train_losses.mean().item()}",
                        end="",
                    )
                    if val_dataset is not None:
                        print(f", validation loss = {mean_val_loss}", end="")
                    print()

            # test dataset
            test_losses_vals = {}
            if self.history and test_data:
                self.model_.eval()
                with torch.no_grad():
                    test_losses_vals = {
                        key: lf(
                            self.model_, X_test, event_test, time_test,
                            check_divergence=self.check_divergence,
                        ).item()
                        for key, lf in zip(test_loss_keys, test_losses)
                    }

            if self.history:
                self.train_history_.append((train_losses, test_losses_vals))
        if self.early_stopping and min_val_model_state is not None:
            self.model_.load_state_dict(min_val_model_state)
        if epoch >= 0 and self.verbose >= 1:
            print(
                f"Final epoch {epoch}, training loss = {train_losses.mean()}",
                end="",
            )
            if val_dataset is not None:
                print(f", validation loss = {mean_val_loss}", end="")
            print()

    
    def get_distribution_params(self, X: numpy.ndarray) -> dict[str, Tensor]:
        r"""Inspect named distribution parameters as device-resident tensors.

        Parameters
        ----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Numeric feature matrix.

        Returns
        -------
        dict of str to torch.Tensor
            Transformed parameter groups of shape ``(n_samples, group_width)``
            on ``device_``, computed without gradients.

        Raises
        ------
        RuntimeError
            If ``model_`` has not been initialized.

        Notes
        -----
        Sets evaluation mode. Unlike ``predict("params", X)``, this returns
        PyTorch tensors and bypasses the divergence checks in TorchModel.forward.

        See Also
        --------
        SurvivalEstimator.predict : NumPy parameter inspection.
        """
        if not hasattr(self, "model_"):
            raise RuntimeError("Model is not trained. Call 'train' before using this method.")
        
        self.model_.eval()
        X_tensor = self._tensor(X)
        with torch.no_grad():
            processed_params = self.model_.get_processed_params(X_tensor)
        return processed_params  # Return PyTorch tensors directly


@dataclass
class SurvivalSimulator(SurvivalEstimator):
    r"""Sample discretized right-censored outcomes from a fixed survival model.

    Parameters
    ----------
    input : BaseInputAdapter, optional
        Feature-map factory; defaults to a new LinearFunctionInputAdapter.
    survival : BaseSurvivalAdapter, optional
        Distribution factory; defaults to a new ExponentialSurvivalAdapter.
    loss : survcraft.losses.BaseSurvivalLoss, optional
        Inherited option, unused by simulation; defaults to None.
    device : str or sequence of str, default='cpu'
        PyTorch device or nonempty list of candidate devices. One candidate
        is randomly chosen and cached on first use, not distributed across.
    verbose : int, default=0
        Training output level: 0 is quiet, 1 periodic, 2 per epoch, 3 per batch.
    check_divergence : {'raise', 'warn', 'no'}, default='raise'
        Policy passed to losses and model prediction calls: raise or warn on
        non-finite raw parameters, predictions and training losses, or
        disable the checks for no. Under warn, a training batch with a
        non-finite loss is dropped.

    Attributes
    ----------
    model_ : TorchModel
        Assembled model, present after predictor initialization or the first
        simulator prediction. Its presence alone does not prove successful training.
    device_ : str
        Cached device, created on first device use.

    Notes
    -----
    Uses all inherited options and contracts in :class:`SurvivalEstimator`.
    The first prediction or simulation builds the model without outcomes.
    The inherited ``fit`` is a no-op. Later calls reuse the model, requiring
    the same feature width; changing adapter options does not rebuild it.

    For a zero-based grid :math:`t_0,\ldots,t_{m-1}`, sampling uses
    :math:`p_j = F(t_{j+1})-F(t_j)` for :math:`j<m-1`, and
    :math:`p_c = 1-\sum_j p_j`. Probabilities are clipped to [0, 1] and
    renormalized. An event is placed at its interval midpoint; the last
    category is censoring at :math:`t_{m-1}`. This is a grid approximation,
    not continuous inverse-CDF sampling. When :math:`F(0)>0`, that initial
    mass is included in censoring rather than the first interval.

    Examples
    --------
    >>> import numpy as np
    >>> simulator = SurvivalSimulator()
    >>> y = simulator.simulate(np.ones((3, 1)), [0.0, 1.0, 2.0], seed=0)
    >>> y.dtype.names
    ('event', 'time')
    """
    input: BaseInputAdapter = field(default_factory=LinearFunctionInputAdapter)
    survival: BaseSurvivalAdapter = field(default_factory=ExponentialSurvivalAdapter)
    # precision: torch.dtype = torch.float64

    def predict(
        self,
        mode: str,
        X: numpy.ndarray,
        times: Optional[ArrayLike] = None,
    ) -> ArrayPrediction:
        # in simulator
        # assert isinstance(mode, str)
        r"""Initialize the simulation model if needed, then predict.

        Parameters
        ----------
        mode : {'failure', 'survival', 'density', 'hazard', 'survival_and_density', 'log_failure', 'log_survival', 'log_density', 'log_hazard', 'expected_time', 'median_time', 'risk', 'params'}
            Distribution quantity to evaluate; see :class:`SurvivalEstimator`.
        X : numpy.ndarray, shape (n_samples, n_features)
            Numeric features following the shared estimator contract.
        times : array-like, scalar or shape (n_times,), optional
            Shared nonnegative evaluation times; required for time-dependent
            modes and omitted for summaries and parameters.

        Returns
        -------
        numpy.ndarray, tuple or dict of str to numpy.ndarray
            A matrix ``(n_samples, n_times)`` for a time vector, a vector
            ``(n_samples,)`` for a scalar time or summary, or named parameter
            arrays ``(n_samples, group_width)`` for ``params``. For models with
            K > 1 causes, ``failure`` (the cumulative incidence functions),
            ``density`` (subdensities) and ``hazard`` (cause-specific hazards)
            have a trailing axis of length K, as do their log modes, while
            ``survival`` and ``log_survival`` are all-cause. ``survival_and_density`` returns the tuple
            (survival, density, hazard).

        Notes
        -----
        Uses :meth:`SurvivalEstimator.predict` and its mode validation.
        Initialization uses no observed outcomes and caches ``model_`` on first use.
        """
        if not hasattr(self, "model_"):
            self._init_model(X, None, None)

        return super().predict(mode, X, times=times)

    def simulate(
        self,
        X: numpy.ndarray,
        times: ArrayLike,
        seed: Optional[int] = None,
    ) -> numpy.ndarray:
        r"""Sample event times on a grid with censoring at its final point.

        Parameters
        ----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Numeric features following :class:`SurvivalEstimator`.
        times : array-like, shape (n_times,)
            At least two finite nonnegative points starting at zero and strictly
            increasing, including after float32 conversion.
        seed : int, optional
            Seed for the local NumPy sampling generator; does not seed model
            initialization or random input weights.

        Returns
        -------
        numpy.ndarray, shape (n_samples,)
            Structured array with boolean event and float32 time fields. Events
            occur at interval midpoints; censoring occurs at the final grid point.

        Raises
        ------
        ValueError
            If the grid is invalid or model prediction fails.

        Notes
        -----
        Uses the probability formulas in :class:`SurvivalSimulator`. Negative
        CDF increments print diagnostics and are clipped before normalization;
        this can hide a nonmonotone failure curve. Initial mass F(0) is not
        sampled as an event.
        """
        times = _validate_time_grid(times, name="times")
        if not hasattr(self, "model_"):
            self._init_model(X, None, None)

        # compute probability of event for each time (interval)
        # all-cause failure, also for competing-risks models
        f = 1.0 - cast(numpy.ndarray, self.predict("survival", X, times))
        p = numpy.zeros_like(f)
        p[..., :-1] = f[..., 1:] - f[..., :-1]
        monot = f[..., 1:] >= f[..., :-1]
        if not monot.all():
            print(f"{self.survival} monotonicity failure(s): {1 - (monot).mean()}")
        # assert monot.all(), f'monotonicity failure {~(monot).sum()}'
        # FIXME we have precision problems here, slightly negative probs and sums that are not 1 due to rounding
        # assert p.min() > -3e-8, f'p.min() == {p.min()} at {numpy.argmin(p)} of {p.shape}'
        if p.min() < -3e-8:
            print(
                f"{self.survival} positivity failure: p.min() == {p.min()} at {numpy.argmin(p)} of {p.shape}"
            )
        p[:, -1] = 1.0 - p[:, :-1].sum(axis=1)
        # fix rounding errors
        p = p.clip(min=0, max=1.0)
        p = p / p.sum(axis=1).reshape(-1, 1)

        # FIXME in systematic simulations there is a monotonicity failure with the LogNormal survival...
        # for i in range(f.shape[1] - 1):
        #    fail = f[:, i] > f[:, i + 1]
        #    if torch.any(fail):
        #        print('monoton fail', numpy.min(p), self.model_, fail.sum().item(), i, f[fail, i - 1:i+3])

        # print('p', p.min(axis=1))

        # print('ciao', p.shape)
        # sample events
        rng = numpy.random.default_rng(seed=seed)
        event_time = numpy.zeros(p.shape[0])
        # get the center of each time interval, keep last value unchanged
        # Compute in float64 to avoid overflow when adding large finite points.
        midpoint_grid = times.astype(numpy.float64)
        mid_times = numpy.concatenate(((midpoint_grid[1:] + midpoint_grid[:-1]) / 2, midpoint_grid[-1:]))
        event_indicator = numpy.zeros(p.shape[0], dtype=bool)
        for i, pi in enumerate(p):
            # if any(pi < 0):
            #    print(i, pi.min(), pi.argmin(), pi)
            #    event_time[i] = -1
            # else:
            interval = rng.choice(len(pi), p=pi)
            event_time[i] = mid_times[interval]
            event_indicator[i] = interval < len(pi) - 1
        # event_time = numpy.array([
        #   times[rng.choice(p.shape[1], p=p[i])]
        #    for i in range(p.shape[0])
        # ])

        # build a structure array like in scikit-survival
        y = numpy.zeros(len(X), dtype=[("event", "?"), ("time", "f4")])
        y["event"], y["time"] = event_indicator, event_time

        return y

class FailedConvergence(Exception):
    r"""Signal that a training epoch has no usable batches.

    See Also
    --------
    SurvivalPredictor.train : Skipped-batch handling.
    """
    pass
