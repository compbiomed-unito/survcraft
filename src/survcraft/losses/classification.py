r"""Composable scalar objectives for right-censored survival models.

Notes
-----
Losses receive the model itself and request the prediction modes they
need. See :class:`BaseSurvivalLoss` for tensor, device, and composition
contracts. Classification objectives omit uninformative censored pairs;
they do not implement inverse-probability-of-censoring weighting (IPCW).
"""

import torch
from torch import Tensor
from typing import Callable
import abc
import inspect

from .numerics import safe_log  # re-exported: the floor of the default log modes
def build_classification_targets(failure, pred_times, events, times):
    r"""Build predictions, informative masks and binary labels for classification.

    Parameters
    ----------
    failure : torch.Tensor, shape (n_samples, n_pred_times, n_causes)
        Cumulative incidence functions :math:`F_k(u_j)` (``failure`` mode).
    pred_times : torch.Tensor, shape (n_pred_times,)
        Shared evaluation times.
    events : torch.Tensor of int64, shape (n_samples,)
        Cause codes, 0 meaning right censoring.
    times : torch.Tensor, shape (n_samples,)
        Observed times.

    Returns
    -------
    preds : torch.Tensor, shape (n_samples, n_pred_times)
        Predicted probability that the outcome of sample i at :math:`u_j`
        is its observed one: the all-cause failure :math:`\sum_kF_k=1-S`
        while at risk, the CIF of the observed cause afterwards.
    mask : torch.Tensor of bool, shape (n_samples, n_pred_times)
        Informative (sample, time) pairs.
    labels : torch.Tensor of bool, shape (n_samples, n_pred_times)
        Binary labels: event occurred by :math:`u_j`.

    Notes
    -----
    With :math:`d_i` the cause code of sample i,

    .. math::

        p_{ij}=\begin{cases}\sum_kF_{ik}(u_j) & t_i>u_j\\
                             F_{id_i}(u_j) & t_i\leq u_j\end{cases},\quad
        M_{ij}=\mathbf{1}\{t_i>u_j\ \mathrm{or}\ d_i>0\},\quad
        y_{ij}=\mathbf{1}\{t_i\leq u_j\}.

    With a single cause every event is an event of that cause. Codes larger
    than ``n_causes`` are not detected here (that would need a
    device-to-host readback); see :func:`_select_cause`.
    """
    # (n, T): sample i is still event-free at u_j; otherwise its outcome at
    # u_j is known, unless it is censored
    at_risk = times.unsqueeze(-1) > pred_times
    mask = at_risk | (events > 0).unsqueeze(-1)
    preds = torch.where(at_risk, failure.sum(dim=-1), _select_cause(failure, events))
    return preds, mask, ~at_risk


class ClassificationLoss(BaseSurvivalLoss):
    r"""Define classification objectives on informative time/outcome pairs.

    Parameters
    ----------
    gpu_mode : bool, default=False
        Use fixed-size masked, elementwise reduction when True, or indexed
        mean reduction when False. These paths are intended for GPU and CPU
        respectively, but either can run on either device. Selection is
        explicit, independent of the input device.

    Attributes
    ----------
    gpu : bool
        Selected reduction path, initialized from gpu_mode.

    Notes
    -----
    Events are cause codes :math:`d_i\in\{0,\dots,K\}`, 0 meaning right
    censoring; a boolean indicator is read as a single cause (codes 0/1).
    The model is evaluated once, in mode ``failure`` (the cumulative
    incidence functions :math:`F_k`), at evaluation times :math:`u_j`. Each
    (sample, time) pair classifies whether an event occurred by :math:`u_j`
    (see :func:`build_classification_targets`): while sample i is at risk,
    the prediction is the all-cause failure :math:`1-S_i(u_j)=\sum_kF_{ik}(u_j)`
    with label 0; after its event of cause k it is :math:`F_{ik}(u_j)` with
    label 1; after its censoring the pair is omitted. For the squared error
    this gives :math:`(1-S_i(u_j))^2` and :math:`(1-F_{ik}(u_j))^2`. With a
    single cause it is the usual all-cause classification of :math:`F`. No
    IPCW correction is applied. :class:`BCEBatchTimesLoss` evaluates its
    objective in log space instead, with a second model evaluation.

    For :class:`survcraft.survival.CompetingRisksSurvivalModule`
    ``failure`` requires a numerical integration.

    The reduction is a mean over all informative (sample, time) pairs, not
    an average of per-time means. An empty mask can produce NaN.

    Event codes must not exceed the number of model causes K. This is not
    checked here, since it needs a device-to-host readback per batch, but
    once on the CPU by :meth:`survcraft.adapters.SurvivalPredictor.train`.

    With gpu_mode=True, predictions and labels keep their full (n, T) shape
    during reduction; excluded predictions are replaced with safe values
    before evaluating the criterion. With gpu_mode=False, informative pairs
    are selected by boolean indexing. Both paths use labels with the
    prediction dtype and compute the same objective up to floating-point
    rounding. Neither repairs invalid upstream gradients. Grid selection can
    still synchronize CUDA even in the masked path.

    Subclasses select times with get_times and a classification criterion
    with get_classification_loss. The indexed path requires a scalar mean;
    the masked path requires reduction="none" and one loss per pair.
    """

    def __init__(self, gpu_mode: bool = False):
        r"""Initialize the reduction path; see ClassificationLoss."""
        super().__init__()
        self.gpu = gpu_mode

    @abc.abstractmethod
    def get_times(self, event: torch.BoolTensor, time: Tensor) -> Tensor:
        r"""Choose the shared classification evaluation grid.

        Parameters
        ----------
        event : torch.Tensor of bool, shape (n_samples,)
            All-cause observed-event indicators.
        time : torch.Tensor, shape (n_samples,)
            Observed event or censoring times.

        Returns
        -------
        torch.Tensor, shape (n_pred_times,)
            Shared evaluation times on the data device.
        """
        ...
    @staticmethod
    @abc.abstractmethod
    def get_classification_loss() -> Callable[..., Tensor]:
        r"""Return the criterion for indexed or masked reduction.

        Returns
        -------
        callable
            Function accepting predictions and labels of the same dtype.
            The default reduction must be a scalar mean for the indexed path.
            For gpu_mode=True, it must also accept reduction="none" and return
            losses matching the input shape.
        """
        ...

    def forward(self, model, x, events, times, *, check_divergence="raise"):
        r"""Compute the scalar objective defined by this loss.

        Parameters
        ----------
        model : torch.nn.Module
            Callable ``model(mode, x, times=None, *, check_divergence="raise")``
            following the prediction contract of survcraft.adapters.TorchModel,
            supporting the ``failure`` mode.
        x : torch.Tensor, shape (n_samples, n_features)
            Floating feature matrix on the model device.
        events : torch.Tensor of bool or int, shape (n_samples,)
            Cause codes, 0 for right censoring and k >= 1 for cause k; a
            boolean tensor is read as codes 0/1.
        times : torch.Tensor, shape (n_samples,)
            Finite nonnegative event or censoring times on the model device.
        check_divergence : {"raise", "warn", "no"}, default="raise"
            Per-call policy following :meth:`BaseSurvivalLoss.forward`.

        Returns
        -------
        torch.Tensor, shape ()
            Scalar loss to minimize, differentiable where the selected objective
            and predictions allow.

        Raises
        ------
        TypeError
            If events are neither boolean nor integer.
        ValueError
            If outcome shapes are invalid.

        See Also
        --------
        ClassificationLoss : Implemented formula and reduction.
        BaseSurvivalLoss : Shared model, tensor, and device contracts.
        """
        events = check_survival_outcomes(events, times)
        # the evaluation grid depends on events of any cause
        pred_times = self.get_times(events > 0, times)

        failure = model("failure", x, pred_times, check_divergence=check_divergence)
        preds, mask, y = build_classification_targets(failure, pred_times, events, times)

        if self.gpu:
            # Keep masks on-device instead of extracting variable-length pairs.
            # Mask before the criterion: NaNs and invalid BCE probabilities in
            # excluded pairs must never enter its forward/backward calculation.
            safe_preds = preds.masked_fill(~mask, 0.5)
            pair_losses = self.get_classification_loss()(
                safe_preds, y.to(preds.dtype), reduction="none")
            return pair_losses.masked_fill(~mask, 0.0).sum() / mask.sum()
        # informative pairs and their binary outcomes
        return self.get_classification_loss()(preds[mask], y[mask].to(preds.dtype))


class ClassificationBatchTimesLoss(ClassificationLoss):
    r"""Select a capped evaluation grid from batch outcomes.

    Parameters
    ----------
    max_times : int or None, default=100
        Maximum evaluation grid length; should be positive. None keeps every
        candidate time.
    only_event_times : bool, default=True
        Use event times (of any cause) if there are events; otherwise use all
        observed times.
    unique_times : bool, default=False
        Remove duplicates before truncation using torch.unique.
    random_sampling : bool, default=False
        Randomly permute candidates before truncation when the count exceeds
        max_times. Uses the global PyTorch RNG on the time tensor's device.
    gpu_mode
        See :class:`ClassificationLoss`.

    Notes
    -----
    Abstract: subclasses supply get_classification_loss. Without random sampling, takes the first max_times candidates in their
    current order (sorted if unique_times=True). Repeated times otherwise
    contribute repeatedly to the loss. Candidate options are not validated.
    Event-time extraction and optional deduplication still require dynamic
    output sizes on CUDA. With only_event_times=False and unique_times=False,
    grid selection uses no data-dependent host readback.
    """
    # arguments shown in history_key when not at their defaults
    objective_params = ("max_times", "only_event_times", "unique_times", "random_sampling")

    def __init__(self, max_times=100, only_event_times=True, unique_times=False, random_sampling=False, *, gpu_mode=False):
        r"""Initialize objective options and registered state.

        See Also
        --------
        ClassificationBatchTimesLoss : Constructor parameters and objective definition.
        """
        super().__init__(gpu_mode=gpu_mode)
        self.max_times = max_times
        self.only_event_times = only_event_times
        self.unique_times = unique_times
        self.random_sampling = random_sampling

    def get_times(self, events: torch.BoolTensor, times: Tensor) -> Tensor:
        r"""Filter, optionally deduplicate, and cap batch times.

        Parameters
        ----------
        events : torch.Tensor of bool, shape (n_samples,)
            Observed-event indicators.
        times : torch.Tensor, shape (n_samples,)
            Observed times.

        Returns
        -------
        torch.Tensor, shape (n_pred_times,)
            Selected times; see the constructor selection rules.
        """
        t = times
        if self.only_event_times:
            # nonzero synchronizes once on CUDA; its output length is then
            # CPU-visible metadata, avoiding a separate events.any() read.
            event_indices = events.nonzero(as_tuple=True)[0]
            if event_indices.numel():
                t = times.index_select(0, event_indices)
        if self.unique_times:
            t = torch.unique(t)
        if self.max_times is not None and len(t) > self.max_times:
            if self.random_sampling:
                t = t[torch.randperm(len(t), device=t.device)]
            t = t[:self.max_times]

        return t


class ClassificationFixedTimesLoss(ClassificationLoss):
    r"""Use a fixed grid for subclass-defined classification objectives.

    Parameters
    ----------
    times : torch.Tensor, shape (n_pred_times,), optional
        Shared evaluation times on the model device. A real tensor is
        required for evaluation despite the constructor default None.
    gpu_mode
        See :class:`ClassificationLoss`.

    Attributes
    ----------
    times : torch.Tensor or None
        Ordinary attribute, not a registered buffer.

    Notes
    -----
    Abstract: subclasses supply get_classification_loss.
    """
    # arguments shown in history_key when not at their defaults
    objective_params = ("times",)

    def __init__(self, times=None, *, gpu_mode=False):
        r"""Initialize objective options and registered state.

        See Also
        --------
        ClassificationFixedTimesLoss : Constructor parameters and objective definition.
        """
        super().__init__(gpu_mode=gpu_mode)
        self.times = times

    def get_times(self, events, times):
        r"""Return the stored evaluation grid unchanged.

        Parameters
        ----------
        events : torch.Tensor
            Unused batch event indicators.
        times : torch.Tensor
            Unused batch observed times.

        Returns
        -------
        torch.Tensor or None
            The constructor-supplied times attribute.
        """
        return self.times
