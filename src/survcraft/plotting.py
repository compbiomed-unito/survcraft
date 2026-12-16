r"""Plot survival distributions and recorded training losses.

Notes
-----
Requires the plotting extras: pandas, matplotlib, and seaborn. Functions
create matplotlib figures as side effects and return None unless stated
otherwise. Model data and prediction contracts are in SurvivalEstimator.
"""

import colorsys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba_array
from matplotlib.lines import Line2D

from .util import detect_max_survival_time

def _extract_times_events(y):
    """Return (times, events) from structured or 2-column targets."""
    if y is None:
        return None, None

    if getattr(y, "dtype", None) is not None and y.dtype.names:
        time_name = "time" if "time" in y.dtype.names else y.dtype.names[1]
        event_name = "event" if "event" in y.dtype.names else y.dtype.names[0]
        return y[time_name], y[event_name]

    return y[:, 0], y[:, 1]


def plot_outputs(model, X, y=None, max_time=None):
    r"""Plot the predicted failure, density, and hazard curves of each sample, one block per cause.

    Parameters
    ----------
    model : SurvivalEstimator
        Initialized estimator; models with several causes must support the
        ``module_conditional_survival``, ``cif``, ``cs_density``, and ``cs_hazard`` modes.
    X : numpy.ndarray, shape (n_samples, n_features)
        Features of the samples.
    y : structured array or numpy.ndarray of shape (n_samples, 2), optional
        Observed outcomes; events are boolean indicators or integer cause
        codes (0 = censored, k >= 1 = cause k).
    max_time : float, optional
        Final evaluation time, inferred with detect_max_survival_time when omitted.

    Returns
    -------
    None
        The figure is available through matplotlib.pyplot.

    Notes
    -----
    A single-cause model gets one row with :math:`F(t)`, :math:`f(t)`, and
    :math:`h(t)`. With K > 1 causes, the block of cause k has the module-conditional
    :math:`1 - S_k(t)`, :math:`f_k(t) = h_k(t) S_k(t)`, and :math:`h_k(t)` in
    its first row, and in its second row the quantities adjusted for the
    competing causes: the CIF :math:`F_k(t)`, the subdensity
    :math:`f_k(t)\prod_{j\neq k}S_j(t)`, and the subdistribution hazard
    :math:`f_k(t)\prod_{j\neq k}S_j(t) / (1 - F_k(t))`. The cause-specific
    hazard is not shown separately since it equals :math:`h_k(t)`.

    With y, samples with an event of the cause of a block are colored by the
    percentage rank of their event time (0 earliest, 100 latest) with the
    viridis colormap and marked at that time on the
    density and hazard panels, while the other samples are grey; censored
    samples are marked at their censoring time on the failure panels. Without y, each sample keeps
    one color of the matplotlib color cycle across all panels.
    """
    X = np.asarray(X)
    if max_time is None:
        max_time = detect_max_survival_time(model, X)
        print("estimated max time:", max_time)
    time_grid = np.linspace(0.0, max_time, 101)
    n_samples = len(X)

    def tail(mode):
        # Hazards can be infinite at t=0 (e.g. Weibull with shape < 1), which
        # predict rejects: evaluate from the second grid point and leave t=0
        # as NaN so matplotlib skips it.
        pred = model.predict(mode, X, time_grid[1:])
        return np.concatenate([np.full_like(pred[:, :1], np.nan), pred], axis=1)

    cif = model.predict("cif", X, time_grid)
    n_causes = cif.shape[-1]
    if n_causes == 1:
        # rows[k] lists (title, values of shape (n_samples, n_times)) per panel row
        rows = [[[("Failure $F(t)$", cif[..., 0]),
                  ("Density $f(t)$", model.predict("density", X, time_grid)),
                  ("Hazard $h(t)$", tail("hazard"))]]]
    else:
        module_conditional_failure = 1.0 - model.predict("module_conditional_survival", X, time_grid)
        hazard = tail("cs_hazard")
        module_conditional_density = hazard * (1.0 - module_conditional_failure)
        cs_density = model.predict("cs_density", X, time_grid)
        with np.errstate(divide="ignore", invalid="ignore"):
            sub_hazard = cs_density / (1.0 - cif)
        rows = [[[(f"Module-conditional failure $1 - S_{k + 1}(t)$", module_conditional_failure[..., k]),
                  (f"Module-conditional density $f_{k + 1}(t)$", module_conditional_density[..., k]),
                  (f"Module-conditional hazard $h_{k + 1}(t)$", hazard[..., k])],
                 [(f"CIF $F_{k + 1}(t)$", cif[..., k]),
                  (f"Subdensity of cause {k + 1}", cs_density[..., k]),
                  (f"Subdistribution hazard of cause {k + 1}", sub_hazard[..., k])]]
                for k in range(n_causes)]

    times, events = _extract_times_events(y)
    if times is not None:
        times, events = np.asarray(times, dtype=float), np.asarray(events).astype(int)
    alpha = min(1.0, 3 / np.sqrt(n_samples))
    cmap = plt.get_cmap("viridis")

    n_rows = len(rows[0])
    fig = plt.figure(figsize=(16, 4 * n_rows * n_causes), layout="constrained")
    subfigs = np.atleast_1d(fig.subfigures(n_causes, 1))
    for k, (subfig, block) in enumerate(zip(subfigs, rows)):
        axes = subfig.subplots(n_rows, 3, sharex=True, squeeze=False)
        if n_causes > 1:
            subfig.suptitle(f"Cause {k + 1}", fontweight="bold")
        if times is not None:
            # with a single cause, any event counts
            has_event = events == k + 1 if n_causes > 1 else events > 0
            # color by rank among the sorted event times, so colors spread evenly over the events
            event_times = np.sort(times[has_event])
            # rank as a percentage: 0 for the earliest event, 100 for the latest
            rank = 100 * np.searchsorted(event_times, times) / max(len(event_times) - 1, 1)
            norm = plt.Normalize(0, 100)
            colors = cmap(norm(rank))
            cbar = subfig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, fraction=0.02, pad=0.01,
                                   label=f"Event time rank (%){'' if n_causes == 1 else f', cause {k + 1}'}")
            cbar.set_ticks(np.arange(0, 101, 10))
        else:
            has_event = np.ones(n_samples, dtype=bool)
            # matplotlib color cycle, as in the default line colors
            cycle_colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
            colors = to_rgba_array([cycle_colors[i % len(cycle_colors)] for i in range(n_samples)])

        for row_axes, row in zip(axes, block):
            for col, (ax, (title, values)) in enumerate(zip(row_axes, row)):
                # Grey samples first so the colored ones stay on top.
                ax.add_collection(LineCollection([np.column_stack([time_grid, v]) for v in values[~has_event]],
                                                 colors="0.55", linewidths=0.6, alpha=alpha*0.5, zorder=1))
                ax.add_collection(LineCollection([np.column_stack([time_grid, v]) for v in values[has_event]],
                                                 colors=colors[has_event], linewidths=0.8, alpha=alpha, zorder=2))
                if times is not None and col > 0 and has_event.any():
                    t_event = np.minimum(times[has_event], time_grid[-1])
                    at_event = [np.interp(t, time_grid, v) for t, v in zip(t_event, values[has_event])]
                    ax.scatter(t_event, at_event, color='grey', marker="X", s=18, alpha=0.2, zorder=3)
                censored = events == 0 if times is not None else None
                if times is not None and col == 0 and censored.any():
                    # Censored samples are marked at their censoring time on the failure panels.
                    t_cens = np.minimum(times[censored], time_grid[-1])
                    at_cens = [np.interp(t, time_grid, v) for t, v in zip(t_cens, values[censored])]
                    ax.scatter(t_cens, at_cens, color='grey', marker="P", s=18, alpha=0.2, zorder=3)
                finite = values[np.isfinite(values)]
                top = np.quantile(finite, 0.99) if finite.size else 1.0  # ignore spikes near t=0
                ax.set_ylim(0, 1.02 if col == 0 else 1.05 * top if top > 0 else 1.0)
                ax.set_xlim(0, max_time)
                ax.set_title(title, loc="left")
                ax.grid(alpha=0.3)
            row_axes[0].set_ylabel("Probability")
        for ax in axes[-1]:
            ax.set_xlabel("Time")
    return


def _group_cause_colors(n_groups, n_causes, lightness=0.45):
    """Return colors[g][k]: one evenly spaced hue per group, decreasing saturation per cause."""
    hues = (0.6 + np.arange(n_groups) / n_groups) % 1.0  # start from blue
    saturations = np.linspace(1.0, 0.25, n_causes) if n_causes > 1 else [0.85]
    return [[colorsys.hls_to_rgb(h, lightness, s) for s in saturations] for h in hues]


def _aalen_johansen(times, events, n_causes, z=1.96):
    r"""Aalen-Johansen cumulative incidence of each cause with log-log confidence bands.

    Returns the event times prefixed with 0, then arrays of shape
    (n_event_times + 1, n_causes) with the estimate and its lower and upper
    bounds. The variance is the delta-method estimate of Marubini and Valsecchi,

        Var F_k(t) = sum_{t_j <= t} (F_k(t) - F_k(t_j))^2 d_j / (n_j (n_j - d_j))
                     + S(t_{j-1})^2 d_kj (n_j - d_kj) / n_j^3
                     - 2 (F_k(t) - F_k(t_j)) S(t_{j-1}) d_kj / n_j^2,

    expanded into cumulative sums. First-sum terms with n_j = d_j are dropped.
    """
    uniq, inverse = np.unique(times, return_inverse=True)
    # d[j, k]: events of cause k at uniq[j]; column 0 counts censorings
    d = np.zeros((len(uniq), n_causes + 1))
    np.add.at(d, (inverse, events), 1.0)
    n = len(times) - np.r_[0.0, np.cumsum(d.sum(axis=1))[:-1]]  # at risk just before uniq[j]
    keep = d[:, 1:].sum(axis=1) > 0
    t, n, d_k = uniq[keep], n[keep, None], d[keep, 1:]
    d_all = d_k.sum(axis=1, keepdims=True)

    surv_prev = np.r_[1.0, np.cumprod(1.0 - d_all[:, 0] / n[:, 0])[:-1]][:, None]
    F = np.cumsum(surv_prev * d_k / n, axis=0)

    a = np.divide(d_all, n * (n - d_all), out=np.zeros_like(d_all), where=n > d_all)
    b = surv_prev * d_k / n ** 2
    var = (F ** 2 * np.cumsum(a, axis=0) - 2 * F * np.cumsum(F * a, axis=0) + np.cumsum(F ** 2 * a, axis=0)
           + np.cumsum(surv_prev ** 2 * d_k * (n - d_k) / n ** 3, axis=0)
           - 2 * F * np.cumsum(b, axis=0) + 2 * np.cumsum(F * b, axis=0))
    sd = np.sqrt(np.clip(var, 0.0, None))

    # log(-log) transform; the band collapses to F where F is 0 or 1
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.exp(z * sd / (F * np.log(F)))
        lo, hi = F ** (1 / e), F ** e
    valid = (F > 0) & (F < 1)
    lo, hi = np.where(valid, lo, F), np.where(valid, hi, F)

    zero = np.zeros((1, n_causes))
    return np.r_[0.0, t], np.r_[zero, F], np.r_[zero, lo], np.r_[zero, hi]


def _draw_group_curves(ax, cif, time_grid, colors, n_std, show_ci, individual_alpha,
                       times, events, empirical_ci, causes):
    """Draw the expected CIF of the given causes for one group and, if times is given, their Aalen-Johansen estimates.

    cif has shape (n_samples, n_times, n_causes), causes holds the 0-based
    indices of the causes to draw and colors one color per entry of causes.
    """
    for k, color in zip(causes, colors):
        cif_k = cif[..., k]
        # Samples with an event of cause k by t are a sum of independent Bernoulli(F_ik(t)).
        mean = cif_k.mean(axis=0)
        std = np.sqrt(np.sum(cif_k * (1 - cif_k), axis=0)) / len(cif_k)
        if show_ci:
            ax.fill_between(time_grid, np.clip(mean - n_std * std, 0, 1), np.clip(mean + n_std * std, 0, 1),
                            color=color, alpha=0.2, linewidth=0, zorder=1)
        mean_effects = None
        if individual_alpha is not None:
            ax.add_collection(LineCollection([np.column_stack([time_grid, c]) for c in cif_k],
                                             colors=[color], linewidths=0.6, alpha=individual_alpha, zorder=1))
            # Ring in the background color keeps the mean visible over the individual curves.
            mean_effects = [patheffects.Stroke(linewidth=5, foreground=ax.get_facecolor()), patheffects.Normal()]
        ax.plot(time_grid, mean, color=color, linewidth=2.5, zorder=5, path_effects=mean_effects)

    if times is not None:
        # Estimated on all causes: competing events still shape the CIF of cause k.
        aj_times, aj_cif, aj_lo, aj_hi = _aalen_johansen(times, events, cif.shape[-1])
        for k, color in zip(causes, colors):
            ax.step(aj_times, aj_cif[:, k], where="post", color=color, linewidth=2, linestyle="--", zorder=6)
            if empirical_ci:
                ax.fill_between(aj_times, aj_lo[:, k], aj_hi[:, k],
                                step="post", color=color, alpha=0.15, linewidth=0, zorder=2)


def plot_expected_survival(model, X, partition=None, y=None, time_grid=None,
                           show_individual=False, show_ci=True, show_empirical=True, empirical_ci=True,
                           n_std=1.96, n_cols=4, split_causes=True):
    r"""Plot the expected cumulative incidence of groups of samples against their Aalen-Johansen estimates.

    The expected cumulative incidence of cause k in a group is the mean of the
    predicted CIFs of its samples, i.e. the Aalen-Johansen curve the model
    expects for that group. Single-risk models are one-cause models: their CIF
    is 1 - S(t) and the Aalen-Johansen estimate is one minus Kaplan-Meier.

    Parameters
    ----------
    model : SurvivalEstimator
        Initialized estimator supporting the ``cif`` mode.
    X : numpy.ndarray, shape (n_samples, n_features)
        Features of the samples.
    partition : numpy.ndarray of int, shape (n_samples,), optional
        Group label of each sample. Defaults to a single group.
    y : structured array or numpy.ndarray of shape (n_samples, 2), optional
        Observed outcomes of the samples, used for the Aalen-Johansen
        estimates. Events are boolean indicators or integer cause codes
        (0 = censored, k >= 1 = cause k).
    time_grid : numpy.ndarray, optional
        Times where predictions are evaluated. Defaults to 200 points from 0 to
        the largest observed time, or to detect_max_survival_time without y.
    show_individual : bool, default=False
        Also draw the predicted CIFs of each sample.
    show_ci : bool, default=True
        Draw a band of n_std standard deviations around the expected CIFs.
    show_empirical : bool, default=True
        Draw the Aalen-Johansen estimates of each group; requires y.
    empirical_ci : bool, default=True
        Draw the 95% log-log confidence intervals of the Aalen-Johansen estimates.
    n_std : float, default=1.96
        Half-width of the expected CIF band in standard deviations.
    n_cols : int, default=4
        Maximum number of panel columns.
    split_causes : bool, default=True
        With two or more causes, draw a separate figure for each cause instead
        of overlaying all causes in one figure.

    Returns
    -------
    matplotlib.figure.Figure or list of matplotlib.figure.Figure
        With one panel per group; with several groups, a first panel overlays
        all of them without confidence bands. With two or more causes and
        split_causes, a list holding one such figure per cause.

    Notes
    -----
    Each group gets its own hue. When causes share a figure, each cause gets
    its own saturation of that hue. Predictions are solid lines and
    Aalen-Johansen estimates dashed. Aalen-Johansen estimates always account
    for all causes, so competing events are handled in per-cause figures too.

    Given the predicted CIFs :math:`F_{ik}(t)` of the :math:`n` samples of a
    group, the number of samples with an event of cause k by :math:`t` is a
    sum of independent Bernoulli variables, so its fraction has mean
    :math:`\frac{1}{n}\sum_i F_{ik}(t)` and standard deviation
    :math:`\frac{1}{n}\sqrt{\sum_i F_{ik}(t)(1 - F_{ik}(t))}`. The band is
    clipped to [0, 1]. Aalen-Johansen intervals use the delta-method variance
    of Marubini and Valsecchi.
    """
    X = np.asarray(X)
    partition = np.ones(len(X), dtype=int) if partition is None else np.asarray(partition)
    times, events = _extract_times_events(y)
    if times is not None:
        times, events = np.asarray(times, dtype=float), np.asarray(events).astype(int)
    if time_grid is None:
        max_time = times.max() if times is not None else detect_max_survival_time(model, X)
        time_grid = np.linspace(0.0, max_time, 200)
    cif = model.predict("cif", X, time_grid)
    n_causes = cif.shape[-1]
    show_empirical = show_empirical and times is not None
    if show_empirical and events.max() > n_causes:
        raise ValueError(f"event codes go up to {events.max()} but the model has {n_causes} causes")

    common = dict(cif=cif, partition=partition, time_grid=time_grid, times=times, events=events,
                  show_individual=show_individual, show_ci=show_ci, show_empirical=show_empirical,
                  empirical_ci=empirical_ci, n_std=n_std, n_cols=n_cols)
    if split_causes and n_causes > 1:
        return [_expected_survival_figure(causes=[k], title=f"Cause {k + 1}", **common) for k in range(n_causes)]
    return _expected_survival_figure(causes=list(range(n_causes)), title=None, **common)


def _expected_survival_figure(cif, partition, time_grid, times, events, causes, title,
                              show_individual, show_ci, show_empirical, empirical_ci, n_std, n_cols):
    """Draw one figure of plot_expected_survival with the curves of the given 0-based causes."""
    labels = np.unique(partition)
    colors = _group_cause_colors(len(labels), len(causes))
    # Overview panel only when there are several groups.
    n_panels = len(labels) + (len(labels) > 1)
    n_cols = min(n_cols, n_panels)
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 4.2 * n_rows),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    panels = axes.flat
    if title is not None:
        fig.suptitle(title, fontweight="bold")

    def draw(ax, label, group_colors, overview):
        mask = partition == label
        # Fainter individual curves in large groups and when groups overlap.
        individual_alpha = np.exp(-mask.sum() / 500) / (len(labels) if overview else 1) if show_individual else None
        _draw_group_curves(
            ax, cif[mask], time_grid, group_colors, n_std, show_ci and not overview, individual_alpha,
            times[mask] if show_empirical else None, events[mask] if show_empirical else None,
            empirical_ci=empirical_ci and not overview, causes=causes,
        )

    def counts(mask):
        if not show_empirical:
            return f"n={mask.sum()}"
        per_cause = "/".join(str((events[mask] == k + 1).sum()) for k in causes)
        return f"n={mask.sum()}, events={per_cause}"

    if len(labels) > 1:
        for label, group_colors in zip(labels, colors):
            draw(panels[0], label, group_colors, overview=True)
        panels[0].set_title(f"All groups  ({counts(partition == partition)})", loc="left")
    for ax, label, group_colors in zip(panels[n_panels - len(labels):], labels, colors):
        draw(ax, label, group_colors, overview=False)
        mask = partition == label
        ax.set_title(f"Group {label}  ({counts(mask)})" if len(labels) > 1 else counts(mask), loc="left")

    for i, ax in enumerate(panels):
        if i >= n_panels:
            ax.set_visible(False)
            continue
        ax.grid(alpha=0.3)
        ax.set_xlabel("Time")
        ax.set_ylabel("Cumulative incidence")
        # Last visible panel of its column shows the time axis.
        if i + n_cols >= n_panels:
            ax.xaxis.set_tick_params(labelbottom=True)
    axes[0, 0].set_xlim(time_grid[0], time_grid[-1])
    axes[0, 0].set_ylim(0, 1.02)

    handles = [Line2D([], [], color="0.15", linewidth=2.5, label="Expected CIF"
                      + (f" (band: ± {n_std:g} SD)" if show_ci else ""))]
    if show_individual:
        handles.append(Line2D([], [], color="0.15", linewidth=0.6, label="Individual predicted CIF"))
    if show_empirical:
        handles.append(Line2D([], [], color="0.15", linewidth=2, linestyle="--",
                              label="Aalen-Johansen" + (" (95% CI)" if empirical_ci else "")))
    if len(causes) > 1:
        # Saturation levels, shown in the hue of the first group.
        handles += [Line2D([], [], color=color, linewidth=2.5, label=f"Cause {k + 1}")
                    for k, color in zip(causes, colors[0])]
    if len(labels) > 1:
        handles += [Line2D([], [], color=group_colors[0], linewidth=2.5, label=f"Group {label}")
                    for label, group_colors in zip(labels, colors)]
    fig.legend(handles=handles, loc="outside lower left", ncol=min(len(handles), 4), frameon=False, fontsize=9)
    return fig


def get_training_history_table(model):
    r"""Convert recorded batch and test losses to a two-level table.

    Parameters
    ----------
    model : SurvivalPredictor
        Predictor with ``train_history_`` populated by ``history=True``.

    Returns
    -------
    pandas.DataFrame
        Rows are epochs; columns group train batch indices and test loss
        names. Unequal batch counts are padded with missing values.

    Notes
    -----
    The implementation expects entries to expose item(). Current predictor
    test-loss history contains Python floats, which do not expose it; review
    this helper before using it with test-loss history.
    """
    train_losses = pd.DataFrame(
        [[l.item() for l in epoch[0]] for epoch in model.train_history_]
    )
    test_losses = pd.DataFrame(
        [{n: v.item() for n, v in epoch[1].items()} for epoch in model.train_history_]
    )
    return pd.concat({"train": train_losses, "test": test_losses}, axis=1)


def plot_training_history(model):
    r"""Plot normalized epoch training and test losses on a log scale.

    Parameters
    ----------
    model : SurvivalPredictor
        Predictor with ``train_history_`` populated by ``history=True``.

    Returns
    -------
    None
        Creates a matplotlib figure.

    Notes
    -----
    Training loss is the unweighted mean of usable batch losses. Every
    series is divided by its maximum before plotting; zero maxima, zero
    values, and negative objectives require care on a log axis.
    """
    train_loss = pd.DataFrame(
        [epoch[0] for epoch in model.train_history_]
    )
    test_losses = pd.DataFrame(
        [{n: v for n, v in epoch[1].items()} for epoch in model.train_history_]
    )
    df = test_losses.copy()
    df["train_loss"] = train_loss.mean(axis=1)
    df = df / df.max()
    plt.figure(figsize=(10, 6))
    seaborn.lineplot(data=df)
    plt.yscale("log")
