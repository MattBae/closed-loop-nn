"""Matplotlib figures for measured IQ, held-out predictions, and comparisons."""

from math import ceil
import re

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Ellipse
import numpy as np
from scipy.stats import chi2, gaussian_kde, kurtosis, skew
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from .evaluation import artifact_path
from .preprocessing import covariance

COLORS = ("#2468A2", "#CC641D")
PREP = ("Ground preparation", "Excited preparation")
BACKGROUND = ListedColormap(["#D7E8F4", "#FAE2CF"])
METRIC_LABELS = {
    "fidelity": "Preparation-label assignment fidelity (%)",
    "assignment_error": "Assignment error (%)",
    "ground_error": "Ground-preparation assignment error (%)",
    "excited_error": "Excited-preparation assignment error (%)",
    "balanced_accuracy": "Balanced accuracy (%)",
    "f1": "Excited-preparation F1",
    "roc_auc": "Mean fold ROC-AUC",
    "brier": "Brier score",
    "log_loss": "Log loss",
    "train_seconds": "Mean training time (s/fold)",
    "predict_us_per_shot": "Mean software prediction time (µs/shot, batch)",
}


def model_label(name):
    """Use the readable name while retaining the benchmark's saved model ID."""
    return re.sub(r"^M\d+\s+", "", name)


def show_figure(figure, dataset_id, qubit, analysis, *, save=True, display=True, dpi=300):
    if save:
        path = artifact_path(dataset_id, qubit, analysis, "png", folder="figures")
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=dpi, bbox_inches="tight")
    if display:
        plt.show()
    plt.close(figure)


def table(rows, columns):
    """Return a Markdown table with explicit columns and unrounded source data elsewhere."""
    def value(item):
        if item is None:
            return "—"
        if isinstance(item, (float, np.floating)):
            return f"{item:.7g}"
        return str(item).replace("|", "\\|")

    return "\n".join([
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *["| " + " | ".join(value(model_label(row[column]) if column == "model" and column in row
                                else row.get(column)) for column in columns) + " |" for row in rows],
    ])


def _grid(X, resolution=121):
    xy = X * 1000
    low, high = xy.min(axis=0), xy.max(axis=0)
    pad = (high - low) * 0.05
    i, q = np.meshgrid(*(np.linspace(a, b, resolution) for a, b in zip(low - pad, high + pad)))
    return i, q, np.column_stack((i.ravel(), q.ravel())) / 1000


def _panels(n, columns=4, *, height=3, width=4):
    columns = min(n, columns)
    rows = ceil(n / columns)
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(width * columns, height * rows),
                             layout="constrained")
    for ax in axes.flat:
        ax.grid(False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()[:n]


def _scatter(ax, X, y, selection=(0, 1), **kwargs):
    for label in selection:
        points = X[y == label] * 1000
        ax.scatter(points[:, 0], points[:, 1], label=PREP[label], color=COLORS[label],
                   s=kwargs.get("s", 8), alpha=kwargs.get("alpha", 0.32), edgecolors="none")


def _iq_axes(ax, title, prefix=""):
    ax.set(title=title, xlabel=f"{prefix}I (mV)", ylabel=f"{prefix}Q (mV)")
    ax.set_aspect("equal", adjustable="box")


def iq_scatter(data, *, rotated=False, split=False, centroids=False, ellipses=False):
    X, y = (data.rotated_iq if rotated else data.X), data.y
    fig, axes = _panels(2 if split else 1, columns=2, width=5.5, height=4)
    for ax, subset in zip(axes, ((0,), (1,)) if split else ((0, 1),)):
        _scatter(ax, X, y, subset)
        for label in subset:
            points = X[y == label] * 1000
            center = points.mean(axis=0)
            if centroids or ellipses:
                ax.scatter(*center, marker="X", color=COLORS[label], s=95, ec="white",
                           linewidth=0.8, zorder=3)
            if ellipses:
                values, vectors = np.linalg.eigh(covariance(points))
                direction = np.rad2deg(np.arctan2(*vectors[:, 1][::-1]))
                ax.add_patch(Ellipse(center, *list(4 * np.sqrt(values[::-1])), angle=direction,
                                     ec=COLORS[label], fill=False, lw=2))
        grid_i, grid_q, _ = _grid(X, 2)
        ax.set(xlim=(grid_i.min(), grid_i.max()), ylim=(grid_q.min(), grid_q.max()))
        _iq_axes(ax, data.qubit, "Rotated " if rotated else "")
        ax.legend(loc="best", fontsize=8)
    return fig


def density(data):
    fig, axes = _panels(2, columns=2, width=5.5, height=4)
    i, q, points = _grid(data.X, 101)
    for label, ax in enumerate(axes):
        values = gaussian_kde((data.X[data.y == label] * 1000).T)((points * 1000).T).reshape(i.shape)
        mesh = ax.contourf(i, q, values, levels=16, cmap=("Blues", "Oranges")[label])
        _iq_axes(ax, f"{data.qubit} · {PREP[label]}")
        fig.colorbar(mesh, ax=ax, label="Density (mV⁻²)")
    return fig


def iq_histogram(data, quadrature=0, *, rotated=False, thresholds=False):
    if thresholds and (not rotated or quadrature != 0):
        raise ValueError("Stored thresholds apply to projected I only.")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    X = (data.rotated_iq if rotated else data.X)[:, quadrature] * 1000
    bins = np.histogram_bin_edges(X, bins=50)
    for j in (0, 1):
        ax.hist(X[data.y == j], bins=bins, histtype="stepfilled", alpha=0.4,
                color=COLORS[j], label=PREP[j])
    if thresholds:
        for value, style, label in [(data.calibration.ge_threshold_v, "--", "GE assignment"),
                                    (data.calibration.rus_threshold_v, ":", "RUS reset")]:
            ax.axvline(value * 1000, color="#222222", ls=style, label=label)
    axis = ("I", "Q")[quadrature]
    ax.set(title=data.qubit, xlabel=f"{'Rotated ' if rotated else ''}{axis} (mV)", ylabel="Shots / bin")
    ax.legend()
    return fig


def distribution_summary(data):
    rows = []
    for level in (0, 1):
        X = data.X[data.y == level] * 1000
        center = X.mean(axis=0)
        cov = covariance(X)
        offset = X - center
        distance_sq = np.sum((offset @ np.linalg.pinv(cov)) * offset, axis=1)
        rows.append({
            "qubit": data.qubit, "preparation": PREP[level], "shots": len(X),
            "centroid_mV": center.tolist(), "covariance_mV2": cov.tolist(),
            "skew_IQ": skew(X, axis=0, bias=False).tolist(),
            "excess_kurtosis_IQ": kurtosis(X, axis=0, bias=False).tolist(),
            "outside_99pct_Gaussian_ellipse": float(np.mean(distance_sq > chi2.ppf(0.99, 2))),
        })
    g, e = [np.asarray(row["centroid_mV"]) for row in rows]
    return {"centroid_distance_mV": float(np.linalg.norm(e - g)), "preparations": rows}


def _confusion_figure(matrices):
    fig, axes = _panels(len(matrices), height=2.9, width=3.6)
    for ax, (label, counts, fractions) in zip(axes, matrices):
        image = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
        ax.set(title=label, xlabel="Predicted label", ylabel="Preparation label", xticks=[0, 1],
               xticklabels=["Ground", "Excited"], yticks=[0, 1], yticklabels=["Ground", "Excited"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{counts[i, j]:g}\n{fractions[i, j]:.1%}", ha="center", va="center",
                        color="white" if fractions[i, j] > 0.55 else "#162945")
    fig.colorbar(image, ax=list(axes), label="Fraction within preparation", shrink=0.85)
    return fig


def historical_confusions(data):
    return _confusion_figure([
        (item.qubit, np.rint(item.calibration.confusion * np.bincount(item.y)[:, None]),
         item.calibration.confusion) for item in data
    ])


def benchmark_confusions(benchmark):
    matrices = []
    for name in benchmark.models:
        counts, fractions = benchmark.confusion(name)
        matrices.append((model_label(name), counts[0], fractions))
    fig = _confusion_figure(matrices)
    fig.suptitle("Held-out matrices · counts from repeat 1, percentages averaged across repeats")
    return fig


def model_regions(data, models, *, probability=False):
    chosen = [(name, model) for name, model in models.items()
              if not probability or hasattr(model, "predict_proba")]
    fig, axes = _panels(len(chosen), width=3.9, height=3.25)
    i, q, points = _grid(data.X)
    for ax, (name, model) in zip(axes, chosen):
        values = model.predict_proba(points)[:, 1] if probability else model.predict(points)
        if probability:
            mesh = ax.contourf(i, q, values.reshape(i.shape), levels=np.linspace(0, 1, 11),
                               cmap="RdBu_r", vmin=0, vmax=1)
        else:
            ax.contourf(i, q, values.reshape(i.shape), levels=[-0.5, 0.5, 1.5], cmap=BACKGROUND)
        _scatter(ax, data.X, data.y, s=3, alpha=0.25)
        _iq_axes(ax, model_label(name))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    if probability:
        fig.colorbar(mesh, ax=list(axes), shrink=0.85, label="Model probability for label 1")
    fig.suptitle(f"{data.qubit} · Full-data fit for visualization only")
    return fig


def metric_comparison(benchmark, metric, stats=None):
    rows = [row for row in benchmark.summary() if row[metric] is not None]
    stats = {} if stats is None else {row["model"]: row for row in stats["models"]}
    key = "fidelity" if metric == "balanced_accuracy" else metric
    factor = 100 if "%" in METRIC_LABELS[metric] else 1
    names = [row["model"] for row in rows]
    values = np.array([row[metric] for row in rows]) * factor
    fig, ax = plt.subplots(figsize=(8.5, max(3, len(names) * 0.31)), layout="constrained")
    labels = [model_label(name) for name in names]
    ax.plot(values, labels, "o", color="#2468A2")
    if rows and stats and key + "_ci" in stats[names[0]]:
        ci = np.array([stats[name][key + "_ci"] for name in names]) * factor
        ax.hlines(labels, ci[:, 0], ci[:, 1], color="#2468A2")
    ax.set(title=benchmark.metadata["qubit"], xlabel=METRIC_LABELS[metric])
    if metric in ("train_seconds", "predict_us_per_shot"):
        ax.set_xscale("log")
    ax.invert_yaxis()
    return fig


def ranking_curves(benchmark, kind):
    fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
    grid = np.linspace(0, 1, 101)
    for j, name in enumerate(benchmark.models):
        estimates = []
        for repeat, fold_ids in enumerate(benchmark.folds):
            for fold in np.unique(fold_ids):
                mask = fold_ids == fold
                y, scores = benchmark.y[mask], benchmark.score[j, repeat, mask]
                if not np.isfinite(scores).all():
                    continue
                if kind == "roc":
                    fpr, tpr, _ = roc_curve(y, scores)
                    estimates.append(np.interp(grid, fpr, tpr))
                elif kind == "pr":
                    precision, recall, _ = precision_recall_curve(y, scores)
                    estimates.append(np.interp(grid, recall[::-1], precision[::-1]))
                elif kind == "threshold":
                    cutoffs = np.quantile(scores, grid)
                    g, e = scores[y == 0], scores[y == 1]
                    estimates.append((np.mean(g[:, None] <= cutoffs, axis=0)
                                      + np.mean(e[:, None] > cutoffs, axis=0)) / 2)
                else:
                    raise ValueError("Select roc, pr, or threshold.")
        if estimates:
            ax.plot(grid, np.mean(estimates, axis=0), label=model_label(name), **_model_line(j))
    baseline = 0.5
    if kind == "roc":
        ax.plot(grid, grid, color="#888888", ls=":", lw=1)
    else:
        ax.axhline(baseline, color="#888888", ls=":", lw=1)
    labels = {"roc": ("False-positive rate", "True-positive rate"),
              "pr": ("Recall", "Precision"), "threshold": ("Within-fold score cutoff quantile", "Assignment fidelity")}
    ax.set(title=benchmark.metadata["qubit"], xlabel=labels[kind][0], ylabel=labels[kind][1])
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    return fig


def _model_line(index):
    return dict(color=plt.get_cmap("tab20")(index % 20), ls=("-", "--", ":", "-.")[index % 4])


def probability_diagnostics(benchmark, *, reliability):
    eligible = [(name, probability) for name, probability in zip(benchmark.models, benchmark.probability)
                if np.isfinite(probability).all()]
    fig, axes = _panels(len(eligible), width=3.5, height=2.8)
    for ax, (name, p) in zip(axes, eligible):
        target = np.broadcast_to(benchmark.y, p.shape).ravel()
        if reliability:
            fraction, confidence = calibration_curve(target, p.ravel(), n_bins=10, strategy="uniform")
            ax.plot([0, 1], [0, 1], color="#888888", ls="--", lw=0.8)
            ax.plot(confidence, fraction, "o-", color=COLORS[0])
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted P(label 1)", ylabel="Excited prep. fraction")
        else:
            score = np.maximum(p.ravel(), 1 - p.ravel())
            for label in (0, 1):
                ax.hist(score[target == label], bins=np.linspace(0.5, 1, 16), histtype="step",
                        weights=np.full(np.count_nonzero(target == label), 1 / p.shape[0]),
                        color=COLORS[label], label=PREP[label])
            ax.set(xlabel="Confidence of predicted label", ylabel="Shots / bin (repeat mean)")
        ax.set_title(model_label(name))
    if not reliability:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return fig


def qubit_comparison(benchmarks, *, ylabel="Assignment fidelity (%)"):
    names = next(iter(benchmarks.values())).models
    fig, ax = plt.subplots(figsize=(8.5, max(3, len(names) * 0.34)), layout="constrained")
    y = np.arange(len(names))
    for j, (label, benchmark) in enumerate(benchmarks.items()):
        values = {row["model"]: row["fidelity"] for row in benchmark.summary()}
        ax.plot([100 * values[name] for name in names], y + (j - (len(benchmarks) - 1) / 2) * 0.18,
                "o", label=label, color=COLORS[j % 2])
    ax.set(yticks=y, yticklabels=[model_label(name) for name in names], xlabel=ylabel)
    ax.invert_yaxis()
    ax.legend()
    return fig


def improvements(stats, *, relative=False):
    rows = [row for row in stats["models"] if row["relative_error_reduction"] is not None or not relative]
    fig, ax = plt.subplots(figsize=(8.5, max(3, len(rows) * 0.34)), layout="constrained")
    field = "relative_error_reduction" if relative else "gain_pp"
    ci_field = "relative_error_reduction_ci" if relative else "simultaneous_gain_ci_pp"
    for row in rows:
        name, scale = model_label(row["model"]), 100 if relative else 1
        ax.plot(scale * row[field], name, "o", color=COLORS[0])
        if row[ci_field] is not None:
            bounds = np.asarray(row[ci_field]) * scale
            ax.hlines(name, *bounds, color=COLORS[0])
    ax.axvline(0, color="#30363C", ls="--", lw=1)
    ax.invert_yaxis()
    ax.set_xlabel("Relative assignment-error reduction (%)" if relative
                  else "Assignment fidelity gain vs Qolab (percentage points)")
    return fig


def fold_distribution(benchmark):
    fig, ax = plt.subplots(figsize=(8.5, max(3, len(benchmark.models) * 0.35)), layout="constrained")
    values = 100 * benchmark.fold_values("fidelity").reshape(len(benchmark.models), -1)
    for index, (name, samples) in enumerate(zip(benchmark.models, values)):
        ax.boxplot(samples, positions=[index], vert=False, widths=0.5)
        ax.plot(samples, np.full(len(samples), index), "|", color=COLORS[0], alpha=0.6)
    ax.set(yticks=np.arange(len(values)), yticklabels=[model_label(name) for name in benchmark.models],
           xlabel="Held-out fold assignment fidelity (%) · descriptive spread")
    ax.invert_yaxis()
    return fig


def training_curve(rows, metric):
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    sizes = sorted({row["shots_per_preparation"] for row in rows})
    for i, model in enumerate(dict.fromkeys(row["model"] for row in rows)):
        samples = [np.array([row["train_seconds" if metric == "time" else "fidelity"]
                            for row in rows if row["model"] == model and row["shots_per_preparation"] == size])
                   for size in sizes]
        values = [np.std(x, ddof=1) * 100 if metric == "variability"
                  else np.mean(x) * (100 if metric == "fidelity" else 1) for x in samples]
        ax.plot(sizes, values, "o", label=model_label(model), **_model_line(i))
    labels = {"time": "Mean training time (s/fold)", "fidelity": "Assignment fidelity (%)",
              "variability": "Fold standard deviation (percentage points)"}
    ax.set(xlabel="Training shots per preparation", ylabel=labels[metric], xscale="log",
           xticks=sizes, xticklabels=sizes)
    if metric == "time":
        ax.set_yscale("log")
    ax.legend()
    return fig
