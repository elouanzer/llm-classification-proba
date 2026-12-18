"""Matplotlib figures (built with the object API, no global pyplot state)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.figure import Figure

from llm_classification_proba.calibration import reliability_table
from llm_classification_proba.evaluation import ClassificationMetrics, ThresholdChoice

COLORS = ["#2a6fdb", "#e8743b", "#19a979", "#945ecf", "#d64f6e"]


def reliability_diagram(
    curves: Mapping[str, tuple[npt.ArrayLike, npt.ArrayLike]],
    *,
    n_bins: int = 10,
    title: str = "Reliability diagram",
) -> Figure:
    """Accuracy vs. mean confidence per bin, with the confidence histogram underneath.

    Args:
        curves: ``name -> (confidences, correct)``, e.g. raw and calibrated.
        n_bins: Number of equal-width bins.
        title: Figure title.
    """
    fig = Figure(figsize=(6.0, 6.5), layout="constrained")
    ax, hist_ax = fig.subplots(2, 1, height_ratios=[3, 1], sharex=True)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1, label="perfect")
    for color, (name, (conf, correct)) in zip(COLORS, curves.items(), strict=False):
        table = reliability_table(conf, correct, n_bins)
        filled = table[table["count"] > 0]
        ax.plot(
            filled["mean_confidence"],
            filled["accuracy"],
            marker="o",
            color=color,
            label=name,
        )
        hist_ax.hist(
            np.asarray(conf, dtype=float),
            bins=np.linspace(0, 1, n_bins + 1),
            alpha=0.5,
            color=color,
            label=name,
        )
    ax.set(xlim=(0, 1), ylim=(0, 1.02), ylabel="Accuracy", title=title)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    hist_ax.set(xlabel="Confidence (predicted-class probability)", ylabel="Count")
    hist_ax.grid(alpha=0.3)
    return fig


def coverage_accuracy_curve(
    curves: Mapping[str, pd.DataFrame],
    *,
    target_accuracy: float | None = None,
    choice: ThresholdChoice | None = None,
    title: str = "Selective prediction",
) -> Figure:
    """Accuracy of the automated predictions as a function of coverage.

    Args:
        curves: ``name -> selective_curve(...)`` frames.
        target_accuracy: Draw a horizontal line at the target.
        choice: Mark the selected operating point.
        title: Figure title.
    """
    fig = Figure(figsize=(6.5, 4.5), layout="constrained")
    ax = fig.subplots()
    for color, (name, curve) in zip(COLORS, curves.items(), strict=False):
        ax.plot(
            curve["coverage"], curve["accuracy"], color=color, label=name, drawstyle="steps-post"
        )
    if target_accuracy is not None:
        ax.axhline(target_accuracy, color="#888888", linestyle="--", linewidth=1, label="target")
    if choice is not None and choice.achievable:
        ax.scatter(
            [choice.coverage],
            [choice.accuracy],
            color="black",
            zorder=5,
            label=f"threshold = {choice.threshold:.3f}",
        )
    ax.set(xlabel="Coverage (share automated)", ylabel="Accuracy of automated predictions")
    ax.set(xlim=(0, 1.01), title=title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    return fig


def confusion_matrix_figure(
    metrics: ClassificationMetrics, display_names: Sequence[str] | None = None
) -> Figure:
    """Heatmap of the confusion matrix (rows: true, columns: predicted)."""
    names = list(display_names) if display_names is not None else metrics.labels
    matrix = np.asarray(metrics.confusion, dtype=np.int64)
    size = 1.0 + 0.7 * len(names)
    fig = Figure(figsize=(size + 1.5, size), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    threshold = float(np.max(matrix)) / 2 if matrix.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
                fontsize=8,
            )
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion matrix")
    fig.colorbar(image, ax=ax, shrink=0.8)
    return fig
