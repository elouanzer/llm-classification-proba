"""Classification metrics and selective prediction (coverage / accuracy trade-off)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from llm_classification_proba.classifier import FailedPrediction, Prediction
from llm_classification_proba.data import Dataset

PREDICTION_COLUMNS = [
    "text_id",
    "label_true",
    "label_pred",
    "probability",
    "logprob",
    "saw_invalid_alternatives",
    "error",
]


def predictions_frame(
    results: Sequence[Prediction | FailedPrediction], dataset: Dataset | None = None
) -> pd.DataFrame:
    """Tabulate predictions (failures included, with ``label_pred`` = NaN and an ``error``).

    If ``dataset`` is given, the gold label is added as ``label_true`` (matched on the id).
    """
    gold: dict[str, str] = {}
    if dataset is not None and dataset.labels is not None:
        gold = dict(zip(dataset.ids, dataset.labels, strict=True))
    rows = []
    for result in results:
        row: dict[str, object] = {
            "text_id": result.text_id,
            "label_true": gold.get(result.text_id),
        }
        if isinstance(result, Prediction):
            row |= {
                "label_pred": result.label,
                "probability": result.probability,
                "logprob": result.logprob,
                "saw_invalid_alternatives": result.saw_invalid_alternatives,
                "error": None,
            }
        else:
            row |= {
                "label_pred": None,
                "probability": np.nan,
                "logprob": np.nan,
                "saw_invalid_alternatives": None,
                "error": f"{result.error_type}: {result.message}",
            }
        rows.append(row)
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)


@dataclass(frozen=True)
class ClassificationMetrics:
    """Accuracy, macro-F1, per-class report and confusion matrix."""

    n: int
    accuracy: float
    macro_f1: float
    labels: list[str]
    confusion: list[list[int]] = field(repr=False)
    per_class_f1: dict[str, float] = field(default_factory=dict)

    def confusion_frame(self) -> pd.DataFrame:
        """Confusion matrix as a frame (rows: true label, columns: predicted label)."""
        return pd.DataFrame(
            self.confusion,
            index=pd.Index(self.labels, name="true"),
            columns=pd.Index(self.labels, name="predicted"),
        )


def classification_metrics(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> ClassificationMetrics:
    """Compute :class:`ClassificationMetrics` (``labels`` fixes the order of the matrix)."""
    label_list = list(labels)
    f1_per_class = f1_score(y_true, y_pred, labels=label_list, average=None, zero_division=0)
    return ClassificationMetrics(
        n=len(y_true),
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(
            f1_score(y_true, y_pred, labels=label_list, average="macro", zero_division=0)
        ),
        labels=label_list,
        confusion=confusion_matrix(y_true, y_pred, labels=label_list).tolist(),
        per_class_f1={
            label: float(score) for label, score in zip(label_list, f1_per_class, strict=True)
        },
    )


def selective_curve(confidences: npt.ArrayLike, correct: npt.ArrayLike) -> pd.DataFrame:
    """Coverage and accuracy of the predictions kept at every confidence threshold.

    A prediction is kept (automated) when ``confidence >= threshold``; the others go to manual
    review.

    Returns:
        One row per distinct confidence, by decreasing threshold:
        ``threshold, n_covered, coverage, accuracy`` (accuracy of the kept predictions).
    """
    conf = np.asarray(confidences, dtype=np.float64)
    hits = np.asarray(correct, dtype=np.float64)
    if conf.size == 0:
        return pd.DataFrame(columns=["threshold", "n_covered", "coverage", "accuracy"])
    order = np.argsort(-conf, kind="stable")
    sorted_conf = conf[order]
    cumulative_hits = np.cumsum(hits[order])
    # Last position of each distinct threshold (ties are kept or rejected together).
    last = np.r_[np.nonzero(np.diff(sorted_conf))[0], sorted_conf.size - 1]
    n_covered = last + 1
    return pd.DataFrame(
        {
            "threshold": sorted_conf[last],
            "n_covered": n_covered,
            "coverage": n_covered / conf.size,
            "accuracy": cumulative_hits[last] / n_covered,
        }
    )


@dataclass(frozen=True)
class ThresholdChoice:
    """Selected confidence threshold for a target accuracy.

    Attributes:
        target_accuracy: Requested accuracy on the automated predictions.
        threshold: Keep a prediction iff ``confidence >= threshold`` (``inf`` if unreachable).
        coverage: Share of predictions kept on the data used to choose the threshold.
        accuracy: Accuracy of the kept predictions on that data.
        achievable: Whether some threshold reaches the target.
    """

    target_accuracy: float
    threshold: float
    coverage: float
    accuracy: float
    achievable: bool


def choose_threshold(
    confidences: npt.ArrayLike,
    correct: npt.ArrayLike,
    target_accuracy: float,
    *,
    min_covered: int = 1,
) -> ThresholdChoice:
    """Lowest threshold (i.e. highest coverage) whose kept predictions reach ``target_accuracy``.

    Choose it on a calibration split and report it on a separate test split.

    Args:
        confidences: Confidence of each prediction.
        correct: Whether each prediction is correct.
        target_accuracy: Required accuracy among the automated predictions.
        min_covered: Ignore thresholds keeping fewer predictions (too noisy).
    """
    curve = selective_curve(confidences, correct)
    feasible = curve[(curve["accuracy"] >= target_accuracy) & (curve["n_covered"] >= min_covered)]
    if feasible.empty:
        return ThresholdChoice(target_accuracy, float("inf"), 0.0, float("nan"), False)
    best = feasible.iloc[-1]  # lowest feasible threshold = highest coverage
    return ThresholdChoice(
        target_accuracy=target_accuracy,
        threshold=float(best["threshold"]),
        coverage=float(best["coverage"]),
        accuracy=float(best["accuracy"]),
        achievable=True,
    )


def apply_threshold(
    confidences: npt.ArrayLike, correct: npt.ArrayLike, threshold: float
) -> tuple[float, float]:
    """``(coverage, accuracy)`` of the predictions with ``confidence >= threshold``."""
    conf = np.asarray(confidences, dtype=np.float64)
    hits = np.asarray(correct, dtype=np.float64)
    kept = conf >= threshold
    coverage = float(kept.mean()) if conf.size else 0.0
    accuracy = float(hits[kept].mean()) if kept.any() else float("nan")
    return coverage, accuracy
