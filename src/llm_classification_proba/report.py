"""End-to-end evaluation of a predictions table: metrics, calibration, selective prediction.

Protocol (no data leakage):

1. classification metrics on every successful prediction;
2. stratified split of the predictions into a *calibration* and a *test* part;
3. calibrator fitted on the calibration part, evaluated on the test part (raw vs calibrated);
4. confidence threshold for the target accuracy chosen on the calibration part (with calibrated
   confidences) and reported on the test part.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from llm_classification_proba import plots
from llm_classification_proba.calibration import (
    CalibrationMetrics,
    Calibrator,
    calibration_metrics,
    make_calibrator,
)
from llm_classification_proba.data import stratified_split
from llm_classification_proba.evaluation import (
    ClassificationMetrics,
    ThresholdChoice,
    apply_threshold,
    choose_threshold,
    classification_metrics,
    selective_curve,
)
from llm_classification_proba.labels import LabelSet

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationReport:
    """Everything produced by :func:`evaluate_predictions`."""

    n_total: int
    n_failed: int
    share_raw_logprobs: float | None
    classification: ClassificationMetrics
    calibrator: str
    n_calibration: int
    n_test: int
    raw_all: CalibrationMetrics
    raw_test: CalibrationMetrics
    calibrated_test: CalibrationMetrics
    threshold: ThresholdChoice
    test_coverage: float
    test_accuracy: float

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation."""
        data = asdict(self)
        data["classification"].pop("labels")
        result: dict[str, Any] = _json_safe(data)
        return result


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    return value


@dataclass(frozen=True)
class EvaluationArtifacts:
    """Report plus the intermediate objects useful for plots and notebooks."""

    report: EvaluationReport
    calibrator: Calibrator
    predictions: pd.DataFrame
    """Successful predictions with ``correct``, ``split`` and ``calibrated_probability``."""


def evaluate_predictions(
    frame: pd.DataFrame,
    labels: Sequence[str],
    *,
    calibrator: str = "isotonic",
    calibration_fraction: float = 0.5,
    target_accuracy: float = 0.95,
    n_bins: int = 10,
    seed: int = 0,
) -> EvaluationArtifacts:
    """Evaluate a predictions table (see :func:`~.evaluation.predictions_frame`).

    Args:
        frame: Columns ``text_id, label_true, label_pred, probability`` (+ optional ``error``,
            ``saw_invalid_alternatives``). Rows with no prediction count as failures.
        labels: Label order for the confusion matrix.
        calibrator: ``isotonic``, ``platt`` or ``identity``.
        calibration_fraction: Share of the predictions used to fit the calibrator.
        target_accuracy: Target accuracy of the automated predictions.
        n_bins: Bins of the reliability diagram / ECE.
        seed: Seed of the calibration/test split.
    """
    if frame["label_true"].isna().any():
        raise ValueError("Every prediction needs a gold label (`label_true`) to be evaluated.")
    ok = frame[frame["label_pred"].notna()].reset_index(drop=True).copy()
    n_failed = len(frame) - len(ok)
    if len(ok) < 4:
        raise ValueError(f"Only {len(ok)} successful predictions: not enough to evaluate.")
    ok["correct"] = (ok["label_true"] == ok["label_pred"]).astype(int)
    ok["probability"] = ok["probability"].astype(float)

    classification = classification_metrics(
        ok["label_true"].tolist(), ok["label_pred"].tolist(), labels
    )

    calib_idx, test_idx = stratified_split(
        ok["label_true"].tolist(), test_size=1 - calibration_fraction, seed=seed
    )
    ok["split"] = "test"
    ok.loc[calib_idx, "split"] = "calibration"
    calib, test = ok.loc[calib_idx], ok.loc[test_idx]
    if len(calib) < 100:
        logger.warning(
            "Small calibration split: calibration will be noisy", extra={"n": len(calib)}
        )

    fitted = make_calibrator(calibrator).fit(calib["probability"], calib["correct"])
    ok["calibrated_probability"] = fitted.transform(ok["probability"])
    calib, test = ok.loc[calib_idx], ok.loc[test_idx]

    choice = choose_threshold(
        calib["calibrated_probability"], calib["correct"], target_accuracy, min_covered=10
    )
    test_coverage, test_accuracy = apply_threshold(
        test["calibrated_probability"], test["correct"], choice.threshold
    )

    share_raw: float | None = None
    if "saw_invalid_alternatives" in ok and ok["saw_invalid_alternatives"].notna().any():
        share_raw = float(ok["saw_invalid_alternatives"].dropna().astype(bool).mean())

    report = EvaluationReport(
        n_total=len(frame),
        n_failed=n_failed,
        share_raw_logprobs=share_raw,
        classification=classification,
        calibrator=fitted.name,
        n_calibration=len(calib),
        n_test=len(test),
        raw_all=calibration_metrics(ok["probability"], ok["correct"], n_bins),
        raw_test=calibration_metrics(test["probability"], test["correct"], n_bins),
        calibrated_test=calibration_metrics(
            test["calibrated_probability"], test["correct"], n_bins
        ),
        threshold=choice,
        test_coverage=test_coverage,
        test_accuracy=test_accuracy,
    )
    return EvaluationArtifacts(report=report, calibrator=fitted, predictions=ok)


def write_report(
    artifacts: EvaluationArtifacts,
    out_dir: str | Path,
    *,
    label_set: LabelSet | None = None,
    all_predictions: pd.DataFrame | None = None,
    n_bins: int = 10,
) -> dict[str, Path]:
    """Write metrics, predictions, figures and the fitted calibrator to ``out_dir``.

    Returns:
        ``artifact name -> path``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = artifacts.report
    frame = artifacts.predictions
    test = frame[frame["split"] == "test"]
    paths = {
        "metrics": out / "metrics.json",
        "predictions": out / "predictions.csv",
        "reliability_diagram": out / "reliability_diagram.png",
        "coverage_accuracy": out / "coverage_accuracy.png",
        "confusion_matrix": out / "confusion_matrix.png",
        "calibrator": out / f"calibrator_{report.calibrator}.pkl",
    }
    paths["metrics"].write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    predictions = frame
    if all_predictions is not None:
        extra = ["text_id", "split", "correct", "calibrated_probability"]
        predictions = all_predictions.merge(frame[extra], on="text_id", how="left")
    predictions.to_csv(paths["predictions"], index=False)

    plots.reliability_diagram(
        {
            "raw (test)": (test["probability"], test["correct"]),
            f"{report.calibrator} (test)": (test["calibrated_probability"], test["correct"]),
        },
        n_bins=n_bins,
    ).savefig(paths["reliability_diagram"], dpi=150)
    plots.coverage_accuracy_curve(
        {
            "raw (test)": selective_curve(test["probability"], test["correct"]),
            f"{report.calibrator} (test)": selective_curve(
                test["calibrated_probability"], test["correct"]
            ),
        },
        target_accuracy=report.threshold.target_accuracy,
        choice=ThresholdChoice(
            report.threshold.target_accuracy,
            report.threshold.threshold,
            report.test_coverage,
            report.test_accuracy,
            report.threshold.achievable and report.test_coverage > 0,
        ),
    ).savefig(paths["coverage_accuracy"], dpi=150)
    names = (
        [label_set.display(s) for s in report.classification.labels]
        if label_set is not None
        else None
    )
    plots.confusion_matrix_figure(report.classification, names).savefig(
        paths["confusion_matrix"], dpi=150
    )
    artifacts.calibrator.save(paths["calibrator"])
    return paths
