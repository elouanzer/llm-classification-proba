from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from llm_classification_proba.calibration import (
    IdentityCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    brier_score,
    calibration_metrics,
    expected_calibration_error,
    load_calibrator,
    make_calibrator,
    maximum_calibration_error,
    reliability_table,
)
from llm_classification_proba.classifier import FailedPrediction, Prediction
from llm_classification_proba.data import Dataset
from llm_classification_proba.evaluation import (
    apply_threshold,
    choose_threshold,
    classification_metrics,
    predictions_frame,
    selective_curve,
)
from llm_classification_proba.labels import LabelSet
from llm_classification_proba.report import evaluate_predictions, write_report
from llm_classification_proba.synthetic import simulate_predictions

LABELS = ["a", "b", "c"]


# ============================================================================ metrics
def test_perfectly_calibrated_bins_have_zero_ece() -> None:
    conf = [0.25] * 4 + [0.75] * 4
    correct = [1, 0, 0, 0, 1, 1, 1, 0]
    assert expected_calibration_error(conf, correct, n_bins=4) == pytest.approx(0.0)
    assert maximum_calibration_error(conf, correct, n_bins=4) == pytest.approx(0.0)


def test_ece_and_brier_known_values() -> None:
    conf = [0.9, 0.9, 0.9, 0.9, 0.6, 0.6]
    correct = [1, 1, 0, 0, 1, 1]
    # bin 0.9: acc 0.5 -> gap 0.4 (weight 4/6); bin 0.6: acc 1 -> gap 0.4 (weight 2/6)
    assert expected_calibration_error(conf, correct) == pytest.approx(0.4)
    assert brier_score(conf, correct) == pytest.approx((2 * 0.01 + 2 * 0.81 + 2 * 0.16) / 6)
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0


def test_reliability_table_edges() -> None:
    table = reliability_table([0.0, 0.1, 0.5, 1.0], [0, 0, 1, 1], n_bins=10)
    assert len(table) == 10
    assert table["count"].sum() == 4
    assert table.iloc[-1]["count"] == 1  # 1.0 falls in the last bin
    assert table.iloc[0]["count"] == 2  # 0.0 and 0.1 (right-closed bins)
    assert np.isnan(table.iloc[5]["accuracy"])


def test_metric_input_validation() -> None:
    with pytest.raises(ValueError, match="equal length"):
        brier_score([0.5], [1, 0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        brier_score([1.5], [1])
    empty = calibration_metrics([], [])
    assert empty.n == 0
    assert np.isnan(empty.ece)


# ============================================================================ calibrators
@pytest.mark.parametrize("name", ["isotonic", "platt"])
def test_calibration_reduces_ece_on_held_out_data(name: str) -> None:
    frame = simulate_predictions(LABELS, n=4000, accuracy=0.8, overconfidence=3.0, seed=1)
    frame["correct"] = (frame["label_true"] == frame["label_pred"]).astype(int)
    fit, held_out = frame.iloc[:2000], frame.iloc[2000:]
    calibrator = make_calibrator(name).fit(fit["probability"], fit["correct"])
    calibrated = calibrator.transform(held_out["probability"])
    assert calibrated.min() >= 0.0
    assert calibrated.max() <= 1.0
    raw_ece = expected_calibration_error(held_out["probability"], held_out["correct"])
    new_ece = expected_calibration_error(calibrated, held_out["correct"])
    assert raw_ece > 0.05
    assert new_ece < raw_ece / 2


def test_isotonic_is_monotone_and_identity_is_noop() -> None:
    conf = np.linspace(0.3, 1.0, 50)
    correct = (np.random.default_rng(0).random(50) < conf).astype(int)
    iso = IsotonicCalibrator().fit(conf, correct)
    out = iso.transform(np.linspace(0, 1, 101))
    assert np.all(np.diff(out) >= 0)
    assert np.array_equal(IdentityCalibrator().fit(conf, correct).transform(conf), conf)


def test_platt_needs_both_classes_and_handles_probability_one() -> None:
    with pytest.raises(ValueError, match="both"):
        PlattCalibrator().fit([0.9, 0.8], [1, 1])
    platt = PlattCalibrator().fit([1.0, 1.0, 0.5, 0.6, 1.0, 0.7], [1, 1, 0, 1, 0, 0])
    assert np.isfinite(platt.transform([1.0, 0.0])).all()


def test_calibrator_persistence(tmp_path: Path) -> None:
    calibrator = IsotonicCalibrator().fit([0.2, 0.4, 0.9, 0.95], [0, 1, 1, 1])
    path = tmp_path / "cal.pkl"
    calibrator.save(path)
    loaded = load_calibrator(path)
    assert np.allclose(loaded.transform([0.3, 0.92]), calibrator.transform([0.3, 0.92]))
    (tmp_path / "bad.pkl").write_bytes(__import__("pickle").dumps({"not": "a calibrator"}))
    with pytest.raises(TypeError):
        load_calibrator(tmp_path / "bad.pkl")
    with pytest.raises(ValueError, match="Unknown"):
        make_calibrator("magic")


# ============================================================================ selective prediction
def test_selective_curve_handles_ties() -> None:
    curve = selective_curve([0.9, 0.9, 0.8, 0.5], [1, 0, 1, 1])
    assert curve["threshold"].tolist() == [0.9, 0.8, 0.5]
    assert curve["n_covered"].tolist() == [2, 3, 4]
    assert curve["accuracy"].tolist() == pytest.approx([0.5, 2 / 3, 0.75])
    assert selective_curve([], []).empty


def test_choose_threshold_maximizes_coverage_under_target() -> None:
    conf = [0.99, 0.98, 0.97, 0.9, 0.85, 0.6, 0.5]
    correct = [1, 1, 1, 1, 0, 1, 0]
    choice = choose_threshold(conf, correct, target_accuracy=0.8)
    # Keeping down to 0.6 gives 5/6 = 0.83 >= 0.8 (the best coverage reaching the target).
    assert choice.achievable
    assert choice.threshold == 0.6
    assert choice.coverage == pytest.approx(6 / 7)
    assert choice.accuracy == pytest.approx(5 / 6)
    assert apply_threshold(conf, correct, 0.6) == (pytest.approx(6 / 7), pytest.approx(5 / 6))
    impossible = choose_threshold(conf, correct, target_accuracy=1.0, min_covered=5)
    assert not impossible.achievable
    assert impossible.threshold == float("inf")
    assert apply_threshold(conf, correct, float("inf"))[0] == 0.0


def test_classification_metrics() -> None:
    metrics = classification_metrics(["a", "a", "b", "c"], ["a", "b", "b", "c"], LABELS)
    assert metrics.accuracy == 0.75
    assert metrics.confusion == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert metrics.per_class_f1["c"] == 1.0
    assert metrics.macro_f1 == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
    assert metrics.confusion_frame().loc["a", "b"] == 1


# ============================================================================ pipeline
def test_predictions_frame_includes_failures() -> None:
    dataset = Dataset(("1", "2"), ("t1", "t2"), ("a", "b"), LabelSet.from_names(LABELS))
    frame = predictions_frame(
        [
            Prediction(
                text_id="1",
                label="a",
                label_display="a",
                probability=0.9,
                logprob=np.log(0.9),
                saw_invalid_alternatives=False,
                strategy="constrained",
            ),
            FailedPrediction(text_id="2", error_type="LabelParseError", message="bad"),
        ],
        dataset,
    )
    assert frame["label_true"].tolist() == ["a", "b"]
    assert frame.loc[1, "error"] == "LabelParseError: bad"
    assert np.isnan(frame.loc[1, "probability"])


def test_evaluate_and_write_report(tmp_path: Path) -> None:
    frame = simulate_predictions(LABELS, n=800, seed=3)
    frame["saw_invalid_alternatives"] = False
    frame.loc[0, ["label_pred", "probability"]] = [None, np.nan]  # one failure
    artifacts = evaluate_predictions(frame, LABELS, target_accuracy=0.9)
    report = artifacts.report
    assert report.n_total == 800
    assert report.n_failed == 1
    assert report.n_calibration + report.n_test == 799
    assert report.share_raw_logprobs == 0.0
    assert report.calibrated_test.ece < report.raw_test.ece
    assert report.threshold.achievable
    assert 0 < report.test_coverage < 1

    paths = write_report(
        artifacts, tmp_path, label_set=LabelSet.from_names(LABELS), all_predictions=frame
    )
    for path in paths.values():
        assert path.exists()
        assert path.stat().st_size > 0
    metrics = json.loads(paths["metrics"].read_text())
    assert metrics["classification"]["accuracy"] == pytest.approx(report.classification.accuracy)
    written = pd.read_csv(paths["predictions"])
    assert len(written) == 800
    assert {"split", "calibrated_probability", "correct"} <= set(written.columns)


def test_evaluate_requires_gold_labels_and_data() -> None:
    frame = simulate_predictions(LABELS, n=10)
    frame.loc[0, "label_true"] = None
    with pytest.raises(ValueError, match="gold"):
        evaluate_predictions(frame, LABELS)
    with pytest.raises(ValueError, match="not enough"):
        evaluate_predictions(simulate_predictions(LABELS, n=3), LABELS)
