"""Quality of the probabilities (ECE, Brier, reliability) and post-hoc calibration.

All metrics are computed on the *confidence* of the prediction against the indicator "the
prediction is correct", i.e. they answer "when the model says 0.9, is it right 90 % of the time?".
"""

from __future__ import annotations

import abc
import inspect
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

FloatArray = npt.NDArray[np.float64]
CalibratorName = Literal["isotonic", "platt", "identity"]

_EPS = 1e-6


def _as_arrays(confidences: npt.ArrayLike, correct: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    conf = np.asarray(confidences, dtype=np.float64)
    hits = np.asarray(correct, dtype=np.float64)
    if conf.shape != hits.shape or conf.ndim != 1:
        raise ValueError(
            f"Expected two 1-D arrays of equal length, got {conf.shape}, {hits.shape}."
        )
    if conf.size and ((conf < 0).any() or (conf > 1).any()):
        raise ValueError("Confidences must lie in [0, 1].")
    return conf, hits


# =============================================================================== metrics
def reliability_table(
    confidences: npt.ArrayLike, correct: npt.ArrayLike, n_bins: int = 10
) -> pd.DataFrame:
    """Equal-width binning of the confidences.

    Returns:
        One row per bin: ``bin_lower, bin_upper, count, mean_confidence, accuracy, gap``. Empty
        bins have ``count == 0`` and NaN statistics. The last bin includes 1.0.
    """
    conf, hits = _as_arrays(confidences, correct)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        mean_conf = float(conf[mask].mean()) if count else float("nan")
        accuracy = float(hits[mask].mean()) if count else float("nan")
        rows.append(
            {
                "bin_lower": float(edges[b]),
                "bin_upper": float(edges[b + 1]),
                "count": count,
                "mean_confidence": mean_conf,
                "accuracy": accuracy,
                "gap": mean_conf - accuracy if count else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    confidences: npt.ArrayLike, correct: npt.ArrayLike, n_bins: int = 10
) -> float:
    """ECE: average |confidence - accuracy| over equal-width bins, weighted by bin size."""
    table = reliability_table(confidences, correct, n_bins)
    total = table["count"].sum()
    if total == 0:
        return float("nan")
    filled = table[table["count"] > 0]
    return float((filled["count"] * filled["gap"].abs()).sum() / total)


def maximum_calibration_error(
    confidences: npt.ArrayLike, correct: npt.ArrayLike, n_bins: int = 10
) -> float:
    """MCE: largest |confidence - accuracy| over non-empty bins."""
    table = reliability_table(confidences, correct, n_bins)
    filled = table[table["count"] > 0]
    return float(filled["gap"].abs().max()) if len(filled) else float("nan")


def brier_score(confidences: npt.ArrayLike, correct: npt.ArrayLike) -> float:
    """Mean squared error between the confidence and the correctness indicator."""
    conf, hits = _as_arrays(confidences, correct)
    return float(np.mean((conf - hits) ** 2)) if conf.size else float("nan")


@dataclass(frozen=True)
class CalibrationMetrics:
    """Summary of the quality of a set of confidences."""

    n: int
    accuracy: float
    mean_confidence: float
    ece: float
    mce: float
    brier: float

    def to_dict(self) -> dict[str, float]:
        """JSON-friendly dict."""
        return {k: float(v) for k, v in asdict(self).items()}


def calibration_metrics(
    confidences: npt.ArrayLike, correct: npt.ArrayLike, n_bins: int = 10
) -> CalibrationMetrics:
    """Compute :class:`CalibrationMetrics`."""
    conf, hits = _as_arrays(confidences, correct)
    return CalibrationMetrics(
        n=int(conf.size),
        accuracy=float(hits.mean()) if conf.size else float("nan"),
        mean_confidence=float(conf.mean()) if conf.size else float("nan"),
        ece=expected_calibration_error(conf, hits, n_bins),
        mce=maximum_calibration_error(conf, hits, n_bins),
        brier=brier_score(conf, hits),
    )


# =============================================================================== calibrators
class Calibrator(abc.ABC):
    """Map raw confidences to calibrated probabilities of being correct."""

    name: ClassVar[str]

    @abc.abstractmethod
    def fit(self, confidences: npt.ArrayLike, correct: npt.ArrayLike) -> Calibrator:
        """Fit on a calibration split (must be disjoint from the evaluation split)."""

    @abc.abstractmethod
    def transform(self, confidences: npt.ArrayLike) -> FloatArray:
        """Calibrated confidences, in ``[0, 1]``."""

    def save(self, path: str | Path) -> None:
        """Pickle the fitted calibrator (trusted, locally produced artifact)."""
        Path(path).write_bytes(pickle.dumps(self))


def load_calibrator(path: str | Path) -> Calibrator:
    """Load a calibrator saved with :meth:`Calibrator.save` (only load trusted files)."""
    calibrator = pickle.loads(Path(path).read_bytes())
    if not isinstance(calibrator, Calibrator):
        raise TypeError(f"{path} does not contain a Calibrator.")
    return calibrator


class IdentityCalibrator(Calibrator):
    """No-op calibrator (baseline)."""

    name = "identity"

    def fit(self, confidences: npt.ArrayLike, correct: npt.ArrayLike) -> IdentityCalibrator:
        """Nothing to fit."""
        _as_arrays(confidences, correct)
        return self

    def transform(self, confidences: npt.ArrayLike) -> FloatArray:
        """Return the confidences unchanged."""
        return np.asarray(confidences, dtype=np.float64).copy()


class IsotonicCalibrator(Calibrator):
    """Non-parametric monotone calibration (isotonic regression).

    Flexible and order-preserving; needs a few hundred calibration examples to be stable.
    """

    name = "isotonic"

    def __init__(self) -> None:
        self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, confidences: npt.ArrayLike, correct: npt.ArrayLike) -> IsotonicCalibrator:
        """Fit the isotonic regression of correctness on confidence."""
        conf, hits = _as_arrays(confidences, correct)
        self._model.fit(conf, hits)
        return self

    def transform(self, confidences: npt.ArrayLike) -> FloatArray:
        """Apply the fitted step function."""
        result: Any = self._model.predict(np.asarray(confidences, dtype=np.float64))
        return np.clip(np.asarray(result, dtype=np.float64), 0.0, 1.0)


class PlattCalibrator(Calibrator):
    """Platt scaling: logistic regression on ``logit(confidence)``.

    Two parameters only: robust with little data, but can only apply a sigmoid-shaped correction.
    """

    name = "platt"

    def __init__(self, regularization: float = 1e-4) -> None:
        # scikit-learn >= 1.10 renamed the inverse regularization `C` into `alpha = 1 / C`.
        accepts_alpha = "alpha" in inspect.signature(LogisticRegression).parameters
        kwargs = {"alpha": regularization} if accepts_alpha else {"C": 1 / regularization}
        self._model = LogisticRegression(**kwargs)

    @staticmethod
    def _features(conf: FloatArray) -> FloatArray:
        clipped = np.clip(conf, _EPS, 1 - _EPS)
        return np.log(clipped / (1 - clipped)).reshape(-1, 1)

    def fit(self, confidences: npt.ArrayLike, correct: npt.ArrayLike) -> PlattCalibrator:
        """Fit the logistic regression.

        Raises:
            ValueError: If the calibration split contains only correct or only wrong predictions.
        """
        conf, hits = _as_arrays(confidences, correct)
        if len(np.unique(hits)) < 2:
            raise ValueError("Platt scaling needs both correct and incorrect predictions.")
        self._model.fit(self._features(conf), hits.astype(int))
        return self

    def transform(self, confidences: npt.ArrayLike) -> FloatArray:
        """Apply the fitted sigmoid."""
        conf = np.asarray(confidences, dtype=np.float64)
        proba: Any = self._model.predict_proba(self._features(conf))
        return np.asarray(proba[:, 1], dtype=np.float64)


CALIBRATORS: dict[str, type[Calibrator]] = {
    IsotonicCalibrator.name: IsotonicCalibrator,
    PlattCalibrator.name: PlattCalibrator,
    IdentityCalibrator.name: IdentityCalibrator,
}


def make_calibrator(name: CalibratorName | str) -> Calibrator:
    """Instantiate a calibrator by name (``isotonic``, ``platt`` or ``identity``)."""
    try:
        return CALIBRATORS[name]()
    except KeyError:
        raise ValueError(
            f"Unknown calibrator {name!r}; choose from {sorted(CALIBRATORS)}."
        ) from None
