"""Single-label text classification with an OpenAI-compatible LLM and a reliable probability.

The probability reported for a prediction is ``P(predicted class | allowed classes)``, computed
from the token logprobs of a schema-constrained answer with the chain rule and a renormalization
over the continuations that lead to an allowed label.
"""

from llm_classification_proba.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    brier_score,
    expected_calibration_error,
)
from llm_classification_proba.classifier import FailedPrediction, LLMClassifier, Prediction
from llm_classification_proba.client import LLMClient
from llm_classification_proba.config import Settings
from llm_classification_proba.data import Dataset, load_dataset
from llm_classification_proba.labels import Label, LabelSet, slugify
from llm_classification_proba.logprobs import LabelLogprobResult, compute_label_logprob
from llm_classification_proba.strategies import (
    ConstrainedLogprobStrategy,
    FullScoringStrategy,
    ProbabilityStrategy,
)

__all__ = [
    "ConstrainedLogprobStrategy",
    "Dataset",
    "FailedPrediction",
    "FullScoringStrategy",
    "IsotonicCalibrator",
    "LLMClassifier",
    "LLMClient",
    "Label",
    "LabelLogprobResult",
    "LabelSet",
    "PlattCalibrator",
    "Prediction",
    "ProbabilityStrategy",
    "Settings",
    "brier_score",
    "compute_label_logprob",
    "expected_calibration_error",
    "load_dataset",
    "slugify",
]

__version__ = "0.1.0"
