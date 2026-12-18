"""High-level API: :class:`LLMClassifier` and the :class:`Prediction` result model."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from llm_classification_proba.client import LLMClient, run_sync
from llm_classification_proba.config import Settings
from llm_classification_proba.exceptions import LLMClassificationError
from llm_classification_proba.labels import LabelSet
from llm_classification_proba.logprobs import TokenDetail
from llm_classification_proba.prompts import PromptBuilder
from llm_classification_proba.strategies import (
    ConstrainedLogprobStrategy,
    FullScoringStrategy,
    ProbabilityStrategy,
)

logger = logging.getLogger(__name__)

StrategyName = Literal["constrained", "full"]
ProgressCallback = Callable[[int, int], None]


class Prediction(BaseModel):
    """Classification of one text.

    Attributes:
        text_id: Identifier of the text.
        label: Predicted slug.
        label_display: Human-readable name of the predicted label.
        probability: ``P(label | allowed labels)``, in ``]0, 1]``.
        logprob: ``log(probability)``.
        saw_invalid_alternatives: ``True`` if the server returned raw (unmasked) logprobs in
            which tokens leading outside the label set appeared; ``None`` if not applicable.
        token_details: Per-token debug information (constrained strategy).
        distribution: Probability of every label (full-scoring strategy only).
        strategy: Name of the strategy that produced the prediction.
    """

    model_config = ConfigDict(frozen=True)

    text_id: str
    label: str
    label_display: str
    probability: float = Field(gt=0.0, le=1.0)
    logprob: float = Field(le=0.0)
    saw_invalid_alternatives: bool | None
    token_details: list[TokenDetail] = Field(default_factory=list, repr=False)
    distribution: dict[str, float] | None = None
    strategy: str


class FailedPrediction(BaseModel):
    """A text that could not be classified (kept so that batch runs never lose track of it)."""

    model_config = ConfigDict(frozen=True)

    text_id: str
    error_type: str
    message: str


class LLMClassifier:
    """Classify texts into one label among N with a calibrated-ready probability.

    Example:
        >>> classifier = LLMClassifier.from_settings(Settings(), label_set)  # doctest: +SKIP
        >>> classifier.predict("Ma facture est fausse").probability  # doctest: +SKIP
        0.93
    """

    def __init__(
        self,
        label_set: LabelSet,
        client: LLMClient,
        *,
        strategy: ProbabilityStrategy | None = None,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self.label_set = label_set
        self.client = client
        self.prompt_builder = prompt_builder or PromptBuilder(label_set)
        self.strategy = strategy or ConstrainedLogprobStrategy(
            client, label_set, self.prompt_builder
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        label_set: LabelSet,
        *,
        strategy: StrategyName = "constrained",
        client: LLMClient | None = None,
    ) -> LLMClassifier:
        """Build a classifier (client, prompt and strategy) from settings."""
        client = client or LLMClient.from_settings(settings)
        prompt_builder = PromptBuilder(label_set)
        selected: ProbabilityStrategy
        if strategy == "constrained":
            selected = ConstrainedLogprobStrategy(
                client,
                label_set,
                prompt_builder,
                top_logprobs=settings.top_logprobs,
                max_tokens=settings.max_tokens,
            )
        else:
            selected = FullScoringStrategy(
                client, label_set, prompt_builder, tokenizer_name=settings.tokenizer
            )
        return cls(label_set, client, strategy=selected, prompt_builder=prompt_builder)

    # ------------------------------------------------------------------ async API
    async def apredict(self, text: str, text_id: str | None = None) -> Prediction:
        """Classify one text.

        Raises:
            LLMClassificationError: Any failure (request, parsing, missing logprobs...).
        """
        result = await self.strategy.score(text)
        return Prediction(
            text_id=text_id if text_id is not None else "0",
            label=result.label,
            label_display=self.label_set.display(result.label),
            probability=result.probability,
            logprob=result.logprob,
            saw_invalid_alternatives=result.saw_invalid_alternatives,
            token_details=list(result.token_details),
            distribution=dict(result.distribution) if result.distribution is not None else None,
            strategy=self.strategy.name,
        )

    async def apredict_many(
        self,
        texts: Sequence[str],
        text_ids: Sequence[str] | None = None,
        *,
        progress: ProgressCallback | None = None,
    ) -> list[Prediction | FailedPrediction]:
        """Classify many texts concurrently (bounded by the client's ``max_concurrency``).

        Failures are returned as :class:`FailedPrediction` instead of aborting the batch. The
        output order matches the input order.
        """
        ids = list(text_ids) if text_ids is not None else [str(i) for i in range(len(texts))]
        if len(ids) != len(texts):
            raise ValueError(f"Got {len(texts)} texts but {len(ids)} ids.")
        done = 0
        start = time.perf_counter()

        async def one(text: str, text_id: str) -> Prediction | FailedPrediction:
            nonlocal done
            try:
                outcome: Prediction | FailedPrediction = await self.apredict(text, text_id)
            except LLMClassificationError as exc:
                logger.warning(
                    "Prediction failed",
                    extra={"text_id": text_id, "error": type(exc).__name__, "detail": str(exc)},
                )
                outcome = FailedPrediction(
                    text_id=text_id, error_type=type(exc).__name__, message=str(exc)
                )
            done += 1
            if progress is not None:
                progress(done, len(texts))
            return outcome

        results = await asyncio.gather(*(one(t, i) for t, i in zip(texts, ids, strict=True)))
        failures = sum(isinstance(r, FailedPrediction) for r in results)
        logger.info(
            "Batch classified",
            extra={
                "n": len(texts),
                "failures": failures,
                "elapsed_s": round(time.perf_counter() - start, 2),
            },
        )
        return list(results)

    # ------------------------------------------------------------------ sync API
    def predict(self, text: str, text_id: str | None = None) -> Prediction:
        """Synchronous :meth:`apredict` (usable from scripts and notebooks)."""
        return run_sync(self.apredict(text, text_id))

    def predict_many(
        self,
        texts: Sequence[str],
        text_ids: Sequence[str] | None = None,
        *,
        progress: ProgressCallback | None = None,
    ) -> list[Prediction | FailedPrediction]:
        """Synchronous :meth:`apredict_many`."""
        return run_sync(self.apredict_many(texts, text_ids, progress=progress))
