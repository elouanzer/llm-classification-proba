"""Probability strategies behind a common interface.

* :class:`ConstrainedLogprobStrategy` (default): one structured-output call per text, probability
  of the *predicted* class from the token logprobs of the answer (see :mod:`.logprobs`). Only
  standard OpenAI parameters are used.
* :class:`FullScoringStrategy` (optional): full distribution over *all* labels, by scoring the
  log-likelihood of every complete answer with vLLM's ``prompt_logprobs`` extension. Needs the
  Hugging Face tokenizer of the served model and a server/gateway that forwards ``extra_body``.
"""

from __future__ import annotations

import abc
import asyncio
import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

from llm_classification_proba.client import LLMClient
from llm_classification_proba.exceptions import (
    LabelParseError,
    MissingLogprobsError,
    UnsupportedServerFeatureError,
)
from llm_classification_proba.labels import LabelSet
from llm_classification_proba.logprobs import (
    AbsentTokenPolicy,
    TokenDetail,
    compute_label_logprob,
    locate_label_span,
    logsumexp,
)
from llm_classification_proba.prompts import PromptBuilder
from llm_classification_proba.schema import LABEL_FIELD, build_output_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StrategyResult:
    """What a strategy returns for one text.

    Attributes:
        label: Predicted slug.
        logprob: ``log P(label | allowed labels)``.
        probability: ``exp(logprob)``.
        saw_invalid_alternatives: Raw-logprob diagnostic (``None`` if not applicable).
        token_details: Per-token debug information (constrained strategy only).
        distribution: Probability of every label (full-scoring strategy only).
    """

    label: str
    logprob: float
    probability: float
    saw_invalid_alternatives: bool | None = None
    token_details: tuple[TokenDetail, ...] = ()
    distribution: Mapping[str, float] | None = None


class ProbabilityStrategy(abc.ABC):
    """Interface: classify one text and attach a probability to the prediction."""

    name: ClassVar[str]

    def __init__(self, client: LLMClient, label_set: LabelSet, prompt_builder: PromptBuilder):
        self.client = client
        self.label_set = label_set
        self.prompt_builder = prompt_builder

    @abc.abstractmethod
    async def score(self, text: str) -> StrategyResult:
        """Classify ``text`` and return the predicted label with its probability."""


class ConstrainedLogprobStrategy(ProbabilityStrategy):
    """Structured output + token logprobs + client-side renormalization (default strategy)."""

    name = "constrained"

    def __init__(
        self,
        client: LLMClient,
        label_set: LabelSet,
        prompt_builder: PromptBuilder,
        *,
        top_logprobs: int = 20,
        max_tokens: int = 64,
        absent_policy: AbsentTokenPolicy = "max",
    ) -> None:
        super().__init__(client, label_set, prompt_builder)
        self.top_logprobs = top_logprobs
        self.max_tokens = max_tokens
        self.absent_policy: AbsentTokenPolicy = absent_policy
        self.output_model = build_output_model(label_set.slugs)

    async def score(self, text: str) -> StrategyResult:
        """Classify ``text`` (see :func:`.logprobs.compute_label_logprob`)."""
        record = await self.client.parse_chat(
            self.prompt_builder.build(text),
            self.output_model,
            logprobs=True,
            top_logprobs=self.top_logprobs,
            max_tokens=self.max_tokens,
        )
        content = record.require_content()
        locate_label_span(content)  # report unparsable answers before missing logprobs
        result = compute_label_logprob(
            content, record.tokens(), self.label_set.slugs, absent_policy=self.absent_policy
        )
        return StrategyResult(
            label=result.label,
            logprob=result.logprob,
            probability=result.probability,
            saw_invalid_alternatives=result.saw_invalid_alternatives,
            token_details=result.token_details,
        )


class TokenizerLike(Protocol):
    """Subset of a Hugging Face tokenizer used by :class:`FullScoringStrategy`."""

    def apply_chat_template(  # noqa: D102 - mirrors transformers' API
        self, conversation: Any, *, tokenize: bool = ..., add_generation_prompt: bool = ...
    ) -> Any: ...

    def encode(self, text: str, *, add_special_tokens: bool = ...) -> list[int]: ...  # noqa: D102


def load_tokenizer(name: str) -> TokenizerLike:
    """Load a Hugging Face tokenizer, with a clear error if ``transformers`` is missing."""
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415 - optional dependency
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise UnsupportedServerFeatureError(
            "FullScoringStrategy needs `transformers`: "
            "install it with `uv sync --extra full-scoring`."
        ) from exc
    try:
        tokenizer: TokenizerLike = AutoTokenizer.from_pretrained(name)
    except Exception as exc:
        raise UnsupportedServerFeatureError(
            f"Could not load the tokenizer {name!r} (set LLM_TOKENIZER to a valid Hugging Face "
            f"id or local path): {exc}"
        ) from exc
    return tokenizer


@dataclass(frozen=True)
class ScoringPrompt:
    """Token ids to score for one label: ``prefix_ids + answer_ids``."""

    prefix_ids: list[int]
    answer_ids: list[int] = field(default_factory=list)

    @property
    def ids(self) -> list[int]:
        """Full prompt sent to the server."""
        return [*self.prefix_ids, *self.answer_ids]


class FullScoringStrategy(ProbabilityStrategy):
    """Distribution over all labels by scoring each complete answer (+ end-of-turn token).

    For each label ``y`` the chat template renders the conversation followed by the assistant
    answer ``{"label": "y"}`` and its end-of-turn marker. The server returns the logprob of every
    prompt token (``prompt_logprobs=0``); the score of ``y`` is the sum over the answer tokens.
    A softmax over labels gives ``P(y | allowed labels)`` for every label. The end-of-turn token
    plays the role of the closing quote: it tells ``livraison`` and ``livraison_retard`` apart.

    Cost: ``len(labels)`` requests per text (shared prefix, cached by vLLM's prefix caching).
    """

    name = "full"

    def __init__(
        self,
        client: LLMClient,
        label_set: LabelSet,
        prompt_builder: PromptBuilder,
        *,
        tokenizer: TokenizerLike | None = None,
        tokenizer_name: str | None = None,
    ) -> None:
        super().__init__(client, label_set, prompt_builder)
        if tokenizer is None:
            tokenizer = load_tokenizer(tokenizer_name or client.model)
        self.tokenizer = tokenizer

    @staticmethod
    def answer_text(slug: str) -> str:
        """The JSON answer whose likelihood is scored (same format as structured outputs)."""
        return json.dumps({LABEL_FIELD: slug})

    def build_scoring_prompt(self, text: str, slug: str) -> ScoringPrompt:
        """Tokenize ``conversation + answer(slug) + end-of-turn`` and split prefix / answer.

        Raises:
            UnsupportedServerFeatureError: If the chat template cannot be split cleanly.
        """
        messages = list(self.prompt_builder.build(text))
        prefix = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        full = self.tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": self.answer_text(slug)}],
            tokenize=False,
            add_generation_prompt=False,
        )
        if not isinstance(prefix, str) or not isinstance(full, str) or not full.startswith(prefix):
            raise UnsupportedServerFeatureError(
                "The chat template does not render the assistant answer as a continuation of the "
                "generation prompt; full scoring cannot isolate the answer tokens."
            )
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        full_ids = self.tokenizer.encode(full, add_special_tokens=False)
        if full_ids[: len(prefix_ids)] == prefix_ids:
            return ScoringPrompt(prefix_ids, full_ids[len(prefix_ids) :])
        # Tokenization merged across the boundary: tokenize the answer separately.
        answer_ids = self.tokenizer.encode(full[len(prefix) :], add_special_tokens=False)
        return ScoringPrompt(prefix_ids, answer_ids)

    async def score_label(self, prompt: ScoringPrompt) -> float:
        """Sum of the logprobs of the answer tokens of ``prompt``."""
        values = await self.client.prompt_logprobs(prompt.ids)
        if len(values) != len(prompt.ids):
            raise MissingLogprobsError(
                f"Got {len(values)} prompt logprobs for {len(prompt.ids)} prompt tokens."
            )
        total = 0.0
        for position in range(len(prompt.prefix_ids), len(prompt.ids)):
            token_id = prompt.ids[position]
            entry = values[position] or {}
            info = entry.get(str(token_id), entry.get(token_id))  # JSON keys are strings
            if info is None:
                raise MissingLogprobsError(
                    f"prompt_logprobs[{position}] does not contain the prompt token {token_id}."
                )
            total += float(info["logprob"] if isinstance(info, Mapping) else info)
        return total

    async def distribution(self, text: str) -> dict[str, float]:
        """``P(label | allowed labels)`` for every label (softmax of the answer log-likelihoods)."""
        prompts = [self.build_scoring_prompt(text, slug) for slug in self.label_set.slugs]
        scores = await asyncio.gather(*(self.score_label(p) for p in prompts))
        log_z = logsumexp(scores)
        if log_z == -math.inf:
            raise LabelParseError("Every label has a zero likelihood.")
        return {
            slug: math.exp(score - log_z)
            for slug, score in zip(self.label_set.slugs, scores, strict=True)
        }

    async def score(self, text: str) -> StrategyResult:
        """Predict the arg-max label of the full distribution."""
        distribution = await self.distribution(text)
        label = max(distribution, key=lambda slug: distribution[slug])
        probability = distribution[label]
        return StrategyResult(
            label=label,
            logprob=math.log(probability),
            probability=probability,
            distribution=distribution,
        )


STRATEGIES: Mapping[str, type[ProbabilityStrategy]] = {
    ConstrainedLogprobStrategy.name: ConstrainedLogprobStrategy,
    FullScoringStrategy.name: FullScoringStrategy,
}
