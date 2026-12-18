"""Classifier, client and strategies against a fake OpenAI SDK client (no server)."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

import openai
import pytest

from llm_classification_proba.cache import ResponseCache, cache_key
from llm_classification_proba.classifier import FailedPrediction, LLMClassifier, Prediction
from llm_classification_proba.client import (
    CompletionRecord,
    LLMClient,
    backoff_delay,
    call_with_retries,
    extract_prompt_logprobs,
    retry_after_seconds,
)
from llm_classification_proba.config import Settings
from llm_classification_proba.exceptions import (
    LabelParseError,
    LLMRequestError,
    MissingLogprobsError,
    UnsupportedServerFeatureError,
)
from llm_classification_proba.labels import LabelSet
from llm_classification_proba.prompts import PromptBuilder
from llm_classification_proba.strategies import FullScoringStrategy, ScoringPrompt
from llm_classification_proba.synthetic import label_response, make_chat_completion

from conftest import http_response

ln = math.log
Handler = Callable[[dict[str, Any]], Awaitable[Any]]


# ============================================================================ fakes
class _Endpoint:
    def __init__(self, handler: Handler) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return await self.handler(kwargs)


class FakeOpenAI:
    """Mimics the subset of ``AsyncOpenAI`` used by ``LLMClient``."""

    def __init__(self, chat: Handler | None = None, completion: Handler | None = None) -> None:
        self.parse = _Endpoint(chat or _unexpected)
        self.create = _Endpoint(chat or _unexpected)
        self.legacy = _Endpoint(completion or _unexpected)
        self.chat = type("Chat", (), {})()
        self.chat.completions = type(
            "Completions", (), {"parse": self.parse, "create": self.create}
        )()
        self.completions = type("Legacy", (), {"create": self.legacy})()


async def _unexpected(kwargs: dict[str, Any]) -> Any:
    raise AssertionError(f"unexpected call {kwargs}")


def user_text(kwargs: Mapping[str, Any]) -> str:
    content = kwargs["messages"][-1]["content"]
    match = re.search(r"<text>\n(.*)\n</text>", content, re.S)
    assert match
    return match.group(1)


RESPONSES = {
    "facture fausse": label_response(
        [
            ("fact", ln(0.9), [("livr", ln(0.1))]),
            ("uration", 0.0, []),
            ("_err", ln(0.7), [("_rel", ln(0.3))]),
            ("eur", 0.0, []),
        ]
    ),
    "colis": label_response(
        [("livraison", ln(0.8), [("fact", ln(0.2))])],
        suffix_logprob=ln(0.6),
        suffix_alternatives=[("_ret", ln(0.4))],
    ),
}


async def scripted_chat(kwargs: dict[str, Any]) -> Any:
    text = user_text(kwargs)
    if text == "bad json":
        return make_chat_completion("oops", [])
    if text == "no logprobs":
        content, _ = RESPONSES["colis"]
        return make_chat_completion(content, None)
    content, tokens = RESPONSES[text]
    return make_chat_completion(content, tokens)


def make_client(
    fake: FakeOpenAI,
    tmp_path: Path | None = None,
    *,
    max_concurrency: int = 4,
    max_retries: int = 3,
) -> LLMClient:
    return LLMClient(
        model="fake-model",
        client_factory=lambda: fake,  # type: ignore[arg-type,return-value]
        max_concurrency=max_concurrency,
        max_retries=max_retries,
        retry_initial_delay_s=0.001,
        retry_max_delay_s=0.002,
        cache=ResponseCache(tmp_path or ".", enabled=tmp_path is not None),
    )


# ============================================================================ classifier
async def test_apredict_returns_prediction(label_set: LabelSet) -> None:
    fake = FakeOpenAI(chat=scripted_chat)
    classifier = LLMClassifier(label_set, make_client(fake))
    prediction = await classifier.apredict("facture fausse", "e1")
    assert prediction.text_id == "e1"
    assert prediction.label == "facturation_erreur"
    assert prediction.label_display == "facturation_erreur"
    assert prediction.probability == pytest.approx(0.63)
    assert prediction.logprob == pytest.approx(ln(0.63))
    assert prediction.saw_invalid_alternatives is False
    assert prediction.strategy == "constrained"
    assert len(prediction.token_details) == 5

    call = fake.parse.calls[0]
    assert call["temperature"] == 0
    assert call["logprobs"] is True
    assert call["top_logprobs"] == 20
    assert "extra_body" not in call
    assert call["response_format"].model_json_schema()["properties"]["label"]["enum"] == list(
        label_set.slugs
    )
    # Prediction is JSON-serializable, token details included.
    assert json.loads(prediction.model_dump_json())["token_details"][0]["token"] == "fact"


def test_sync_predict_and_display_names(caplog: pytest.LogCaptureFixture) -> None:
    label_set = LabelSet.from_names(
        ["Facturation erreur", "Facturation relance", "Livraison", "Livraison retard", "Remb"]
    )
    classifier = LLMClassifier(label_set, make_client(FakeOpenAI(chat=scripted_chat)))
    prediction = classifier.predict("colis")
    assert prediction.label == "livraison"
    assert prediction.label_display == "Livraison"
    assert prediction.probability == pytest.approx(0.48)


async def test_sync_predict_inside_a_running_loop(label_set: LabelSet) -> None:
    """Like in Jupyter: the sync API must work while an event loop is running."""
    classifier = LLMClassifier(label_set, make_client(FakeOpenAI(chat=scripted_chat)))
    assert classifier.predict("colis").label == "livraison"


def test_predict_many_keeps_order_and_reports_failures(label_set: LabelSet) -> None:
    classifier = LLMClassifier(label_set, make_client(FakeOpenAI(chat=scripted_chat)))
    seen: list[tuple[int, int]] = []
    results = classifier.predict_many(
        ["colis", "bad json", "facture fausse", "no logprobs"],
        ["a", "b", "c", "d"],
        progress=lambda done, total: seen.append((done, total)),
    )
    assert [r.text_id for r in results] == ["a", "b", "c", "d"]
    assert isinstance(results[0], Prediction)
    assert isinstance(results[2], Prediction)
    assert isinstance(results[1], FailedPrediction)
    assert results[1].error_type == "LabelParseError"
    assert isinstance(results[3], FailedPrediction)
    assert results[3].error_type == "MissingLogprobsError"
    assert seen[-1] == (4, 4)
    with pytest.raises(ValueError, match="ids"):
        classifier.predict_many(["colis"], ["a", "b"])


async def test_concurrency_is_bounded(label_set: LabelSet) -> None:
    in_flight = 0
    peak = 0

    async def slow(kwargs: dict[str, Any]) -> Any:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return await scripted_chat(kwargs)

    classifier = LLMClassifier(label_set, make_client(FakeOpenAI(chat=slow), max_concurrency=3))
    results = await classifier.apredict_many(["colis"] * 12)
    assert all(isinstance(r, Prediction) for r in results)
    assert peak == 3


async def test_cache_avoids_repeated_calls(label_set: LabelSet, tmp_path: Path) -> None:
    fake = FakeOpenAI(chat=scripted_chat)
    first = await LLMClassifier(label_set, make_client(fake, tmp_path)).apredict("colis")
    second = await LLMClassifier(label_set, make_client(fake, tmp_path)).apredict("colis")
    assert len(fake.parse.calls) == 1
    assert first == second
    assert list(tmp_path.rglob("*.json"))


# ============================================================================ errors & retries
async def test_rate_limit_is_retried(label_set: LabelSet) -> None:
    attempts = 0

    async def flaky(kwargs: dict[str, Any]) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise openai.RateLimitError("slow down", response=http_response(429), body=None)  # type: ignore[arg-type]
        return await scripted_chat(kwargs)

    prediction = await LLMClassifier(label_set, make_client(FakeOpenAI(chat=flaky))).apredict(
        "colis"
    )
    assert prediction.label == "livraison"
    assert attempts == 3


async def test_retries_exhausted(label_set: LabelSet) -> None:
    async def down(kwargs: dict[str, Any]) -> Any:
        raise openai.InternalServerError("boom", response=http_response(503), body=None)  # type: ignore[arg-type]

    fake = FakeOpenAI(chat=down)
    classifier = LLMClassifier(label_set, make_client(fake, max_retries=2))
    with pytest.raises(LLMRequestError, match="3 attempt"):
        await classifier.apredict("colis")
    assert len(fake.parse.calls) == 3


async def test_timeout_is_retried_then_reported(label_set: LabelSet) -> None:
    async def timeout(kwargs: dict[str, Any]) -> Any:
        raise openai.APITimeoutError(request=http_response(504).request)  # type: ignore[attr-defined]

    classifier = LLMClassifier(label_set, make_client(FakeOpenAI(chat=timeout), max_retries=1))
    with pytest.raises(LLMRequestError, match="2 attempt"):
        await classifier.apredict("colis")


@pytest.mark.parametrize(
    ("error", "expected", "match"),
    [
        (
            lambda: openai.BadRequestError("bad", response=http_response(400), body=None),
            LLMRequestError,
            "400",
        ),
        (
            lambda: openai.AuthenticationError("no", response=http_response(401), body=None),
            LLMRequestError,
            "401",
        ),
        (
            lambda: openai.LengthFinishReasonError(completion=make_chat_completion("{", [])),
            LabelParseError,
            "truncated",
        ),
        (
            openai.ContentFilterFinishReasonError,
            LabelParseError,
            "content filter",
        ),
    ],
)
async def test_non_retryable_errors(
    label_set: LabelSet, error: Callable[[], Exception], expected: type[Exception], match: str
) -> None:
    async def failing(kwargs: dict[str, Any]) -> Any:
        raise error()

    fake = FakeOpenAI(chat=failing)
    with pytest.raises(expected, match=match):
        await LLMClassifier(label_set, make_client(fake)).apredict("colis")
    assert len(fake.parse.calls) == 1


async def test_schema_violation_is_a_parse_error(label_set: LabelSet) -> None:
    async def invalid(kwargs: dict[str, Any]) -> Any:
        kwargs["response_format"].model_validate_json('{"label": "unknown"}')

    with pytest.raises(LabelParseError, match="schema"):
        await LLMClassifier(label_set, make_client(FakeOpenAI(chat=invalid))).apredict("x")


def test_completion_record_errors() -> None:
    with pytest.raises(LabelParseError, match="refusal"):
        CompletionRecord(content=None, refusal="no").require_content()
    with pytest.raises(MissingLogprobsError):
        CompletionRecord(content="{}").tokens()
    empty = make_chat_completion("x", None).model_copy(update={"choices": []})
    with pytest.raises(LabelParseError, match="no choice"):
        CompletionRecord.from_chat_completion(empty)


async def test_call_with_retries_backoff_and_retry_after() -> None:
    delays: list[float] = []
    errors = [
        openai.RateLimitError("a", response=http_response(429), body=None),  # type: ignore[arg-type]
        openai.RateLimitError(
            "b",
            response=http_response(429, {"retry-after": "0.5"}),  # type: ignore[arg-type]
            body=None,
        ),
        openai.APIConnectionError(request=http_response(500).request),  # type: ignore[attr-defined]
    ]

    async def fn() -> str:
        if errors:
            raise errors.pop(0)
        return "ok"

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    result = await call_with_retries(
        fn, max_retries=5, initial_delay=1.0, max_delay=10.0, sleep=fake_sleep, jitter=lambda: 1.0
    )
    assert result == "ok"
    assert delays == [1.0, 0.5, 4.0]


def test_backoff_delay_bounds() -> None:
    assert backoff_delay(0, 1.0, 30.0, jitter=lambda: 0.0) == 0.5
    assert backoff_delay(3, 1.0, 30.0, jitter=lambda: 1.0) == 8.0
    assert backoff_delay(10, 1.0, 30.0, jitter=lambda: 1.0) == 30.0
    assert retry_after_seconds(ValueError()) is None
    bad = openai.RateLimitError(
        "x",
        response=http_response(429, {"retry-after": "Wed, 21 Oct"}),  # type: ignore[arg-type]
        body=None,
    )
    assert retry_after_seconds(bad) is None


# ============================================================================ settings / cache
def test_settings_from_env(monkeypatch: pytest.MonkeyPatch, label_set: LabelSet) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://gateway.local/v1")
    monkeypatch.setenv("LLM_API_KEY", "secret-key")
    monkeypatch.setenv("LLM_MODEL", "gemma")
    monkeypatch.setenv("LLM_TOP_LOGPROBS", "5")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.top_logprobs == 5
    assert "secret-key" not in repr(settings)
    classifier = LLMClassifier.from_settings(settings, label_set)
    assert classifier.client.model == "gemma"
    assert classifier.strategy.name == "constrained"
    monkeypatch.setenv("LLM_TOP_LOGPROBS", "21")
    with pytest.raises(ValueError, match="20"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_cache_key_and_corruption(tmp_path: Path) -> None:
    assert cache_key({"a": 1, "b": [1, 2]}) == cache_key({"b": [1, 2], "a": 1})
    assert cache_key({"a": 1}) != cache_key({"a": 2})
    cache = ResponseCache(tmp_path)
    key = cache_key({"x": 1})
    assert cache.get(key) is None
    cache.set(key, {"value": 1})
    assert cache.get(key) == {"value": 1}
    (tmp_path / key[:2] / f"{key}.json").write_text("{not json")
    assert cache.get(key) is None
    disabled = ResponseCache(tmp_path / "off", enabled=False)
    disabled.set(key, {"value": 1})
    assert disabled.get(key) is None
    assert not (tmp_path / "off").exists()


# ============================================================================ full scoring
class CharTokenizer:
    """One token per character; chat template ``<role>content<end>``."""

    def apply_chat_template(
        self, conversation: Any, *, tokenize: bool = False, add_generation_prompt: bool = False
    ) -> str:
        text = "".join(f"<{m['role']}>{m['content']}<end>" for m in conversation)
        return text + ("<assistant>" if add_generation_prompt else "")

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        return [ord(c) for c in text]


DISTRIBUTION = {
    "facturation_erreur": 0.5,
    "facturation_relance": 0.2,
    "livraison": 0.15,
    "livraison_retard": 0.1,
    "remboursement": 0.05,
}


class _Dumpable:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        return self.data


async def fake_prompt_logprobs(kwargs: dict[str, Any]) -> Any:
    """A vLLM-like server whose answer likelihoods follow ``DISTRIBUTION``."""
    assert kwargs["extra_body"] == {"prompt_logprobs": 0}
    ids = kwargs["prompt"]
    text = "".join(chr(i) for i in ids)
    label = re.findall(r'\{"label": "(\w+)"\}<end>$', text)[0]
    values: list[Any] = [None] + [{str(i): {"logprob": 0.0, "rank": 1}} for i in ids[1:-1]]
    values.append({str(ids[-1]): {"logprob": ln(DISTRIBUTION[label]) - 3.0, "rank": 1}})
    return _Dumpable({"choices": [{"text": "", "prompt_logprobs": values}]})


async def test_full_scoring_strategy(label_set: LabelSet, tmp_path: Path) -> None:
    fake = FakeOpenAI(completion=fake_prompt_logprobs)
    client = make_client(fake, tmp_path)
    strategy = FullScoringStrategy(
        client, label_set, PromptBuilder(label_set), tokenizer=CharTokenizer()
    )
    classifier = LLMClassifier(label_set, client, strategy=strategy)
    prediction = await classifier.apredict("Ma facture est fausse")
    assert prediction.strategy == "full"
    assert prediction.label == "facturation_erreur"
    assert prediction.probability == pytest.approx(0.5)
    assert prediction.saw_invalid_alternatives is None
    assert prediction.distribution is not None
    assert prediction.distribution == pytest.approx(DISTRIBUTION)
    assert len(fake.legacy.calls) == len(label_set)
    # Answer tokens include the end-of-turn marker of the template.
    prompt = strategy.build_scoring_prompt("x", "livraison")
    assert "".join(map(chr, prompt.answer_ids)) == '{"label": "livraison"}<end>'
    await classifier.apredict("Ma facture est fausse")
    assert len(fake.legacy.calls) == len(label_set)  # cached


async def test_full_scoring_errors(label_set: LabelSet) -> None:
    async def not_vllm(kwargs: dict[str, Any]) -> Any:
        return _Dumpable({"choices": [{"text": ""}]})

    strategy = FullScoringStrategy(
        make_client(FakeOpenAI(completion=not_vllm)),
        label_set,
        PromptBuilder(label_set),
        tokenizer=CharTokenizer(),
    )
    with pytest.raises(MissingLogprobsError, match="extra_body"):
        await strategy.score("x")

    class BrokenTemplate(CharTokenizer):
        def apply_chat_template(self, conversation: Any, **kwargs: Any) -> str:
            return "different" if kwargs.get("add_generation_prompt") else "rendering"

    broken = FullScoringStrategy(
        make_client(FakeOpenAI()), label_set, PromptBuilder(label_set), tokenizer=BrokenTemplate()
    )
    with pytest.raises(UnsupportedServerFeatureError):
        broken.build_scoring_prompt("x", "livraison")

    async def wrong_token(kwargs: dict[str, Any]) -> Any:
        ids = kwargs["prompt"]
        return _Dumpable(
            {"choices": [{"prompt_logprobs": [None] + [{"0": -1.0}] * (len(ids) - 1)}]}
        )

    mismatched = FullScoringStrategy(
        make_client(FakeOpenAI(completion=wrong_token)),
        label_set,
        PromptBuilder(label_set),
        tokenizer=CharTokenizer(),
    )
    with pytest.raises(MissingLogprobsError, match="does not contain"):
        await mismatched.score_label(ScoringPrompt([1, 2], [3]))


def test_extract_prompt_logprobs_variants() -> None:
    assert extract_prompt_logprobs({"choices": [{"prompt_logprobs": [None, {"1": 0.0}]}]}) == [
        None,
        {"1": 0.0},
    ]
    assert extract_prompt_logprobs({"choices": [{}], "prompt_logprobs": [None]}) == [None]
    with pytest.raises(MissingLogprobsError):
        extract_prompt_logprobs({"choices": []})
