"""Discover what an OpenAI-compatible server (and the gateway in front of it) really supports."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from llm_classification_proba.client import LLMClient, extract_prompt_logprobs
from llm_classification_proba.labels import LabelSet
from llm_classification_proba.logprobs import (
    check_alignment,
    compute_label_logprob,
    tokens_from_openai,
)
from llm_classification_proba.prompts import PromptBuilder
from llm_classification_proba.schema import build_output_model

logger = logging.getLogger(__name__)

PROBE_LABELS = ("livraison", "livraison_retard", "remboursement")
PROBE_TEXT = "Bonjour, ma commande devait arriver il y a dix jours et je n'ai toujours rien reçu."


@dataclass(frozen=True)
class ProbeResult:
    """Outcome of one capability check."""

    feature: str
    supported: bool
    detail: str
    required: bool = False
    """Whether the default strategy needs this feature."""


async def _check(feature: str, required: bool, fn: Callable[[], Awaitable[str]]) -> ProbeResult:
    try:
        detail = await fn()
    except Exception as exc:
        logger.debug("Probe check failed", extra={"feature": feature}, exc_info=True)
        return ProbeResult(feature, False, f"{type(exc).__name__}: {exc}", required)
    return ProbeResult(feature, True, detail, required)


async def probe_server(client: LLMClient, *, top_logprobs: int = 20) -> list[ProbeResult]:
    """Run every capability check against the server behind ``client``.

    Checks: plain chat completion; ``logprobs`` / ``top_logprobs``; token/content alignment;
    ``response_format`` with a JSON schema; logprobs together with ``response_format`` (and
    whether they are grammar-masked or raw); vLLM's ``structured_outputs.choice`` and legacy
    ``guided_choice`` (``extra_body``); vLLM's ``prompt_logprobs`` on the completions endpoint.
    """
    label_set = LabelSet.from_names(PROBE_LABELS)
    messages = PromptBuilder(label_set).build(PROBE_TEXT)
    simple = [{"role": "user", "content": "Reply with the single word: OK"}]

    async def chat() -> str:
        completion = await client.raw_chat(messages=simple, max_tokens=5, temperature=0)
        return f"model={completion.model!r}, answer={completion.choices[0].message.content!r}"

    async def logprobs() -> str:
        completion = await client.raw_chat(
            messages=simple, max_tokens=5, temperature=0, logprobs=True, top_logprobs=top_logprobs
        )
        choice = completion.choices[0]
        if choice.logprobs is None or not choice.logprobs.content:
            raise RuntimeError("logprobs requested but not returned")
        tokens = tokens_from_openai(choice.logprobs.content)
        sizes = sorted({len(t.top_logprobs) for t in tokens})
        content = choice.message.content or ""
        check_alignment(content, tokens, len(content.encode("utf-8")))
        return (
            f"{len(tokens)} tokens, top_logprobs sizes {sizes} (requested {top_logprobs}); "
            "tokens concatenate to the content"
        )

    async def response_format() -> str:
        record = await client.parse_chat(
            messages, build_output_model(label_set.slugs), logprobs=False, top_logprobs=None
        )
        content = record.require_content()
        return f"answer={content!r}"

    async def constrained_logprobs() -> str:
        record = await client.parse_chat(
            messages, build_output_model(label_set.slugs), top_logprobs=top_logprobs
        )
        result = compute_label_logprob(record.require_content(), record.tokens(), label_set.slugs)
        kind = (
            "RAW logprobs (invalid alternatives seen; renormalization is doing real work)"
            if result.saw_invalid_alternatives
            else "logprobs consistent with grammar masking (no invalid alternative seen)"
        )
        return f"label={result.label!r}, P={result.probability:.4f}; {kind}"

    async def choice(key: str, body: dict[str, Any]) -> str:
        completion = await client.raw_chat(
            messages=[{"role": "user", "content": "Answer with the word: gamma"}],
            max_tokens=5,
            temperature=0,
            extra_body=body,
        )
        answer = (completion.choices[0].message.content or "").strip()
        if answer not in {"alpha", "beta"}:
            raise RuntimeError(f"{key} ignored (answer={answer!r}); a gateway may strip it")
        return f"answer constrained to the choices: {answer!r}"

    async def prompt_logprobs() -> str:
        data = await client.raw_completion(
            prompt="The capital of France is Paris.",
            max_tokens=1,
            temperature=0,
            extra_body={"prompt_logprobs": 0},
        )
        values = extract_prompt_logprobs(data)
        return f"{len(values)} prompt positions scored"

    return [
        await _check("chat.completions", True, chat),
        await _check("logprobs + top_logprobs", True, logprobs),
        await _check("response_format (json_schema)", True, response_format),
        await _check("response_format + logprobs", True, constrained_logprobs),
        await _check(
            "extra_body structured_outputs.choice",
            False,
            lambda: choice(
                "structured_outputs", {"structured_outputs": {"choice": ["alpha", "beta"]}}
            ),
        ),
        await _check(
            "extra_body guided_choice (legacy vLLM)",
            False,
            lambda: choice("guided_choice", {"guided_choice": ["alpha", "beta"]}),
        ),
        await _check("extra_body prompt_logprobs (full scoring)", False, prompt_logprobs),
    ]
