"""Thin asynchronous wrapper around the OpenAI SDK.

Responsibilities: bounded concurrency (semaphore), timeouts, exponential-backoff retries on rate
limits and transient errors, disk caching of raw responses, and translation of SDK errors into
the package's exceptions. It knows nothing about probabilities.
"""

from __future__ import annotations

import asyncio
import logging
import random
import threading
import weakref
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from typing import Any, TypeVar, cast

import openai
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, ValidationError

from llm_classification_proba.cache import ResponseCache, cache_key
from llm_classification_proba.config import Settings
from llm_classification_proba.exceptions import (
    LabelParseError,
    LLMRequestError,
    MissingLogprobsError,
)
from llm_classification_proba.logprobs import TokenLogprob, tokens_from_openai

logger = logging.getLogger(__name__)

T = TypeVar("T")

RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)
"""Errors worth retrying: 429, timeouts, connection failures and 5xx."""


# =============================================================================== records
class CompletionRecord(BaseModel):
    """The part of a chat completion we need, in a cacheable JSON-friendly form."""

    model_config = ConfigDict(frozen=True)

    content: str | None
    refusal: str | None = None
    finish_reason: str | None = None
    model: str | None = None
    logprobs: list[dict[str, Any]] | None = None

    @classmethod
    def from_chat_completion(cls, completion: Any) -> CompletionRecord:
        """Extract the first choice of an SDK chat completion (plain or parsed)."""
        if not completion.choices:
            raise LabelParseError("The server returned no choice.")
        choice = completion.choices[0]
        content_logprobs = choice.logprobs.content if choice.logprobs is not None else None
        return cls(
            content=choice.message.content,
            refusal=getattr(choice.message, "refusal", None),
            finish_reason=choice.finish_reason,
            model=completion.model,
            logprobs=(
                [item.model_dump(mode="json") for item in content_logprobs]
                if content_logprobs is not None
                else None
            ),
        )

    def require_content(self) -> str:
        """Return the message content.

        Raises:
            LabelParseError: If the model refused or returned no content.
        """
        if self.content is None:
            raise LabelParseError(f"Empty model answer (refusal={self.refusal!r}).")
        return self.content

    def tokens(self) -> list[TokenLogprob]:
        """Token logprobs of the answer.

        Raises:
            MissingLogprobsError: If the server returned no logprobs.
        """
        if self.logprobs is None:
            raise MissingLogprobsError(
                "The server returned no logprobs although `logprobs=True` was requested "
                "(check with `llm-proba probe`)."
            )
        return tokens_from_openai(self.logprobs)


# =============================================================================== retries
def backoff_delay(
    attempt: int, initial: float, maximum: float, jitter: Callable[[], float] = random.random
) -> float:
    """Exponential backoff with "equal jitter".

    Returns ``d/2 + U(0, d/2)`` where ``d = min(maximum, initial * 2**attempt)``.
    """
    delay = min(maximum, initial * (2**attempt))
    return delay / 2 + jitter() * delay / 2


def retry_after_seconds(exc: BaseException) -> float | None:
    """Value of the ``Retry-After`` header of an HTTP error, if any."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


async def call_with_retries(
    fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    initial_delay: float = 1.0,
    max_delay: float = 30.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter: Callable[[], float] = random.random,
    description: str = "request",
) -> T:
    """Call ``fn`` and retry retryable errors with exponential backoff.

    Raises:
        LLMRequestError: When retries are exhausted or on a non-retryable API error.
    """
    attempt = 0
    while True:
        try:
            return await fn()
        except RETRYABLE_ERRORS as exc:
            if attempt >= max_retries:
                raise LLMRequestError(
                    f"{description} failed after {attempt + 1} attempt(s): {exc}"
                ) from exc
            delay = retry_after_seconds(exc) or backoff_delay(
                attempt, initial_delay, max_delay, jitter
            )
            logger.warning(
                "Retryable error, backing off",
                extra={
                    "request": description,
                    "error": type(exc).__name__,
                    "attempt": attempt + 1,
                    "delay_s": round(delay, 3),
                },
            )
            await sleep(min(delay, max_delay))
            attempt += 1
        except openai.BadRequestError as exc:
            raise LLMRequestError(
                f"{description} rejected by the server (400): {exc}. The server may not support "
                "one of the requested features (run `llm-proba probe`)."
            ) from exc
        except openai.APIStatusError as exc:
            raise LLMRequestError(f"{description} failed ({exc.status_code}): {exc}") from exc


# =============================================================================== sync bridge
class _BackgroundLoop:
    """A single event loop running in a daemon thread, used by the synchronous API.

    Running every synchronous call on the same loop lets the underlying HTTP connection pool be
    reused, and works inside environments that already run a loop (e.g. Jupyter).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None:
                loop = asyncio.new_event_loop()
                thread = threading.Thread(
                    target=loop.run_forever, name="llm-proba-loop", daemon=True
                )
                thread.start()
                self._loop = loop
            return self._loop

    def run(self, coro: Coroutine[Any, Any, T]) -> T:
        future = asyncio.run_coroutine_threadsafe(coro, self._ensure_loop())
        try:
            return future.result()
        except BaseException:
            future.cancel()
            raise


_BACKGROUND_LOOP = _BackgroundLoop()


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` to completion from synchronous code (also works inside Jupyter)."""
    return _BACKGROUND_LOOP.run(coro)


# =============================================================================== client
class LLMClient:
    """Asynchronous client for an OpenAI-compatible server.

    One :class:`openai.AsyncOpenAI` instance and one semaphore are created lazily per event loop,
    so the same ``LLMClient`` can be used from several loops (e.g. tests and :func:`run_sync`).
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 5,
        retry_initial_delay_s: float = 1.0,
        retry_max_delay_s: float = 30.0,
        max_concurrency: int = 8,
        cache: ResponseCache | None = None,
        client_factory: Callable[[], AsyncOpenAI] | None = None,
    ) -> None:
        self.model = model
        self.max_retries = max_retries
        self.retry_initial_delay_s = retry_initial_delay_s
        self.retry_max_delay_s = retry_max_delay_s
        self.max_concurrency = max_concurrency
        self.cache = cache or ResponseCache(".cache/llm", enabled=False)
        self._factory = client_factory or (
            lambda: AsyncOpenAI(
                base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=0
            )
        )
        self._clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, AsyncOpenAI] = (
            weakref.WeakKeyDictionary()
        )
        self._semaphores: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = weakref.WeakKeyDictionary()

    @classmethod
    def from_settings(cls, settings: Settings) -> LLMClient:
        """Create a client from :class:`~llm_classification_proba.config.Settings`."""
        return cls(
            model=settings.model,
            base_url=settings.base_url,
            api_key=settings.api_key.get_secret_value(),
            timeout_s=settings.timeout_s,
            max_retries=settings.max_retries,
            retry_initial_delay_s=settings.retry_initial_delay_s,
            retry_max_delay_s=settings.retry_max_delay_s,
            max_concurrency=settings.max_concurrency,
            cache=ResponseCache(settings.cache_dir, enabled=settings.cache_enabled),
        )

    # ------------------------------------------------------------------ plumbing
    @property
    def openai(self) -> AsyncOpenAI:
        """The SDK client bound to the running event loop."""
        loop = asyncio.get_running_loop()
        if loop not in self._clients:
            self._clients[loop] = self._factory()
        return self._clients[loop]

    def _semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if loop not in self._semaphores:
            self._semaphores[loop] = asyncio.Semaphore(self.max_concurrency)
        return self._semaphores[loop]

    async def _call(self, fn: Callable[[], Awaitable[T]], description: str) -> T:
        async with self._semaphore():
            return await call_with_retries(
                fn,
                max_retries=self.max_retries,
                initial_delay=self.retry_initial_delay_s,
                max_delay=self.retry_max_delay_s,
                description=description,
            )

    def _parse_method(self) -> Callable[..., Awaitable[Any]]:
        """``chat.completions.parse`` (recent SDKs) or ``beta.chat.completions.parse`` (older)."""
        parse = getattr(self.openai.chat.completions, "parse", None)
        if parse is None:  # pragma: no cover - depends on the installed SDK version
            parse = self.openai.beta.chat.completions.parse
        return cast(Callable[..., Awaitable[Any]], parse)

    # ------------------------------------------------------------------ public API
    async def parse_chat(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        response_model: type[BaseModel],
        *,
        logprobs: bool = True,
        top_logprobs: int | None = 20,
        max_tokens: int = 64,
    ) -> CompletionRecord:
        """Structured chat completion (``response_format=response_model``), ``temperature=0``.

        Raises:
            LabelParseError: Truncated output, content filter, or output violating the schema.
            LLMRequestError: Network / API errors (after retries).
        """
        payload = {
            "kind": "parse_chat",
            "model": self.model,
            "messages": list(messages),
            "schema": response_model.model_json_schema(),
            "logprobs": logprobs,
            "top_logprobs": top_logprobs,
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        key = cache_key(payload)
        cached = self.cache.get(key)
        if cached is not None:
            return CompletionRecord.model_validate(cached)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "response_format": response_model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "logprobs": logprobs,
        }
        if logprobs and top_logprobs:
            kwargs["top_logprobs"] = top_logprobs

        async def request() -> Any:
            return await self._parse_method()(**kwargs)

        try:
            completion = await self._call(request, "chat.completions.parse")
        except openai.LengthFinishReasonError as exc:
            raise LabelParseError(
                f"Answer truncated by max_tokens={max_tokens}; increase LLM_MAX_TOKENS."
            ) from exc
        except openai.ContentFilterFinishReasonError as exc:
            raise LabelParseError("Answer blocked by the server content filter.") from exc
        except ValidationError as exc:
            raise LabelParseError(
                f"Answer does not match the output schema (is `response_format` ignored?): {exc}"
            ) from exc

        record = CompletionRecord.from_chat_completion(completion)
        self.cache.set(key, record.model_dump(mode="json"))
        return record

    async def raw_chat(self, **kwargs: Any) -> ChatCompletion:
        """Uncached ``chat.completions.create`` (used by ``probe``)."""
        kwargs.setdefault("model", self.model)

        async def request() -> ChatCompletion:
            return cast(ChatCompletion, await self.openai.chat.completions.create(**kwargs))

        return await self._call(request, "chat.completions.create")

    async def raw_completion(self, **kwargs: Any) -> dict[str, Any]:
        """Uncached legacy ``completions.create``, returned as a dict (extra fields included)."""
        kwargs.setdefault("model", self.model)

        async def request() -> dict[str, Any]:
            completion = await self.openai.completions.create(**kwargs)
            data: dict[str, Any] = completion.model_dump(mode="json")
            return data

        return await self._call(request, "completions.create")

    async def prompt_logprobs(self, prompt_token_ids: Sequence[int]) -> list[Any]:
        """Logprobs of every prompt token (vLLM ``prompt_logprobs`` extension, cached).

        Returns:
            One entry per prompt position: ``None`` for the first token, else a mapping
            ``token_id -> {"logprob": ..., ...}`` that contains the actual prompt token.

        Raises:
            MissingLogprobsError: If the server ignored ``prompt_logprobs``.
        """
        payload = {"kind": "prompt_logprobs", "model": self.model, "prompt": list(prompt_token_ids)}
        key = cache_key(payload)
        cached = self.cache.get(key)
        if cached is not None:
            return list(cached["prompt_logprobs"])

        data = await self.raw_completion(
            prompt=list(prompt_token_ids),
            max_tokens=1,
            temperature=0,
            extra_body={"prompt_logprobs": 0},
        )
        values = extract_prompt_logprobs(data)
        self.cache.set(key, {"prompt_logprobs": values})
        return values


def extract_prompt_logprobs(data: Mapping[str, Any]) -> list[Any]:
    """Read vLLM's ``prompt_logprobs`` from a completion response dict.

    Raises:
        MissingLogprobsError: If the field is absent (non-vLLM server, or a gateway dropped it).
    """
    choices = data.get("choices") or [{}]
    values = choices[0].get("prompt_logprobs") or data.get("prompt_logprobs")
    if not values:
        raise MissingLogprobsError(
            "The server returned no `prompt_logprobs`: it is not vLLM, or a gateway strips the "
            "`extra_body` parameter. The full-scoring strategy cannot be used."
        )
    return list(values)
