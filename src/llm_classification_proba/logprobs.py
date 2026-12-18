r"""Core of the method: P(predicted label | allowed labels) from token logprobs.

Everything in this module is pure (no network, no global state) and fully unit-tested.

Intuition
---------
The model generates ``{"label": "livraison_retard"}``. By the chain rule, the probability of the
label value is the product of the probabilities of the tokens that spell it::

    P(label) = prod_t P(token_t | prompt, previous tokens)

We want this probability *restricted to the allowed labels*, i.e. at every step the probability is
renormalized over the alternatives that can still lead to an allowed label::

    log P(token_t | valid) = logprob(token_t) - log sum_{a in valid(t)} exp(logprob(a))

``valid(t)`` is approximated by the valid alternatives present in ``top_logprobs``. This
renormalization makes the result correct whether the server returns logprobs that are already
masked by the grammar (the renormalization is then ~ the identity) or raw logprobs (the invalid
alternatives are discarded).

The closing quote of the JSON string is part of the scored span: it carries the decision "the
label stops here", which is what distinguishes ``livraison`` from ``livraison_retard``.

Assumptions (enforced, each covered by a test)
----------------------------------------------
* The byte strings of the tokens (``bytes`` field, or the UTF-8 encoding of ``token``),
  concatenated, reproduce the message content at least up to the end of the label span. Trailing
  tokens past the content (e.g. an end-of-turn token) are tolerated.
* The label value is a JSON string whose encoding equals the raw slug (true for ASCII slugs).
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from llm_classification_proba.exceptions import (
    LabelParseError,
    MissingLogprobsError,
    TokenAlignmentError,
)
from llm_classification_proba.schema import LABEL_FIELD

logger = logging.getLogger(__name__)

DEFAULT_MASKED_LOGPROB_THRESHOLD = -1000.0
"""Alternatives at or below this logprob are treated as masked (vLLM reports -inf as -9999)."""

DEFAULT_TRAILER_PATTERN = re.compile(rb"\s*(?:\}\s*)?")
"""What the JSON schema allows right after the closing quote of the label: spaces and ``}``."""

AbsentTokenPolicy = Literal["max", "sum"]


# =============================================================================== data types
@dataclass(frozen=True, slots=True)
class TopLogprob:
    """One alternative of ``top_logprobs``."""

    token: str
    logprob: float
    bytes: bytes


@dataclass(frozen=True, slots=True)
class TokenLogprob:
    """One generated token with its logprob and its ``top_logprobs`` alternatives."""

    token: str
    logprob: float
    bytes: bytes
    top_logprobs: tuple[TopLogprob, ...]


class AlternativeKind(StrEnum):
    """Classification of a ``top_logprobs`` alternative at a label position."""

    CHOSEN = "chosen"
    """The generated token itself."""
    VALID = "valid"
    """Extends the generated prefix towards at least one allowed label (closing quote included)."""
    NEUTRAL = "neutral"
    """Stops inside the JSON scaffolding before the label starts (another tokenization)."""
    INVALID = "invalid"
    """Cannot lead to any allowed label (only possible with raw, unmasked logprobs)."""
    MASKED = "masked"
    """Logprob at or below the masking threshold (probability ~0, ignored)."""


@dataclass(frozen=True, slots=True)
class AlternativeDetail:
    """Debug view of one alternative."""

    token: str
    logprob: float
    kind: AlternativeKind


@dataclass(frozen=True, slots=True)
class TokenDetail:
    """Debug view of one token overlapping the label span.

    Attributes:
        index: Position of the token in ``logprobs.content``.
        token: Token text.
        logprob: Logprob returned by the server for this token.
        json_part: Part of the token before the label (JSON scaffolding such as ``":"``).
        label_part: Part of the token inside the label span (closing quote included).
        trailing_part: Part of the token after the closing quote (e.g. ``}``).
        chosen_in_top: Whether the token was found among its own ``top_logprobs``.
        log_normalizer: ``log Z``, log of the mass of the valid continuations.
        conditional_logprob: ``logprob - log Z`` (always <= 0).
        alternatives: Every alternative of ``top_logprobs`` with its classification.
    """

    index: int
    token: str
    logprob: float
    json_part: str
    label_part: str
    trailing_part: str
    chosen_in_top: bool
    log_normalizer: float
    conditional_logprob: float
    alternatives: tuple[AlternativeDetail, ...]

    @property
    def conditional_probability(self) -> float:
        """``exp(conditional_logprob)``."""
        return math.exp(self.conditional_logprob)


@dataclass(frozen=True, slots=True)
class LabelSpan:
    """Byte range ``[start, end)`` of the label value in the content, closing quote included."""

    label: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class LabelLogprobResult:
    """Result of :func:`compute_label_logprob`.

    Attributes:
        label: The generated label (slug).
        logprob: ``log P(label | allowed labels)``, sum of the conditional token logprobs.
        probability: ``exp(logprob)``, in ``]0, 1]``.
        raw_logprob: Sum of the unnormalized logprobs of the same tokens (diagnostic only).
        saw_invalid_alternatives: ``True`` if some non-masked alternative could not lead to an
            allowed label, which means the server returns raw (not grammar-masked) logprobs.
        token_details: Per-token debug information.
    """

    label: str
    logprob: float
    probability: float
    raw_logprob: float
    saw_invalid_alternatives: bool
    token_details: tuple[TokenDetail, ...]


# =============================================================================== conversion
def _get(obj: Any, name: str) -> Any:
    """Read ``name`` from an attribute-style object or a mapping."""
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def token_bytes(token: str, raw_bytes: Sequence[int] | None) -> bytes:
    """Byte string of a token: the ``bytes`` field when present, else ``token`` in UTF-8."""
    if raw_bytes is not None:
        return bytes(raw_bytes)
    return token.encode("utf-8")


def tokens_from_openai(content_logprobs: Iterable[Any] | None) -> list[TokenLogprob]:
    """Convert ``choices[0].logprobs.content`` (SDK objects or dicts) to :class:`TokenLogprob`.

    Raises:
        MissingLogprobsError: If ``content_logprobs`` is ``None`` or empty.
    """
    if content_logprobs is None:
        raise MissingLogprobsError(
            "The response has no `logprobs.content`: the server ignored `logprobs=True`."
        )
    tokens = []
    for item in content_logprobs:
        top_items = _get(item, "top_logprobs") or []
        top = tuple(
            TopLogprob(
                token=str(_get(alt, "token")),
                logprob=float(_get(alt, "logprob")),
                bytes=token_bytes(str(_get(alt, "token")), _get(alt, "bytes")),
            )
            for alt in top_items
        )
        token = str(_get(item, "token"))
        tokens.append(
            TokenLogprob(
                token=token,
                logprob=float(_get(item, "logprob")),
                bytes=token_bytes(token, _get(item, "bytes")),
                top_logprobs=top,
            )
        )
    if not tokens:
        raise MissingLogprobsError("The response has an empty `logprobs.content`.")
    return tokens


# =============================================================================== pure helpers
def logsumexp(values: Iterable[float]) -> float:
    """Numerically stable ``log(sum(exp(values)))``; ``-inf`` for an empty input."""
    items = [v for v in values if v != -math.inf]
    if not items:
        return -math.inf
    top = max(items)
    return top + math.log(sum(math.exp(v - top) for v in items))


def token_offsets(tokens: Sequence[TokenLogprob]) -> list[tuple[int, int]]:
    """Byte offsets ``[start, end)`` of each token in the concatenated output."""
    offsets = []
    cursor = 0
    for tok in tokens:
        offsets.append((cursor, cursor + len(tok.bytes)))
        cursor += len(tok.bytes)
    return offsets


def check_alignment(content: str, tokens: Sequence[TokenLogprob], required_end: int) -> None:
    """Check that the tokens reproduce ``content`` (in bytes) at least up to ``required_end``.

    Raises:
        TokenAlignmentError: If the tokens disagree with the content or stop too early.
    """
    content_bytes = content.encode("utf-8")
    joined = b"".join(tok.bytes for tok in tokens)
    common = min(len(joined), len(content_bytes))
    if joined[:common] != content_bytes[:common]:
        position = next(i for i in range(common) if joined[i] != content_bytes[i])
        raise TokenAlignmentError(
            "Concatenated tokens differ from the message content at byte "
            f"{position}: tokens={joined[max(0, position - 10) : position + 10]!r} vs "
            f"content={content_bytes[max(0, position - 10) : position + 10]!r}. The server may "
            "detokenize single tokens differently from the full text (e.g. stripped spaces)."
        )
    if common < required_end:
        raise TokenAlignmentError(
            f"Tokens cover {common} bytes but the label span ends at byte {required_end}."
        )
    if len(joined) != len(content_bytes):
        logger.debug(
            "Tokens (%d bytes) and content (%d bytes) differ in length after the common prefix.",
            len(joined),
            len(content_bytes),
        )


def locate_label_span(content: str, field: str = LABEL_FIELD) -> LabelSpan:
    """Locate the label value in the JSON content, closing quote included.

    Example: in ``{"label": "livraison"}`` the span covers ``livraison"``.

    Returns:
        The label and its byte range in ``content.encode("utf-8")``.

    Raises:
        LabelParseError: If the content is not a JSON object with a string ``field``, or the
            value cannot be located verbatim (e.g. it contains JSON escapes).
    """
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise LabelParseError(f"Model output is not valid JSON: {content!r}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get(field), str):
        raise LabelParseError(f"Model output has no string field {field!r}: {content!r}")
    label: str = payload[field]

    content_bytes = content.encode("utf-8")
    label_bytes = label.encode("utf-8")
    key_pattern = re.compile(rb'"' + re.escape(field.encode("utf-8")) + rb'"\s*:\s*"')
    for match in key_pattern.finditer(content_bytes):
        start = match.end()
        end = start + len(label_bytes) + 1  # + closing quote
        if content_bytes[start:end] == label_bytes + b'"':
            return LabelSpan(label=label, start=start, end=end)
    raise LabelParseError(
        f"Could not locate the raw value {label!r} of field {field!r} in {content!r} "
        "(labels must be plain ASCII slugs without JSON escapes)."
    )


def is_consistent_prefix(
    generated: bytes,
    candidates: Sequence[bytes],
    trailer: re.Pattern[bytes] = DEFAULT_TRAILER_PATTERN,
) -> bool:
    """Whether ``generated`` can still lead to (or already is) one of ``candidates``.

    ``candidates`` are the allowed labels followed by their closing quote. ``generated`` is
    consistent if it is a prefix of a candidate, or a complete candidate followed by JSON that
    the schema allows after the closing quote (``trailer``).
    """
    for candidate in candidates:
        if candidate.startswith(generated):
            return True
        if generated.startswith(candidate) and trailer.fullmatch(generated[len(candidate) :]):
            return True
    return False


def classify_alternative(
    alternative: bytes,
    *,
    json_part: bytes,
    label_prefix: bytes,
    candidates: Sequence[bytes],
    trailer: re.Pattern[bytes] = DEFAULT_TRAILER_PATTERN,
) -> AlternativeKind:
    """Classify an alternative token at a position overlapping the label span.

    Args:
        alternative: Bytes of the alternative token.
        json_part: Bytes of the chosen token that precede the label (non-empty only for a token
            such as ``":"fact`` that mixes JSON scaffolding and the start of the label).
        label_prefix: Label bytes already generated by the previous tokens.
        candidates: Allowed labels followed by their closing quote.
        trailer: Pattern of what may follow the closing quote.

    Returns:
        ``VALID``, ``NEUTRAL`` or ``INVALID`` (masking is decided by the caller from the logprob).
    """
    piece = alternative
    if json_part:
        if not alternative.startswith(json_part):
            # Shorter tokenization of the same JSON scaffolding: does not commit to a label.
            if json_part.startswith(alternative) and alternative:
                return AlternativeKind.NEUTRAL
            return AlternativeKind.INVALID
        piece = alternative[len(json_part) :]
        if not piece:
            return AlternativeKind.NEUTRAL
    if not piece:
        return AlternativeKind.INVALID  # e.g. an end-of-sequence token decoded as ""
    if is_consistent_prefix(label_prefix + piece, candidates, trailer):
        return AlternativeKind.VALID
    return AlternativeKind.INVALID


def _is_masked(logprob: float, threshold: float) -> bool:
    return math.isnan(logprob) or logprob <= threshold


def _find_chosen(tok: TokenLogprob) -> int | None:
    """Index of the chosen token in its own ``top_logprobs`` (same bytes and logprob)."""
    for i, alt in enumerate(tok.top_logprobs):
        if alt.bytes == tok.bytes and math.isclose(
            alt.logprob, tok.logprob, rel_tol=1e-6, abs_tol=1e-6
        ):
            return i
    return None


def _decode(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


# =============================================================================== main entry
def score_token(
    index: int,
    tok: TokenLogprob,
    *,
    json_part: bytes,
    label_part: bytes,
    trailing_part: bytes,
    label_prefix: bytes,
    candidates: Sequence[bytes],
    trailer: re.Pattern[bytes] = DEFAULT_TRAILER_PATTERN,
    masked_threshold: float = DEFAULT_MASKED_LOGPROB_THRESHOLD,
    absent_policy: AbsentTokenPolicy = "max",
) -> TokenDetail:
    """Compute ``log P(token | valid continuations)`` for one token of the label span.

    The denominator ``Z`` is the probability mass of the valid alternatives in ``top_logprobs``
    (chosen token included). If the chosen token is absent from ``top_logprobs``:

    * ``absent_policy="max"`` (default) uses ``max(Z, p(token))``. This never double counts the
      chosen token if it *is* in the list but could not be matched (e.g. a slightly different
      logprob representation), at the price of a slightly optimistic value otherwise;
    * ``absent_policy="sum"`` uses ``Z + p(token)``, the exact lower bound of the true mass when
      the token is really absent.

    Raises:
        MissingLogprobsError: If the token has no ``top_logprobs`` at all.
    """
    if not tok.top_logprobs:
        raise MissingLogprobsError(
            f"Token {index} ({tok.token!r}) has no `top_logprobs`: request top_logprobs > 0."
        )
    chosen_index = _find_chosen(tok)
    alternatives = []
    valid_logprobs = []
    for i, alt in enumerate(tok.top_logprobs):
        if i == chosen_index:
            kind = AlternativeKind.CHOSEN
        elif _is_masked(alt.logprob, masked_threshold):
            kind = AlternativeKind.MASKED
        else:
            kind = classify_alternative(
                alt.bytes,
                json_part=json_part,
                label_prefix=label_prefix,
                candidates=candidates,
                trailer=trailer,
            )
            if kind is AlternativeKind.VALID:
                valid_logprobs.append(alt.logprob)
        alternatives.append(AlternativeDetail(alt.token, alt.logprob, kind))

    others = logsumexp(valid_logprobs)
    if chosen_index is not None:
        log_z = logsumexp([tok.logprob, others])
    elif absent_policy == "max":
        log_z = max(others, tok.logprob)
    else:
        log_z = logsumexp([tok.logprob, others])
    conditional = min(0.0, tok.logprob - log_z)
    return TokenDetail(
        index=index,
        token=tok.token,
        logprob=tok.logprob,
        json_part=_decode(json_part),
        label_part=_decode(label_part),
        trailing_part=_decode(trailing_part),
        chosen_in_top=chosen_index is not None,
        log_normalizer=log_z,
        conditional_logprob=conditional,
        alternatives=tuple(alternatives),
    )


def compute_label_logprob(
    content: str,
    tokens: Sequence[TokenLogprob],
    labels: Sequence[str],
    *,
    field: str = LABEL_FIELD,
    trailer: re.Pattern[bytes] = DEFAULT_TRAILER_PATTERN,
    masked_threshold: float = DEFAULT_MASKED_LOGPROB_THRESHOLD,
    absent_policy: AbsentTokenPolicy = "max",
) -> LabelLogprobResult:
    """Compute ``P(generated label | allowed labels)`` from the response tokens.

    Steps: locate the label value (closing quote included) in ``content``; walk the tokens by byte
    offset; skip tokens entirely outside the span; renormalize each overlapping token over the
    alternatives that keep the generated prefix consistent with an allowed label; sum the
    conditional logprobs. No length normalization is applied (it would break the probabilistic
    interpretation).

    Args:
        content: ``choices[0].message.content``.
        tokens: Converted ``choices[0].logprobs.content`` (see :func:`tokens_from_openai`).
        labels: Allowed labels (slugs).
        field: JSON field holding the label.
        trailer: Pattern of what the schema allows after the closing quote.
        masked_threshold: Alternatives at or below this logprob are considered masked.
        absent_policy: Denominator rule when the chosen token is absent from its top list.

    Raises:
        LabelParseError: If the label cannot be located or is not an allowed label.
        TokenAlignmentError: If tokens and content cannot be aligned.
        MissingLogprobsError: If ``tokens`` or a required ``top_logprobs`` list is empty.
    """
    if not tokens:
        raise MissingLogprobsError("No token logprobs to score.")
    span = locate_label_span(content, field)
    if span.label not in labels:
        raise LabelParseError(f"Generated label {span.label!r} is not one of {list(labels)}.")
    check_alignment(content, tokens, span.end)

    candidates = [label.encode("utf-8") + b'"' for label in labels]
    details = []
    label_prefix = b""
    for index, (tok, (start, end)) in enumerate(zip(tokens, token_offsets(tokens), strict=True)):
        if end <= span.start or start >= span.end:
            continue  # JSON scaffolding imposed by the schema: probability 1 under the grammar
        inner_start = max(start, span.start) - start
        inner_end = min(end, span.end) - start
        detail = score_token(
            index,
            tok,
            json_part=tok.bytes[:inner_start],
            label_part=tok.bytes[inner_start:inner_end],
            trailing_part=tok.bytes[inner_end:],
            label_prefix=label_prefix,
            candidates=candidates,
            trailer=trailer,
            masked_threshold=masked_threshold,
            absent_policy=absent_policy,
        )
        details.append(detail)
        label_prefix += tok.bytes[inner_start:inner_end]

    logprob = sum(d.conditional_logprob for d in details)
    return LabelLogprobResult(
        label=span.label,
        logprob=logprob,
        probability=math.exp(logprob),
        raw_logprob=sum(d.logprob for d in details),
        saw_invalid_alternatives=any(
            alt.kind is AlternativeKind.INVALID for d in details for alt in d.alternatives
        ),
        token_details=tuple(details),
    )


def token_details_table(details: Iterable[TokenDetail]) -> list[dict[str, Any]]:
    """Flatten token details into one row per (token, alternative), for display.

    Columns: ``index, token, json_part, label_part, conditional_probability, alternative,
    alternative_logprob, alternative_probability, kind``.
    """
    rows = []
    for detail in details:
        for alternative in detail.alternatives:
            rows.append(
                {
                    "index": detail.index,
                    "token": detail.token,
                    "json_part": detail.json_part,
                    "label_part": detail.label_part,
                    "conditional_probability": detail.conditional_probability,
                    "alternative": alternative.token,
                    "alternative_logprob": alternative.logprob,
                    "alternative_probability": math.exp(alternative.logprob),
                    "kind": alternative.kind.value,
                }
            )
    return rows
