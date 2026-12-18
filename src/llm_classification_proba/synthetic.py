"""Server-free synthetic objects: fake OpenAI responses and simulated predictions.

Used by the unit tests, the documentation and the notebooks, so that the method can be explored
and tested without an LLM server. Nothing here is used on the production path.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
from openai.types.chat import ChatCompletion, ChatCompletionTokenLogprob
from openai.types.chat.chat_completion import Choice, ChoiceLogprobs
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_token_logprob import TopLogprob as OpenAITopLogprob

from llm_classification_proba.logprobs import TokenLogprob, TopLogprob

Alternatives = Sequence[tuple[str, float]]


def make_token(
    token: str,
    logprob: float,
    alternatives: Alternatives = (),
    *,
    include_self: bool = True,
) -> TokenLogprob:
    """Build a :class:`TokenLogprob`.

    Args:
        token: Generated token text.
        logprob: Its logprob.
        alternatives: Other ``(token, logprob)`` entries of ``top_logprobs``.
        include_self: Whether the chosen token also appears in ``top_logprobs`` (it does on real
            servers at temperature 0 when logprobs are those of the sampling distribution).
    """
    entries = [(token, logprob)] if include_self else []
    entries += list(alternatives)
    entries.sort(key=lambda item: item[1], reverse=True)
    return TokenLogprob(
        token=token,
        logprob=logprob,
        bytes=token.encode("utf-8"),
        top_logprobs=tuple(TopLogprob(t, lp, t.encode("utf-8")) for t, lp in entries),
    )


def scaffold_tokens(pieces: Sequence[str]) -> list[TokenLogprob]:
    """Tokens of JSON scaffolding, generated with probability 1 and no alternative."""
    return [make_token(piece, 0.0) for piece in pieces]


def to_openai_logprobs(tokens: Sequence[TokenLogprob]) -> list[ChatCompletionTokenLogprob]:
    """Convert :class:`TokenLogprob` objects to the OpenAI SDK types."""
    return [
        ChatCompletionTokenLogprob(
            token=tok.token,
            logprob=tok.logprob,
            bytes=list(tok.bytes),
            top_logprobs=[
                OpenAITopLogprob(token=alt.token, logprob=alt.logprob, bytes=list(alt.bytes))
                for alt in tok.top_logprobs
            ],
        )
        for tok in tokens
    ]


def make_chat_completion(
    content: str,
    tokens: Sequence[TokenLogprob] | None,
    *,
    model: str = "fake-model",
    finish_reason: str = "stop",
) -> ChatCompletion:
    """Build a :class:`ChatCompletion` as an OpenAI-compatible server would return it."""
    logprobs = ChoiceLogprobs(content=to_openai_logprobs(tokens)) if tokens is not None else None
    return ChatCompletion(
        id="chatcmpl-fake",
        object="chat.completion",
        created=int(time.time()),
        model=model,
        choices=[
            Choice(
                index=0,
                finish_reason=finish_reason,
                message=ChatCompletionMessage(role="assistant", content=content),
                logprobs=logprobs,
            )
        ],
    )


def label_response(
    label_pieces: Sequence[tuple[str, float, Alternatives]],
    *,
    prefix: Sequence[str] = ('{"', "label", '":', ' "'),
    suffix: Sequence[str] = ('"}',),
    suffix_logprob: float = 0.0,
    suffix_alternatives: Alternatives = (),
) -> tuple[str, list[TokenLogprob]]:
    """Build ``(content, tokens)`` for ``{"label": "<pieces>"}``.

    Args:
        label_pieces: ``(token, logprob, alternatives)`` for each token of the label value.
        prefix: JSON scaffolding tokens before the label.
        suffix: Tokens after the label; the first one must start with the closing quote.
        suffix_logprob: Logprob of the first suffix token (the "stop here" decision).
        suffix_alternatives: Alternatives of the first suffix token.
    """
    tokens = scaffold_tokens(prefix)
    tokens += [make_token(tok, lp, alts) for tok, lp, alts in label_pieces]
    tokens.append(make_token(suffix[0], suffix_logprob, suffix_alternatives))
    tokens += scaffold_tokens(suffix[1:])
    content = "".join(tok.token for tok in tokens)
    return content, tokens


def simulate_predictions(
    labels: Sequence[str],
    n: int = 600,
    *,
    accuracy: float = 0.85,
    overconfidence: float = 2.5,
    seed: int = 0,
) -> pd.DataFrame:
    """Simulate classifier outputs with overconfident probabilities.

    The latent probability of being correct ``q`` is drawn uniformly-ish around ``accuracy``; the
    reported probability is ``sigmoid(overconfidence * logit(q))``, i.e. pushed towards 0/1,
    mimicking the typical over-confidence of LLM token probabilities.

    Returns:
        A frame with columns ``text_id, label_true, label_pred, probability``.
    """
    rng = np.random.default_rng(seed)
    alpha = 4.0
    beta = alpha * (1 - accuracy) / accuracy
    q = rng.beta(alpha, beta, size=n).clip(1e-4, 1 - 1e-4)
    correct = rng.random(n) < q
    logit = np.log(q / (1 - q))
    probability = 1.0 / (1.0 + np.exp(-overconfidence * logit))
    probability = np.maximum(probability, 1.0 / len(labels))
    truth = rng.choice(np.asarray(labels), size=n)
    predicted = []
    for true_label, ok in zip(truth, correct, strict=True):
        if ok:
            predicted.append(str(true_label))
        else:
            others = [label for label in labels if label != true_label]
            predicted.append(str(rng.choice(np.asarray(others))))
    return pd.DataFrame(
        {
            "text_id": [f"sim-{i}" for i in range(n)],
            "label_true": [str(t) for t in truth],
            "label_pred": predicted,
            "probability": probability,
            "logprob": np.log(probability),
        }
    )
