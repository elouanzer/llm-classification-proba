"""Tests of the core probability computation, with hand-built server responses."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

import pytest

from llm_classification_proba.exceptions import (
    LabelParseError,
    MissingLogprobsError,
    TokenAlignmentError,
)
from llm_classification_proba.logprobs import (
    AlternativeKind,
    TokenLogprob,
    TopLogprob,
    classify_alternative,
    compute_label_logprob,
    is_consistent_prefix,
    locate_label_span,
    logsumexp,
    token_details_table,
    tokens_from_openai,
)
from llm_classification_proba.synthetic import (
    label_response,
    make_chat_completion,
    make_token,
    scaffold_tokens,
    to_openai_logprobs,
)

LABELS = [
    "facturation_erreur",
    "facturation_relance",
    "livraison",
    "livraison_retard",
    "remboursement",
]
ln = math.log


# ============================================================================ helpers
def test_logsumexp() -> None:
    assert logsumexp([]) == -math.inf
    assert logsumexp([-math.inf]) == -math.inf
    assert logsumexp([ln(0.2), ln(0.3)]) == pytest.approx(ln(0.5))
    assert logsumexp([-1000.0, -1000.0]) == pytest.approx(-1000.0 + ln(2))


@pytest.mark.parametrize(
    ("content", "label", "span_text"),
    [
        ('{"label": "livraison"}', "livraison", 'livraison"'),
        ('{"label":"livraison_retard"}', "livraison_retard", 'livraison_retard"'),
        ('{ "label" :  "remboursement" }\n', "remboursement", 'remboursement"'),
    ],
)
def test_locate_label_span_includes_closing_quote(content: str, label: str, span_text: str) -> None:
    span = locate_label_span(content)
    assert span.label == label
    assert content.encode()[span.start : span.end].decode() == span_text


@pytest.mark.parametrize(
    "content", ["not json", '{"other": "x"}', '{"label": 3}', '["label"]', '{"label": "a\\u0062"}']
)
def test_locate_label_span_errors(content: str) -> None:
    with pytest.raises(LabelParseError):
        locate_label_span(content)


def test_is_consistent_prefix() -> None:
    candidates = [b'livraison"', b'livraison_retard"']
    assert is_consistent_prefix(b"liv", candidates)
    assert is_consistent_prefix(b"livraison", candidates)
    assert is_consistent_prefix(b'livraison"', candidates)
    assert is_consistent_prefix(b'livraison"}', candidates)
    assert is_consistent_prefix(b'livraison" }\n', candidates)
    assert is_consistent_prefix(b"livraison_r", candidates)
    assert not is_consistent_prefix(b"livraisons", candidates)
    assert not is_consistent_prefix(b'livraison",', candidates)
    assert not is_consistent_prefix(b'livraison"}}', candidates)


def test_classify_alternative_with_json_part() -> None:
    candidates = [b'facturation_erreur"', b'livraison"']

    def kind(alt: bytes) -> AlternativeKind:
        return classify_alternative(alt, json_part=b'":"', label_prefix=b"", candidates=candidates)

    assert kind(b'":"fact') is AlternativeKind.VALID
    assert kind(b'":"livr') is AlternativeKind.VALID
    assert kind(b'":"') is AlternativeKind.NEUTRAL  # label starts in the next token
    assert kind(b'":') is AlternativeKind.NEUTRAL  # shorter tokenization of the scaffolding
    assert kind(b'": "') is AlternativeKind.INVALID
    assert kind(b'":"bill') is AlternativeKind.INVALID
    assert (
        classify_alternative(b"", json_part=b"", label_prefix=b"fact", candidates=candidates)
        is AlternativeKind.INVALID
    )


# ============================================================================ scenarios
def test_common_prefix_labels_masked_logprobs() -> None:
    content, tokens = label_response(
        [
            ("fact", ln(0.90), [("livr", ln(0.06)), ("rem", ln(0.04))]),
            ("uration", 0.0, []),
            ("_err", ln(0.70), [("_rel", ln(0.30))]),
            ("eur", 0.0, []),
        ]
    )
    assert content == '{"label": "facturation_erreur"}'
    result = compute_label_logprob(content, tokens, LABELS)
    assert result.label == "facturation_erreur"
    assert result.probability == pytest.approx(0.90 * 0.70)
    assert result.logprob == pytest.approx(ln(0.63))
    assert not result.saw_invalid_alternatives
    # Masked logprobs already sum to 1 over valid continuations: renormalization ~ identity.
    assert result.logprob == pytest.approx(result.raw_logprob)
    # Scaffolding tokens are skipped, the closing quote token is scored.
    assert [d.token for d in result.token_details] == ["fact", "uration", "_err", "eur", '"}']
    assert result.token_details[-1].label_part == '"'
    assert result.token_details[-1].trailing_part == "}"


def test_raw_logprobs_with_invalid_alternatives_are_renormalized() -> None:
    content, tokens = label_response(
        [
            ("fact", ln(0.50), [("Fact", ln(0.20)), ("livr", ln(0.10)), ("bill", ln(0.10))]),
            ("uration", ln(0.95), [("ure", ln(0.05))]),
            ("_err", ln(0.60), [("_rel", ln(0.15)), ("_e", ln(0.05)), ("-err", ln(0.10))]),
            ("eur", ln(0.99), [("eurs", ln(0.01))]),
        ],
        suffix_logprob=ln(0.9),
        suffix_alternatives=[('",', ln(0.1))],
    )
    result = compute_label_logprob(content, tokens, LABELS)
    expected = (0.50 / 0.60) * 1.0 * (0.60 / 0.80) * 1.0 * 1.0
    assert result.probability == pytest.approx(expected)
    assert result.saw_invalid_alternatives
    assert result.raw_logprob == pytest.approx(ln(0.5 * 0.95 * 0.6 * 0.99 * 0.9))
    kinds = {a.token: a.kind for a in result.token_details[0].alternatives}
    assert kinds == {
        "fact": AlternativeKind.CHOSEN,
        "Fact": AlternativeKind.INVALID,
        "livr": AlternativeKind.VALID,
        "bill": AlternativeKind.INVALID,
    }


def test_label_that_is_prefix_of_another_counts_the_closing_quote() -> None:
    # P(livraison) = P(livr...) * P(stop | livraison) ; P(livraison_retard) gets the rest.
    short_content, short_tokens = label_response(
        [("livraison", ln(0.8), [("fact", ln(0.2))])],
        suffix_logprob=ln(0.6),
        suffix_alternatives=[("_ret", ln(0.4))],
    )
    long_content, long_tokens = label_response(
        [
            ("livraison", ln(0.8), [("fact", ln(0.2))]),
            ("_ret", ln(0.4), [('"}', ln(0.6))]),
            ("ard", 0.0, []),
        ]
    )
    short = compute_label_logprob(short_content, short_tokens, LABELS)
    long = compute_label_logprob(long_content, long_tokens, LABELS)
    assert short.label == "livraison"
    assert short.probability == pytest.approx(0.8 * 0.6)
    assert long.probability == pytest.approx(0.8 * 0.4)
    assert short.probability + long.probability == pytest.approx(0.8)
    stop = short.token_details[-1]
    assert (stop.token, stop.label_part) == ('"}', '"')
    assert stop.conditional_probability == pytest.approx(0.6)


def test_closing_quote_as_separate_token() -> None:
    content, tokens = label_response(
        [("livraison", 0.0, [])],
        suffix=('"', "}"),
        suffix_logprob=ln(0.7),
        suffix_alternatives=[("_", ln(0.2)), ('"}', ln(0.1))],
    )
    result = compute_label_logprob(content, tokens, LABELS)
    # Both `"` and `"}` close the label: P(stop) = 0.7 / (0.7 + 0.2 + 0.1) but only `"` was
    # generated, so its conditional share is 0.7 (other tokenizations of "stop" are siblings).
    assert result.probability == pytest.approx(0.7)
    assert [d.token for d in result.token_details] == ["livraison", '"']


def test_token_overlapping_json_and_label() -> None:
    tokens = scaffold_tokens(['{"', "label"])
    tokens.append(
        make_token(
            '":"fact',
            ln(0.70),
            [('":"livr', ln(0.20)), ('":', ln(0.05)), ('": "', ln(0.05))],
        )
    )
    tokens.append(make_token("uration", 0.0))
    tokens.append(make_token("_rel", ln(0.25), [("_err", ln(0.75))]))
    tokens.append(make_token("ance", 0.0))
    tokens.append(make_token('"}', 0.0))
    content = "".join(t.token for t in tokens)
    assert content == '{"label":"facturation_relance"}'

    result = compute_label_logprob(content, tokens, LABELS)
    first = result.token_details[0]
    assert (first.json_part, first.label_part) == ('":"', "fact")
    kinds = {a.token: a.kind for a in first.alternatives}
    assert kinds['":"livr'] is AlternativeKind.VALID
    assert kinds['":'] is AlternativeKind.NEUTRAL
    assert kinds['": "'] is AlternativeKind.INVALID
    assert first.conditional_probability == pytest.approx(0.70 / 0.90)
    assert result.probability == pytest.approx(0.70 / 0.90 * 0.25)


def test_chosen_token_absent_from_top_logprobs() -> None:
    def response() -> tuple[str, list[TokenLogprob]]:
        tokens = scaffold_tokens(['{"', "label", '":', ' "'])
        tokens.append(
            make_token("rem", ln(0.3), [("fact", ln(0.5)), ("livr", ln(0.1))], include_self=False)
        )
        tokens += scaffold_tokens(["boursement", '"}'])
        return "".join(t.token for t in tokens), tokens

    content, tokens = response()
    with_max = compute_label_logprob(content, tokens, LABELS)
    assert not with_max.token_details[0].chosen_in_top
    assert with_max.probability == pytest.approx(0.3 / 0.6)  # max(Z=0.6, p=0.3)
    with_sum = compute_label_logprob(content, tokens, LABELS, absent_policy="sum")
    assert with_sum.probability == pytest.approx(0.3 / 0.9)


def test_chosen_token_absent_and_no_valid_alternative_gives_one() -> None:
    tokens = scaffold_tokens(['{"', "label", '":', ' "'])
    tokens.append(make_token("rem", ln(0.3), [("Rem", ln(0.6))], include_self=False))
    tokens += scaffold_tokens(["boursement", '"}'])
    content = "".join(t.token for t in tokens)
    result = compute_label_logprob(content, tokens, LABELS)
    assert result.probability == pytest.approx(1.0)
    assert result.saw_invalid_alternatives


def test_single_possible_continuation_gives_probability_one() -> None:
    content, tokens = label_response(
        [("rem", ln(0.4), [("Re", ln(0.3)), ("\n", ln(0.2))]), ("boursement", ln(0.9), [])],
        suffix_logprob=ln(0.8),
        suffix_alternatives=[("s", ln(0.2))],
    )
    result = compute_label_logprob(content, tokens, LABELS)
    assert result.probability == 1.0
    assert result.logprob == 0.0


def test_masked_alternatives_are_not_reported_as_invalid() -> None:
    content, tokens = label_response(
        [
            ("fact", ln(0.6), [("livr", ln(0.4)), ("Fact", -9999.0), ("bill", -math.inf)]),
            ("uration_erreur", 0.0, []),
        ]
    )
    result = compute_label_logprob(content, tokens, LABELS)
    assert result.probability == pytest.approx(0.6)
    assert not result.saw_invalid_alternatives
    kinds = [a.kind for a in result.token_details[0].alternatives]
    assert kinds.count(AlternativeKind.MASKED) == 2


def test_duplicate_token_strings_in_top_are_both_counted() -> None:
    # Two token ids can decode to the same text: both are genuine valid alternatives.
    content, tokens = label_response(
        [("fact", ln(0.5), [("fact", ln(0.25)), ("livr", ln(0.25))]), ("uration_erreur", 0.0, [])]
    )
    result = compute_label_logprob(content, tokens, LABELS)
    assert result.probability == pytest.approx(0.5)


# ============================================================================ invariants
TOKENIZATION: Mapping[str, Sequence[str]] = {
    "facturation_erreur": ["fact", "uration", "_err", "eur"],
    "facturation_relance": ["fact", "uration", "_rel", "ance"],
    "livraison": ["livr", "aison"],
    "livraison_retard": ["livr", "aison", "_ret", "ard"],
    "remboursement": ["rem", "bourse", "ment"],
}
END = '"}'


def _responses_from_distribution(
    distribution: Mapping[str, float],
    *,
    raw_noise: float = 0.0,
    rng: random.Random | None = None,
) -> dict[str, tuple[str, list[TokenLogprob]]]:
    """Responses a model with this label distribution would produce for each label.

    The next-token distribution at each node of the token trie is derived from the label
    distribution. With ``raw_noise > 0`` the valid mass is shrunk by a random factor and invalid
    alternatives are added, mimicking raw (unmasked) logprobs.
    """
    rng = rng or random.Random(0)
    paths = {label: [*pieces, END] for label, pieces in TOKENIZATION.items()}

    def children(prefix: tuple[str, ...]) -> dict[str, float]:
        mass: dict[str, float] = {}
        for label, path in paths.items():
            if tuple(path[: len(prefix)]) == prefix and len(path) > len(prefix):
                mass[path[len(prefix)]] = mass.get(path[len(prefix)], 0.0) + distribution[label]
        total = sum(mass.values())
        return {tok: m / total for tok, m in mass.items()}

    responses = {}
    for label, path in paths.items():
        tokens = scaffold_tokens(['{"', "label", '":', ' "'])
        for depth, tok in enumerate(path):
            probs = children(tuple(path[:depth]))
            scale = 1.0 - raw_noise * rng.random()
            top = [(t, ln(p * scale)) for t, p in probs.items() if p > 0]
            if raw_noise:
                top += [(f"~invalid{i}", ln((1 - scale) / 3)) for i in range(3)]
            top.sort(key=lambda item: item[1], reverse=True)
            chosen_lp = dict(top)[tok]
            tokens.append(
                TokenLogprob(
                    tok,
                    chosen_lp,
                    tok.encode(),
                    tuple(TopLogprob(t, lp, t.encode()) for t, lp in top),
                )
            )
        responses[label] = ("".join(t.token for t in tokens), tokens)
    return responses


@pytest.mark.parametrize("raw_noise", [0.0, 0.5])
@pytest.mark.parametrize("seed", range(5))
def test_recovers_the_label_distribution(raw_noise: float, seed: int) -> None:
    rng = random.Random(seed)
    weights = [rng.random() + 1e-3 for _ in TOKENIZATION]
    distribution = {label: w / sum(weights) for label, w in zip(TOKENIZATION, weights, strict=True)}
    responses = _responses_from_distribution(distribution, raw_noise=raw_noise, rng=rng)
    computed = {}
    for label, (content, tokens) in responses.items():
        result = compute_label_logprob(content, tokens, LABELS)
        assert result.label == label
        assert result.saw_invalid_alternatives is (raw_noise > 0)
        computed[label] = result.probability
    for label, probability in distribution.items():
        assert computed[label] == pytest.approx(probability, rel=1e-9)
    assert sum(computed.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(30))
def test_probability_always_in_half_open_unit_interval(seed: int) -> None:
    rng = random.Random(seed)
    label = rng.choice(LABELS)
    pieces = []
    cursor = 0
    while cursor < len(label):
        size = rng.randint(1, 5)
        piece = label[cursor : cursor + size]
        cursor += size
        alts = [(rng.choice(["a", "_", "x", "liv", "fact", "re"]), ln(rng.random() + 1e-9))]
        pieces.append((piece, ln(rng.random() + 1e-9), alts))
    content, tokens = label_response(
        pieces, suffix_logprob=ln(rng.random() + 1e-9), suffix_alternatives=[("_", -0.5)]
    )
    result = compute_label_logprob(content, tokens, LABELS)
    assert 0.0 < result.probability <= 1.0
    assert result.logprob <= 0.0


# ============================================================================ API assumptions
def test_assumption_tokens_concatenate_to_content() -> None:
    """Documents the alignment assumption: a server that strips spaces fails loudly."""
    content, tokens = label_response([("livraison", 0.0, [])])
    stripped = [*tokens[:3], make_token('"', 0.0), *tokens[4:]]  # ' "' detokenized as '"'
    with pytest.raises(TokenAlignmentError, match="differ"):
        compute_label_logprob(content, stripped, LABELS)


def test_trailing_tokens_beyond_content_are_tolerated() -> None:
    content, tokens = label_response([("livraison", ln(0.9), [("fact", ln(0.1))])])
    tokens.append(make_token("<end_of_turn>", 0.0))
    assert compute_label_logprob(content, tokens, LABELS).probability == pytest.approx(0.9)


def test_tokens_that_stop_before_the_label_end() -> None:
    content, tokens = label_response([("livraison", 0.0, [])])
    with pytest.raises(TokenAlignmentError, match="cover"):
        compute_label_logprob(content, tokens[:-1], LABELS)


def test_bytes_field_takes_precedence_over_token_text() -> None:
    """vLLM may render byte-level tokens as e.g. 'bytes:\\xe2'; offsets come from `bytes`."""
    content, tokens = label_response([("livraison", 0.0, [])])
    sdk = to_openai_logprobs(tokens)
    sdk[0] = sdk[0].model_copy(update={"token": "bytes:\\x7b\\x22"})
    converted = tokens_from_openai(sdk)
    assert converted[0].bytes == b'{"'
    assert compute_label_logprob(content, converted, LABELS).probability == 1.0


def test_tokens_from_openai_accepts_sdk_objects_and_dicts() -> None:
    content, tokens = label_response(
        [("fact", ln(0.9), [("livr", ln(0.1))]), ("uration_erreur", 0.0, [])]
    )
    completion = make_chat_completion(content, tokens)
    assert completion.choices[0].logprobs is not None
    from_sdk = tokens_from_openai(completion.choices[0].logprobs.content)
    from_dict = tokens_from_openai(
        [item.model_dump() for item in completion.choices[0].logprobs.content or []]
    )
    no_bytes = tokens_from_openai(
        [
            {**item.model_dump(), "bytes": None}
            for item in completion.choices[0].logprobs.content or []
        ]
    )
    assert from_sdk == from_dict == no_bytes == tokens


def test_missing_logprobs_errors() -> None:
    with pytest.raises(MissingLogprobsError):
        tokens_from_openai(None)
    with pytest.raises(MissingLogprobsError):
        tokens_from_openai([])
    content, tokens = label_response([("livraison", 0.0, [])])
    with pytest.raises(MissingLogprobsError):
        compute_label_logprob(content, [], LABELS)
    no_top = [TokenLogprob(t.token, t.logprob, t.bytes, ()) for t in tokens]
    with pytest.raises(MissingLogprobsError, match="top_logprobs"):
        compute_label_logprob(content, no_top, LABELS)


def test_label_outside_the_allowed_set() -> None:
    content, tokens = label_response([("livraison", 0.0, [])])
    with pytest.raises(LabelParseError, match="not one of"):
        compute_label_logprob(content, tokens, ["facturation_erreur", "remboursement"])


def test_token_details_table() -> None:
    content, tokens = label_response(
        [("livraison", ln(0.8), [("fact", ln(0.2)), ("Liv", ln(0.1))])]
    )
    rows = compute_label_logprob(content, tokens, LABELS).token_details
    table = token_details_table(rows)
    assert [r["kind"] for r in table if r["token"] == "livraison"] == ["chosen", "valid", "invalid"]
    assert table[0]["alternative_probability"] == pytest.approx(0.8)
