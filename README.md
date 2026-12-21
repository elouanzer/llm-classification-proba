# llm-classification-proba

Classify texts into **exactly one of N labels** with an LLM served behind an OpenAI-compatible
API (e.g. vLLM behind a corporate gateway, open-source model such as Gemma), and attach a
reliable probability to the prediction:

$$P(\text{predicted label} \mid \text{allowed labels})$$

This is neither a probability over the whole vocabulary nor a confidence *declared* by the model
in its answer. It is computed from the token logprobs of a schema-constrained answer, works
with **any** `(text, label)` dataset and **any** set of labels, and uses only standard OpenAI
parameters on its main path (no `extra_body`).

```text
"Bonjour, ma commande CMD-123 devait arriver lundi, toujours rien..."
        │  one request: response_format = {"label": Literal[...]}, logprobs, top_logprobs=20
        ▼
{"label": "livraison_retard"}  +  token logprobs
        │  chain rule + renormalization over valid continuations
        ▼
Prediction(label="livraison_retard", label_display="Retard de livraison", probability=0.87, ...)
```

---

## Contents

1. [The method](#the-method)
2. [Installation](#installation)
3. [Configuration](#configuration)
4. [Command line](#command-line)
5. [Python API](#python-api)
6. [Dataset, evaluation and calibration](#dataset-evaluation-and-calibration)
7. [Free local test with Ollama (Docker)](#free-local-test-with-ollama-docker)
8. [Plugging in another dataset](#plugging-in-another-dataset)
9. [Limitations](#limitations)
10. [Development](#development)
11. [License](#license)

---

## The method

### 1. Constrain the output

The response format is a Pydantic model with a single field, `label: Literal[<slugs>]`, built
dynamically from the label set. The server's structured-output engine can then only generate
`{"label": "<one of the slugs>"}`. Labels sent to the model are **ASCII slugs** (lowercase,
digits, `_`): accents and exotic characters tend to be split into byte-level tokens, which would
make the token-level computation fragile. A slug ↔ display-name mapping is kept for reports.

### 2. Chain rule over the label tokens

The label value is generated token by token, so

$$\log P(\text{label}) = \sum_{t \,\in\, \text{label tokens}} \log P(\text{token}_t \mid \text{prompt}, \text{token}_{<t})$$

The tokens of the JSON scaffolding (`{"`, `label`, `":`…) are forced by the schema and carry no
information: they are skipped.

### 3. Renormalize over the valid continuations

What we want is the probability **conditional on the answer being one of the allowed labels**.
At each label token, the probability is renormalized over the alternatives of `top_logprobs`
that can still lead to an allowed label:

$$\log P(\text{token}_t \mid \text{valid}) = \text{logprob}(\text{token}_t) - \log \sum_{a \,\in\, \text{valid}(t)} e^{\text{logprob}(a)}$$

An alternative `a` is *valid* if `generated prefix + a` is a prefix of some `label"`, or is a
complete `label"` followed only by what the schema allows after it (spaces, `}`).

This makes the result correct **whatever the server returns**:

| Server returns | `top_logprobs` contains | Effect of the renormalization |
|---|---|---|
| logprobs of the grammar-masked distribution | only valid tokens, summing to ~1 | ≈ identity |
| raw logprobs (before the mask) | valid *and* invalid tokens (`Fact`, `\n`, `bill`…) | discards the invalid mass |

You do not need to know the vLLM version or its `--logprobs-mode`: the diagnostic
`saw_invalid_alternatives` tells you which case you are in (invalid alternatives seen ⇒ raw
logprobs). Alternatives at or below −1000 (vLLM reports −∞ as −9999) are treated as masked.

### 4. The closing quote matters

The scored span is the label value **including its closing quote**. The quote carries the
decision *"the label stops here"*, which is the only thing that separates `livraison` from
`livraison_retard`:

```text
P(livraison)        = P(livraison | …) × P(" | livraison)      = 0.8 × 0.6 = 0.48
P(livraison_retard) = P(livraison | …) × P(_ret | livraison) × … = 0.8 × 0.4 = 0.32
```

Without the quote, `livraison` would get 0.8, more than the true 0.48, and the two probabilities
would no longer be consistent.

### 5. Edge cases handled

* **Tokens mixing JSON and label** (e.g. `":"fact`): only alternatives that keep the JSON part
  and extend it towards a label are valid; a shorter tokenization of the scaffolding (`":`)
  commits to no label and is ignored (*neutral*).
* **Chosen token absent from `top_logprobs`**: the denominator is `max(Z, p(token))` where `Z`
  is the mass of the valid alternatives. This never double-counts the chosen token if it is in
  the list but could not be matched; `absent_policy="sum"` (`Z + p(token)`) is available.
* **No length normalization**: dividing by the number of tokens would break the probabilistic
  interpretation (probabilities of different labels would no longer be comparable).

Each step is a short pure function in [`logprobs.py`](src/llm_classification_proba/logprobs.py),
tested against hand-built server responses — including a property test that derives token
logprobs from a known label distribution (masked *and* raw) and checks that the computed
probabilities recover it exactly.

### Optional: full distribution over all labels

`FullScoringStrategy` (disabled by default) scores the log-likelihood of **every** complete
answer `{"label": "<slug>"}` followed by the end-of-turn token, using vLLM's `prompt_logprobs`
extension on the `completions` endpoint, then applies a softmax over labels. It returns the
whole distribution, at the cost of `len(labels)` requests per text, the Hugging Face tokenizer of
the model (`uv sync --extra full-scoring`) and a server/gateway that forwards `extra_body`. It
fails with an explicit error otherwise. Use `llm-proba probe` to check support.

---

## Installation

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/elouanzer/llm-classification-proba.git
cd llm-classification-proba
uv sync                          # runtime + dev dependencies
uv sync --extra full-scoring     # optional: transformers, for FullScoringStrategy
```

## Configuration

All settings are environment variables, read from the environment or a `.env` file
(see [`.env.example`](.env.example)). No secret lives in the code.

```bash
cp .env.example .env   # then edit
```

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL` | — | OpenAI-compatible base URL (`https://…/v1`) |
| `LLM_API_KEY` | — | API key |
| `LLM_MODEL` | — | Model name exposed by the server |
| `LLM_TOP_LOGPROBS` | `20` | Alternatives per token (1–20) |
| `LLM_MAX_CONCURRENCY` | `8` | Maximum in-flight requests |
| `LLM_MAX_RETRIES` | `5` | Retries on 429 / timeouts / 5xx (exponential backoff, honours `Retry-After`) |
| `LLM_TIMEOUT_S` | `60` | Per-request timeout |
| `LLM_MAX_TOKENS` | `64` | Generation budget of the JSON answer |
| `LLM_CACHE_ENABLED` / `LLM_CACHE_DIR` | `true` / `.cache/llm` | Disk cache of raw responses |
| `LLM_TOKENIZER` | `LLM_MODEL` | HF tokenizer (full-scoring strategy only) |

Raw responses (not probabilities) are cached, keyed by a hash of model + messages + output
schema (i.e. the labels) + sampling parameters: re-running an evaluation is free, and changing
the probability computation does not require new API calls.

## Command line

```bash
uv run llm-proba --help
```

**`probe`** — what does the server (and the gateway in front of it) really support?

```bash
uv run llm-proba probe
```

It checks: chat completions; `logprobs` + `top_logprobs` (and that tokens concatenate to the
content); `response_format` with a JSON schema; both together (and whether logprobs are raw or
grammar-masked); `extra_body` features (`structured_outputs.choice`, legacy `guided_choice`,
`prompt_logprobs`). It exits with code 1 if the default strategy cannot run.

**`predict`** — a single text, or a CSV (labelled or not):

```bash
uv run llm-proba predict --text "Mon colis n'est jamais arrivé" \
    --labels data/processed/emails_labels.json --details
uv run llm-proba predict --data inbox.csv --labels data/processed/emails_labels.json \
    --out reports/inbox_predictions.jsonl     # .jsonl keeps the per-token details
```

**`evaluate`** — classify a labelled CSV, then metrics + calibration + selective prediction:

```bash
uv run python scripts/generate_dataset.py          # creates data/processed/emails.csv
uv run llm-proba evaluate --data data/processed/emails.csv \
    --calibrator isotonic --target-accuracy 0.95
```

Writes to `reports/`: `metrics.json`, `predictions.csv`, `reliability_diagram.png`,
`coverage_accuracy.png`, `confusion_matrix.png`, `calibrator_<name>.pkl`, `labels.json`.

**`calibrate`** — re-fit calibration and threshold from saved predictions, without calling the LLM:

```bash
uv run llm-proba calibrate --predictions reports/predictions.csv \
    --labels reports/labels.json --calibrator platt --target-accuracy 0.9
```

Global options: `--log-level INFO` and `--log-format json` (structured logs, one JSON object per
line, on stderr).

## Python API

```python
from llm_classification_proba import LLMClassifier, LabelSet, Settings

labels = LabelSet.from_names(
    ["Erreur de facturation", "Relance / impayé", "Livraison", "Retard de livraison"],
    descriptions={"livraison": "Delivery questions, no complaint about a delay"},
    task_description="Classify the customer e-mail by its main request.",
)
classifier = LLMClassifier.from_settings(Settings(), labels)

prediction = classifier.predict("Bonjour, j'ai été débité deux fois.")
print(prediction.label)  # 'erreur_de_facturation'
print(prediction.label_display)  # 'Erreur de facturation'
print(prediction.probability)  # P(label | allowed labels)
print(prediction.saw_invalid_alternatives)  # True => the server returns raw logprobs
print(prediction.token_details)  # per-token alternatives and renormalization

# Bounded concurrency, order preserved; failures come back as FailedPrediction.
results = classifier.predict_many(texts, ids)
```

`predict` / `predict_many` work from scripts and notebooks; `apredict` / `apredict_many` are
the `async` versions. The core computation is usable on its own, without any network:

```python
from llm_classification_proba.logprobs import compute_label_logprob, tokens_from_openai

result = compute_label_logprob(
    completion.choices[0].message.content,
    tokens_from_openai(completion.choices[0].logprobs.content),
    labels=["livraison", "livraison_retard", "remboursement"],
)
```

## Dataset, evaluation and calibration

`scripts/generate_dataset.py` (seed 42) generates ~400 synthetic French customer e-mails over 8
categories, with deliberate traps: a common prefix (`facturation_erreur` /
`facturation_relance`), a label that is a prefix of another (`livraison` / `livraison_retard`)
and ~18 % ambiguous e-mails mixing two intents (labelled by the main one). Only a stratified
sample (`emails_sample.csv`) and the label definitions (`emails_labels.json`) are versioned.

Evaluation protocol (no leakage):

1. **classification**: accuracy, macro-F1, confusion matrix on all successful predictions
   (failures are counted and reported separately);
2. **probability quality**: reliability diagram, ECE, MCE and Brier score of the confidence
   against the indicator *"the prediction is correct"*;
3. **calibration**: isotonic regression (or Platt scaling) fitted on a stratified *calibration*
   split, evaluated on a separate *test* split;
4. **selective prediction**: coverage / accuracy curve; the lowest threshold reaching the target
   accuracy is chosen on the calibration split and reported on the test split. Predictions below
   it go to manual review.

Notebooks (they import the package and run top to bottom, offline by default):

* `01_dataset_exploration.ipynb` — classes, lengths, examples, the prompt and the JSON schema;
* `02_logprobs_inspection.ipynb` — tokens, alternatives, masked vs raw, the closing quote,
  mixed JSON/label tokens (synthetic responses, or your server with `USE_SERVER = True`);
* `03_calibration_and_selective_prediction.ipynb` — uses `reports/predictions.csv` if present,
  otherwise clearly-labelled simulated predictions;
* `04_ollama_logprobs_check.ipynb` — **live** run against a local Ollama server (see below):
  raw tokens, label probability, raw / masked / one-hot diagnosis, confidence on the sample.

## Free local test with Ollama (Docker)

`compose.yaml` starts [Ollama](https://ollama.com) with its OpenAI-compatible API and pulls a
small model, so the whole method can be tried on a real model without any paid API or GPU:

```bash
docker compose up -d                  # http://localhost:11435/v1, pulls gemma3:1b (~800 MB)
docker compose logs -f ollama-pull    # wait for "success"
uv run jupyter lab notebooks/04_ollama_logprobs_check.ipynb
```

The CLI works against it too:

```bash
export LLM_BASE_URL=http://localhost:11435/v1 LLM_API_KEY=ollama LLM_MODEL=gemma3:1b
uv run llm-proba probe
uv run llm-proba predict --labels data/processed/emails_labels.json --text "Mon colis n'est pas arrivé."
```

* `OLLAMA_PORT` (default 11435, to avoid a native Ollama on 11434), `OLLAMA_MODEL` (default
  `gemma3:1b`) and `OLLAMA_IMAGE_TAG` (default `latest`) override the defaults.
* On macOS, containers have no access to the Apple GPU: the model runs on CPU (about 1–2 s per
  e-mail for a 1B model). A native Ollama install is faster; point `OLLAMA_BASE_URL` at it.
* Observed behaviour (Ollama 0.40, `gemma3:1b`): structured outputs and `logprobs` work
  together, and the logprobs are **raw** (computed before the grammar mask). For example, the
  scaffolding token `{"` can have a probability far below 1, and in
  `{"label": "remboursement"}` the token `bour` has a raw probability of 0.41 because the
  unconstrained model preferred ` remboursement` (with a leading space, invalid here): the raw
  product gives 0.40, the renormalized probability 0.99. `extra_body` options and
  `prompt_logprobs` are not supported, so `FullScoringStrategy` is unavailable.
* A 1B model is a weak, overconfident classifier (about 50 % accuracy on the sample): the
  setup is meant to exercise the method, not to measure what a production model achieves.

## Plugging in another dataset

Any CSV with a text column and a label column works:

```bash
uv run llm-proba evaluate --data my_tickets.csv --text-column body --label-column category
```

* Labels are taken from, in order: `--labels file.json`, a `<csv stem>_labels.json` next to the
  CSV, or the distinct values of the label column (slugified; the original values become
  display names). Dataset values may be slugs or display names.
* A labels file lets you add descriptions (shown to the model) and a task description:

  ```json
  {
    "task_description": "Classify the support ticket by its main request.",
    "labels": [
      {"slug": "billing", "display_name": "Billing", "description": "Invoices, payments."},
      {"slug": "bug_report", "display_name": "Bug report", "description": "Something is broken."}
    ]
  }
  ```

* At load time the label set is validated: unique slugs and display names, slug format (errors),
  and labels that are a prefix of another (warning only: supported thanks to the closing quote).
* Without an `id` column, row numbers are used. `predict` also accepts unlabelled CSVs.

## Limitations

* **Probability of the predicted class only** with the default strategy. The probability of the
  other labels is not available (the beam is not explored); use `FullScoringStrategy` when the
  server supports `prompt_logprobs` and the whole distribution is needed.
* **`top_logprobs` is capped at 20.** Valid alternatives outside the top 20 are missing from the
  denominator, so the probability is an upper bound of the exact one (tight in practice: the
  top 20 almost always contain all the mass of the valid continuations). With many labels
  sharing their first token, the bound can loosen.
* **Different tokenizations** of the same label (e.g. `livr`+`aison` vs `liv`+`raison`) are
  sibling alternatives at a given position; the probability conditions on the tokenization path
  chosen by the model, as is standard for token-level scoring.
* **Over-confidence.** Even exactly computed, `P(label | allowed labels)` is the model's belief,
  not a calibrated probability of being correct. LLMs are typically over-confident: calibrate on
  held-out labelled data before using the probability for decisions (the `evaluate` command
  does it).
* **Diagnostic caveat.** `saw_invalid_alternatives` can also be triggered by a whitespace variant
  of the JSON scaffolding inside a token that mixes JSON and label (e.g. `": "` vs `":"`), if
  the grammar allows whitespace.
* **API assumption.** The byte strings of the returned tokens must concatenate to the message
  content (up to the end of the label). A server that detokenizes single tokens differently
  (e.g. stripping leading spaces) makes the computation fail with `TokenAlignmentError` rather
  than return a silently wrong value; `probe` checks it.
* One API call per text, `temperature=0`; labels must be plain slugs (no JSON escapes).

## Development

```bash
uv run pytest                 # unit + end-to-end tests (fake OpenAI-compatible server, no GPU)
docker compose up -d          # optional: local Ollama for notebook 04 (see above)
uv run ruff check . && uv run ruff format --check .
uv run mypy                   # strict, on src/
uv run pre-commit install     # ruff, mypy, nbstripout, hygiene hooks
```

The tests never need a real server: they build OpenAI responses by hand
(`llm_classification_proba.synthetic`) and run the CLI over HTTP against a small fake vLLM-like
server (`tests/fake_server.py`), which exercises the real SDK `parse()` path.

```text
src/llm_classification_proba/
├── config.py       settings (pydantic-settings, LLM_* variables)
├── labels.py       LabelSet: slugs, display names, validation
├── schema.py       dynamic Pydantic output model {"label": Literal[...]}
├── prompts.py      chat messages
├── logprobs.py     core: label span, alignment, renormalization (pure)
├── strategies.py   ProbabilityStrategy, ConstrainedLogprobStrategy, FullScoringStrategy
├── client.py       async OpenAI wrapper: retries, timeout, semaphore, cache
├── classifier.py   LLMClassifier, Prediction, FailedPrediction
├── data.py         CSV loading, stratified splits
├── evaluation.py   metrics, selective prediction
├── calibration.py  ECE, Brier, reliability, isotonic / Platt
├── report.py       evaluation protocol + report files
├── plots.py        figures
├── probe.py        server capability checks
├── cache.py        disk cache of raw responses
├── synthetic.py    fake responses / simulated predictions (tests, notebooks)
├── logging_utils.py structured logging
├── exceptions.py   error hierarchy
└── cli.py          Typer CLI (llm-proba)
```

Added compared to the initial layout: `exceptions.py` (explicit error types), `probe.py`,
`report.py` and `plots.py` (keep the CLI and notebooks thin), `synthetic.py` (server-free
responses shared by tests and notebooks), `logging_utils.py`, and tests for data loading and
the CLI.

## License

Released under the [MIT License](LICENSE).
