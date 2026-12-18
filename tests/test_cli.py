"""End-to-end tests: CLI + real OpenAI SDK over HTTP against a local fake server."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from llm_classification_proba.cli import app
from llm_classification_proba.logging_utils import JsonFormatter, configure_logging

from fake_server import run_fake_server

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "processed" / "emails_sample.csv"
runner = CliRunner()


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    monkeypatch.chdir(tmp_path)  # no stray .env file, reports written in tmp
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "fake-gemma")
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    monkeypatch.setenv("COLUMNS", "250")  # keep rich tables on one line
    yield tmp_path
    logging.getLogger().handlers.clear()


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch, env: Path) -> Iterator[str]:
    with run_fake_server() as url:
        monkeypatch.setenv("LLM_BASE_URL", url)
        yield url


def invoke(*args: str) -> str:
    result = runner.invoke(app, list(args), catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.stdout  # logs go to stderr


def test_probe_masked(server: str) -> None:
    output = invoke("probe")
    assert "grammar masking" in output
    assert "default (constrained) strategy is supported" in output
    # structured_outputs is honoured, legacy guided_choice and prompt_logprobs are dropped.
    lines = {line.split("│")[1].strip(): line for line in output.splitlines() if "│" in line}
    assert "yes" in lines["extra_body structured_outputs.choice"]
    assert "no" in lines["extra_body prompt_logprobs (full scoring)"]
    assert "no" in lines["extra_body guided_choice (legacy vLLM)"]


def test_probe_raw(monkeypatch: pytest.MonkeyPatch, env: Path) -> None:
    with run_fake_server(raw_logprobs=True) as url:
        monkeypatch.setenv("LLM_BASE_URL", url)
        output = invoke("probe", "--top-logprobs", "5")
    assert "RAW logprobs" in output


def test_probe_fails_when_server_is_down(monkeypatch: pytest.MonkeyPatch, env: Path) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("LLM_TIMEOUT_S", "2")
    result = runner.invoke(app, ["probe"])
    assert result.exit_code == 1
    assert "cannot run" in result.output


def test_predict_single_text(server: str) -> None:
    output = invoke(
        "predict",
        "--text",
        "Mon colis a dix jours de retard, je l'attends toujours.",
        "--label",
        "livraison",
        "--label",
        "livraison_retard",
        "--label",
        "remboursement",
        "--details",
    )
    payload = json.loads(output)
    assert payload["label"] == "livraison_retard"
    assert 0 < payload["probability"] <= 1
    assert payload["saw_invalid_alternatives"] is False
    assert payload["token_details"]


def test_predict_csv_with_raw_logprobs(monkeypatch: pytest.MonkeyPatch, env: Path) -> None:
    unlabelled = env / "inbox.csv"
    pd.read_csv(SAMPLE)[["id", "text"]].head(6).to_csv(unlabelled, index=False)
    with run_fake_server(raw_logprobs=True) as url:
        monkeypatch.setenv("LLM_BASE_URL", url)
        invoke(
            "predict",
            "--data",
            str(unlabelled),
            "--labels",
            str(ROOT / "data" / "processed" / "emails_labels.json"),
            "--out",
            "out/predictions.jsonl",
        )
    lines = (env / "out" / "predictions.jsonl").read_text().splitlines()
    assert len(lines) == 6
    assert all(json.loads(line)["saw_invalid_alternatives"] for line in lines)


def test_evaluate_then_calibrate(server: str, env: Path) -> None:
    output = invoke("evaluate", "--data", str(SAMPLE), "--target-accuracy", "0.9")
    assert "accuracy" in output
    reports = env / "reports"
    for name in (
        "metrics.json",
        "predictions.csv",
        "reliability_diagram.png",
        "coverage_accuracy.png",
        "confusion_matrix.png",
        "labels.json",
    ):
        assert (reports / name).exists(), name
    metrics = json.loads((reports / "metrics.json").read_text())
    assert metrics["n_total"] == len(pd.read_csv(SAMPLE))
    assert metrics["share_raw_logprobs"] == 0.0

    output = invoke(
        "calibrate",
        "--predictions",
        str(reports / "predictions.csv"),
        "--labels",
        str(reports / "labels.json"),
        "--calibrator",
        "platt",
    )
    assert "platt" in output
    assert (reports / "calibration" / "calibrator_platt.pkl").exists()


def test_usage_errors(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    result = runner.invoke(app, ["predict", "--text", "x", "--label", "a", "--label", "b"])
    assert result.exit_code == 1
    assert "Invalid configuration" in result.output

    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    result = runner.invoke(app, ["predict", "--text", "x"])
    assert result.exit_code == 1
    assert "--labels" in result.output
    result = runner.invoke(app, ["predict"])
    assert "exactly one" in result.output
    result = runner.invoke(app, ["evaluate", "--data", str(SAMPLE), "--strategy", "magic"])
    assert "Unknown strategy" in result.output


def test_json_logging(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")
    logging.getLogger("llm_classification_proba.test").info("hello", extra={"text_id": "e1"})
    record = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert record["message"] == "hello"
    assert record["text_id"] == "e1"
    assert record["level"] == "INFO"
    try:
        raise ValueError("boom")
    except ValueError:
        formatted = JsonFormatter().format(
            logging.LogRecord(
                "x", logging.ERROR, "", 0, "failed", None, __import__("sys").exc_info()
            )
        )
    assert "boom" in json.loads(formatted)["exception"]
    configure_logging("WARNING", "text")
    logging.getLogger().handlers.clear()
