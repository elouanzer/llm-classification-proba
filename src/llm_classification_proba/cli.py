"""Command-line interface: ``llm-proba probe | predict | evaluate | calibrate``."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from pydantic import ValidationError
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeElapsedColumn
from rich.table import Table

from llm_classification_proba.cache import ResponseCache
from llm_classification_proba.classifier import (
    FailedPrediction,
    LLMClassifier,
    Prediction,
    StrategyName,
)
from llm_classification_proba.client import LLMClient, run_sync
from llm_classification_proba.config import Settings
from llm_classification_proba.data import Dataset, load_dataset
from llm_classification_proba.evaluation import predictions_frame
from llm_classification_proba.exceptions import LLMClassificationError
from llm_classification_proba.labels import LabelSet
from llm_classification_proba.logging_utils import LogFormat, configure_logging
from llm_classification_proba.probe import probe_server
from llm_classification_proba.report import EvaluationArtifacts, evaluate_predictions, write_report

app = typer.Typer(
    help="Single-label LLM classification with P(predicted class | allowed classes).",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
console = Console()
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------- shared options
DataOpt = Annotated[Path, typer.Option("--data", help="CSV with a text and a label column.")]
LabelsOpt = Annotated[
    Path | None,
    typer.Option(help="JSON label definitions (default: <csv stem>_labels.json if present)."),
]
TextColOpt = Annotated[str, typer.Option(help="Name of the text column.")]
LabelColOpt = Annotated[str, typer.Option(help="Name of the gold label column.")]
IdColOpt = Annotated[str, typer.Option(help="Name of the id column (row number if absent).")]
LimitOpt = Annotated[int | None, typer.Option(help="Only use the first N rows.")]
StrategyOpt = Annotated[
    str, typer.Option(help="Probability strategy: 'constrained' (default) or 'full'.")
]
CalibratorOpt = Annotated[str, typer.Option(help="'isotonic', 'platt' or 'identity'.")]
CalibFractionOpt = Annotated[
    float, typer.Option(min=0.1, max=0.9, help="Share of predictions used to fit calibration.")
]
TargetOpt = Annotated[
    float, typer.Option(min=0.0, max=1.0, help="Target accuracy of automated predictions.")
]
ReportsOpt = Annotated[Path, typer.Option(help="Output directory of the reports.")]
SeedOpt = Annotated[int, typer.Option(help="Seed of the calibration/test split.")]
NoCacheOpt = Annotated[bool, typer.Option("--no-cache", help="Disable the response cache.")]


@app.callback()
def main(
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "WARNING",
    log_format: Annotated[str, typer.Option(help="'text' or 'json' (one object per line).")] = (
        "text"
    ),
) -> None:
    """Configure logging for every command."""
    fmt: LogFormat = "json" if log_format == "json" else "text"
    configure_logging(log_level, fmt)


@contextmanager
def handle_errors() -> Iterator[None]:
    """Turn expected errors into a readable message and exit code 1."""
    try:
        yield
    except ValidationError as exc:
        console.print(
            "[red]Invalid configuration[/red] (set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL "
            f"in the environment or in .env):\n{exc}"
        )
        raise typer.Exit(1) from exc
    except (LLMClassificationError, ValueError, FileNotFoundError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc


def _settings(no_cache: bool = False) -> Settings:
    settings = Settings()  # values come from the environment
    if no_cache:
        settings = settings.model_copy(update={"cache_enabled": False})
    return settings


def _strategy(name: str) -> StrategyName:
    if name not in ("constrained", "full"):
        raise ValueError(f"Unknown strategy {name!r}: use 'constrained' or 'full'.")
    return "full" if name == "full" else "constrained"


def _predict_dataset(
    classifier: LLMClassifier, dataset: Dataset
) -> list[Prediction | FailedPrediction]:
    columns = (
        *Progress.get_default_columns()[:1],
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
    )
    with Progress(*columns, console=console, transient=True) as progress:
        task = progress.add_task("Classifying", total=len(dataset))
        return classifier.predict_many(
            dataset.texts,
            dataset.ids,
            progress=lambda done, _total: progress.update(task, completed=done),
        )


def _print_report(artifacts: EvaluationArtifacts, paths: dict[str, Path]) -> None:
    report = artifacts.report
    table = Table(title="Evaluation", show_header=True)
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    rows = [
        ("texts / failed", f"{report.n_total} / {report.n_failed}"),
        ("accuracy", f"{report.classification.accuracy:.3f}"),
        ("macro-F1", f"{report.classification.macro_f1:.3f}"),
        ("calibration / test split", f"{report.n_calibration} / {report.n_test}"),
        (
            "ECE test (raw → calibrated)",
            f"{report.raw_test.ece:.3f} → {report.calibrated_test.ece:.3f}",
        ),
        (
            "Brier test (raw → calibrated)",
            f"{report.raw_test.brier:.3f} → {report.calibrated_test.brier:.3f}",
        ),
        ("calibrator", report.calibrator),
    ]
    if report.share_raw_logprobs is not None:
        rows.append(("share with raw logprobs", f"{report.share_raw_logprobs:.1%}"))
    choice = report.threshold
    if choice.achievable:
        rows += [
            (f"threshold for {choice.target_accuracy:.0%} accuracy", f"{choice.threshold:.4f}"),
            (
                "test coverage / accuracy",
                f"{report.test_coverage:.1%} / {report.test_accuracy:.3f}",
            ),
        ]
    else:
        rows.append((f"threshold for {choice.target_accuracy:.0%}", "not reachable"))
    for name, value in rows:
        table.add_row(name, value)
    console.print(table)
    for name, path in paths.items():
        console.print(f"  {name:<20} {path}")


# ----------------------------------------------------------------------------- commands
@app.command()
def probe(
    top_logprobs: Annotated[int, typer.Option(min=1, max=20)] = 20,
) -> None:
    """Test which features the server (and gateway) actually supports."""
    with handle_errors():
        settings = _settings()
        client = LLMClient.from_settings(settings)
        client.cache = ResponseCache(settings.cache_dir, enabled=False)
        console.print(
            f"Probing [bold]{settings.base_url}[/bold] with model [bold]{settings.model}[/bold]"
        )
        results = run_sync(probe_server(client, top_logprobs=top_logprobs))

    table = Table(title="Server capabilities")
    table.add_column("Feature")
    table.add_column("Needed by")
    table.add_column("Supported")
    table.add_column("Detail", overflow="fold")
    for result in results:
        mark = "[green]yes[/green]" if result.supported else "[red]no[/red]"
        table.add_row(
            result.feature, "default" if result.required else "optional", mark, result.detail
        )
    console.print(table)
    if not all(r.supported for r in results if r.required):
        console.print("[red]The default (constrained) strategy cannot run on this server.[/red]")
        raise typer.Exit(1)
    console.print("[green]The default (constrained) strategy is supported.[/green]")


@app.command()
def predict(
    data: Annotated[Path | None, typer.Option(help="CSV to classify.")] = None,
    text: Annotated[str | None, typer.Option(help="A single text to classify.")] = None,
    labels: LabelsOpt = None,
    label: Annotated[
        list[str] | None, typer.Option(help="Label name (repeatable), alternative to --labels.")
    ] = None,
    text_column: TextColOpt = "text",
    label_column: LabelColOpt = "label",
    id_column: IdColOpt = "id",
    limit: LimitOpt = None,
    strategy: StrategyOpt = "constrained",
    out: Annotated[Path | None, typer.Option(help="Write predictions (.csv or .jsonl).")] = None,
    details: Annotated[bool, typer.Option(help="Print per-token details (single text).")] = False,
    no_cache: NoCacheOpt = False,
) -> None:
    """Classify a CSV (--data) or a single text (--text)."""
    with handle_errors():
        settings = _settings(no_cache)
        if text is not None and data is None:
            if labels is not None:
                label_set = LabelSet.from_json(labels)
            elif label:
                label_set = LabelSet.from_names(label)
            else:
                raise ValueError("--text needs --labels FILE or several --label NAME.")
            classifier = LLMClassifier.from_settings(
                settings, label_set, strategy=_strategy(strategy)
            )
            prediction = classifier.predict(text)
            console.print_json(
                prediction.model_dump_json(exclude=set() if details else {"token_details"})
            )
            return
        if data is None or text is not None:
            raise ValueError("Give exactly one of --data or --text.")

        dataset = _load(
            data, labels, text_column, label_column, id_column, limit, require_labels=False
        )
        classifier = LLMClassifier.from_settings(
            settings, dataset.label_set, strategy=_strategy(strategy)
        )
        results = _predict_dataset(classifier, dataset)
        frame = predictions_frame(results, dataset)
        console.print(frame.drop(columns=["error"]).head(20).to_string(index=False))
        failures = frame["error"].notna().sum()
        console.print(f"{len(frame)} texts, {failures} failure(s).")
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.suffix == ".jsonl":
                with out.open("w", encoding="utf-8") as handle:
                    for result in results:
                        handle.write(result.model_dump_json() + "\n")
            else:
                frame.to_csv(out, index=False)
            console.print(f"Predictions written to {out}")


def _load(
    data: Path,
    labels: Path | None,
    text_column: str,
    label_column: str,
    id_column: str,
    limit: int | None,
    *,
    require_labels: bool = True,
) -> Dataset:
    dataset = load_dataset(
        data,
        text_column=text_column,
        label_column=label_column,
        id_column=id_column,
        labels_path=labels,
        limit=limit,
        require_labels=require_labels,
    )
    console.print(
        f"Loaded {len(dataset)} texts, {len(dataset.label_set)} labels: "
        f"{', '.join(dataset.label_set.slugs)}"
    )
    return dataset


@app.command()
def evaluate(
    data: DataOpt,
    labels: LabelsOpt = None,
    text_column: TextColOpt = "text",
    label_column: LabelColOpt = "label",
    id_column: IdColOpt = "id",
    limit: LimitOpt = None,
    strategy: StrategyOpt = "constrained",
    calibrator: CalibratorOpt = "isotonic",
    calibration_fraction: CalibFractionOpt = 0.5,
    target_accuracy: TargetOpt = 0.95,
    reports_dir: ReportsOpt = Path("reports"),
    seed: SeedOpt = 0,
    no_cache: NoCacheOpt = False,
) -> None:
    """Classify a labelled CSV, then report metrics, calibration and selective prediction."""
    with handle_errors():
        settings = _settings(no_cache)
        dataset = _load(data, labels, text_column, label_column, id_column, limit)
        classifier = LLMClassifier.from_settings(
            settings, dataset.label_set, strategy=_strategy(strategy)
        )
        frame = predictions_frame(_predict_dataset(classifier, dataset), dataset)
        artifacts = evaluate_predictions(
            frame,
            dataset.label_set.slugs,
            calibrator=calibrator,
            calibration_fraction=calibration_fraction,
            target_accuracy=target_accuracy,
            seed=seed,
        )
        paths = write_report(
            artifacts, reports_dir, label_set=dataset.label_set, all_predictions=frame
        )
        dataset.label_set.to_json(reports_dir / "labels.json")
        _print_report(artifacts, paths)


@app.command()
def calibrate(
    predictions: Annotated[
        Path, typer.Option(help="Predictions CSV (from `evaluate` or `predict --out`).")
    ] = Path("reports/predictions.csv"),
    labels: LabelsOpt = None,
    calibrator: CalibratorOpt = "isotonic",
    calibration_fraction: CalibFractionOpt = 0.5,
    target_accuracy: TargetOpt = 0.95,
    reports_dir: ReportsOpt = Path("reports/calibration"),
    seed: SeedOpt = 0,
) -> None:
    """Re-fit calibration and threshold from saved predictions, without calling the LLM."""
    with handle_errors():
        frame = pd.read_csv(predictions)
        if labels is not None:
            label_set = LabelSet.from_json(labels)
        else:
            label_set = LabelSet.from_names(
                sorted(set(frame["label_true"].dropna()) | set(frame["label_pred"].dropna()))
            )
        columns = ["text_id", "label_true", "label_pred", "probability", "logprob"]
        columns += [c for c in ("saw_invalid_alternatives", "error") if c in frame.columns]
        frame = frame[columns]
        artifacts = evaluate_predictions(
            frame,
            label_set.slugs,
            calibrator=calibrator,
            calibration_fraction=calibration_fraction,
            target_accuracy=target_accuracy,
            seed=seed,
        )
        paths = write_report(artifacts, reports_dir, label_set=label_set, all_predictions=frame)
        _print_report(artifacts, paths)
