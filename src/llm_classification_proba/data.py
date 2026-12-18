"""Loading of any ``(text, label)`` CSV and stratified splitting."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from llm_classification_proba.exceptions import LabelSetError
from llm_classification_proba.labels import LabelSet

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Dataset:
    """Texts with their gold labels (slugs of ``label_set``; ``None`` for unlabelled data)."""

    ids: tuple[str, ...]
    texts: tuple[str, ...]
    labels: tuple[str, ...] | None
    label_set: LabelSet

    def __len__(self) -> int:
        return len(self.ids)

    def subset(self, indices: Sequence[int] | np.ndarray) -> Dataset:
        """Return the rows at ``indices``."""
        idx = [int(i) for i in indices]
        return Dataset(
            ids=tuple(self.ids[i] for i in idx),
            texts=tuple(self.texts[i] for i in idx),
            labels=tuple(self.labels[i] for i in idx) if self.labels is not None else None,
            label_set=self.label_set,
        )

    def to_frame(self) -> pd.DataFrame:
        """As a frame with columns ``id, text, label``."""
        return pd.DataFrame(
            {
                "id": self.ids,
                "text": self.texts,
                "label": self.labels if self.labels is not None else [None] * len(self.ids),
            }
        )


def find_labels_file(data_path: str | Path) -> Path | None:
    """Find label definitions next to a CSV.

    Looks for ``<stem>_labels.json``, then any ``<prefix>_labels.json`` whose prefix starts the
    CSV stem (``emails_labels.json`` for ``emails_sample.csv``), then ``labels.json``.
    """
    path = Path(data_path)
    exact = path.with_name(f"{path.stem}_labels.json")
    if exact.exists():
        return exact
    matches = [
        candidate
        for candidate in path.parent.glob("*_labels.json")
        if path.stem.startswith(candidate.name.removesuffix("_labels.json"))
    ]
    if matches:
        return max(matches, key=lambda p: len(p.name))
    generic = path.with_name("labels.json")
    return generic if generic.exists() else None


def load_dataset(
    path: str | Path,
    *,
    text_column: str = "text",
    label_column: str = "label",
    id_column: str | None = "id",
    label_set: LabelSet | None = None,
    labels_path: str | Path | None = None,
    limit: int | None = None,
    require_labels: bool = True,
) -> Dataset:
    """Load a CSV with (at least) a text column and a label column.

    Labels are resolved, in order: ``label_set``; the JSON file ``labels_path``; a labels file
    found next to the CSV (:func:`find_labels_file`); otherwise the distinct values of the label
    column (slugified, display name = original value). Dataset values may be slugs or display
    names.

    Args:
        path: CSV file.
        text_column: Name of the text column.
        label_column: Name of the gold label column.
        id_column: Name of the id column; row numbers are used if ``None`` or absent.
        label_set: Explicit label set.
        labels_path: JSON label definitions (see :meth:`LabelSet.from_json`).
        limit: Keep only the first ``limit`` rows.
        require_labels: If ``False``, a CSV without the label column is accepted (for
            prediction only); the label set must then come from ``label_set`` or a JSON file.

    Raises:
        ValueError: Missing columns or duplicate ids.
        LabelSetError: A gold label does not belong to the label set.
    """
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    has_labels = label_column in frame.columns
    required = [text_column, label_column] if require_labels else [text_column]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing}; found {list(frame.columns)}.")
    empty = frame[text_column].str.strip() == ""
    if empty.any():
        logger.warning("Dropping rows with an empty text", extra={"count": int(empty.sum())})
        frame = frame.loc[~empty]
    if limit is not None:
        frame = frame.head(limit)

    if label_set is None:
        labels_file = labels_path or find_labels_file(path)
        if labels_file is not None:
            label_set = LabelSet.from_json(labels_file)
            logger.info("Loaded label definitions", extra={"path": str(labels_file)})
        elif has_labels:
            label_set = LabelSet.from_names(sorted(frame[label_column].unique()))
        else:
            raise ValueError(
                f"{path} has no {label_column!r} column: provide the labels (JSON definitions)."
            )

    labels: tuple[str, ...] | None = None
    if has_labels:
        raw_labels = frame[label_column].tolist()
        unknown = sorted({value for value in raw_labels if not _matches(label_set, value)})
        if unknown:
            raise LabelSetError(
                f"Gold label(s) {unknown} are not in the label set {label_set.slugs}."
            )
        labels = tuple(label_set.to_slug(value) for value in raw_labels)

    if id_column and id_column in frame.columns:
        ids = frame[id_column].tolist()
    else:
        ids = [str(i) for i in range(len(frame))]
    duplicates = [i for i, n in Counter(ids).items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate ids in {path}: {duplicates[:5]}...")

    return Dataset(
        ids=tuple(ids),
        texts=tuple(frame[text_column].tolist()),
        labels=labels,
        label_set=label_set,
    )


def _matches(label_set: LabelSet, value: str) -> bool:
    try:
        label_set.to_slug(value)
    except LabelSetError:
        return False
    return True


def stratified_split(
    labels: Sequence[str], test_size: float = 0.5, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices into two stratified parts (e.g. calibration / test).

    Falls back to a plain random split (with a warning) when some class has fewer than two
    examples, which makes stratification impossible.

    Returns:
        ``(first_indices, second_indices)`` where the second part has ``test_size`` of the rows.
    """
    indices = np.arange(len(labels))
    counts = Counter(labels)
    stratify: Sequence[str] | None = labels
    if min(counts.values()) < 2:
        logger.warning("A class has < 2 examples: falling back to a non-stratified split.")
        stratify = None
    first, second = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=stratify
    )
    return np.sort(first), np.sort(second)
