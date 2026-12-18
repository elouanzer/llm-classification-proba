from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import pytest

from llm_classification_proba.data import find_labels_file, load_dataset, stratified_split
from llm_classification_proba.exceptions import LabelSetError
from llm_classification_proba.labels import LabelSet

ROOT = Path(__file__).resolve().parents[1]


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_any_csv_with_display_names_and_no_id(tmp_path: Path) -> None:
    csv = write(
        tmp_path / "tickets.csv",
        "message,category,extra\n"
        '"Mon colis, où est-il ?",Livraison,x\n'
        "Facture fausse,Erreur de facturation,y\n"
        "   ,Livraison,z\n",
    )
    dataset = load_dataset(csv, text_column="message", label_column="category")
    assert len(dataset) == 2  # the empty text is dropped
    assert dataset.ids == ("0", "1")
    assert dataset.labels == ("livraison", "erreur_de_facturation")
    assert dataset.label_set.display("erreur_de_facturation") == "Erreur de facturation"
    assert dataset.subset([1]).texts == ("Facture fausse",)
    assert list(dataset.to_frame().columns) == ["id", "text", "label"]


def test_labels_file_is_found_and_used(tmp_path: Path) -> None:
    LabelSet.from_names(["Alpha", "Beta", "Gamma"], task_description="Task").to_json(
        tmp_path / "things_labels.json"
    )
    csv = write(tmp_path / "things_sample.csv", "id,text,label\n1,t1,Alpha\n2,t2,beta\n")
    assert find_labels_file(csv) == tmp_path / "things_labels.json"
    dataset = load_dataset(csv)
    assert dataset.label_set.slugs == ("alpha", "beta", "gamma")
    assert dataset.label_set.task_description == "Task"
    assert dataset.labels == ("alpha", "beta")


def test_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing column"):
        load_dataset(write(tmp_path / "a.csv", "id,body\n1,x\n"))
    with pytest.raises(ValueError, match="Duplicate ids"):
        load_dataset(write(tmp_path / "b.csv", "id,text,label\n1,x,A\n1,y,B\n"))
    label_set = LabelSet.from_names(["A", "B"])
    with pytest.raises(LabelSetError, match="not in the label set"):
        load_dataset(
            write(tmp_path / "c.csv", "id,text,label\n1,x,A\n2,y,C\n"), label_set=label_set
        )


def test_limit(tmp_path: Path) -> None:
    csv = write(tmp_path / "d.csv", "text,label\nx,A\ny,B\nz,A\n")
    assert len(load_dataset(csv, limit=2)) == 2


def test_stratified_split() -> None:
    labels = ["a"] * 40 + ["b"] * 20 + ["c"] * 10
    first, second = stratified_split(labels, test_size=0.5, seed=0)
    assert len(first) + len(second) == 70
    assert set(first).isdisjoint(second)
    assert Counter(labels[i] for i in second) == {"a": 20, "b": 10, "c": 5}


def test_stratified_split_falls_back(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        first, second = stratified_split(["a", "a", "a", "b"], test_size=0.5)
    assert "non-stratified" in caplog.text
    assert len(first) + len(second) == 4


def test_versioned_sample_loads_with_its_label_definitions() -> None:
    dataset = load_dataset(ROOT / "data" / "processed" / "emails_sample.csv")
    assert len(dataset.label_set) == 8
    assert dataset.label_set.prefix_pairs() == [("livraison", "livraison_retard")]
    assert dataset.label_set.display("resiliation") == "Résiliation"
    assert set(dataset.labels) == set(dataset.label_set.slugs)
