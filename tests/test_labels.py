import json
import logging
import typing

import pytest
from pydantic import ValidationError

from llm_classification_proba.exceptions import LabelSetError
from llm_classification_proba.labels import (
    Label,
    LabelSet,
    find_prefix_pairs,
    is_valid_slug,
    slugify,
)
from llm_classification_proba.prompts import PromptBuilder
from llm_classification_proba.schema import build_output_model


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Facturation - Erreur", "facturation_erreur"),
        ("Livraison (retard)", "livraison_retard"),
        ("  Résiliation  ", "resiliation"),
        ("Problème_technique!!", "probleme_technique"),
        ("Café 2", "cafe_2"),
        ("ÉLÈVE", "eleve"),
    ],
)
def test_slugify(name: str, expected: str) -> None:
    assert slugify(name) == expected
    assert is_valid_slug(expected)


@pytest.mark.parametrize("value", ["Abc", "a-b", "a__b", "_a", "a_", "é", "", "a b"])
def test_invalid_slugs(value: str) -> None:
    assert not is_valid_slug(value)


def test_label_set_rejects_duplicates() -> None:
    with pytest.raises(LabelSetError, match="Duplicate"):
        LabelSet((Label("a", "A"), Label("a", "B")))
    with pytest.raises(LabelSetError, match="Duplicate"):
        LabelSet((Label("a", "Same"), Label("b", "Same")))


def test_label_set_rejects_non_slug_and_too_few() -> None:
    with pytest.raises(LabelSetError, match="Invalid slug"):
        LabelSet((Label("Facturation", "F"), Label("b", "B")))
    with pytest.raises(LabelSetError, match="At least two"):
        LabelSet((Label("a", "A"),))


def test_from_names_collision_and_empty() -> None:
    with pytest.raises(LabelSetError, match="same slug"):
        LabelSet.from_names(["Livraison", "livraison"])
    with pytest.raises(LabelSetError, match="cannot be converted"):
        LabelSet.from_names(["!!!", "ok"])


def test_prefix_labels_warn_but_are_accepted(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        label_set = LabelSet.from_names(["livraison", "livraison_retard", "remboursement"])
    assert label_set.prefix_pairs() == [("livraison", "livraison_retard")]
    assert "prefix" in caplog.text


def test_common_prefix_is_not_a_prefix_pair() -> None:
    assert find_prefix_pairs(["facturation_erreur", "facturation_relance"]) == []


def test_mapping_and_lookup() -> None:
    label_set = LabelSet.from_names(
        ["Erreur de facturation", "Retard de livraison"],
        descriptions={"erreur_de_facturation": "Wrong invoice"},
    )
    assert label_set.slugs == ("erreur_de_facturation", "retard_de_livraison")
    assert label_set.display("retard_de_livraison") == "Retard de livraison"
    assert label_set.to_slug("Erreur de facturation") == "erreur_de_facturation"
    assert label_set.to_slug("retard_de_livraison") == "retard_de_livraison"
    assert label_set.to_slug("Retard  de   LIVRAISON") == "retard_de_livraison"
    assert label_set.get("erreur_de_facturation").description == "Wrong invoice"
    assert "retard_de_livraison" in label_set
    assert len(label_set) == 2
    with pytest.raises(LabelSetError):
        label_set.to_slug("inconnu")
    with pytest.raises(LabelSetError):
        label_set.get("inconnu")


def test_json_roundtrip(tmp_path: typing.Any) -> None:
    label_set = LabelSet.from_names(["A b", "C d"], task_description="Do it.")
    path = tmp_path / "labels.json"
    label_set.to_json(path)
    loaded = LabelSet.from_json(path)
    assert loaded == label_set
    assert json.loads(path.read_text())["task_description"] == "Do it."
    with pytest.raises(LabelSetError, match="Malformed"):
        LabelSet.from_dict({"labels": [{"display_name": "no slug"}]})


def test_output_model_constrains_label() -> None:
    model = build_output_model(["livraison", "livraison_retard"])
    assert model.model_validate_json('{"label": "livraison"}').label == "livraison"
    with pytest.raises(ValidationError):
        model.model_validate_json('{"label": "other"}')
    with pytest.raises(ValidationError):
        model.model_validate_json('{"label": "livraison", "extra": 1}')
    schema = model.model_json_schema()
    assert schema["properties"]["label"]["enum"] == ["livraison", "livraison_retard"]
    assert build_output_model(["livraison", "livraison_retard"]) is model  # cached
    with pytest.raises(LabelSetError):
        build_output_model([])
    with pytest.raises(LabelSetError):
        build_output_model(["a", "a"])


def test_prompt_lists_every_slug() -> None:
    label_set = LabelSet.from_names(
        ["livraison", "remboursement"], descriptions={"livraison": "Where is my parcel"}
    )
    messages = PromptBuilder(label_set).build("  Bonjour, mon colis ?  ")
    system = typing.cast(str, messages[0]["content"])
    user = typing.cast(str, messages[1]["content"])
    assert "- livraison: livraison — Where is my parcel" in system
    assert "- remboursement: remboursement" in system
    assert '{"label": "<identifier>"}' in system
    assert "<text>\nBonjour, mon colis ?\n</text>" in user
