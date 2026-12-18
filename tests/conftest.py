from __future__ import annotations

import importlib
import logging
from types import ModuleType

import pytest

from llm_classification_proba.labels import LabelSet

EMAIL_LABELS = [
    "facturation_erreur",
    "facturation_relance",
    "livraison",
    "livraison_retard",
    "remboursement",
]


def http_module() -> ModuleType:
    """The HTTP library the installed OpenAI SDK is built on (``httpx`` or ``httpx2``)."""
    for name in ("httpx2", "httpx"):
        try:
            return importlib.import_module(name)
        except ImportError:  # pragma: no cover
            continue
    raise RuntimeError("No httpx module found")  # pragma: no cover


def http_response(status: int, headers: dict[str, str] | None = None) -> object:
    httpx = http_module()
    request = httpx.Request("POST", "http://test.local/v1/chat/completions")
    return httpx.Response(status, request=request, headers=headers or {})


@pytest.fixture
def label_set(caplog: pytest.LogCaptureFixture) -> LabelSet:
    with caplog.at_level(logging.ERROR):
        return LabelSet.from_names(EMAIL_LABELS)
