"""A minimal OpenAI-compatible HTTP server for end-to-end tests (no GPU, no network).

It mimics a vLLM server behind a gateway: ``/v1/chat/completions`` honours ``response_format``
(JSON schema with an ``enum`` of labels), ``logprobs`` / ``top_logprobs`` and
``structured_outputs.choice``; ``/v1/completions`` ignores ``prompt_logprobs`` (as a gateway that
strips ``extra_body`` would). The label distribution comes from keyword matching, and token
logprobs are derived from it consistently (token trie), either grammar-masked or raw.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

KEYWORDS = {
    "facturation_erreur": ["erreur", "factur", "débité", "prix", "frais", "tva", "de trop"],
    "facturation_relance": ["relance", "impayé", "payer", "paiement", "délai", "échéancier"],
    "livraison": ["livr", "colis", "suivi", "point relais", "créneau", "adresse"],
    "livraison_retard": ["retard", "toujours pas", "attends", "bloqué", "repoussée", "rien reçu"],
    "remboursement": ["rembours", "retourner", "retour", "avoir", "rétractation"],
    "resiliation": ["résili", "clôture", "désabonner", "mettre fin", "terme", "reconduit"],
    "support_technique": ["plante", "application", "appli", "erreur 500", "fonctionne", "bouton"],
    "modification_compte": [
        "modifier",
        "changer",
        "mettre à jour",
        "e-mail",
        "mot de passe",
        "rib",
    ],
}
CHUNK = 4


def label_distribution(text: str, labels: Sequence[str]) -> dict[str, float]:
    """Deterministic, keyword-based distribution over ``labels``."""
    lowered = text.lower()
    digest = hashlib.sha256(text.encode()).digest()
    logits = []
    for i, label in enumerate(labels):
        hits = sum(lowered.count(k) for k in KEYWORDS.get(label, [label.split("_")[0]]))
        noise = (digest[i % len(digest)] / 255 - 0.5) * 1.5
        logits.append(1.6 * hits + noise)
    top = max(logits)
    exps = [math.exp(v - top) for v in logits]
    return {label: e / sum(exps) for label, e in zip(labels, exps, strict=True)}


def tokenize_label(label: str) -> list[str]:
    """Fixed-width chunks of the label, then the closing ``"}``."""
    return [label[i : i + CHUNK] for i in range(0, len(label), CHUNK)] + ['"}']


def token_entry(token: str, logprob: float, top: list[tuple[str, float]]) -> dict[str, Any]:
    return {
        "token": token,
        "logprob": logprob,
        "bytes": list(token.encode()),
        "top_logprobs": [{"token": t, "logprob": lp, "bytes": list(t.encode())} for t, lp in top],
    }


def label_tokens(
    label: str, distribution: dict[str, float], top_n: int, raw: bool
) -> list[dict[str, Any]]:
    """Token logprobs of ``{"label": "<label>"}`` consistent with ``distribution``."""
    paths = {lb: tokenize_label(lb) for lb in distribution}
    entries = [token_entry(t, 0.0, [(t, 0.0)]) for t in ['{"', "label", '":', ' "']]
    path = paths[label]
    for depth, token in enumerate(path):
        mass: dict[str, float] = {}
        for other, other_path in paths.items():
            if other_path[:depth] == path[:depth] and len(other_path) > depth:
                mass[other_path[depth]] = mass.get(other_path[depth], 0.0) + distribution[other]
        total = sum(mass.values())
        scale = 0.7 if raw else 1.0
        top = [(t, math.log(max(m / total * scale, 1e-300))) for t, m in mass.items()]
        if raw:
            top += [("Le", math.log(0.2)), ("\n", math.log(0.1))]
        else:
            top += [("Le", -9999.0)]
        top.sort(key=lambda item: item[1], reverse=True)
        entries.append(token_entry(token, dict(top)[token], top[:top_n]))
    return entries


class Handler(BaseHTTPRequestHandler):
    raw_logprobs = False

    def log_message(self, *args: Any) -> None:
        return

    def _send(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/chat/completions"):
            self._send(self.chat(request))
        elif self.path.endswith("/completions"):
            self._send(
                {
                    "id": "cmpl-fake",
                    "object": "text_completion",
                    "created": 0,
                    "model": request["model"],
                    "choices": [{"index": 0, "text": " x", "finish_reason": "length"}],
                }
            )
        else:
            self._send({"error": {"message": "not found"}}, 404)

    def chat(self, request: dict[str, Any]) -> dict[str, Any]:
        text = request["messages"][-1]["content"]
        top_n = int(request.get("top_logprobs") or 0)
        response_format = request.get("response_format") or {}
        choices_param = (request.get("structured_outputs") or {}).get("choice")
        tokens: list[dict[str, Any]]
        if response_format.get("type") == "json_schema":
            schema = response_format["json_schema"]["schema"]
            labels = schema["properties"]["label"]["enum"]
            distribution = label_distribution(text, labels)
            label = max(distribution, key=lambda lb: distribution[lb])
            content = json.dumps({"label": label})
            tokens = label_tokens(label, distribution, top_n, self.raw_logprobs)
        elif choices_param:
            content = choices_param[0]
            tokens = [token_entry(content, 0.0, [(content, 0.0)])]
        else:
            content = "OK"
            tokens = [token_entry("OK", -0.01, [("OK", -0.01), ("Ok", -4.6)][: max(top_n, 1)])]
        return {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": 0,
            "model": request["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "logprobs": {"content": tokens} if request.get("logprobs") else None,
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }


@contextmanager
def run_fake_server(*, raw_logprobs: bool = False) -> Iterator[str]:
    """Start the server on a free port; yield its base URL (``http://127.0.0.1:<port>/v1``)."""
    handler = type("ConfiguredHandler", (Handler,), {"raw_logprobs": raw_logprobs})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()
