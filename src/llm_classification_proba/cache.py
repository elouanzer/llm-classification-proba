"""Disk cache of raw LLM responses.

The key is a SHA-256 hash of everything that determines the response (model, messages, labels /
output schema, sampling parameters), so re-running an evaluation is free and deterministic, and a
change of the probability computation does not require new API calls (raw responses are cached,
not probabilities).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CACHE_FORMAT_VERSION = 1


def cache_key(payload: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 key of a JSON-serializable request description."""
    canonical = json.dumps(
        {"v": CACHE_FORMAT_VERSION, **payload},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """A directory of JSON files, one per key (``<dir>/<key[:2]>/<key>.json``).

    Writes are atomic (temporary file + rename) so concurrent workers never read partial files.
    Corrupted entries are ignored (and overwritten on the next write).
    """

    def __init__(self, directory: str | Path, *, enabled: bool = True) -> None:
        self.directory = Path(directory)
        self.enabled = enabled

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """Return the cached value for ``key``, or ``None``."""
        if not self.enabled:
            return None
        path = self._path(key)
        try:
            with path.open(encoding="utf-8") as handle:
                value = json.load(handle)
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "Ignoring unreadable cache entry", extra={"path": str(path), "error": repr(exc)}
            )
            return None
        return value if isinstance(value, dict) else None

    def set(self, key: str, value: Mapping[str, Any]) -> None:
        """Store ``value`` under ``key`` (no-op when the cache is disabled)."""
        if not self.enabled:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(value, handle, ensure_ascii=False)
            Path(tmp_name).replace(path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
