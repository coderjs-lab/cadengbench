"""Canonical encodings and strict validation shared by governance records."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class GovernanceError(ValueError):
    """Raised when a governance record is incomplete or internally inconsistent."""


def canonical_json_bytes(value: Any) -> bytes:
    """Return the repository's deterministic JSON representation."""
    return (
        json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("ascii")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise GovernanceError(f"{field} must be a mapping")
    return value


def require_nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GovernanceError(f"{field} must be a non-empty string")
    return value


def require_sha256(value: Any, field: str) -> str:
    digest = require_nonempty_string(value, field)
    if not SHA256_RE.fullmatch(digest):
        raise GovernanceError(f"{field} must be a lowercase SHA-256 digest")
    return digest


def require_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise GovernanceError(f"{field} must be boolean")
    return value
