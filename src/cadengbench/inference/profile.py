"""Content identities for local annotation routing profiles."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

from cadengbench.selection.model import read_json, sha256_file, sha256_json


_RUNTIME_LOCATION_FIELDS = frozenset({"base_url", "health_url"})


def annotation_profile_contract(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Return the inference semantics without restart-specific endpoint locations.

    Slurm can restart the visual server on another host while preserving the
    exact model, decoding, routing, and policy contract. Those locations must
    remain observable, but they must not invalidate otherwise compatible
    checkpoints or perturb deterministic request seeds.
    """

    value = copy.deepcopy(dict(profile))
    endpoints = value.get("endpoints")
    if endpoints is None:
        return value
    if not isinstance(endpoints, dict):
        raise ValueError("annotation profile endpoints must be an object")
    for name, endpoint in endpoints.items():
        if not isinstance(endpoint, dict):
            raise ValueError(f"annotation endpoint is not an object: {name}")
        for field in _RUNTIME_LOCATION_FIELDS:
            endpoint.pop(field, None)
    return value


def annotation_profile_sha256(profile: Mapping[str, Any]) -> str:
    """Hash every annotation-affecting profile field."""

    return sha256_json(annotation_profile_contract(profile))


def profile_identities(path: str | Path) -> dict[str, str]:
    """Return exact-runtime and restart-stable profile identities."""

    profile_path = Path(path).resolve()
    profile = read_json(profile_path)
    return {
        "runtime_profile_sha256": sha256_file(profile_path),
        "annotation_profile_sha256": annotation_profile_sha256(profile),
    }
