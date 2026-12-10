"""Local model inference adapters for dataset construction."""

from __future__ import annotations

from typing import Any

from .pair import (
    PAIR_SCHEMA_VERSION,
    DurablePairError,
    build_durable_pair,
    validate_durable_pair,
)
from .profile import annotation_profile_contract, annotation_profile_sha256, profile_identities


def run_annotation_manifest(**kwargs: Any) -> dict[str, Any]:
    """Load the CadQuery-dependent pipeline adapter only when inference runs."""

    from .vllm import run_annotation_manifest as implementation

    return implementation(**kwargs)


def durable_repair_metrics(inbox: Any) -> dict[str, Any]:
    """Load the CadQuery-dependent adapter only for durable repair accounting."""

    from .vllm import durable_repair_metrics as implementation

    return implementation(inbox)

__all__ = [
    "DurablePairError",
    "PAIR_SCHEMA_VERSION",
    "annotation_profile_contract",
    "annotation_profile_sha256",
    "build_durable_pair",
    "durable_repair_metrics",
    "profile_identities",
    "run_annotation_manifest",
    "validate_durable_pair",
]
