"""Deterministic, kernel-free geometric-signature matching."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Iterable, Mapping


def normalize_geometric_signature(value: Any, *, digits: int = 7) -> Any:
    """Recursively canonicalize signature values for stable comparison/hashing."""

    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("geometric signatures cannot contain non-finite numbers")
        rounded = round(value, digits)
        return 0 if rounded == 0 else rounded
    if isinstance(value, Mapping):
        return {
            str(key): normalize_geometric_signature(value[key], digits=digits)
            for key in sorted(value, key=str)
        }
    if isinstance(value, (list, tuple)):
        return [normalize_geometric_signature(item, digits=digits) for item in value]
    raise TypeError(f"unsupported geometric signature value: {type(value).__name__}")


def geometric_signature_hash(signature: Mapping[str, Any], *, digits: int = 7) -> str:
    canonical = normalize_geometric_signature(signature, digits=digits)
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _max_numeric_delta(left: Any, right: Any) -> float:
    if isinstance(left, bool) or isinstance(right, bool):
        return 0.0 if left == right else math.inf
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right))
    if isinstance(left, str) or isinstance(right, str) or left is None or right is None:
        return 0.0 if left == right else math.inf
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        keys = set(left) | set(right)
        return max((_max_numeric_delta(left.get(key), right.get(key)) for key in keys), default=0.0)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return math.inf
        return max((_max_numeric_delta(a, b) for a, b in zip(left, right)), default=0.0)
    return math.inf


@dataclass(frozen=True)
class GeometricMatch:
    candidate_id: str
    status: str
    distance: float | None
    signature_hash: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "status": self.status,
            "distance": self.distance,
            "signature_hash": self.signature_hash,
        }


def match_geometric_signature(
    source_signature: Mapping[str, Any],
    candidates: Iterable[tuple[str, Mapping[str, Any]]],
    *,
    tolerance: float = 1e-7,
    require_geometry_type: bool = True,
) -> list[GeometricMatch]:
    """Return stable candidate results; never break ties by input order.

    The result status is ``matched_unambiguous`` for one eligible candidate,
    ``ambiguous`` for multiple eligible candidates, and ``unmatched`` when no
    candidate satisfies the signature.  Candidate IDs must be unique.
    """

    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance must be a finite non-negative number")
    source = normalize_geometric_signature(source_signature)
    source_type = source.get("geometry_type") if isinstance(source, Mapping) else None
    prepared = []
    seen_ids: set[str] = set()
    for candidate_id, signature in candidates:
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError("candidate IDs must be non-empty strings")
        if candidate_id in seen_ids:
            raise ValueError(f"duplicate candidate ID: {candidate_id}")
        seen_ids.add(candidate_id)
        normalized = normalize_geometric_signature(signature)
        distance = _max_numeric_delta(source, normalized)
        eligible = distance <= tolerance
        if require_geometry_type and source_type is not None:
            eligible = eligible and normalized.get("geometry_type") == source_type
        prepared.append((candidate_id, normalized, distance, eligible))

    eligible = sorted(
        (item for item in prepared if item[3]),
        key=lambda item: (item[2], item[0]),
    )
    status = "matched_unambiguous" if len(eligible) == 1 else "ambiguous" if eligible else "unmatched"
    result_by_id = {
        candidate_id: GeometricMatch(
            candidate_id=candidate_id,
            status=status if candidate_id in {item[0] for item in eligible} else "unmatched",
            distance=distance if math.isfinite(distance) else None,
            signature_hash=geometric_signature_hash(signature),
        )
        for candidate_id, signature, distance, _ in prepared
    }
    return [result_by_id[candidate_id] for candidate_id in sorted(result_by_id)]


def match_geometric_signatures(
    source_signature: Mapping[str, Any],
    candidates: Iterable[tuple[str, Mapping[str, Any]]],
    *,
    tolerance: float = 1e-7,
    require_geometry_type: bool = True,
) -> list[GeometricMatch]:
    """Plural alias for callers matching a source signature against a set."""

    return match_geometric_signature(
        source_signature,
        candidates,
        tolerance=tolerance,
        require_geometry_type=require_geometry_type,
    )
