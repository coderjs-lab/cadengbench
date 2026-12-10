"""Group-aware deterministic split assignment and cross-split leakage rejection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from .canonical import (
    GovernanceError,
    require_mapping,
    require_nonempty_string,
    require_sha256,
    sha256_json,
)


def _identity_value(item: Mapping[str, Any], *fields: str) -> str:
    for field in fields:
        value = item.get(field)
        if value is not None:
            return require_sha256(value, field)
    raise GovernanceError(f"missing duplicate identity; expected one of {', '.join(fields)}")


def detect_exact_duplicate_families(items: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Find exact geometry/code duplicate components in the selected set.

    Components are unioned, so a code duplicate and a geometry duplicate that touch
    different rows still receive one family.  Near-duplicate analysis is intentionally
    not inferred from these exact hashes.
    """
    rows = [require_mapping(item, "duplicate-audit item") for item in items]
    item_ids = [require_nonempty_string(row.get("item_id"), "item_id") for row in rows]
    if len(item_ids) != len(set(item_ids)):
        raise GovernanceError("duplicate-audit item IDs must be unique")

    parent = {item_id: item_id for item_id in item_ids}

    def find(item_id: str) -> str:
        while parent[item_id] != item_id:
            parent[item_id] = parent[parent[item_id]]
            item_id = parent[item_id]
        return item_id

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    identities: dict[str, dict[str, list[str]]] = {"geometry": defaultdict(list), "code": defaultdict(list)}
    for row, item_id in zip(rows, item_ids):
        geometry = _identity_value(row, "geometry_sha256", "geometry_fingerprint_sha256")
        code = _identity_value(row, "code_sha256", "code_fingerprint_sha256", "artifact_hashes_sha256")
        identities["geometry"][geometry].append(item_id)
        identities["code"][code].append(item_id)
    for groups in identities.values():
        for members in groups.values():
            for member in members[1:]:
                union(members[0], member)

    components: dict[str, list[str]] = defaultdict(list)
    for item_id in item_ids:
        components[find(item_id)].append(item_id)
    families = []
    for members in sorted((sorted(value) for value in components.values()), key=lambda value: value[0]):
        geometry_hashes = sorted({
            _identity_value(row, "geometry_sha256", "geometry_fingerprint_sha256")
            for row in rows if row["item_id"] in members
        })
        code_hashes = sorted({
            _identity_value(row, "code_sha256", "code_fingerprint_sha256", "artifact_hashes_sha256")
            for row in rows if row["item_id"] in members
        })
        if len(members) > 1:
            families.append({
                "family_id": f"duplicate:{sha256_json({'geometry': geometry_hashes, 'code': code_hashes})}",
                "item_ids": members,
                "geometry_hashes": geometry_hashes,
                "code_hashes": code_hashes,
                "duplicate_kinds": sorted({
                    kind for kind, grouped in identities.items()
                    if any(set(group) & set(members) for group in grouped.values() if len(group) > 1)
                }),
            })
    return {
        "schema_version": "cadengbench.duplicate-report.v1",
        "item_count": len(rows),
        "exact_geometry_families": [
            {"geometry_sha256": identity, "item_ids": sorted(members)}
            for identity, members in sorted(identities["geometry"].items()) if len(members) > 1
        ],
        "exact_code_families": [
            {"code_sha256": identity, "item_ids": sorted(members)}
            for identity, members in sorted(identities["code"].items()) if len(members) > 1
        ],
        "families": families,
        "near_duplicate_detection": False,
        "near_duplicate_status": "unavailable",
        "near_duplicate_reason": "No tolerance or shape-similarity oracle is configured.",
    }


def family_ids_for_exact_duplicates(
    items: Iterable[Mapping[str, Any]], report: Mapping[str, Any]
) -> dict[str, str]:
    """Return stable family IDs for exact duplicate components and source groups otherwise."""
    result = {require_nonempty_string(item.get("item_id"), "item_id"): require_nonempty_string(item.get("group_id"), "group_id") for item in items}
    for family in report.get("families", []):
        family_id = require_nonempty_string(family.get("family_id"), "family_id")
        for item_id in family.get("item_ids", []):
            result[require_nonempty_string(item_id, "family item_id")] = family_id
    return result


def _validate_weights(weights: Mapping[str, float]) -> list[tuple[str, float]]:
    if not isinstance(weights, Mapping) or not weights:
        raise GovernanceError("split weights must be a non-empty mapping")
    result = []
    total = 0.0
    for split, weight in sorted(weights.items()):
        require_nonempty_string(split, "split name")
        if not isinstance(weight, (float, int)) or isinstance(weight, bool) or weight <= 0:
            raise GovernanceError("split weights must be positive numbers")
        result.append((split, float(weight)))
        total += float(weight)
    if abs(total - 1.0) > 1e-9:
        raise GovernanceError("split weights must sum to one")
    return result


def assign_group_aware_splits(
    items: Iterable[Mapping[str, Any]], *, seed: str, weights: Mapping[str, float]
) -> list[dict[str, Any]]:
    """Assign every group as a unit using a stable hash of its seed and group id."""
    require_nonempty_string(seed, "seed")
    weighted_splits = _validate_weights(weights)
    rows = [dict(require_mapping(item, "split item")) for item in items]
    seen_ids: set[str] = set()
    group_assignment: dict[str, str] = {}
    for row in rows:
        item_id = require_nonempty_string(row.get("item_id"), "item_id")
        group_id = require_nonempty_string(row.get("group_id"), "group_id")
        if item_id in seen_ids:
            raise GovernanceError(f"duplicate item_id: {item_id}")
        seen_ids.add(item_id)
        if group_id not in group_assignment:
            fraction = int(sha256_json({"seed": seed, "group_id": group_id})[:16], 16) / 2**64
            cumulative = 0.0
            for split, weight in weighted_splits:
                cumulative += weight
                if fraction < cumulative:
                    group_assignment[group_id] = split
                    break
            else:  # Floating-point rounding at exactly one is impossible, but fail closed.
                raise GovernanceError("could not assign split")
        row["split"] = group_assignment[group_id]
    return sorted(rows, key=lambda row: row["item_id"])


def reject_cross_split_leakage(items: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Reject groups, geometry, or artifact-bound duplicates spanning split boundaries."""
    identities: dict[str, dict[str, set[str]]] = {
        "group_id": defaultdict(set),
        "geometry_sha256": defaultdict(set),
        "dedup_sha256": defaultdict(set),
    }
    count = 0
    for raw in items:
        item = require_mapping(raw, "split item")
        require_nonempty_string(item.get("item_id"), "item_id")
        split = require_nonempty_string(item.get("split"), "split")
        group_id = require_nonempty_string(item.get("group_id"), "group_id")
        identities["group_id"][group_id].add(split)
        for field in ("geometry_sha256", "dedup_sha256"):
            values = identities[field]
            identity = require_sha256(item.get(field), field)
            values[identity].add(split)
        count += 1
    collisions = []
    for field, values in identities.items():
        for identity, splits in sorted(values.items()):
            if len(splits) > 1:
                collisions.append({"field": field, "identity": identity, "splits": sorted(splits)})
    if collisions:
        raise GovernanceError(f"cross-split leakage detected: {collisions}")
    return {
        "schema_version": "cadengbench.split-leakage-report.v1",
        "status": "passed",
        "item_count": count,
        "identity_counts": {field: len(values) for field, values in identities.items()},
    }
