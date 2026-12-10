"""Selection and scale manifests for bounded, reproducible construction runs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from .canonical import GovernanceError, require_mapping, require_nonempty_string, require_sha256, sha256_json


def environment_digest(environment: Mapping[str, Any]) -> str:
    """Hash an explicit environment record; callers must capture values before the run."""
    if not environment:
        raise GovernanceError("environment record must not be empty")
    return sha256_json(require_mapping(environment, "environment"))


def validate_stage_dag(stages: Mapping[str, Mapping[str, Any]]) -> list[str]:
    if not isinstance(stages, Mapping) or not stages:
        raise GovernanceError("stages must be a non-empty mapping")
    normalized: dict[str, list[str]] = {}
    for name, stage in stages.items():
        require_nonempty_string(name, "stage name")
        value = require_mapping(stage, f"stage {name}")
        dependencies = value.get("depends_on")
        artifacts = value.get("expected_artifacts")
        if not isinstance(dependencies, list) or not all(isinstance(dep, str) for dep in dependencies):
            raise GovernanceError(f"stage {name} depends_on must be a string list")
        if not isinstance(artifacts, list) or not artifacts or not all(isinstance(path, str) and path for path in artifacts):
            raise GovernanceError(f"stage {name} requires non-empty expected_artifacts")
        normalized[name] = dependencies
    unknown = sorted({dep for deps in normalized.values() for dep in deps if dep not in normalized})
    if unknown:
        raise GovernanceError(f"stage DAG references unknown stages: {', '.join(unknown)}")
    order: list[str] = []
    unresolved = {name: set(deps) for name, deps in normalized.items()}
    while unresolved:
        ready = sorted(name for name, deps in unresolved.items() if not deps)
        if not ready:
            raise GovernanceError("stage DAG contains a cycle")
        order.extend(ready)
        for name in ready:
            del unresolved[name]
        for deps in unresolved.values():
            deps.difference_update(ready)
    return order


def _validate_retry_policy(policy: Mapping[str, Any]) -> dict[str, Any]:
    value = require_mapping(policy, "retry_policy")
    max_attempts = value.get("max_attempts")
    retryable = value.get("retryable_statuses")
    if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts < 1:
        raise GovernanceError("retry_policy.max_attempts must be a positive integer")
    if not isinstance(retryable, list) or not retryable or not all(isinstance(status, str) and status for status in retryable):
        raise GovernanceError("retry_policy.retryable_statuses must be a non-empty string list")
    return {"max_attempts": max_attempts, "retryable_statuses": sorted(set(retryable))}


def _validate_resource_estimates(estimates: Mapping[str, Any]) -> dict[str, Any]:
    value = require_mapping(estimates, "resource_estimates")
    if not value:
        raise GovernanceError("resource_estimates must not be empty")
    normalized = {}
    for key, amount in sorted(value.items()):
        require_nonempty_string(key, "resource estimate name")
        if not isinstance(amount, (int, float)) or isinstance(amount, bool) or amount < 0:
            raise GovernanceError("resource estimates must be non-negative numbers")
        normalized[key] = amount
    return normalized


def build_selection_manifest(
    *,
    dataset_version: str,
    selection_seed: str,
    split_seed: str,
    selected_items: Sequence[Mapping[str, Any]],
    resource_estimates: Mapping[str, Any],
    stages: Mapping[str, Mapping[str, Any]],
    retry_policy: Mapping[str, Any],
    environment: Mapping[str, Any],
) -> dict[str, Any]:
    """Construct a deterministic scale manifest with no implicit operational defaults."""
    require_nonempty_string(dataset_version, "dataset_version")
    require_nonempty_string(selection_seed, "selection_seed")
    require_nonempty_string(split_seed, "split_seed")
    if not selected_items:
        raise GovernanceError("selected_items must not be empty")
    items = []
    seen = set()
    for raw in selected_items:
        item = require_mapping(raw, "selected item")
        item_id = require_nonempty_string(item.get("item_id"), "item_id")
        source_id = require_nonempty_string(item.get("source_id"), "source_id")
        group_id = require_nonempty_string(item.get("group_id"), "group_id")
        split = require_nonempty_string(item.get("split"), "split")
        if item_id in seen:
            raise GovernanceError(f"duplicate selected item_id: {item_id}")
        seen.add(item_id)
        items.append({
            "item_id": item_id,
            "source_id": source_id,
            "group_id": group_id,
            "split": split,
            "geometry_sha256": require_sha256(item.get("geometry_sha256"), "geometry_sha256"),
            "dedup_sha256": require_sha256(item.get("dedup_sha256"), "dedup_sha256"),
            "license_decision_sha256": require_sha256(item.get("license_decision_sha256"), "license_decision_sha256"),
        })
    stage_order = validate_stage_dag(stages)
    body = {
        "schema_version": "cadengbench.selection-scale-manifest.v1",
        "dataset_version": dataset_version,
        "selection_seed": selection_seed,
        "split_seed": split_seed,
        "selected_items": sorted(items, key=lambda item: item["item_id"]),
        "source_counts": dict(sorted(Counter(item["source_id"] for item in items).items())),
        "resource_estimates": _validate_resource_estimates(resource_estimates),
        "stages": {name: dict(stages[name]) for name in sorted(stages)},
        "stage_order": stage_order,
        "retry_policy": _validate_retry_policy(retry_policy),
        "environment_digest": environment_digest(environment),
    }
    return {**body, "selection_manifest_sha256": sha256_json(body)}


def verify_selection_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(require_mapping(manifest, "selection manifest"))
    digest = value.pop("selection_manifest_sha256", None)
    rebuilt = build_selection_manifest(
        dataset_version=value.get("dataset_version"),
        selection_seed=value.get("selection_seed"),
        split_seed=value.get("split_seed"),
        selected_items=value.get("selected_items"),
        resource_estimates=value.get("resource_estimates"),
        stages=value.get("stages"),
        retry_policy=value.get("retry_policy"),
        environment={"precomputed_digest": value.get("environment_digest")},
    )
    # The caller may only possess the digest at verification time. Rebuild the same body
    # without inventing an environment record.
    rebuilt["environment_digest"] = value.get("environment_digest")
    expected_digest = sha256_json({key: item for key, item in rebuilt.items() if key != "selection_manifest_sha256"})
    if digest != expected_digest or value != {key: item for key, item in rebuilt.items() if key != "selection_manifest_sha256"}:
        raise GovernanceError("selection manifest is invalid or non-canonical")
    return dict(manifest)
