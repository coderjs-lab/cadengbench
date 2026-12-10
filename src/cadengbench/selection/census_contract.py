"""Cryptographic provenance for reusable pre-annotation source censuses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .model import (
    atomic_write_json,
    read_jsonl,
    sha256_file,
    sha256_json,
)
from .source_content import verify_source_content_inventory


SCHEMA_VERSION = "cadengbench-p.candidate-census-contract.v1"
DEFAULT_CODE_INPUTS = (
    "src/cadengbench/cadquery_ast.py",
    "src/cadengbench/selection/census.py",
    "src/cadengbench/selection/census_contract.py",
    "src/cadengbench/selection/model.py",
    "src/cadengbench/selection/selector.py",
    "src/cadengbench/selection/source_content.py",
    "src/cadengbench/fusion360/__init__.py",
    "src/cadengbench/fusion360/_worker.py",
    "src/cadengbench/fusion360/replay.py",
    "scripts/datasets/build_cadengbench_p_1800_selection.py",
    "scripts/hpc/stage_cadengbench_p_sources.py",
)


def _stable_write(path: Path, value: Mapping[str, Any]) -> None:
    if path.is_file():
        observed = json.loads(path.read_text(encoding="utf-8"))
        if observed != value:
            raise FileExistsError(f"refusing to replace changed census contract: {path}")
        return
    atomic_write_json(path, value, exclusive=True)


def build_generation_contract(
    *,
    repo_root: Path,
    policy_path: Path,
    source_staging_manifest_path: Path | None,
    source_roots: Mapping[str, Path | None],
    source_snapshots: Mapping[str, str | None],
    license_statuses: Mapping[str, str],
    enabled_sources: Sequence[str],
    code_inputs: Sequence[str] = DEFAULT_CODE_INPUTS,
) -> dict[str, Any]:
    """Describe every mutable input that can change census or selection semantics."""

    root = repo_root.resolve()
    policy = policy_path.resolve()
    if not policy.is_file():
        raise FileNotFoundError(f"selection policy is missing: {policy}")
    sources: dict[str, dict[str, Any]] = {}
    for source in sorted(enabled_sources):
        source_root = source_roots.get(source)
        snapshot = source_snapshots.get(source)
        license_status = license_statuses.get(source)
        if source_root is None or snapshot is None or license_status is None:
            raise ValueError(f"incomplete census generation identity for {source}")
        resolved_root = source_root.resolve()
        if not resolved_root.is_dir():
            raise FileNotFoundError(f"{source} root is missing: {resolved_root}")
        sources[source] = {
            "root": resolved_root.as_posix(),
            "snapshot": str(snapshot),
            "license_status": str(license_status),
        }

    code_files: list[dict[str, str]] = []
    for relative in code_inputs:
        path = (root / relative).resolve()
        try:
            normalized = path.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError(f"census code input escapes repository: {relative}") from exc
        if not path.is_file():
            raise FileNotFoundError(f"census code input is missing: {path}")
        code_files.append({"path": normalized, "sha256": sha256_file(path)})

    source_manifest: dict[str, Any] | None = None
    if source_staging_manifest_path is not None:
        manifest_path = source_staging_manifest_path.resolve()
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"source staging manifest is missing: {manifest_path}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != "cadengbench-p.hpc-source-staging.v3":
            raise ValueError("source staging manifest lacks byte-level provenance")
        manifest_sources = manifest.get("sources")
        if not isinstance(manifest_sources, Mapping):
            raise ValueError("source staging manifest lacks source records")
        content_identities: dict[str, dict[str, Any]] = {}
        for source in sorted(enabled_sources):
            raw = manifest_sources.get(source)
            if not isinstance(raw, Mapping):
                raise ValueError(f"source staging manifest lacks {source}")
            content_path_raw = raw.get("content_inventory_path")
            if not isinstance(content_path_raw, str):
                raise ValueError(f"{source} lacks a content inventory")
            content_path = Path(content_path_raw).resolve()
            if not content_path.is_file():
                raise FileNotFoundError(
                    f"{source} content inventory is missing: {content_path}"
                )
            if raw.get("content_inventory_sha256") != sha256_file(content_path):
                raise ValueError(f"{source} content inventory file changed")
            inventory = verify_source_content_inventory(
                content_path,
                source_key=source,
                root=source_roots[source],  # type: ignore[arg-type]
                verify_live_tree=True,
            )
            if raw.get("content_tree_sha256") != inventory["content_tree_sha256"]:
                raise ValueError(f"{source} content tree identity mismatch")
            content_identities[source] = {
                "inventory_path": content_path.as_posix(),
                "inventory_sha256": sha256_file(content_path),
                "content_tree_sha256": inventory["content_tree_sha256"],
                "file_count": inventory["file_count"],
                "total_bytes": inventory["total_bytes"],
            }
        source_manifest = {
            "path": manifest_path.as_posix(),
            "sha256": sha256_file(manifest_path),
            "content_identities": content_identities,
        }

    body = {
        "schema_version": "cadengbench-p.census-generation-contract.v1",
        "enabled_sources": sorted(enabled_sources),
        "sources": sources,
        "policy": {"path": policy.as_posix(), "sha256": sha256_file(policy)},
        "source_staging_manifest": source_manifest,
        "code_inputs": code_files,
    }
    return {**body, "generation_sha256": sha256_json(body)}


def seal_census_contract(
    *,
    contract_path: Path,
    census_path: Path,
    generation: Mapping[str, Any],
    candidate_count: int,
) -> dict[str, Any]:
    if candidate_count < 1:
        raise ValueError("candidate census must contain at least one record")
    census = census_path.resolve()
    if not census.is_file():
        raise FileNotFoundError(f"candidate census is missing: {census}")
    body = {
        "schema_version": SCHEMA_VERSION,
        "census_path": census.as_posix(),
        "census_sha256": sha256_file(census),
        "candidate_count": candidate_count,
        "generation": dict(generation),
    }
    value = {**body, "contract_sha256": sha256_json(body)}
    verify_census_contract_integrity(value, census_path=census)
    _stable_write(contract_path, value)
    return value


def verify_census_contract_integrity(
    value_or_path: Mapping[str, Any] | Path,
    *,
    census_path: Path | None = None,
) -> dict[str, Any]:
    if isinstance(value_or_path, Path):
        value = json.loads(value_or_path.read_text(encoding="utf-8"))
    else:
        value = dict(value_or_path)
    if value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("invalid candidate census contract schema")
    recorded = value.get("contract_sha256")
    body = {key: child for key, child in value.items() if key != "contract_sha256"}
    if recorded != sha256_json(body):
        raise ValueError("candidate census contract digest mismatch")
    generation = value.get("generation")
    if not isinstance(generation, Mapping):
        raise ValueError("candidate census contract lacks generation provenance")
    generation_body = {
        key: child for key, child in generation.items() if key != "generation_sha256"
    }
    if generation.get("generation_sha256") != sha256_json(generation_body):
        raise ValueError("candidate census generation digest mismatch")

    recorded_path = Path(str(value.get("census_path", ""))).resolve()
    expected_path = census_path.resolve() if census_path is not None else recorded_path
    if recorded_path != expected_path:
        raise ValueError("candidate census contract binds a different census path")
    if not expected_path.is_file():
        raise FileNotFoundError(f"candidate census is missing: {expected_path}")
    if value.get("census_sha256") != sha256_file(expected_path):
        raise ValueError("candidate census changed after its contract was sealed")
    observed_count = sum(1 for _ in read_jsonl(expected_path))
    if value.get("candidate_count") != observed_count:
        raise ValueError("candidate census count differs from its contract")
    return value


def verify_reusable_census(
    *,
    contract_path: Path,
    census_path: Path,
    expected_generation: Mapping[str, Any],
) -> dict[str, Any]:
    if not contract_path.is_file():
        raise FileNotFoundError(
            f"reusable census lacks its generation contract: {contract_path}"
        )
    value = verify_census_contract_integrity(
        contract_path,
        census_path=census_path,
    )
    if value["generation"] != dict(expected_generation):
        raise ValueError(
            "reusable census generation inputs differ from the current source, "
            "policy, or code contract"
        )
    return value
