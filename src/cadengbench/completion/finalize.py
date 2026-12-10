"""Write-once v2 release sealing over the aggregate release tree."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json
import jsonschema

from cadengbench.governance import (
    build_completion_manifest,
    evaluate_release_gate,
    verify_completion_manifest,
    write_completion_manifest_immutable,
)
from cadengbench.pipeline.config import PipelineConfig
from cadengbench.pipeline.io import (
    read_json,
    relative_posix,
    sha256_file,
    sha256_json,
)


def _readiness_evidence(config: PipelineConfig) -> list[dict[str, Any]]:
    """Hash every governance record used to decide release readiness.

    These records deliberately live outside the release tree, so the raw artifact
    manifest cannot protect them. The v2 completion manifest commits this exact
    inventory and re-finalization compares it against the write-once seal.
    """
    governance_root = config.output_root / "governance" / "v2"
    required = [
        ("selection_manifest", governance_root / "selection_manifest.raw.json"),
        ("release_gate", governance_root / "release_gate.json"),
        ("duplicate_report", governance_root / "duplicate_report.json"),
        ("leakage_report", governance_root / "leakage_report.json"),
        ("split_manifest", governance_root / "split_manifest.json"),
        ("preflight_summary", governance_root / "preflight_summary.json"),
        ("scale_manifest", governance_root / "scale_manifest.json"),
        ("validation_summary", config.output_root / "reports" / "validation_summary.json"),
    ]
    preannotation = governance_root / "preannotation_selection_evidence.json"
    if preannotation.is_file():
        required.append(("preannotation_selection", preannotation))
    elif config.completion.get("preannotation_selection_required", False):
        raise RuntimeError("production completion requires frozen pre-annotation evidence")
    license_root = governance_root / "licenses"
    for item in config.items:
        required.extend(
            [
                ("license_decision", license_root / f"{item.item_id}.raw.json"),
                ("license_decision", license_root / f"{item.item_id}.json"),
            ]
        )

    evidence = []
    for evidence_type, path in required:
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"missing or unsafe readiness evidence: {path}")
        evidence.append(
            {
                "evidence_type": evidence_type,
                "path": relative_posix(path, config.repo_root),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    return sorted(evidence, key=lambda record: record["path"])


def _readiness_evidence_details(evidence: list[dict[str, Any]]) -> str:
    return json.dumps(
        evidence,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _verify_sealed_readiness_evidence(
    manifest: dict[str, Any], evidence_details: str
) -> None:
    gates = manifest.get("gate_results")
    if not isinstance(gates, list):
        raise RuntimeError("existing v2 completion seal has no readiness evidence")
    sealed_details = next(
        (
            gate.get("details")
            for gate in gates
            if isinstance(gate, dict)
            and gate.get("gate_id") == "readiness_evidence_integrity"
        ),
        None,
    )
    if sealed_details != evidence_details:
        raise RuntimeError("sealed readiness evidence differs from completion manifest")


def seal_completion_release(config: PipelineConfig) -> list[Path]:
    if not config.is_completion_profile:
        return []
    release_root = config.output_root / "release"
    selection_path = (
        config.output_root
        / "governance"
        / "v2"
        / "selection_manifest.raw.json"
    )
    if not selection_path.is_file():
        raise RuntimeError("v2 finalize requires governance preflight selection manifest")
    selection = read_json(selection_path)
    expected = sorted(
        path.relative_to(release_root).as_posix()
        for path in release_root.rglob("*")
        if path.is_file()
    )
    raw_manifest = build_completion_manifest(release_root, selection, expected)
    governance_root = config.output_root / "governance" / "v2"
    raw_path = governance_root / "completion_manifest.raw.json"
    if raw_path.is_file():
        existing = read_json(raw_path)
        verify_completion_manifest(release_root, existing)
        if existing != raw_manifest:
            raise RuntimeError("existing raw completion seal differs from current release")
    else:
        write_completion_manifest_immutable(raw_path, raw_manifest)
    readiness_evidence = _readiness_evidence(config)
    readiness_evidence_details = _readiness_evidence_details(readiness_evidence)
    output = governance_root / "completion_manifest.json"
    if output.is_file():
        _verify_sealed_readiness_evidence(
            read_json(output), readiness_evidence_details
        )
    marker_records = []
    for stage in config.stages:
        for item in config.items:
            marker = config.output_root / "state" / stage / item.item_id / "_SUCCESS.json"
            if not marker.is_file():
                raise RuntimeError(f"missing final stage marker: {stage}/{item.item_id}")
            marker_records.append(
                {
                    "stage_id": f"{stage}:{item.item_id}",
                    "status": "complete",
                    "marker_sha256": sha256_file(marker),
                }
            )
    validation = read_json(config.output_root / "reports" / "validation_summary.json")
    release_gate = read_json(
        config.output_root / "governance" / "v2" / "release_gate.json"
    )
    license_root = config.output_root / "governance" / "v2" / "licenses"
    license_decisions = [
        read_json(license_root / f"{item.item_id}.raw.json")
        for item in config.items
    ]
    recomputed_release_gate = evaluate_release_gate("sealed", license_decisions)
    if release_gate != recomputed_release_gate:
        raise RuntimeError("release gate differs from independently verified license decisions")
    body: dict[str, Any] = {
        "schema_version": "cadengbench-p.completion-manifest.v2",
        "record_type": "completion_manifest",
        "manifest_id": f"{config.run_id}:completion:v2",
        "dataset_version": config.dataset_version,
        "selection_manifest_sha256": selection["selection_manifest_sha256"],
        "artifact_root": relative_posix(release_root, config.repo_root),
        "expected_artifacts": expected,
        "artifacts": raw_manifest["artifact_manifest"],
        "item_count": len(config.items),
        "stage_markers": marker_records,
        "gate_results": [
            {
                "gate_id": "construction_validation",
                "status": "pass" if validation["status"] == "ready" else "fail",
                "errors": validation["error_count"],
                "warnings": validation["warning_count"],
                "details": "All item-level deterministic construction gates.",
            },
            {
                "gate_id": "redistribution_license",
                "status": "warning" if release_gate["status"] != "allowed" else "pass",
                "errors": 0,
                "warnings": 1 if release_gate["status"] != "allowed" else 0,
                "details": "Pilot may remain sealed even when redistribution is not cleared.",
            },
            {
                "gate_id": "readiness_evidence_integrity",
                "status": "pass",
                "errors": 0,
                "warnings": 0,
                "details": readiness_evidence_details,
            },
        ],
        "readiness_status": "complete" if validation["status"] == "ready" else "incomplete",
        "immutable": True,
    }
    manifest_v2 = {
        **body,
        "completion_manifest_sha256": sha256_json(body),
    }
    schema = read_json(
        config.repo_root / "schemas" / "cadengbench_p_completion_manifest_v2.schema.json"
    )
    errors = sorted(
        jsonschema.Draft202012Validator(schema).iter_errors(manifest_v2),
        key=lambda error: list(error.path),
    )
    if errors:
        raise ValueError("invalid v2 completion manifest: " + "; ".join(error.message for error in errors))
    if output.is_file():
        existing = read_json(output)
        if existing != manifest_v2:
            raise RuntimeError("existing v2 completion seal differs from current release")
    else:
        write_completion_manifest_immutable(output, manifest_v2)
    return [raw_path, output]
