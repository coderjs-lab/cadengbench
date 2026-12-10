"""Canonical records and I/O for source-native selection evidence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Iterator, Mapping

from cadengbench.fusion360 import (
    EDIT_REPLAY_CONTRACT,
    INTERPRETATION_CONTRACT,
    RECONSTRUCTION_CONTRACT,
)


SCHEMA_VERSION = "cadengbench-p.selection-candidate.v1"
FUSION_OPERATION_HISTORY_TAXONOMY = "fusion360-new-body-join-cut-history.v1"
FUSION_OPERATION_TYPES = (
    "NewBodyFeatureOperation",
    "JoinFeatureOperation",
    "CutFeatureOperation",
)
FUSION_OPERATION_HISTORY_STRATA = (
    "single_new_body",
    "multi_new_body",
    "new_body_with_join",
    "new_body_with_cut",
    "new_body_with_join_and_cut",
)
# Compatibility for callers that imported the old symbol. The values now denote
# operation-history strata, not extent/profile strata.
FUSION_EDIT_STRATA = FUSION_OPERATION_HISTORY_STRATA


def classify_fusion_operation_history(operation_counts: Mapping[str, Any]) -> str:
    """Classify one supported Fusion history into exactly one operation stratum."""

    if not isinstance(operation_counts, Mapping):
        raise ValueError("Fusion operation counts must be an object")
    normalized: dict[str, int] = {}
    for key, raw_count in operation_counts.items():
        if isinstance(raw_count, bool) or not isinstance(raw_count, int):
            raise ValueError("Fusion operation counts must be non-negative integers")
        if raw_count < 0:
            raise ValueError("Fusion operation counts must be non-negative integers")
        if raw_count:
            normalized[str(key)] = raw_count
    unsupported = sorted(set(normalized) - set(FUSION_OPERATION_TYPES))
    if unsupported:
        raise ValueError(
            "Fusion operation history contains unsupported operations: "
            + ", ".join(unsupported)
        )
    new_body = normalized.get("NewBodyFeatureOperation", 0)
    joins = normalized.get("JoinFeatureOperation", 0)
    cuts = normalized.get("CutFeatureOperation", 0)
    if new_body < 1:
        raise ValueError("Fusion operation history must start from at least one new body")
    if joins and cuts:
        return "new_body_with_join_and_cut"
    if joins:
        return "new_body_with_join"
    if cuts:
        return "new_body_with_cut"
    if new_body == 1:
        return "single_new_body"
    return "multi_new_body"


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL record {line_number} is not an object: {path}")
            yield value


def atomic_write_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(value)
    if exclusive and path.exists():
        raise FileExistsError(f"refusing to replace frozen artifact: {path}")
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        temporary.write(payload)
        temporary.flush()
        os.fsync(temporary.fileno())
        temporary.close()
        if exclusive:
            try:
                os.link(temporary_path, path)
            except FileExistsError:
                raise FileExistsError(f"refusing to replace frozen artifact: {path}")
            temporary_path.unlink()
        else:
            os.replace(temporary_path, path)
    finally:
        temporary.close()
        if temporary_path.exists():
            temporary_path.unlink()


def atomic_write_jsonl(
    path: Path, records: Iterable[Mapping[str, Any]], *, exclusive: bool = False
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise FileExistsError(f"refusing to replace frozen artifact: {path}")
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        for record in records:
            temporary.write(canonical_json_bytes(dict(record)))
        temporary.flush()
        os.fsync(temporary.fileno())
        temporary.close()
        if exclusive:
            try:
                os.link(temporary_path, path)
            except FileExistsError:
                raise FileExistsError(f"refusing to replace frozen artifact: {path}")
            temporary_path.unlink()
        else:
            os.replace(temporary_path, path)
    finally:
        temporary.close()
        if temporary_path.exists():
            temporary_path.unlink()


def validate_candidate(record: Mapping[str, Any]) -> None:
    required = {
        "schema_version",
        "candidate_id",
        "source_key",
        "source_record_id",
        "source_locator",
        "source_sha256",
        "source_snapshot",
        "license_status",
        "native_metadata",
        "operation_sequence",
        "operation_histogram",
        "descriptors",
        "eligibility",
        "exact_duplicate_key",
        "near_duplicate_key",
    }
    missing = sorted(required - set(record))
    if missing:
        raise ValueError("selection candidate is missing: " + ", ".join(missing))
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError("invalid selection candidate schema_version")
    if record["source_key"] not in {"benchcad", "futurecad", "fusion360"}:
        raise ValueError("invalid candidate source_key")
    if not isinstance(record["operation_sequence"], list):
        raise ValueError("candidate operation_sequence must be an array")
    if not isinstance(record["descriptors"], dict):
        raise ValueError("candidate descriptors must be an object")
    eligibility = record["eligibility"]
    if not isinstance(eligibility, dict) or not isinstance(
        eligibility.get("eligible"), bool
    ):
        raise ValueError("candidate eligibility must contain a boolean eligible field")
    if record["source_key"] == "fusion360":
        history = record.get("fusion360_operation_history")
        if not isinstance(history, Mapping):
            raise ValueError(
                "Fusion candidate requires source-derived operation-history evidence"
            )
        if history.get("schema_version") != (
            "cadengbench-p.fusion360-operation-history.v1"
        ):
            raise ValueError("invalid Fusion operation-history schema_version")
        if history.get("taxonomy") != FUSION_OPERATION_HISTORY_TAXONOMY:
            raise ValueError("invalid Fusion operation-history taxonomy")
        if history.get("classification_state") not in {"classified", "unsupported"}:
            raise ValueError("invalid Fusion operation-history classification state")
        if not isinstance(history.get("ordered_operations"), list) or not isinstance(
            history.get("operation_counts"), Mapping
        ):
            raise ValueError("invalid Fusion ordered operation-history evidence")
        if eligibility["eligible"] and (
            history.get("classification_state") != "classified"
            or history.get("support_counts_match") is not True
        ):
            raise ValueError(
                "eligible Fusion candidate lacks classified replay-consistent "
                "operation-history evidence"
            )


def validate_selection_policy(policy: Mapping[str, Any]) -> None:
    """Reject inconsistent quota contracts before source scanning starts."""

    target = int(policy.get("target_size", 0))
    source_quotas = policy.get("source_quotas")
    if target < 1 or not isinstance(source_quotas, Mapping) or not source_quotas:
        raise ValueError(
            "selection policy requires a positive target and source quotas"
        )
    sources = set(source_quotas)
    if policy.get("schema_version") == "cadengbench-p.selection-policy.v2":
        if sources != {"benchcad", "fusion360"}:
            raise ValueError(
                "selection-policy v2 requires exactly BenchCAD and Fusion 360"
            )
        if policy.get("fusion360_require_nominal_solid_set_equivalence") is not True:
            raise ValueError(
                "selection-policy v2 requires nominal Fusion solid-set equivalence"
            )
        if policy.get("fusion360_reconstruction_contract") != RECONSTRUCTION_CONTRACT:
            raise ValueError(
                "selection-policy v2 requires the frozen Fusion reconstruction contract"
            )
        if policy.get("fusion360_interpretation_contract") != INTERPRETATION_CONTRACT:
            raise ValueError(
                "selection-policy v2 requires the frozen Fusion interpretation contract"
            )
        if policy.get("fusion360_edit_replay_contract") != EDIT_REPLAY_CONTRACT:
            raise ValueError(
                "selection-policy v2 requires the frozen bounded Fusion edit contract"
            )
        if "fusion360_replay_contract" in policy:
            raise ValueError(
                "selection-policy v2 contains a superseded replay-contract key"
            )
        if "fusion360_require_lossless_geometry_qualification" in policy:
            raise ValueError("selection-policy v2 contains a superseded lossless claim")
        reserve_counts = policy.get("materialization_reserves_per_slot")
        if not isinstance(reserve_counts, Mapping) or set(reserve_counts) != sources:
            raise ValueError(
                "selection-policy v2 requires reserve counts for both sources"
            )
        if any(int(reserve_counts[source]) != 0 for source in sources):
            raise ValueError(
                "selection-policy v2 forbids post-selection candidate substitution"
            )
        if policy.get("materialization_reserve_compatibility") != (
            "disabled_after_runtime_preselection_qualification_v1"
        ):
            raise ValueError(
                "selection-policy v2 requires disabled materialization reserves"
            )
        if policy.get("admission_qualification_contract") != (
            "deterministic_runtime_preselection_v5"
        ):
            raise ValueError(
                "selection-policy v2 requires deterministic runtime preselection "
                "qualification"
            )
        if policy.get("materialization_failure_policy") != (
            "retry_same_frozen_candidate_no_substitution_v1"
        ):
            raise ValueError(
                "selection-policy v2 requires same-candidate materialization retry"
            )
    if sum(int(value) for value in source_quotas.values()) != target:
        raise ValueError("source quotas do not sum to target_size")
    for section in (
        "complexity_quotas",
        "source_stratum_quotas",
        "challenge_overlay_quotas",
    ):
        value = policy.get(section)
        if not isinstance(value, Mapping) or set(value) != sources:
            raise ValueError(f"{section} source set does not match source_quotas")
    split_quotas = policy.get("split_quotas")
    if not isinstance(split_quotas, Mapping) or set(split_quotas) != {
        "development",
        "frozen_evaluation",
    }:
        raise ValueError("split_quotas must define development and frozen_evaluation")
    for split, quotas in split_quotas.items():
        if not isinstance(quotas, Mapping) or set(quotas) != sources:
            raise ValueError(f"{split} split source set does not match source_quotas")
    for source in sorted(sources):
        source_quota = int(source_quotas[source])
        complexity = policy["complexity_quotas"][source]
        if not isinstance(complexity, Mapping) or set(complexity) != {
            "easy",
            "medium",
            "hard",
        }:
            raise ValueError(f"{source} complexity quotas must define easy/medium/hard")
        if sum(int(value) for value in complexity.values()) != source_quota:
            raise ValueError(
                f"{source} complexity quotas do not sum to its source quota"
            )
        split_total = sum(int(split_quotas[split][source]) for split in split_quotas)
        if split_total != source_quota:
            raise ValueError(f"{source} split quotas do not sum to its source quota")
        if int(policy["challenge_overlay_quotas"][source]) > int(
            split_quotas["frozen_evaluation"][source]
        ):
            raise ValueError(f"{source} challenge overlay exceeds frozen evaluation")
        strata = policy["source_stratum_quotas"][source]
        if source == "benchcad":
            required = {
                "mode",
                "source_family_count",
                "expected_family_count",
                "family_eligibility_contract",
                "rejection_class_policy",
                "runtime_ineligible_families",
                "minimum_items_per_family",
                "preferred_items_per_family",
                "family_quota_algorithm",
                "complexity_balance",
                "cover_all_nonempty_family_complexity_cells",
            }
            if not isinstance(strata, Mapping) or not required.issubset(strata):
                raise ValueError("BenchCAD stratum policy is incomplete")
            source_families = int(strata["source_family_count"])
            families = int(strata["expected_family_count"])
            minimum = int(strata["minimum_items_per_family"])
            preferred = int(strata["preferred_items_per_family"])
            exclusions = strata["runtime_ineligible_families"]
            if strata["mode"] != "all_runtime_qualified_families_capped_balanced":
                raise ValueError("BenchCAD family allocation mode is not frozen")
            if (
                strata["family_eligibility_contract"]
                != "executable_nominal_valid_step_roundtrip_and_two_sided_edit_v1"
            ):
                raise ValueError("BenchCAD family eligibility contract is not frozen")
            if strata["rejection_class_policy"] != (
                "observed_nonempty_subset_of_declared_allowed_classes_v1"
            ):
                raise ValueError(
                    "BenchCAD runtime rejection-class policy is not frozen"
                )
            if not isinstance(exclusions, Mapping) or any(
                not isinstance(family, str)
                or not family
                or not isinstance(reasons, list)
                or not reasons
                or any(not isinstance(reason, str) or not reason for reason in reasons)
                for family, reasons in exclusions.items()
            ):
                raise ValueError("BenchCAD runtime-ineligible families are invalid")
            if source_families != families + len(exclusions):
                raise ValueError(
                    "BenchCAD source, eligible, and excluded family counts disagree"
                )
            if strata["family_quota_algorithm"] != "capped_waterfill_v1":
                raise ValueError("BenchCAD family quota algorithm is not frozen")
            if strata["complexity_balance"] != "global_exact":
                raise ValueError("BenchCAD complexity balance must be globally exact")
            if strata["cover_all_nonempty_family_complexity_cells"] is not True:
                raise ValueError(
                    "BenchCAD must cover every nonempty family/complexity cell"
                )
            if (
                source_families <= 0
                or families <= 0
                or minimum <= 0
                or preferred < minimum
            ):
                raise ValueError("BenchCAD family allocation bounds are invalid")
            if families * minimum > source_quota:
                raise ValueError(
                    "BenchCAD minimum family coverage exceeds its source quota"
                )
            if not (
                families * (preferred - 1) < source_quota
                and source_quota <= families * preferred
            ):
                raise ValueError(
                    "BenchCAD preferred family allocation must be the ceiling average"
                )
        elif source == "fusion360":
            required = {
                "mode",
                "expected_strata",
                "minimum_items_per_stratum",
                "stratum_quota_algorithm",
                "allocation_objective",
                "complexity_balance",
                "cover_all_nonempty_stratum_complexity_cells",
                "operation_history_taxonomy",
                "required_operation_types",
            }
            if not isinstance(strata, Mapping) or not required.issubset(strata):
                raise ValueError("Fusion stratum policy is incomplete")
            expected_strata = strata["expected_strata"]
            if (
                not isinstance(expected_strata, list)
                or not expected_strata
                or any(
                    not isinstance(value, str) or not value for value in expected_strata
                )
                or len(set(expected_strata)) != len(expected_strata)
            ):
                raise ValueError("Fusion expected strata are invalid")
            if tuple(expected_strata) != FUSION_OPERATION_HISTORY_STRATA:
                raise ValueError(
                    "Fusion expected strata must match the frozen operation-history strata"
                )
            minimum = int(strata["minimum_items_per_stratum"])
            if strata["mode"] != "all_operation_history_strata_capacity_aware":
                raise ValueError("Fusion stratum allocation mode is not frozen")
            if strata["stratum_quota_algorithm"] != "convex_min_cost_flow_v1":
                raise ValueError("Fusion stratum quota algorithm is not frozen")
            if strata["allocation_objective"] != (
                "minimum_convex_imbalance_subject_to_capacity_and_complexity"
            ):
                raise ValueError("Fusion stratum allocation objective is not frozen")
            if strata["complexity_balance"] != "global_exact":
                raise ValueError("Fusion complexity balance must be globally exact")
            if strata["cover_all_nonempty_stratum_complexity_cells"] is not True:
                raise ValueError(
                    "Fusion must cover every nonempty stratum/complexity cell"
                )
            if strata["operation_history_taxonomy"] != (
                FUSION_OPERATION_HISTORY_TAXONOMY
            ):
                raise ValueError("Fusion operation-history taxonomy is not frozen")
            required_operations = strata["required_operation_types"]
            if (
                not isinstance(required_operations, list)
                or tuple(required_operations) != FUSION_OPERATION_TYPES
            ):
                raise ValueError("Fusion required operation types are not frozen")
            if "preferred_items_per_stratum" in strata:
                raise ValueError(
                    "Fusion capacity-aware policy must not encode infeasible fixed "
                    "preferred stratum quotas"
                )
            if minimum <= 0:
                raise ValueError("Fusion stratum allocation bounds are invalid")
            if len(expected_strata) * minimum > source_quota:
                raise ValueError(
                    "Fusion minimum stratum coverage exceeds its source quota"
                )
        elif (
            not isinstance(strata, Mapping)
            or sum(int(value) for value in strata.values()) != source_quota
        ):
            raise ValueError(f"{source} stratum quotas do not sum to its source quota")
    if policy.get("allow_llm_selection_features") is not False:
        raise ValueError(
            "production selection must prohibit LLM-derived selection features"
        )
