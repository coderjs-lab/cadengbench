"""Deterministically align orientation-free candidate families to L3 source frames."""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cadengbench.pipeline.io import read_json, sha256_file, write_json

from .reference_bank import unique_schedule_assignments


ALIGNMENT_SCHEMA = "cadengbench-p.l3-family-alignment.v3"


def _rotation_group() -> list[np.ndarray]:
    matrices: list[np.ndarray] = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            matrix = np.zeros((3, 3), dtype=float)
            for row, column in enumerate(permutation):
                matrix[row, column] = signs[row]
            if round(float(np.linalg.det(matrix))) == 1:
                matrices.append(matrix)
    return sorted(matrices, key=lambda value: tuple(value.reshape(-1)))


RIGHT_HANDED_AXIS_TRANSFORMS = tuple(_rotation_group())


def _shape_and_points(path: Path, *, tolerance_mm: float, maximum_points: int):
    import cadquery as cq

    shape = cq.importers.importStep(str(path)).val()
    vertices, _ = shape.tessellate(tolerance_mm)
    points = np.asarray(
        [[value.x, value.y, value.z] for value in vertices], dtype=float
    )
    if len(points) < 4 or not np.isfinite(points).all():
        raise ValueError(f"STEP tessellation is insufficient for alignment: {path}")
    if len(points) > maximum_points:
        indices = np.linspace(0, len(points) - 1, maximum_points, dtype=int)
        points = points[indices]
    return shape, points


def _symmetric_distance(source: np.ndarray, candidate: np.ndarray) -> float:
    from scipy.spatial import cKDTree

    source_tree = cKDTree(source)
    candidate_tree = cKDTree(candidate)
    candidate_to_source = source_tree.query(candidate, workers=1)[0]
    source_to_candidate = candidate_tree.query(source, workers=1)[0]
    return float(
        max(
            np.percentile(candidate_to_source, 95.0),
            np.percentile(source_to_candidate, 95.0),
        )
    )


def _proper_rotation(moving: np.ndarray, target: np.ndarray) -> np.ndarray:
    covariance = moving.T @ target
    left, _, right_transpose = np.linalg.svd(covariance)
    rotation = right_transpose.T @ left.T
    if np.linalg.det(rotation) < 0.0:
        right_transpose[-1, :] *= -1.0
        rotation = right_transpose.T @ left.T
    return rotation


def _refine_rotation(
    source: np.ndarray,
    candidate: np.ndarray,
    initial_rotation: np.ndarray,
    *,
    maximum_iterations: int = 30,
) -> tuple[np.ndarray, int]:
    from scipy.spatial import cKDTree

    source_tree = cKDTree(source)
    rotation = initial_rotation
    for iteration in range(1, maximum_iterations + 1):
        transformed = candidate @ rotation.T
        candidate_distances, source_indices = source_tree.query(
            transformed, workers=1
        )
        candidate_tree = cKDTree(transformed)
        source_distances, candidate_indices = candidate_tree.query(
            source, workers=1
        )
        candidate_limit = float(np.percentile(candidate_distances, 90.0))
        source_limit = float(np.percentile(source_distances, 90.0))
        candidate_mask = candidate_distances <= candidate_limit
        source_mask = source_distances <= source_limit
        moving = np.concatenate(
            (
                candidate[candidate_mask],
                candidate[candidate_indices[source_mask]],
            )
        )
        target = np.concatenate(
            (
                source[source_indices[candidate_mask]],
                source[source_mask],
            )
        )
        refined = _proper_rotation(moving, target)
        if float(np.linalg.norm(refined - rotation)) <= 1e-10:
            return refined, iteration
        rotation = refined
    return rotation, maximum_iterations


def select_family_transform(
    reference_step: Path,
    candidate_step: Path,
    *,
    tolerance_mm: float = 0.15,
    maximum_points: int = 5000,
) -> dict[str, Any]:
    """Select one deterministic proper-rigid transform using nominal geometry."""

    _, source = _shape_and_points(
        reference_step, tolerance_mm=tolerance_mm, maximum_points=maximum_points
    )
    _, candidate = _shape_and_points(
        candidate_step, tolerance_mm=tolerance_mm, maximum_points=maximum_points
    )
    source_center = np.mean(source, axis=0)
    candidate_center = np.mean(candidate, axis=0)
    source_centered = source - source_center
    candidate_centered = candidate - candidate_center
    source_diagonal = float(np.linalg.norm(np.ptp(source, axis=0)))
    if not math.isfinite(source_diagonal) or source_diagonal <= 0.0:
        raise ValueError("reference tessellation has a degenerate bounding box")

    rotations: dict[tuple[float, ...], tuple[np.ndarray, int]] = {}
    for initial_rotation in RIGHT_HANDED_AXIS_TRANSFORMS:
        refined, iterations = _refine_rotation(
            source_centered,
            candidate_centered,
            initial_rotation,
        )
        for rotation, count in ((initial_rotation, 0), (refined, iterations)):
            key = tuple(float(value) for value in np.round(rotation, 12).reshape(-1))
            rotations[key] = (rotation, count)

    source_extents = np.ptp(source, axis=0)
    scored: list[
        tuple[
            float,
            float,
            float,
            tuple[float, ...],
            np.ndarray,
            np.ndarray,
            int,
        ]
    ] = []
    for key, (rotation, iterations) in rotations.items():
        translation = source_center - rotation @ candidate_center
        transformed = candidate_centered @ rotation.T + source_center
        surface_score = _symmetric_distance(source, transformed) / source_diagonal
        extent_score = float(
            np.max(np.abs(np.ptp(transformed, axis=0) - source_extents))
            / source_diagonal
        )
        objective = surface_score + extent_score
        scored.append(
            (
                objective,
                extent_score,
                surface_score,
                key,
                rotation,
                translation,
                iterations,
            )
        )
    scored.sort(key=lambda value: (value[0], value[1], value[2], value[3]))
    (
        best_objective,
        best_extent_score,
        best_surface_score,
        _,
        rotation,
        translation,
        iterations,
    ) = scored[0]
    tie_tolerance = max(1e-9, best_objective * 1e-6)
    tied = sum(
        abs(record[0] - best_objective) <= tie_tolerance for record in scored
    )
    return {
        "method": (
            "nominal_surface_p95_plus_bbox_extent_over_24_axis_seeded_"
            "proper_rigid_icp_v3"
        ),
        "rotation": rotation.tolist(),
        "translation_mm": translation.tolist(),
        "normalized_alignment_residual": best_surface_score,
        "normalized_bbox_extent_residual": best_extent_score,
        "normalized_alignment_objective": best_objective,
        "equivalent_best_transform_count": tied,
        "ambiguity_status": "unique" if tied == 1 else "geometrically_tied",
        "tessellation_tolerance_mm": tolerance_mm,
        "maximum_points_per_shape": maximum_points,
        "initial_transform_count": len(RIGHT_HANDED_AXIS_TRANSFORMS),
        "refined_transform_count": len(rotations),
        "selected_refinement_iterations": iterations,
        "candidate_repaired": False,
    }


def apply_transform(
    source_step: Path,
    output_step: Path,
    *,
    rotation: Sequence[Sequence[float]],
    translation_mm: Sequence[float],
) -> None:
    import cadquery as cq
    from OCP.gp import gp_Trsf

    if len(rotation) != 3 or any(len(row) != 3 for row in rotation):
        raise ValueError("alignment rotation must be 3x3")
    if len(translation_mm) != 3:
        raise ValueError("alignment translation must have three components")
    values = [
        *map(float, rotation[0]),
        float(translation_mm[0]),
        *map(float, rotation[1]),
        float(translation_mm[1]),
        *map(float, rotation[2]),
        float(translation_mm[2]),
    ]
    transformation = gp_Trsf()
    transformation.SetValues(*values)
    matrix = cq.Matrix(transformation)
    shape = cq.importers.importStep(str(source_step)).val()
    transformed = shape.transformShape(matrix)
    output_step.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(transformed, str(output_step), exportType="STEP")


def _variant_status_and_path(
    *, item_run: Path, l2: Mapping[str, Any], variant_id: str
) -> tuple[str, Path | None, str | None]:
    if variant_id == "nominal":
        path = item_run / "l0/candidate.step"
        return (
            "passed" if path.is_file() else "not_reached",
            path if path.is_file() else None,
            None,
        )
    replay = (l2.get("artifacts") or {}).get("replay") or {}
    for record in replay.get("variants") or []:
        variant = record.get("variant") or {}
        record_variant_id = record.get("variant_id") or variant.get("variant_id")
        if str(record_variant_id) != variant_id:
            continue
        statuses = [
            (record.get("execution") or {}).get("status"),
            (record.get("l0") or {}).get("status"),
        ]
        path = item_run / "l2/variants" / variant_id / "candidate.step"
        ready = all(value == "passed" for value in statuses) and path.is_file()
        return (
            "passed" if ready else "not_reached",
            path if path.is_file() else None,
            (record.get("execution") or {}).get("fingerprint"),
        )
    return "not_reached", None, None


def align_candidate_families(
    *,
    l02_run: Path,
    reference_bank_path: Path,
    output_root: Path,
    item_ids: Sequence[str] | None = None,
    tolerance_mm: float = 0.15,
    maximum_points: int = 5000,
) -> dict[str, Any]:
    bank = read_json(reference_bank_path)
    bank_items = {record["item_id"]: record for record in bank.get("items") or []}
    selected = list(item_ids) if item_ids is not None else sorted(bank_items)
    output_root.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for item_id in selected:
        if bank_items[item_id].get("status") != "ready":
            items.append(
                {
                    "item_id": item_id,
                    "status": bank_items[item_id].get("status", "blocked"),
                    "reason": bank_items[item_id].get("reason"),
                    "variants": [],
                }
            )
            continue
        item_run = l02_run / "items" / item_id
        l2 = read_json(item_run / "l2.json")
        groups = unique_schedule_assignments(l2)
        references = {
            json_key(record["assignments"]): record
            for record in bank_items[item_id]["references"]
        }
        nominal_group = next(
            group
            for group in groups
            if any(member["variant_id"] == "nominal" for member in group["memberships"])
        )
        nominal_reference = Path(
            references[json_key(nominal_group["assignments"])]["step_path"]
        )
        nominal_candidate = item_run / "l0/candidate.step"
        if not nominal_candidate.is_file():
            items.append(
                {
                    "item_id": item_id,
                    "status": "not_reached",
                    "reason": "nominal_candidate_missing",
                    "variants": [],
                }
            )
            continue
        transform = select_family_transform(
            nominal_reference,
            nominal_candidate,
            tolerance_mm=tolerance_mm,
            maximum_points=maximum_points,
        )
        variants: list[dict[str, Any]] = []
        for group in groups:
            source_paths: list[Path] = []
            statuses: list[str] = []
            fingerprints: list[str | None] = []
            for membership in group["memberships"]:
                status, path, fingerprint = _variant_status_and_path(
                    item_run=item_run,
                    l2=l2,
                    variant_id=membership["variant_id"],
                )
                statuses.append(status)
                if path is not None:
                    source_paths.append(path)
                    fingerprints.append(fingerprint)
            unique_hashes = {sha256_file(path) for path in source_paths}
            complete_fingerprints = [value for value in fingerprints if value]
            semantically_identical = (
                len(complete_fingerprints) == len(source_paths)
                and len(set(complete_fingerprints)) <= 1
            )
            if len(unique_hashes) > 1 and not semantically_identical:
                raise ValueError(
                    f"duplicate assignment produced different candidate geometry: {item_id}"
                )
            aligned_path: Path | None = None
            if source_paths and any(status == "passed" for status in statuses):
                aligned_path = (
                    output_root
                    / "items"
                    / item_id
                    / group["reference_id"]
                    / "candidate.source_frame.step"
                )
                apply_transform(
                    source_paths[0],
                    aligned_path,
                    rotation=transform["rotation"],
                    translation_mm=transform["translation_mm"],
                )
            variants.append(
                {
                    **group,
                    "upstream_status": "passed" if aligned_path else "not_reached",
                    "source_candidate_step_path": str(source_paths[0].resolve())
                    if source_paths
                    else None,
                    "aligned_candidate_step_path": str(aligned_path.resolve())
                    if aligned_path
                    else None,
                    "aligned_candidate_step_sha256": sha256_file(aligned_path)
                    if aligned_path
                    else None,
                }
            )
        items.append(
            {
                "item_id": item_id,
                "status": "ready",
                "transform": transform,
                "variants": variants,
            }
        )
    manifest = {
        "schema_version": ALIGNMENT_SCHEMA,
        "source_l02_run": str(l02_run.resolve()),
        "reference_bank_path": str(reference_bank_path.resolve()),
        "item_count": len(items),
        "items": items,
    }
    write_json(output_root / "manifest.json", manifest)
    return manifest


def json_key(assignments: Mapping[str, Any]) -> str:
    return json.dumps(
        {str(key): float(value) for key, value in sorted(assignments.items())},
        sort_keys=True,
        separators=(",", ":"),
    )
