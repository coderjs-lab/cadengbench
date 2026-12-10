"""Quota-constrained, diversity-driven selection and split freezing."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .model import (
    FUSION_OPERATION_HISTORY_STRATA,
    FUSION_OPERATION_HISTORY_TAXONOMY,
    atomic_write_json,
    atomic_write_jsonl,
    classify_fusion_operation_history,
    read_jsonl,
    sha256_file,
    sha256_json,
    validate_candidate,
    validate_selection_policy,
)


COMPLEXITY_LEVELS = ("easy", "medium", "hard")


def _stable_rank(seed: str, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def _assert_unique_candidate_ids(records: Sequence[Mapping[str, Any]]) -> None:
    counts = Counter(str(value.get("candidate_id")) for value in records)
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(
            "source census contains duplicate candidate IDs: "
            + ", ".join(duplicates[:20])
        )


def _write_stable_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise FileExistsError(
                f"refusing to replace changed selection artifact: {path}"
            )
        return
    atomic_write_json(path, value, exclusive=True)


def _write_stable_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    expected = [dict(value) for value in records]
    if path.is_file():
        if list(read_jsonl(path)) != expected:
            raise FileExistsError(
                f"refusing to replace changed selection artifact: {path}"
            )
        return
    atomic_write_jsonl(path, expected, exclusive=True)


def _rank_percentiles(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return array
    order = np.argsort(array, kind="mergesort")
    result = np.empty(len(array), dtype=np.float64)
    if len(array) == 1:
        result[0] = 0.5
        return result
    sorted_values = array[order]
    start = 0
    while start < len(array):
        end = start + 1
        while end < len(array) and sorted_values[end] == sorted_values[start]:
            end += 1
        percentile = ((start + end - 1) / 2.0) / (len(array) - 1)
        result[order[start:end]] = percentile
        start = end
    return result


def _annotate_complexity(
    records: list[dict[str, Any]], policy: Mapping[str, Any]
) -> None:
    descriptor_names = (
        "history_length",
        "unique_operation_count",
        "advanced_operation_count",
        "sketch_entity_count",
        "sketch_loop_count",
        "constraint_count",
        "parameter_count",
        "sketch_plane_count",
        "subtractive_operation_count",
        "additive_operation_count",
    )
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_source[record["source_key"]].append(record)
    for source, source_records in by_source.items():
        percentiles = {
            name: _rank_percentiles(
                [float(value["descriptors"].get(name, 0.0)) for value in source_records]
            )
            for name in descriptor_names
        }
        for index, record in enumerate(source_records):
            axes = {
                "history": float(
                    np.mean(
                        [
                            percentiles["history_length"][index],
                            percentiles["unique_operation_count"][index],
                            percentiles["advanced_operation_count"][index],
                        ]
                    )
                ),
                "sketch": float(
                    np.mean(
                        [
                            percentiles["sketch_entity_count"][index],
                            percentiles["sketch_loop_count"][index],
                            percentiles["constraint_count"][index],
                        ]
                    )
                ),
                "parametric": float(percentiles["parameter_count"][index]),
                "construction_topology": float(
                    np.mean(
                        [
                            percentiles["sketch_plane_count"][index],
                            percentiles["subtractive_operation_count"][index],
                            percentiles["additive_operation_count"][index],
                        ]
                    )
                ),
            }
            score = float(np.mean(list(axes.values())))
            source_tier = record["native_metadata"].get("source_difficulty")
            if source == "benchcad" and source_tier in COMPLEXITY_LEVELS:
                tier = str(source_tier)
                method = "source_explicit_benchcad_difficulty"
            else:
                quantiles = policy["complexity_quantiles"]
                if score <= float(quantiles["easy_upper"]):
                    tier = "easy"
                elif score <= float(quantiles["medium_upper"]):
                    tier = "medium"
                else:
                    tier = "hard"
                method = "within_source_multiaxis_percentile_v1"
            record["complexity"] = {
                "tier": tier,
                "axes": axes,
                "aggregate_for_stratification_only": score,
                "method": method,
                "single_scalar_is_not_benchmark_truth": True,
            }


def _futurecad_stratum(record: Mapping[str, Any], history_p90: float) -> str:
    sequence = [value.split(":", 1)[0] for value in record["operation_sequence"]]
    advanced = {
        value
        for value in sequence
        if value in {"revolve", "fillet", "chamfer", "shell"}
    }
    if float(record["descriptors"]["history_length"]) >= history_p90:
        return "rare_long_history"
    if "shell" in advanced:
        return "shell_thin_wall"
    if len(advanced) >= 2:
        return "mixed_advanced"
    if "revolve" in advanced:
        return "revolve"
    if advanced & {"fillet", "chamfer"}:
        return "edge_treatment"
    return "basic_sketch_extrude"


def _fusion_stratum(record: Mapping[str, Any]) -> str:
    history = record.get("fusion360_operation_history")
    if not isinstance(history, Mapping):
        raise ValueError("Fusion stratum requires operation-history census evidence")
    if history.get("taxonomy") != FUSION_OPERATION_HISTORY_TAXONOMY:
        raise ValueError("Fusion operation-history taxonomy does not match policy")
    if history.get("classification_state") != "classified":
        raise ValueError("Fusion operation history is not classified")
    ordered = history.get("ordered_operations")
    if not isinstance(ordered, list) or not ordered:
        raise ValueError("Fusion operation history requires ordered operations")
    if ordered[0] != "NewBodyFeatureOperation":
        raise ValueError("Fusion operation history must begin with a new body")
    observed_counts = dict(sorted(Counter(str(value) for value in ordered).items()))
    recorded_counts = history.get("operation_counts")
    if not isinstance(recorded_counts, Mapping) or {
        str(key): int(value) for key, value in recorded_counts.items()
    } != observed_counts:
        raise ValueError("Fusion operation-history counts are inconsistent")
    support = record.get("fusion360_occ_reconstruction_support") or {}
    support_counts = support.get("operation_types")
    if not isinstance(support_counts, Mapping) or {
        str(key): int(value) for key, value in support_counts.items()
    } != observed_counts:
        raise ValueError("Fusion replay support and census operation counts disagree")
    if history.get("support_counts_match") is not True:
        raise ValueError("Fusion operation support cross-check did not pass")
    stratum = classify_fusion_operation_history(observed_counts)
    if history.get("stratum") != stratum:
        raise ValueError("Fusion recorded operation stratum is inconsistent")
    if stratum not in FUSION_OPERATION_HISTORY_STRATA:
        raise AssertionError(f"derived an unfrozen Fusion stratum: {stratum}")
    return stratum


def _annotate_strata(records: list[dict[str, Any]]) -> None:
    future = [value for value in records if value["source_key"] == "futurecad"]
    future_p90 = (
        float(
            np.quantile(
                [value["descriptors"]["history_length"] for value in future], 0.9
            )
        )
        if future
        else math.inf
    )
    for record in records:
        if record["source_key"] == "benchcad":
            family = record["native_metadata"].get("family")
            record["selection_stratum"] = f"family:{family}"
        elif record["source_key"] == "futurecad":
            record["selection_stratum"] = _futurecad_stratum(record, future_p90)
        else:
            record["selection_stratum"] = _fusion_stratum(record)


def _operation_hash_vector(sequence: Sequence[str], dimensions: int) -> np.ndarray:
    result = np.zeros(dimensions, dtype=np.float64)
    tokens = [*sequence, *(f"{a}>{b}" for a, b in zip(sequence, sequence[1:]))]
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        result[index] += 1.0
    norm = float(np.linalg.norm(result))
    return result / norm if norm else result


def _vector(record: Mapping[str, Any], dimensions: int) -> np.ndarray:
    axes = record["complexity"]["axes"]
    numeric = np.asarray(
        [
            axes["history"],
            axes["sketch"],
            axes["parametric"],
            axes["construction_topology"],
        ],
        dtype=np.float64,
    )
    operation = _operation_hash_vector(record["operation_sequence"], dimensions)
    # Equal block norm prevents a long operation vocabulary from dominating the four axes.
    numeric_norm = float(np.linalg.norm(numeric))
    if numeric_norm:
        numeric = numeric / numeric_norm
    return np.concatenate((numeric, operation)) / math.sqrt(2.0)


def _unique_pool(records: Iterable[dict[str, Any]], seed: str) -> list[dict[str, Any]]:
    by_exact: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_exact[record["exact_duplicate_key"]].append(record)
    exact_representatives = [
        min(
            values,
            key=lambda value: (
                _stable_rank(seed, value["candidate_id"]),
                value["candidate_id"],
            ),
        )
        for values in by_exact.values()
    ]
    by_near: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in exact_representatives:
        by_near[record["near_duplicate_key"]].append(record)
    return sorted(
        (
            min(
                values,
                key=lambda value: (
                    _stable_rank(seed, value["candidate_id"]),
                    value["candidate_id"],
                ),
            )
            for values in by_near.values()
        ),
        key=lambda value: value["candidate_id"],
    )


def _k_center(
    records: Sequence[dict[str, Any]], count: int, *, seed: str, dimensions: int
) -> list[dict[str, Any]]:
    if count < 0 or count > len(records):
        raise ValueError(f"k-center quota {count} exceeds pool {len(records)}")
    if count == 0:
        return []
    ordered = sorted(records, key=lambda value: value["candidate_id"])
    vectors = np.vstack([_vector(value, dimensions) for value in ordered])
    centroid = vectors.mean(axis=0)
    distance_to_centroid = np.sum((vectors - centroid) ** 2, axis=1)
    tied = np.flatnonzero(np.isclose(distance_to_centroid, distance_to_centroid.min()))
    first = min(
        tied.tolist(),
        key=lambda index: (
            _stable_rank(seed, ordered[index]["candidate_id"]),
            ordered[index]["candidate_id"],
        ),
    )
    selected = [first]
    minimum_distance = np.sum((vectors - vectors[first]) ** 2, axis=1)
    minimum_distance[first] = -1.0
    while len(selected) < count:
        maximum = float(minimum_distance.max())
        tied = np.flatnonzero(np.isclose(minimum_distance, maximum))
        chosen = min(
            tied.tolist(),
            key=lambda index: (
                _stable_rank(seed, ordered[index]["candidate_id"]),
                ordered[index]["candidate_id"],
            ),
        )
        selected.append(chosen)
        distance = np.sum((vectors - vectors[chosen]) ** 2, axis=1)
        minimum_distance = np.minimum(minimum_distance, distance)
        minimum_distance[selected] = -1.0
    return [ordered[index] for index in selected]


def _bounded_diversity_pool(
    records: Sequence[dict[str, Any]],
    count: int,
    *,
    seed: str,
    policy: Mapping[str, Any],
) -> list[dict[str, Any]]:
    multiplier = int(policy.get("k_center_candidate_multiplier", 20))
    maximum = int(policy.get("k_center_max_pool", 12000))
    limit = min(len(records), max(count, min(maximum, count * multiplier)))
    if len(records) <= limit:
        return list(records)
    descriptor_names = sorted(records[0]["descriptors"])
    extremes: dict[str, dict[str, Any]] = {}
    for name in descriptor_names:
        ordered = sorted(
            records,
            key=lambda value: (
                float(value["descriptors"].get(name, 0.0)),
                value["candidate_id"],
            ),
        )
        for value in (ordered[0], ordered[-1]):
            extremes[value["candidate_id"]] = value
    remaining = sorted(
        (value for value in records if value["candidate_id"] not in extremes),
        key=lambda value: (
            _stable_rank(seed, value["candidate_id"]),
            value["candidate_id"],
        ),
    )
    result = [extremes[key] for key in sorted(extremes)]
    result.extend(remaining[: max(0, limit - len(result))])
    return result[:limit]


class _Dinic:
    def __init__(self, size: int) -> None:
        self.graph: list[list[list[int]]] = [[] for _ in range(size)]

    def add(self, source: int, target: int, capacity: int) -> None:
        forward = [target, capacity, len(self.graph[target])]
        reverse = [source, 0, len(self.graph[source])]
        self.graph[source].append(forward)
        self.graph[target].append(reverse)

    def flow(self, source: int, sink: int) -> int:
        result = 0
        while True:
            level = [-1] * len(self.graph)
            level[source] = 0
            queue = deque([source])
            while queue:
                node = queue.popleft()
                for target, capacity, _ in self.graph[node]:
                    if capacity and level[target] < 0:
                        level[target] = level[node] + 1
                        queue.append(target)
            if level[sink] < 0:
                return result
            cursor = [0] * len(self.graph)

            def send(node: int, amount: int) -> int:
                if node == sink:
                    return amount
                while cursor[node] < len(self.graph[node]):
                    edge = self.graph[node][cursor[node]]
                    target, capacity, reverse_index = edge
                    if capacity and level[target] == level[node] + 1:
                        sent = send(target, min(amount, capacity))
                        if sent:
                            edge[1] -= sent
                            self.graph[target][reverse_index][1] += sent
                            return sent
                    cursor[node] += 1
                return 0

            while sent := send(source, 10**9):
                result += sent


class _MinCostFlow:
    """Small deterministic integer min-cost flow for quota balancing."""

    def __init__(self, size: int) -> None:
        self.graph: list[list[list[int]]] = [[] for _ in range(size)]

    def add(self, source: int, target: int, capacity: int, cost: int) -> list[int]:
        forward = [target, capacity, cost, len(self.graph[target])]
        reverse = [source, 0, -cost, len(self.graph[source])]
        self.graph[source].append(forward)
        self.graph[target].append(reverse)
        return forward

    def flow(self, source: int, sink: int, demand: int) -> int:
        delivered = 0
        while delivered < demand:
            distance = [10**30] * len(self.graph)
            previous: list[tuple[int, int] | None] = [None] * len(self.graph)
            queued = [False] * len(self.graph)
            distance[source] = 0
            queue = deque([source])
            queued[source] = True
            while queue:
                node = queue.popleft()
                queued[node] = False
                for edge_index, edge in enumerate(self.graph[node]):
                    target, capacity, cost, _ = edge
                    candidate = distance[node] + cost
                    if capacity > 0 and candidate < distance[target]:
                        distance[target] = candidate
                        previous[target] = (node, edge_index)
                        if not queued[target]:
                            queue.append(target)
                            queued[target] = True
            if previous[sink] is None:
                return delivered
            amount = demand - delivered
            node = sink
            while node != source:
                parent, edge_index = previous[node]  # type: ignore[misc]
                amount = min(amount, self.graph[parent][edge_index][1])
                node = parent
            node = sink
            while node != source:
                parent, edge_index = previous[node]  # type: ignore[misc]
                edge = self.graph[parent][edge_index]
                edge[1] -= amount
                self.graph[node][edge[3]][1] += amount
                node = parent
            delivered += amount
        return delivered


def _quota_matrix(
    pools: Mapping[tuple[str, str], Sequence[dict[str, Any]]],
    row_quotas: Mapping[str, int],
    column_quotas: Mapping[str, int],
    *,
    capacity_divisor: int = 1,
    cover_nonempty_cells: bool = False,
) -> dict[tuple[str, str], int]:
    rows = sorted(row_quotas)
    columns = sorted(column_quotas)
    if sum(row_quotas.values()) != sum(column_quotas.values()):
        raise ValueError("row and complexity quotas do not have the same total")
    if capacity_divisor < 1:
        raise ValueError("quota capacity divisor must be positive")
    capacities = {
        (row, column): len(pools.get((row, column), ())) // capacity_divisor
        for row in rows
        for column in columns
    }
    lower_bounds = {
        key: int(cover_nonempty_cells and capacity > 0)
        for key, capacity in capacities.items()
    }
    row_remainders = {
        row: int(row_quotas[row])
        - sum(lower_bounds[(row, column)] for column in columns)
        for row in rows
    }
    column_remainders = {
        column: int(column_quotas[column])
        - sum(lower_bounds[(row, column)] for row in rows)
        for column in columns
    }
    if any(value < 0 for value in row_remainders.values()) or any(
        value < 0 for value in column_remainders.values()
    ):
        raise ValueError("quota matrix cannot cover every nonempty cell")
    source = 0
    row_offset = 1
    column_offset = row_offset + len(rows)
    sink = column_offset + len(columns)
    network = _Dinic(sink + 1)
    for index, row in enumerate(rows):
        network.add(source, row_offset + index, row_remainders[row])
    edge_refs: dict[tuple[str, str], tuple[list[int], int]] = {}
    for row_index, row in enumerate(rows):
        for column_index, column in enumerate(columns):
            edge_index = len(network.graph[row_offset + row_index])
            capacity = capacities[(row, column)] - lower_bounds[(row, column)]
            network.add(row_offset + row_index, column_offset + column_index, capacity)
            edge_refs[(row, column)] = (
                network.graph[row_offset + row_index][edge_index],
                capacity,
            )
    for index, column in enumerate(columns):
        network.add(column_offset + index, sink, column_remainders[column])
    expected = sum(row_remainders.values())
    observed = network.flow(source, sink)
    if observed != expected:
        availability = {
            f"{row}/{column}": {
                "unique_candidates": len(pools.get((row, column), ())),
                "selectable_slots": len(pools.get((row, column), ()))
                // capacity_divisor,
                "coverage_lower_bound": lower_bounds[(row, column)],
            }
            for row in rows
            for column in columns
        }
        raise ValueError(
            f"quota matrix is infeasible: flow {observed}/{expected}; availability={availability}"
        )
    return {
        key: lower_bounds[key] + capacity - edge[1]
        for key, (edge, capacity) in edge_refs.items()
    }


def _balanced_variable_quota_matrix(
    pools: Mapping[tuple[str, str], Sequence[dict[str, Any]]],
    rows: Sequence[str],
    column_quotas: Mapping[str, int],
    *,
    capacity_divisor: int = 1,
    minimum_per_row: int = 1,
    cover_nonempty_cells: bool = True,
) -> dict[tuple[str, str], int]:
    """Balance data-derived row quotas while enforcing exact global columns."""

    ordered_rows = sorted(str(value) for value in rows)
    columns = sorted(str(value) for value in column_quotas)
    if capacity_divisor < 1 or minimum_per_row < 1:
        raise ValueError("variable quota bounds must be positive")
    capacities = {
        (row, column): len(pools.get((row, column), ())) // capacity_divisor
        for row in ordered_rows
        for column in columns
    }
    lower_bounds = {
        key: int(cover_nonempty_cells and capacity > 0)
        for key, capacity in capacities.items()
    }
    row_lower = {
        row: sum(lower_bounds[(row, column)] for column in columns)
        for row in ordered_rows
    }
    if any(value < minimum_per_row for value in row_lower.values()):
        raise ValueError("variable quota rows cannot meet minimum coverage")
    column_remainders = {
        column: int(column_quotas[column])
        - sum(lower_bounds[(row, column)] for row in ordered_rows)
        for column in columns
    }
    if any(value < 0 for value in column_remainders.values()):
        raise ValueError("column quota is below required nonempty-cell coverage")
    remaining = sum(column_remainders.values())
    source = 0
    row_offset = 1
    column_offset = row_offset + len(ordered_rows)
    sink = column_offset + len(columns)
    network = _MinCostFlow(sink + 1)
    total = sum(int(value) for value in column_quotas.values())
    for row_index, row in enumerate(ordered_rows):
        maximum = min(total, sum(capacities[(row, column)] for column in columns))
        for quota in range(row_lower[row] + 1, maximum + 1):
            # Marginal cost of q^2. With a fixed total this minimizes imbalance.
            network.add(source, row_offset + row_index, 1, 2 * quota - 1)
    edge_refs: dict[tuple[str, str], tuple[list[int], int]] = {}
    for row_index, row in enumerate(ordered_rows):
        for column_index, column in enumerate(columns):
            capacity = capacities[(row, column)] - lower_bounds[(row, column)]
            edge = network.add(
                row_offset + row_index,
                column_offset + column_index,
                capacity,
                0,
            )
            edge_refs[(row, column)] = (edge, capacity)
    for column_index, column in enumerate(columns):
        network.add(
            column_offset + column_index,
            sink,
            column_remainders[column],
            0,
        )
    observed = network.flow(source, sink, remaining)
    if observed != remaining:
        raise ValueError(
            f"capacity-aware quota matrix is infeasible: flow {observed}/{remaining}"
        )
    return {
        key: lower_bounds[key] + capacity - edge[1]
        for key, (edge, capacity) in edge_refs.items()
    }


def _reserve_rounds(policy: Mapping[str, Any], source: str) -> int:
    configured = policy.get("materialization_reserves_per_slot", 0)
    value = configured.get(source, 0) if isinstance(configured, Mapping) else configured
    rounds = int(value)
    if rounds < 0:
        raise ValueError(f"negative materialization reserve count for {source}")
    return rounds


def _balanced_capped_quotas(
    capacities: Mapping[str, int],
    target: int,
    *,
    minimum: int,
    seed: str,
    label: str = "selection groups",
) -> dict[str, int]:
    """Allocate a target as evenly as possible without exceeding source capacity."""

    if not capacities:
        raise ValueError("cannot allocate quotas over an empty family set")
    if minimum < 1:
        raise ValueError("family minimum must be positive")
    normalized = {str(key): int(value) for key, value in capacities.items()}
    deficient = sorted(key for key, value in normalized.items() if value < minimum)
    if deficient:
        raise ValueError(
            f"{label} cannot meet minimum coverage: " + ", ".join(deficient[:20])
        )
    if sum(normalized.values()) < target:
        raise ValueError(f"{label} capacity is below its source quota")
    quotas = {key: minimum for key in sorted(normalized)}
    remaining = target - sum(quotas.values())
    if remaining < 0:
        raise ValueError(f"{label} minimum coverage exceeds its source quota")
    tie_order = {key: _stable_rank(f"{seed}:family-waterfill", key) for key in quotas}
    while remaining:
        available = [key for key in quotas if quotas[key] < normalized[key]]
        if not available:
            raise ValueError(f"{label} capacities cannot satisfy its source quota")
        family = min(available, key=lambda key: (quotas[key], tie_order[key], key))
        quotas[family] += 1
        remaining -= 1
    return quotas


def _select_source(
    source: str,
    records: list[dict[str, Any]],
    policy: Mapping[str, Any],
) -> list[dict[str, Any]]:
    seed = str(policy["selection_seed"])
    dimensions = int(policy["operation_hash_dimensions"])
    unique = _unique_pool(records, f"{seed}:{source}:dedup")
    complexity_quotas = policy["complexity_quotas"][source]
    if source == "benchcad":
        expected_families = int(
            policy["source_stratum_quotas"][source]["expected_family_count"]
        )
        family_policy = policy["source_stratum_quotas"][source]
        families = sorted({value["native_metadata"].get("family") for value in unique})
        if None in families or len(families) != expected_families:
            raise ValueError(
                f"BenchCAD census has {len(families)} families; expected {expected_families}"
            )
        pools: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for family in families:
            for tier in COMPLEXITY_LEVELS:
                pools[(str(family), tier)] = [
                    value
                    for value in unique
                    if value["native_metadata"].get("family") == family
                    and value["complexity"]["tier"] == tier
                ]
        family_capacities = {
            str(family): sum(
                len(pools[(str(family), tier)]) for tier in COMPLEXITY_LEVELS
            )
            for family in families
        }
        family_quotas = _balanced_capped_quotas(
            family_capacities,
            int(policy["source_quotas"][source]),
            minimum=int(family_policy["minimum_items_per_family"]),
            seed=f"{seed}:{source}",
            label="BenchCAD families",
        )
        matrix = _quota_matrix(
            pools,
            family_quotas,
            {key: int(value) for key, value in complexity_quotas.items()},
            capacity_divisor=1,
            cover_nonempty_cells=bool(
                family_policy["cover_all_nonempty_family_complexity_cells"]
            ),
        )
        selected: list[dict[str, Any]] = []
        for (family, tier), count in sorted(matrix.items()):
            pool = _bounded_diversity_pool(
                pools[(family, tier)],
                count,
                seed=f"{seed}:{family}:{tier}:prefilter",
                policy=policy,
            )
            selected.extend(
                _k_center(
                    pool,
                    count,
                    seed=f"{seed}:{family}:{tier}",
                    dimensions=dimensions,
                )
            )
        if Counter(value["complexity"]["tier"] for value in selected) != Counter(
            {key: int(value) for key, value in complexity_quotas.items()}
        ):
            raise AssertionError("BenchCAD family selection violated complexity quotas")
        return selected
    stratum_policy = policy["source_stratum_quotas"][source]
    if source == "fusion360":
        expected_strata = [str(value) for value in stratum_policy["expected_strata"]]
        observed_strata = sorted({str(value["selection_stratum"]) for value in unique})
        if observed_strata != sorted(expected_strata):
            raise ValueError(
                "Fusion census stratum set differs from policy: "
                f"observed={observed_strata}, expected={sorted(expected_strata)}"
            )
    else:
        expected_strata = sorted(str(stratum) for stratum in stratum_policy)
    pools: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in unique:
        pools[(record["selection_stratum"], record["complexity"]["tier"])].append(
            record
        )
    if source == "fusion360":
        matrix = _balanced_variable_quota_matrix(
            pools,
            expected_strata,
            complexity_quotas,
            capacity_divisor=1,
            minimum_per_row=int(stratum_policy["minimum_items_per_stratum"]),
            cover_nonempty_cells=bool(
                stratum_policy["cover_all_nonempty_stratum_complexity_cells"]
            ),
        )
    else:
        row_quotas = {key: int(value) for key, value in stratum_policy.items()}
        matrix = _quota_matrix(
            pools,
            row_quotas,
            complexity_quotas,
            capacity_divisor=1,
        )
    selected = []
    for (stratum, tier), count in sorted(matrix.items()):
        pool = _bounded_diversity_pool(
            pools[(stratum, tier)],
            count,
            seed=f"{seed}:{source}:{stratum}:{tier}:prefilter",
            policy=policy,
        )
        selected.extend(
            _k_center(
                pool,
                count,
                seed=f"{seed}:{source}:{stratum}:{tier}",
                dimensions=dimensions,
            )
        )
    return selected


def _largest_remainder(counts: Mapping[str, int], total: int) -> dict[str, int]:
    denominator = sum(counts.values())
    raw = {key: total * value / denominator for key, value in counts.items()}
    result = {key: int(math.floor(value)) for key, value in raw.items()}
    remaining = total - sum(result.values())
    for key in sorted(counts, key=lambda value: (-(raw[value] - result[value]), value))[
        :remaining
    ]:
        result[key] += 1
    return result


def _exact_weighted_subset(
    ordered_keys: Sequence[str], weights: Mapping[str, int], target: int
) -> set[str]:
    """Choose an exact deterministic subset, preferring earlier diversity ranks."""

    reachable: dict[int, tuple[str, ...]] = {0: ()}
    for key in ordered_keys:
        weight = int(weights[key])
        for subtotal, chosen in sorted(tuple(reachable.items()), reverse=True):
            candidate = subtotal + weight
            if candidate <= target and candidate not in reachable:
                reachable[candidate] = (*chosen, key)
    if target not in reachable:
        raise ValueError(
            f"BenchCAD family-disjoint development split cannot total {target} items"
        )
    return set(reachable[target])


def _assign_splits(selected: list[dict[str, Any]], policy: Mapping[str, Any]) -> None:
    seed = str(policy["split_seed"])
    dimensions = int(policy["operation_hash_dimensions"])
    for source in policy["source_quotas"]:
        source_records = [value for value in selected if value["source_key"] == source]
        dev_target = int(policy["split_quotas"]["development"][source])
        if source == "benchcad":
            families = sorted(
                {value["native_metadata"]["family"] for value in source_records}
            )
            centroids = []
            for family in families:
                members = [
                    value
                    for value in source_records
                    if value["native_metadata"]["family"] == family
                ]
                representative = dict(members[0])
                representative["candidate_id"] = f"benchcad-family:{family}"
                representative["operation_sequence"] = sorted(
                    {
                        operation
                        for value in members
                        for operation in value["operation_sequence"]
                    }
                )
                representative["complexity"] = {
                    "axes": {
                        key: float(
                            np.mean(
                                [value["complexity"]["axes"][key] for value in members]
                            )
                        )
                        for key in members[0]["complexity"]["axes"]
                    }
                }
                centroids.append(representative)
            ordered = _k_center(
                centroids,
                len(centroids),
                seed=f"{seed}:benchcad:families",
                dimensions=dimensions,
            )
            family_counts = Counter(
                str(value["native_metadata"]["family"]) for value in source_records
            )
            ordered_families = [
                value["candidate_id"].split(":", 1)[1] for value in ordered
            ]
            dev_families = _exact_weighted_subset(
                ordered_families, family_counts, dev_target
            )
            development = [
                value
                for value in source_records
                if value["native_metadata"]["family"] in dev_families
            ]
        else:
            strata_counts = Counter(
                value["selection_stratum"] for value in source_records
            )
            allocations = _largest_remainder(strata_counts, dev_target)
            development = []
            for stratum, count in sorted(allocations.items()):
                pool = [
                    value
                    for value in source_records
                    if value["selection_stratum"] == stratum
                ]
                development.extend(
                    _k_center(
                        pool,
                        count,
                        seed=f"{seed}:{source}:{stratum}:development",
                        dimensions=dimensions,
                    )
                )
        if len(development) != dev_target:
            raise AssertionError(f"{source} development split is not exact")
        development_ids = {value["candidate_id"] for value in development}
        for value in source_records:
            value["split"] = (
                "development"
                if value["candidate_id"] in development_ids
                else "frozen_evaluation"
            )
            value["split_group_id"] = (
                f"benchcad-family:{value['native_metadata']['family']}"
                if source == "benchcad"
                else f"near:{value['near_duplicate_key']}"
            )


def _assign_challenge_overlay(
    selected: list[dict[str, Any]], policy: Mapping[str, Any]
) -> None:
    dimensions = int(policy["operation_hash_dimensions"])
    seed = str(policy["selection_seed"])
    for source, target in policy["challenge_overlay_quotas"].items():
        pool = [
            value
            for value in selected
            if value["source_key"] == source
            and value["split"] == "frozen_evaluation"
            and value["complexity"]["tier"] == "hard"
        ]
        chosen = _k_center(
            pool,
            int(target),
            seed=f"{seed}:{source}:challenge",
            dimensions=dimensions,
        )
        chosen_ids = {value["candidate_id"] for value in chosen}
        for value in selected:
            if value["source_key"] == source:
                value["challenge_overlay"] = value["candidate_id"] in chosen_ids


def _selection_metrics(
    candidates: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    dimensions = int(policy["operation_hash_dimensions"])
    vectors = np.vstack([_vector(value, dimensions) for value in selected])
    # Audit redundancy without materializing an N x N x D tensor.  The blocked
    # Gram formulation keeps peak memory bounded when the policy is scaled up.
    norms = np.sum(vectors * vectors, axis=1)
    nearest_squared = np.full(len(vectors), np.inf, dtype=np.float64)
    block_size = 128
    for start in range(0, len(vectors), block_size):
        stop = min(start + block_size, len(vectors))
        squared = (
            norms[start:stop, None]
            + norms[None, :]
            - 2.0 * (vectors[start:stop] @ vectors.T)
        )
        np.maximum(squared, 0.0, out=squared)
        local_rows = np.arange(stop - start)
        squared[local_rows, np.arange(start, stop)] = np.inf
        nearest_squared[start:stop] = np.min(squared, axis=1)
    nearest = np.sqrt(nearest_squared)
    operation_pool = Counter(
        operation
        for value in candidates
        for operation in set(value["operation_sequence"])
    )
    operation_selected = Counter(
        operation
        for value in selected
        for operation in set(value["operation_sequence"])
    )
    benchcad_family_counts = Counter(
        str(value["native_metadata"]["family"])
        for value in selected
        if value["source_key"] == "benchcad"
    )
    unique_benchcad_candidates = _unique_pool(
        [value for value in candidates if value["source_key"] == "benchcad"],
        f"{policy['selection_seed']}:benchcad:dedup",
    )
    available_benchcad_cells = {
        (
            str(value["native_metadata"]["family"]),
            str(value["complexity"]["tier"]),
        )
        for value in unique_benchcad_candidates
    }
    selected_benchcad_cells = {
        (
            str(value["native_metadata"]["family"]),
            str(value["complexity"]["tier"]),
        )
        for value in selected
        if value["source_key"] == "benchcad"
    }
    fusion360_stratum_counts = Counter(
        str(value["selection_stratum"])
        for value in selected
        if value["source_key"] == "fusion360"
    )
    unique_fusion360_candidates = _unique_pool(
        [value for value in candidates if value["source_key"] == "fusion360"],
        f"{policy['selection_seed']}:fusion360:dedup",
    )
    available_fusion360_cells = {
        (str(value["selection_stratum"]), str(value["complexity"]["tier"]))
        for value in unique_fusion360_candidates
    }
    selected_fusion360_cells = {
        (str(value["selection_stratum"]), str(value["complexity"]["tier"]))
        for value in selected
        if value["source_key"] == "fusion360"
    }
    available_fusion360_strata = Counter(
        str(value["selection_stratum"]) for value in unique_fusion360_candidates
    )
    selected_fusion360_records = [
        value for value in selected if value["source_key"] == "fusion360"
    ]

    def operation_evidence(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        history_presence: Counter[str] = Counter()
        feature_instances: Counter[str] = Counter()
        binding_role_presence: Counter[str] = Counter()
        extent_type_presence: Counter[str] = Counter()
        for value in records:
            history = value["fusion360_operation_history"]
            counts = history["operation_counts"]
            for operation, count in counts.items():
                if int(count) > 0:
                    history_presence[str(operation)] += 1
                    feature_instances[str(operation)] += int(count)
            support = value["fusion360_occ_reconstruction_support"]
            binding_role_presence.update(
                {
                    str(binding.get("parameter_role"))
                    for binding in support.get("scoreable_edit_bindings") or []
                    if isinstance(binding, Mapping) and binding.get("parameter_role")
                }
            )
            extent_type_presence.update(
                {
                    str(extent)
                    for extent, count in (support.get("extent_types") or {}).items()
                    if int(count) > 0
                }
            )
        return {
            "history_presence": dict(sorted(history_presence.items())),
            "feature_instances": dict(sorted(feature_instances.items())),
            "scoreable_binding_role_presence": dict(
                sorted(binding_role_presence.items())
            ),
            "extent_type_history_presence": dict(
                sorted(extent_type_presence.items())
            ),
        }

    fusion_policy = policy["source_stratum_quotas"]["fusion360"]
    fusion_operation_allocation = {
        "taxonomy": fusion_policy["operation_history_taxonomy"],
        "coverage_basis": "runtime_qualified_source_native_deduplicated_census",
        "algorithm": fusion_policy.get("stratum_quota_algorithm"),
        "allocation_objective": fusion_policy.get("allocation_objective"),
        "required_operation_types": list(fusion_policy["required_operation_types"]),
        "required_strata": list(fusion_policy["expected_strata"]),
        "stratum_count": len(fusion360_stratum_counts),
        "minimum": min(fusion360_stratum_counts.values(), default=0),
        "maximum": max(fusion360_stratum_counts.values(), default=0),
        "available_counts_after_deduplication": dict(
            sorted(available_fusion360_strata.items())
        ),
        "selected_counts": dict(sorted(fusion360_stratum_counts.items())),
        "capacity_margin": {
            stratum: int(available_fusion360_strata[stratum])
            - int(fusion360_stratum_counts[stratum])
            for stratum in fusion_policy["expected_strata"]
        },
        "available_stratum_complexity_cells": len(available_fusion360_cells),
        "selected_stratum_complexity_cells": len(selected_fusion360_cells),
        "stratum_complexity_cell_coverage": len(selected_fusion360_cells)
        / max(1, len(available_fusion360_cells)),
        "available_operation_evidence": operation_evidence(
            unique_fusion360_candidates
        ),
        "selected_operation_evidence": operation_evidence(
            selected_fusion360_records
        ),
    }
    return {
        "selected_count": len(selected),
        "source_counts": dict(
            sorted(Counter(value["source_key"] for value in selected).items())
        ),
        "complexity_counts": {
            source: dict(
                sorted(
                    Counter(
                        value["complexity"]["tier"]
                        for value in selected
                        if value["source_key"] == source
                    ).items()
                )
            )
            for source in sorted({value["source_key"] for value in selected})
        },
        "stratum_counts": {
            source: dict(
                sorted(
                    Counter(
                        value["selection_stratum"]
                        for value in selected
                        if value["source_key"] == source
                    ).items()
                )
            )
            for source in sorted({value["source_key"] for value in selected})
        },
        "benchcad_family_allocation": {
            "algorithm": policy["source_stratum_quotas"]["benchcad"].get(
                "family_quota_algorithm"
            ),
            "family_count": len(benchcad_family_counts),
            "minimum": min(benchcad_family_counts.values(), default=0),
            "maximum": max(benchcad_family_counts.values(), default=0),
            "count_distribution": {
                str(count): families
                for count, families in sorted(
                    Counter(benchcad_family_counts.values()).items()
                )
            },
            "counts": dict(sorted(benchcad_family_counts.items())),
            "available_family_complexity_cells": len(available_benchcad_cells),
            "selected_family_complexity_cells": len(selected_benchcad_cells),
            "family_complexity_cell_coverage": len(selected_benchcad_cells)
            / max(1, len(available_benchcad_cells)),
        },
        "fusion360_operation_history_allocation": fusion_operation_allocation,
        # Retain the report key for consumers of the earlier report schema while
        # making its new operation-history semantics explicit.
        "fusion360_stratum_allocation": fusion_operation_allocation,
        "split_counts": dict(
            sorted(Counter(value["split"] for value in selected).items())
        ),
        "challenge_count": sum(bool(value["challenge_overlay"]) for value in selected),
        "operation_vocabulary_pool": sorted(operation_pool),
        "operation_vocabulary_selected": sorted(operation_selected),
        "operation_vocabulary_recall": len(operation_selected)
        / max(1, len(operation_pool)),
        "nearest_neighbor_distance": {
            "minimum": float(nearest.min()),
            "p10": float(np.quantile(nearest, 0.1)),
            "median": float(np.median(nearest)),
            "mean": float(nearest.mean()),
        },
        "exact_duplicate_count": len(selected)
        - len({value["exact_duplicate_key"] for value in selected}),
        "near_duplicate_count": len(selected)
        - len({value["near_duplicate_key"] for value in selected}),
        "llm_features_used": False,
    }


def _assert_quotas(selected: list[dict[str, Any]], policy: Mapping[str, Any]) -> None:
    if len(selected) != int(policy["target_size"]):
        raise AssertionError("selected item count does not equal target_size")
    source_counts = Counter(value["source_key"] for value in selected)
    if source_counts != Counter(
        {key: int(value) for key, value in policy["source_quotas"].items()}
    ):
        raise AssertionError(f"source quota mismatch: {source_counts}")
    for source, quotas in policy["complexity_quotas"].items():
        observed = Counter(
            value["complexity"]["tier"]
            for value in selected
            if value["source_key"] == source
        )
        if observed != Counter({key: int(value) for key, value in quotas.items()}):
            raise AssertionError(f"{source} complexity quota mismatch: {observed}")
    if "benchcad" in policy["source_quotas"]:
        family_policy = policy["source_stratum_quotas"]["benchcad"]
        expected_family_count = int(family_policy["expected_family_count"])
        minimum_items_per_family = int(family_policy["minimum_items_per_family"])
        family_counts = Counter(
            value["native_metadata"].get("family")
            for value in selected
            if value["source_key"] == "benchcad"
        )
        if None in family_counts or len(family_counts) != expected_family_count:
            raise AssertionError("BenchCAD family coverage mismatch")
        if any(count < minimum_items_per_family for count in family_counts.values()):
            raise AssertionError("BenchCAD minimum family coverage mismatch")
    if "fusion360" in policy["source_quotas"]:
        stratum_policy = policy["source_stratum_quotas"]["fusion360"]
        expected_strata = {str(value) for value in stratum_policy["expected_strata"]}
        fusion_records = [
            value for value in selected if value["source_key"] == "fusion360"
        ]
        for value in fusion_records:
            if str(value["selection_stratum"]) != _fusion_stratum(value):
                raise AssertionError(
                    "Fusion selected stratum does not match operation history"
                )
        stratum_counts = Counter(
            str(value["selection_stratum"]) for value in fusion_records
        )
        if set(stratum_counts) != expected_strata:
            raise AssertionError("Fusion operation-history stratum coverage mismatch")
        minimum = int(stratum_policy["minimum_items_per_stratum"])
        if any(count < minimum for count in stratum_counts.values()):
            raise AssertionError(
                "Fusion minimum operation-history stratum coverage mismatch"
            )
        selected_operation_types = {
            str(operation)
            for value in fusion_records
            for operation, count in value["fusion360_operation_history"][
                "operation_counts"
            ].items()
            if int(count) > 0
        }
        required_operation_types = {
            str(value) for value in stratum_policy["required_operation_types"]
        }
        if not required_operation_types.issubset(selected_operation_types):
            missing = sorted(required_operation_types - selected_operation_types)
            raise AssertionError(
                "Fusion required operation-type coverage mismatch: "
                + ", ".join(missing)
            )
    for split, quotas in policy["split_quotas"].items():
        for source, quota in quotas.items():
            observed = sum(
                value["source_key"] == source and value["split"] == split
                for value in selected
            )
            if observed != int(quota):
                raise AssertionError(
                    f"{split}/{source} split quota mismatch: {observed}"
                )
    if len({value["exact_duplicate_key"] for value in selected}) != len(selected):
        raise AssertionError("exact duplicates remain in selection")
    if len({value["near_duplicate_key"] for value in selected}) != len(selected):
        raise AssertionError("near duplicates remain in selection")
    source_records = [
        (
            value["source_key"],
            value["source_snapshot"],
            value["source_record_id"],
        )
        for value in selected
    ]
    if len(set(source_records)) != len(source_records):
        raise AssertionError("duplicate source records remain in selection")
    groups: dict[str, set[str]] = defaultdict(set)
    for value in selected:
        groups[value["split_group_id"]].add(value["split"])
    crossing = sorted(group for group, splits in groups.items() if len(splits) > 1)
    if crossing:
        raise AssertionError(
            "split leakage groups detected: " + ", ".join(crossing[:10])
        )


def _quota_cell(record: Mapping[str, Any]) -> tuple[str, str, str]:
    source = str(record["source_key"])
    row = (
        f"family:{record['native_metadata']['family']}"
        if source == "benchcad"
        else str(record["selection_stratum"])
    )
    return source, row, str(record["complexity"]["tier"])


def _shared_materialization_reserve_pools(
    eligible: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    policy: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Freeze duplicate-safe global fallback pools by source and difficulty."""

    seed = str(policy["selection_seed"])
    selected_ids = {str(value["candidate_id"]) for value in selected}
    selected_near = {str(value["near_duplicate_key"]) for value in selected}
    selected_exact = {str(value["exact_duplicate_key"]) for value in selected}
    pools = []
    for source in sorted({str(value["source_key"]) for value in selected}):
        if _reserve_rounds(policy, source) == 0:
            continue
        candidates = [
            value
            for value in eligible
            if str(value["source_key"]) == source
            and str(value["candidate_id"]) not in selected_ids
            and str(value["near_duplicate_key"]) not in selected_near
            and str(value["exact_duplicate_key"]) not in selected_exact
        ]
        unique = _unique_pool(candidates, f"{seed}:{source}:shared-reserve-dedup")
        for tier in COMPLEXITY_LEVELS:
            records = [
                value for value in unique if str(value["complexity"]["tier"]) == tier
            ]
            rank_seed = f"{seed}:{source}:{tier}:shared-reserve-pool"
            records.sort(
                key=lambda value: (
                    _stable_rank(rank_seed, str(value["candidate_id"])),
                    str(value["candidate_id"]),
                )
            )
            pools.append(
                {
                    "schema_version": (
                        "cadengbench-p.materialization-shared-reserve-pool.v1"
                    ),
                    "pool_id": f"{source}:{tier}",
                    "source_key": source,
                    "complexity_tier": tier,
                    "candidate_count": len(records),
                    "candidates": records,
                }
            )
    return pools


def _materialization_plan(
    eligible: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    policy: Mapping[str, Any],
    *,
    shared_pools: Sequence[Mapping[str, Any]] = (),
    shared_pool_artifact: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    seed = str(policy["selection_seed"])
    selected_candidate_ids = {str(value["candidate_id"]) for value in selected}
    selected_near_owners = {
        str(value["near_duplicate_key"]): str(value["item_id"]) for value in selected
    }
    selected_exact_owners = {
        str(value["exact_duplicate_key"]): str(value["item_id"]) for value in selected
    }
    pool_index = {str(value["pool_id"]): value for value in shared_pools}
    plans = []
    used_private_reserves: set[str] = set()
    for primary in sorted(selected, key=lambda value: int(value["selection_rank"])):
        item_id = str(primary["item_id"])
        source = str(primary["source_key"])
        tier = str(primary["complexity"]["tier"])
        primary_cell = _quota_cell(primary)
        private_limit = _reserve_rounds(policy, source)
        private_candidates = [
            value
            for value in eligible
            if str(value["source_key"]) == source
            and value["complexity"]["tier"] == primary["complexity"]["tier"]
            and str(value["candidate_id"]) not in selected_candidate_ids
            and str(value["candidate_id"]) not in used_private_reserves
            and (
                str(value["near_duplicate_key"]) == str(primary["near_duplicate_key"])
                or str(value["exact_duplicate_key"])
                == str(primary["exact_duplicate_key"])
            )
            and selected_near_owners.get(str(value["near_duplicate_key"]), item_id)
            == item_id
            and selected_exact_owners.get(str(value["exact_duplicate_key"]), item_id)
            == item_id
        ]
        rank_seed = f"{seed}:{item_id}:private-reserves"
        private_candidates.sort(
            key=lambda value: (
                value["exact_duplicate_key"] == primary["exact_duplicate_key"],
                _stable_rank(rank_seed, str(value["candidate_id"])),
                str(value["candidate_id"]),
            )
        )
        private_candidates = private_candidates[:private_limit]
        used_private_reserves.update(
            str(value["candidate_id"]) for value in private_candidates
        )
        candidates = [primary, *private_candidates]
        activated_candidates = []
        for activation_rank, candidate in enumerate(candidates):
            candidate_cell = _quota_cell(candidate)
            record = deepcopy(candidate)
            for key in (
                "item_id",
                "selection_rank",
                "split",
                "split_group_id",
                "challenge_overlay",
            ):
                record[key] = primary[key]
            record["selection_authority"] = (
                "deterministic_source_native_primary"
                if activation_rank == 0
                else "deterministic_source_native_private_reserve"
            )
            record["materialization_activation_rank"] = activation_rank
            record["materialization_quota_compatibility"] = (
                "primary" if activation_rank == 0 else "same_source_complexity_tier"
            )
            record["materialization_candidate_quota_cell"] = {
                "source_key": candidate_cell[0],
                "selection_stratum": candidate_cell[1],
                "complexity_tier": candidate_cell[2],
            }
            record["materialization_duplicate_compatibility"] = (
                "primary"
                if activation_rank == 0
                else (
                    "exact_duplicate_variant_of_primary"
                    if candidate["exact_duplicate_key"]
                    == primary["exact_duplicate_key"]
                    else "near_duplicate_variant_of_primary"
                )
            )
            record["materialization_reserve_sharing"] = "private"
            activated_candidates.append(record)
        plan = {
            "schema_version": "cadengbench-p.materialization-slot.v1",
            "item_id": primary["item_id"],
            "selection_rank": primary["selection_rank"],
            "quota_cell": {
                "source_key": primary_cell[0],
                "selection_stratum": primary_cell[1],
                "complexity_tier": primary_cell[2],
            },
            "reserve_compatibility_policy": policy.get(
                "materialization_reserve_compatibility",
                "private_same_group_then_frozen_shared_source_tier_pool_v1",
            ),
            "candidate_count": len(activated_candidates),
            "candidates": activated_candidates,
            "llm_features_used": False,
        }
        pool = pool_index.get(f"{source}:{tier}")
        if pool is not None:
            if shared_pool_artifact is None:
                raise ValueError("shared reserve pool lacks its frozen artifact")
            if int(pool["candidate_count"]) > 0:
                plan["shared_reserve_pool"] = {
                    "pool_id": pool["pool_id"],
                    "candidate_count": pool["candidate_count"],
                    "path": shared_pool_artifact["path"],
                    "sha256": shared_pool_artifact["sha256"],
                    "selection_seed": seed,
                }
        elif (
            private_limit
            and not shared_pools
            and len(private_candidates) < private_limit
        ):
            raise ValueError(
                "insufficient unique materialization reserves for "
                f"{item_id}: found {len(private_candidates)}, required {private_limit}"
            )
        if (
            private_limit
            and len(activated_candidates) == 1
            and ("shared_reserve_pool" not in plan)
        ):
            raise ValueError(
                "materialization slot has no usable frozen fallback for "
                f"{item_id} ({source}/{tier})"
            )
        plans.append(plan)
    if len(plans) != len(selected):
        raise AssertionError("materialization plan does not cover every selected slot")
    used_reserves = [
        candidate["candidate_id"]
        for plan in plans
        for candidate in plan["candidates"][1:]
    ]
    if len(used_reserves) != len(set(used_reserves)):
        raise AssertionError("a private materialization reserve is assigned twice")
    return plans


def audit_activated_selection(
    *,
    census_path: Path,
    selected: list[dict[str, Any]],
    policy: Mapping[str, Any],
    qualification_manifest_path: Path | None = None,
    policy_path: Path | None = None,
    artifact_root: Path | None = None,
) -> dict[str, Any]:
    candidates = list(read_jsonl(census_path))
    if policy.get("schema_version") == "cadengbench-p.selection-policy.v2":
        if qualification_manifest_path is None or policy_path is None:
            raise ValueError(
                "selection-policy v2 audit requires frozen runtime qualification"
            )
        from .admission import (
            apply_qualification_records,
            load_qualification_records,
        )

        qualification_records = load_qualification_records(
            qualification_manifest_path,
            census_path=census_path,
            policy_path=policy_path,
            artifact_root=artifact_root,
        )
        candidates = apply_qualification_records(candidates, qualification_records)
    eligible = [value for value in candidates if value["eligibility"]["eligible"]]
    # Complexity and strata are deterministic selection-time annotations. The
    # immutable census intentionally stores source-native facts only, so every
    # independent audit must reconstruct these fields before recomputing metrics.
    _annotate_complexity(eligible, policy)
    _annotate_strata(eligible)
    _assert_quotas(selected, policy)
    return _selection_metrics(eligible, selected, policy)


def freeze_selection(
    *,
    census_path: Path,
    census_contract_path: Path,
    output_dir: Path,
    policy: Mapping[str, Any],
    policy_path: Path,
    source_staging_manifest_path: Path | None = None,
    qualification_manifest_path: Path | None = None,
    artifact_root: Path | None = None,
) -> dict[str, Any]:
    validate_selection_policy(policy)
    candidates = list(read_jsonl(census_path))
    _assert_unique_candidate_ids(candidates)
    for candidate in candidates:
        validate_candidate(candidate)
    qualification_manifest: dict[str, Any] | None = None
    if policy.get("schema_version") == "cadengbench-p.selection-policy.v2":
        if qualification_manifest_path is None:
            raise ValueError(
                "selection-policy v2 requires frozen runtime qualification before selection"
            )
        from .admission import (
            apply_qualification_records,
            load_qualification_records,
        )

        qualification_records = load_qualification_records(
            qualification_manifest_path,
            census_path=census_path,
            policy_path=policy_path,
            artifact_root=artifact_root,
        )
        candidates = apply_qualification_records(candidates, qualification_records)
        qualification_manifest = json.loads(
            qualification_manifest_path.read_text(encoding="utf-8")
        )
    eligible = [value for value in candidates if value["eligibility"]["eligible"]]
    _annotate_complexity(eligible, policy)
    _annotate_strata(eligible)
    selected = []
    for source in policy["source_quotas"]:
        selected.extend(
            _select_source(
                source,
                [value for value in eligible if value["source_key"] == source],
                policy,
            )
        )
    _assign_splits(selected, policy)
    _assign_challenge_overlay(selected, policy)
    selected.sort(key=lambda value: value["candidate_id"])
    for index, value in enumerate(selected, 1):
        prefix = {
            "benchcad": "benchcad",
            "futurecad": "futurecad",
            "fusion360": "fusion360",
        }[value["source_key"]]
        value["item_id"] = f"p_{prefix}_{index:06d}"
        value["selection_rank"] = index
        value["selection_authority"] = "deterministic_runtime_qualified_source_native"
    _assert_quotas(selected, policy)
    metrics = _selection_metrics(eligible, selected, policy)
    selection_path = output_dir / "selected_items.jsonl"
    report_path = output_dir / "selection_report.json"
    split_path = output_dir / "split_manifest.json"
    materialization_plan_path = output_dir / "materialization_plan.jsonl"
    shared_reserve_pool_path = output_dir / "materialization_shared_reserve_pools.jsonl"
    manifest_path = output_dir / "selection_manifest.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    shared_reserve_pools = _shared_materialization_reserve_pools(
        eligible, selected, policy
    )
    _write_stable_jsonl(shared_reserve_pool_path, shared_reserve_pools)
    shared_pool_artifact = {
        "path": str(shared_reserve_pool_path),
        "sha256": sha256_file(shared_reserve_pool_path),
    }
    materialization_plan = _materialization_plan(
        eligible,
        selected,
        policy,
        shared_pools=shared_reserve_pools,
        shared_pool_artifact=shared_pool_artifact,
    )
    split_manifest = {
        "schema_version": "cadengbench-p.preannotation-split.v1",
        "dataset_version": policy["dataset_version"],
        "split_seed": policy["split_seed"],
        "groups": [
            {
                "item_id": value["item_id"],
                "source_key": value["source_key"],
                "source_record_id": value["source_record_id"],
                "split_group_id": value["split_group_id"],
                "split": value["split"],
                "challenge_overlay": value["challenge_overlay"],
            }
            for value in selected
        ],
        "cross_split_duplicate_groups": [],
        "llm_features_used": False,
    }
    _write_stable_jsonl(selection_path, selected)
    _write_stable_jsonl(materialization_plan_path, materialization_plan)
    _write_stable_json(split_path, split_manifest)
    _write_stable_json(report_path, metrics)
    census_contract_path = census_contract_path.resolve()
    if not census_contract_path.is_file():
        raise FileNotFoundError(
            f"candidate census contract is missing: {census_contract_path}"
        )
    manifest_body = {
        "schema_version": "cadengbench-p.preannotation-selection-manifest.v2",
        "dataset_version": policy["dataset_version"],
        "target_size": policy["target_size"],
        "status": "frozen_before_annotation",
        "selection_stage": "preassigned_materialization_candidates",
        "selection_seed": policy["selection_seed"],
        "split_seed": policy["split_seed"],
        "policy_path": str(policy_path),
        "policy_sha256": sha256_file(policy_path),
        "census_path": str(census_path),
        "census_sha256": sha256_file(census_path),
        "census_contract_path": str(census_contract_path),
        "census_contract_sha256": sha256_file(census_contract_path),
        "selected_items_path": str(selection_path),
        "selected_items_sha256": sha256_file(selection_path),
        "selection_report_path": str(report_path),
        "selection_report_sha256": sha256_file(report_path),
        "materialization_plan_path": str(materialization_plan_path),
        "materialization_plan_sha256": sha256_file(materialization_plan_path),
        "materialization_shared_reserve_pools_path": str(shared_reserve_pool_path),
        "materialization_shared_reserve_pools_sha256": sha256_file(
            shared_reserve_pool_path
        ),
        "materialization_reserves_per_slot": {
            source: _reserve_rounds(policy, source)
            for source in sorted(policy["source_quotas"])
        },
        "materialization_reserve_compatibility": policy.get(
            "materialization_reserve_compatibility"
        ),
        "split_manifest_path": str(split_path),
        "split_manifest_sha256": sha256_file(split_path),
        "metrics": metrics,
        "annotation_started": False,
        "llm_features_used": False,
        "selection_algorithm": policy["selection_algorithm"],
    }
    if qualification_manifest_path is not None:
        qualification_manifest_path = qualification_manifest_path.resolve()
        manifest_body.update(
            {
                "qualification_manifest_path": str(qualification_manifest_path),
                "qualification_manifest_sha256": sha256_file(
                    qualification_manifest_path
                ),
                "qualification_contract_sha256": (qualification_manifest or {}).get(
                    "qualification_contract_sha256"
                ),
                "qualified_candidate_count": (qualification_manifest or {}).get(
                    "qualified_candidate_count"
                ),
            }
        )
    if source_staging_manifest_path is not None:
        source_staging_manifest_path = source_staging_manifest_path.resolve()
        if not source_staging_manifest_path.is_file():
            raise FileNotFoundError(
                f"source staging manifest is missing: {source_staging_manifest_path}"
            )
        manifest_body.update(
            {
                "source_staging_manifest_path": str(source_staging_manifest_path),
                "source_staging_manifest_sha256": sha256_file(
                    source_staging_manifest_path
                ),
            }
        )
    manifest = {**manifest_body, "manifest_sha256": sha256_json(manifest_body)}
    _write_stable_json(manifest_path, manifest)
    persisted_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    persisted_body = {
        key: value
        for key, value in persisted_manifest.items()
        if key != "manifest_sha256"
    }
    if persisted_manifest.get("manifest_sha256") != sha256_json(persisted_body):
        raise AssertionError(
            "persisted selection manifest does not match its canonical digest"
        )
    return manifest
