"""Bounded, seeded sampling and empirical parameter-space summaries."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import random
from typing import Mapping

from .relations import (
    EvaluationContext,
    Relation,
    ValueSource,
    ValueState,
    VariableRef,
    evaluate_relation,
)
from .units import Quantity, UnitError, coerce_quantity


@dataclass(frozen=True)
class ParameterDomain:
    """A bounded or discrete domain for one editable current parameter."""

    domain_id: str
    variable: VariableRef
    lower: Quantity | None = None
    upper: Quantity | None = None
    allowed_values: tuple[Quantity, ...] = ()

    def __post_init__(self) -> None:
        if not self.domain_id.strip():
            raise ValueError("domain_id must not be empty")
        if self.variable.source is not ValueSource.PARAMETER:
            raise ValueError("parameter domains must reference parameter values")
        if self.variable.state is not ValueState.CURRENT:
            raise ValueError("parameter domains must reference current values")
        if self.lower is not None:
            self.lower.in_unit(self.variable.unit)
        if self.upper is not None:
            self.upper.in_unit(self.variable.unit)
        if self.lower is not None and self.upper is not None:
            if self.lower.in_unit(self.variable.unit).value > self.upper.in_unit(self.variable.unit).value:
                raise UnitError("parameter lower bound exceeds upper bound")
        normalized = tuple(value.in_unit(self.variable.unit) for value in self.allowed_values)
        if len({value.value for value in normalized}) != len(normalized):
            raise UnitError("parameter allowed_values must be unique")
        object.__setattr__(self, "allowed_values", normalized)

    @property
    def key(self) -> str:
        return self.variable.key

    def contains(self, value: Quantity | float | int) -> bool:
        quantity = coerce_quantity(value, self.variable.unit)
        if self.lower is not None and quantity.value < self.lower.in_unit(self.variable.unit).value:
            return False
        if self.upper is not None and quantity.value > self.upper.in_unit(self.variable.unit).value:
            return False
        if self.allowed_values:
            return any(quantity.value == allowed.value for allowed in self.allowed_values)
        return True

    def can_sample_valid_value(self) -> bool:
        return bool(self.allowed_values) or (self.lower is not None and self.upper is not None)


@dataclass(frozen=True)
class ParameterSpace:
    """Observed contract domains and deterministic relation constraints.

    This object defines how to check a candidate point; it does not assert that
    every value between sampled or bounded points is feasible in a CAD kernel.
    """

    domains: tuple[ParameterDomain, ...]
    hard_relations: tuple[Relation, ...] = ()

    def __post_init__(self) -> None:
        ids = [domain.domain_id for domain in self.domains]
        keys = [domain.key for domain in self.domains]
        if len(ids) != len(set(ids)):
            raise ValueError("parameter domain IDs must be unique")
        if len(keys) != len(set(keys)):
            raise ValueError("parameter domains must not target the same key twice")


@dataclass(frozen=True)
class CandidateAssessment:
    valid: bool
    reasons: tuple[str, ...]


def assess_parameter_candidate(
    space: ParameterSpace,
    parameters: Mapping[str, Quantity | float | int],
) -> CandidateAssessment:
    """Check only declared domains and relations; unavailable evidence fails."""

    reasons: list[str] = []
    for domain in space.domains:
        if domain.key not in parameters:
            reasons.append(f"missing parameter {domain.key}")
            continue
        try:
            if not domain.contains(parameters[domain.key]):
                reasons.append(f"domain {domain.domain_id} rejected {domain.key}")
        except UnitError as exc:
            reasons.append(f"domain {domain.domain_id} unit error: {exc}")
    context = EvaluationContext(parameters=parameters)
    for relation in space.hard_relations:
        result = evaluate_relation(relation, context)
        if not result.passed:
            reasons.append(f"relation {relation.relation_id} {result.status.value}")
    return CandidateAssessment(not reasons, tuple(reasons))


class ProbeKind(str, Enum):
    VALID = "valid"
    INVALID = "invalid"


@dataclass(frozen=True)
class ParameterProbe:
    probe_id: str
    kind: ProbeKind
    parameters: Mapping[str, Quantity | float | int]
    assessment: CandidateAssessment
    construction_reason: str


@dataclass(frozen=True)
class SamplingBatch:
    kind: ProbeKind
    seed: int
    requested_count: int
    probes: tuple[ParameterProbe, ...]
    exhausted: bool
    exhaustion_reason: str | None = None

    @property
    def complete(self) -> bool:
        return len(self.probes) == self.requested_count and not self.exhausted


def sample_parameter_space(
    space: ParameterSpace,
    baseline_parameters: Mapping[str, Quantity | float | int],
    *,
    kind: ProbeKind,
    count: int,
    seed: int,
    max_attempts_per_probe: int = 64,
) -> SamplingBatch:
    """Generate reproducible probes using finite, deterministic attempt bounds."""

    if count < 0:
        raise ValueError("count must be non-negative")
    if max_attempts_per_probe <= 0:
        raise ValueError("max_attempts_per_probe must be positive")
    random_source = random.Random(seed)
    normalized = _normalized_baseline(space, baseline_parameters)
    probes: list[ParameterProbe] = []
    exhausted = False
    reason: str | None = None

    for index in range(count):
        if kind is ProbeKind.VALID:
            probe = _sample_valid_probe(
                space,
                normalized,
                index,
                random_source,
                max_attempts_per_probe,
            )
        else:
            probe = _sample_invalid_probe(space, normalized, index, random_source)
        if probe is None:
            exhausted = True
            reason = (
                "no declared invalid domain mutation is available"
                if kind is ProbeKind.INVALID
                else "bounded sampling could not find a declared valid point"
            )
            break
        probes.append(probe)
    return SamplingBatch(kind, seed, count, tuple(probes), exhausted, reason)


def _normalized_baseline(
    space: ParameterSpace, parameters: Mapping[str, Quantity | float | int]
) -> dict[str, Quantity | float | int]:
    normalized: dict[str, Quantity | float | int] = {}
    units_by_key = {domain.key: domain.variable.unit for domain in space.domains}
    for key, value in parameters.items():
        normalized[key] = (
            coerce_quantity(value, units_by_key[key]) if key in units_by_key else value
        )
    return normalized


def _sample_valid_probe(
    space: ParameterSpace,
    baseline: Mapping[str, Quantity | float | int],
    index: int,
    random_source: random.Random,
    max_attempts: int,
) -> ParameterProbe | None:
    if not all(domain.can_sample_valid_value() for domain in space.domains):
        return None
    for attempt in range(max_attempts):
        candidate = dict(baseline)
        for domain in space.domains:
            candidate[domain.key] = _sample_domain_value(domain, random_source)
        assessment = assess_parameter_candidate(space, candidate)
        if assessment.valid:
            return ParameterProbe(
                f"valid-{index:03d}",
                ProbeKind.VALID,
                candidate,
                assessment,
                f"seeded_uniform_or_discrete_attempt_{attempt}",
            )
    return None


def _sample_domain_value(domain: ParameterDomain, random_source: random.Random) -> Quantity:
    if domain.allowed_values:
        return domain.allowed_values[random_source.randrange(len(domain.allowed_values))]
    assert domain.lower is not None and domain.upper is not None
    lower = domain.lower.in_unit(domain.variable.unit).value
    upper = domain.upper.in_unit(domain.variable.unit).value
    return Quantity(random_source.uniform(lower, upper), domain.variable.unit)


def _sample_invalid_probe(
    space: ParameterSpace,
    baseline: Mapping[str, Quantity | float | int],
    index: int,
    random_source: random.Random,
) -> ParameterProbe | None:
    candidates = [domain for domain in space.domains if _invalid_value_for(domain) is not None]
    if not candidates:
        return None
    domain = candidates[(index + random_source.randrange(len(candidates))) % len(candidates)]
    invalid_value = _invalid_value_for(domain)
    assert invalid_value is not None
    candidate = dict(baseline)
    candidate[domain.key] = invalid_value
    assessment = assess_parameter_candidate(space, candidate)
    if assessment.valid:
        # This is deliberately a hard failure, not an attempt to manufacture a
        # different reason for invalidity from an incomplete contract.
        return None
    return ParameterProbe(
        f"invalid-{index:03d}",
        ProbeKind.INVALID,
        candidate,
        assessment,
        f"declared_domain_violation:{domain.domain_id}",
    )


def _invalid_value_for(domain: ParameterDomain) -> Quantity | None:
    unit = domain.variable.unit
    if domain.lower is not None:
        lower = domain.lower.in_unit(unit).value
        margin = max(1.0, abs(lower) * 0.1)
        return Quantity(lower - margin, unit)
    if domain.upper is not None:
        upper = domain.upper.in_unit(unit).value
        margin = max(1.0, abs(upper) * 0.1)
        return Quantity(upper + margin, unit)
    if domain.allowed_values:
        values = [value.value for value in domain.allowed_values]
        candidate = max(values) + max(1.0, abs(max(values)) * 0.1)
        while candidate in values:
            candidate += 1.0
        return Quantity(candidate, unit)
    return None


@dataclass(frozen=True)
class EmpiricalParameterSummary:
    """A sample summary that explicitly refuses continuous-validity claims."""

    total_observed: int
    valid_observed: int
    invalid_observed: int
    observed_value_extrema: Mapping[str, tuple[Quantity, Quantity]]
    continuous_validity_inference: str = "not_inferred"


def summarize_empirical_samples(
    batches: tuple[SamplingBatch, ...] | list[SamplingBatch],
) -> EmpiricalParameterSummary:
    probes = [probe for batch in batches for probe in batch.probes]
    extrema: dict[str, tuple[Quantity, Quantity]] = {}
    for probe in probes:
        for key, quantity in probe.parameters.items():
            # A raw value outside a declared domain has no unit declaration in
            # this sampling API.  It may participate in a relation through its
            # VariableRef, but cannot safely appear in a unit-aware summary.
            if not isinstance(quantity, Quantity):
                continue
            if key not in extrema:
                extrema[key] = (quantity, quantity)
                continue
            low, high = extrema[key]
            candidate = quantity.in_unit(low.unit)
            extrema[key] = (
                candidate if candidate.value < low.value else low,
                candidate if candidate.value > high.value else high,
            )
    return EmpiricalParameterSummary(
        total_observed=len(probes),
        valid_observed=sum(probe.assessment.valid for probe in probes),
        invalid_observed=sum(not probe.assessment.valid for probe in probes),
        observed_value_extrema=extrema,
    )
