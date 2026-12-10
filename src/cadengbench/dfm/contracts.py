"""Common result semantics for deterministic DFM checks."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

from cadengbench.manufacturing.evidence import EvidenceError, EvidenceReference, EvidenceRegistry


CHECK_STATUSES = frozenset(
    {"pass", "fail", "not_applicable", "unsupported", "not_evaluated"}
)


class DFMContractError(ValueError):
    """Raised when a DFM contract violates evidence or type requirements."""


@dataclass(frozen=True)
class Threshold:
    value: float
    unit: str
    evidence_ref: EvidenceReference | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "Threshold":
        if not isinstance(value, Mapping):
            raise DFMContractError("threshold must be a mapping")
        numeric = value.get("value")
        unit = value.get("unit")
        if isinstance(numeric, bool) or not isinstance(numeric, (int, float)):
            raise DFMContractError("threshold value must be numeric")
        if not math.isfinite(float(numeric)):
            raise DFMContractError("threshold value must be finite")
        if not isinstance(unit, str) or not unit.strip():
            raise DFMContractError("threshold unit is required")
        reference = value.get("evidence_ref")
        return cls(
            value=float(numeric),
            unit=unit,
            evidence_ref=EvidenceReference.from_value(reference) if reference is not None else None,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "unit": self.unit,
            "evidence_ref": self.evidence_ref.as_dict() if self.evidence_ref else None,
        }


@dataclass(frozen=True)
class DFMCheckContract:
    check_id: str
    requirement: str
    process_family: str | None = None
    scenario_id: str | None = None
    severity: str = "advisory"
    threshold: Threshold | None = None
    requirement_evidence_ref: EvidenceReference | None = None
    context_evidence_ref: EvidenceReference | None = None
    context: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "DFMCheckContract":
        if not isinstance(value, Mapping):
            raise DFMContractError("DFM contract must be a mapping")
        check_id = value.get("check_id")
        requirement = value.get("requirement")
        if not isinstance(check_id, str) or not check_id.strip():
            raise DFMContractError("check_id is required")
        if not isinstance(requirement, str) or not requirement.strip():
            raise DFMContractError("requirement is required")
        severity = value.get("severity", "advisory")
        if severity not in {"fatal", "major", "advisory"}:
            raise DFMContractError("severity must be fatal, major, or advisory")
        process_family = value.get("process_family")
        scenario_id = value.get("scenario_id")
        if process_family is not None and not isinstance(process_family, str):
            raise DFMContractError("process_family must be a string when supplied")
        if scenario_id is not None and not isinstance(scenario_id, str):
            raise DFMContractError("scenario_id must be a string when supplied")
        threshold_value = value.get("threshold")
        requirement_ref = value.get("requirement_evidence_ref")
        context_ref = value.get("context_evidence_ref")
        context = value.get("context", {})
        if not isinstance(context, Mapping):
            raise DFMContractError("context must be a mapping")
        return cls(
            check_id=check_id,
            requirement=requirement,
            process_family=process_family,
            scenario_id=scenario_id,
            severity=severity,
            threshold=Threshold.from_mapping(threshold_value) if threshold_value is not None else None,
            requirement_evidence_ref=(
                EvidenceReference.from_value(requirement_ref)
                if requirement_ref is not None
                else None
            ),
            context_evidence_ref=(
                EvidenceReference.from_value(context_ref) if context_ref is not None else None
            ),
            context=dict(context),
        )


@dataclass(frozen=True)
class DFMCheckResult:
    check_id: str
    status: str
    applicability: str
    measurements: Mapping[str, Any]
    reason: str
    method: str
    threshold: Mapping[str, Any] | None = None
    affected_feature_ids: tuple[str, ...] = ()
    evidence_refs: tuple[Mapping[str, str], ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in CHECK_STATUSES:
            raise DFMContractError(f"unknown DFM result status: {self.status}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "status": self.status,
            "applicability": self.applicability,
            "measurements": dict(self.measurements),
            "reason": self.reason,
            "method": self.method,
            "threshold": dict(self.threshold) if self.threshold is not None else None,
            "affected_feature_ids": list(self.affected_feature_ids),
            "evidence_refs": [dict(reference) for reference in self.evidence_refs],
            "limitations": list(self.limitations),
        }


def not_applicable(
    contract: DFMCheckContract, reason: str, method: str, measurements: Mapping[str, Any] | None = None
) -> DFMCheckResult:
    return _result(contract, "not_applicable", "not_applicable", measurements or {}, reason, method)


def unsupported(
    contract: DFMCheckContract, reason: str, method: str, measurements: Mapping[str, Any] | None = None
) -> DFMCheckResult:
    return _result(contract, "unsupported", "unsupported", measurements or {}, reason, method)


def measurement_only(
    contract: DFMCheckContract,
    measurements: Mapping[str, Any],
    reason: str,
    method: str,
    affected_feature_ids: tuple[str, ...] = (),
    limitations: tuple[str, ...] = (),
) -> DFMCheckResult:
    return _result(
        contract,
        "not_evaluated",
        "applicable_measurement_only",
        measurements,
        reason,
        method,
        affected_feature_ids=affected_feature_ids,
        limitations=limitations,
    )


def evaluate_numeric_threshold(
    contract: DFMCheckContract,
    evidence: EvidenceRegistry,
    measured_value: float,
    measured_unit: str,
    comparison: str,
    measurements: Mapping[str, Any],
    method: str,
    affected_feature_ids: tuple[str, ...] = (),
    limitations: tuple[str, ...] = (),
) -> DFMCheckResult:
    if comparison not in {"minimum", "maximum"}:
        raise DFMContractError("comparison must be minimum or maximum")
    if isinstance(measured_value, bool) or not isinstance(measured_value, (int, float)):
        raise DFMContractError("measured_value must be numeric")
    if not math.isfinite(float(measured_value)):
        raise DFMContractError("measured_value must be finite")
    threshold, reason = _resolved_threshold(contract, evidence, measured_unit)
    if threshold is None:
        return measurement_only(
            contract,
            measurements,
            reason,
            method,
            affected_feature_ids=affected_feature_ids,
            limitations=limitations,
        )
    passed = measured_value >= threshold.value if comparison == "minimum" else measured_value <= threshold.value
    comparison_text = ">=" if comparison == "minimum" else "<="
    return _result(
        contract,
        "pass" if passed else "fail",
        "applicable_threshold_resolved",
        measurements,
        f"measured value {measured_value:g} {comparison_text} threshold {threshold.value:g} {threshold.unit}",
        method,
        threshold=threshold.as_dict(),
        affected_feature_ids=affected_feature_ids,
        evidence_refs=(threshold.evidence_ref.as_dict(),),
        limitations=limitations,
    )


def evaluate_boolean_requirement(
    contract: DFMCheckContract,
    evidence: EvidenceRegistry,
    actual: bool,
    measurements: Mapping[str, Any],
    method: str,
    affected_feature_ids: tuple[str, ...] = (),
    expected_context: Any = None,
    limitations: tuple[str, ...] = (),
) -> DFMCheckResult:
    reference = contract.requirement_evidence_ref
    if reference is None:
        return measurement_only(
            contract,
            measurements,
            "no evidence-backed or benchmark requirement resolves the boolean verdict",
            method,
            affected_feature_ids=affected_feature_ids,
            limitations=limitations,
        )
    try:
        resolved = evidence.resolve(reference)
        authorized = evidence.supports_requirement(reference)
    except EvidenceError as exc:
        return measurement_only(
            contract,
            measurements,
            f"requirement evidence is unresolved: {exc}",
            method,
            affected_feature_ids=affected_feature_ids,
            limitations=limitations,
        )
    if not authorized or (expected_context is not None and resolved != expected_context):
        return measurement_only(
            contract,
            measurements,
            "requirement evidence does not resolve this declared benchmark condition",
            method,
            affected_feature_ids=affected_feature_ids,
            limitations=limitations,
        )
    return _result(
        contract,
        "pass" if actual else "fail",
        "applicable_requirement_resolved",
        measurements,
        "declared evidence-backed requirement is satisfied" if actual else "declared evidence-backed requirement is violated",
        method,
        affected_feature_ids=affected_feature_ids,
        evidence_refs=(reference.as_dict(),),
        limitations=limitations,
    )


def _resolved_threshold(
    contract: DFMCheckContract, evidence: EvidenceRegistry, measured_unit: str
) -> tuple[Threshold | None, str]:
    threshold = contract.threshold
    if threshold is None:
        return None, "no threshold is declared; measurement is retained without a compliance verdict"
    if threshold.unit != measured_unit:
        return None, "threshold unit does not match the deterministic measurement unit"
    if threshold.evidence_ref is None:
        return None, "threshold lacks an evidence reference or explicit benchmark requirement"
    try:
        resolved = evidence.require_numeric(threshold.evidence_ref)
        authorized = evidence.supports_threshold(threshold.evidence_ref)
    except EvidenceError as exc:
        return None, f"threshold evidence is unresolved: {exc}"
    if not authorized:
        return None, "threshold evidence kind is not authoritative for a verdict"
    if not math.isclose(resolved, threshold.value, rel_tol=0.0, abs_tol=1e-12):
        return None, "threshold does not equal its referenced evidence value"
    return threshold, ""


def _result(
    contract: DFMCheckContract,
    status: str,
    applicability: str,
    measurements: Mapping[str, Any],
    reason: str,
    method: str,
    threshold: Mapping[str, Any] | None = None,
    affected_feature_ids: tuple[str, ...] = (),
    evidence_refs: tuple[Mapping[str, str], ...] = (),
    limitations: tuple[str, ...] = (),
) -> DFMCheckResult:
    return DFMCheckResult(
        check_id=contract.check_id,
        status=status,
        applicability=applicability,
        measurements=dict(measurements),
        reason=reason,
        method=method,
        threshold=threshold,
        affected_feature_ids=tuple(sorted(set(affected_feature_ids))),
        evidence_refs=evidence_refs,
        limitations=limitations,
    )
