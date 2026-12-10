"""Strict evidence registration and JSON-pointer reference resolution."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Mapping


_EVIDENCE_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]*$")
_EVIDENCE_KINDS = frozenset(
    {
        "source_artifact",
        "authoritative_external",
        "benchmark_requirement",
        "deterministic_geometry",
        "derived_observation",
    }
)
_THRESHOLD_KINDS = frozenset(
    {"source_artifact", "authoritative_external", "benchmark_requirement"}
)


class EvidenceError(ValueError):
    """Raised when evidence is malformed, missing, or used outside its authority."""


@dataclass(frozen=True)
class EvidenceReference:
    """An exact reference to an immutable evidence record or JSON sub-value."""

    evidence_id: str
    pointer: str = ""

    @classmethod
    def from_value(cls, value: "EvidenceReference | Mapping[str, Any] | str") -> "EvidenceReference":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(value)
        if isinstance(value, Mapping):
            evidence_id = value.get("evidence_id")
            pointer = value.get("pointer", "")
            if isinstance(evidence_id, str) and isinstance(pointer, str):
                return cls(evidence_id=evidence_id, pointer=pointer)
        raise EvidenceError("evidence reference must be an ID or {evidence_id, pointer} mapping")

    def as_dict(self) -> dict[str, str]:
        return {"evidence_id": self.evidence_id, "pointer": self.pointer}


class EvidenceRegistry:
    """Registry that resolves only declared evidence; it never fills missing facts."""

    def __init__(self, records: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]] = ()):
        self._records: dict[str, dict[str, Any]] = {}
        for record in records:
            self.add(record)

    def add(self, record: Mapping[str, Any]) -> None:
        if not isinstance(record, Mapping):
            raise EvidenceError("evidence record must be a mapping")
        evidence_id = record.get("evidence_id")
        kind = record.get("kind")
        authority = record.get("authority")
        content = record.get("content")
        if not isinstance(evidence_id, str) or not _EVIDENCE_ID.fullmatch(evidence_id):
            raise EvidenceError("evidence_id must be a stable non-empty identifier")
        if evidence_id in self._records:
            raise EvidenceError(f"duplicate evidence_id: {evidence_id}")
        if kind not in _EVIDENCE_KINDS:
            raise EvidenceError(f"unsupported evidence kind: {kind!r}")
        if not isinstance(authority, str) or not authority.strip():
            raise EvidenceError("evidence authority is required")
        if not isinstance(content, Mapping):
            raise EvidenceError("evidence content must be a mapping")
        artifact = record.get("artifact")
        if artifact is not None and not isinstance(artifact, Mapping):
            raise EvidenceError("evidence artifact must be a mapping when supplied")
        self._records[evidence_id] = {
            "evidence_id": evidence_id,
            "kind": kind,
            "authority": authority,
            "content": dict(content),
            **({"artifact": dict(artifact)} if artifact is not None else {}),
        }

    def __contains__(self, evidence_id: object) -> bool:
        return isinstance(evidence_id, str) and evidence_id in self._records

    def record(self, evidence_id: str) -> dict[str, Any]:
        try:
            record = self._records[evidence_id]
        except KeyError as exc:
            raise EvidenceError(f"unknown evidence_id: {evidence_id}") from exc
        return {
            **record,
            "content": _copy_json_value(record["content"]),
            **({"artifact": _copy_json_value(record["artifact"])} if "artifact" in record else {}),
        }

    def resolve(self, reference: EvidenceReference | Mapping[str, Any] | str) -> Any:
        ref = EvidenceReference.from_value(reference)
        if not _EVIDENCE_ID.fullmatch(ref.evidence_id):
            raise EvidenceError("evidence reference has an invalid evidence_id")
        record = self.record(ref.evidence_id)
        value: Any = record["content"]
        if ref.pointer == "":
            return _copy_json_value(value)
        if not ref.pointer.startswith("/"):
            raise EvidenceError("JSON pointer must be empty or start with '/'")
        for token in ref.pointer[1:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if isinstance(value, Mapping):
                if token not in value:
                    raise EvidenceError(f"evidence pointer does not resolve: {ref.pointer}")
                value = value[token]
            elif isinstance(value, list):
                if not token.isdigit():
                    raise EvidenceError(f"evidence pointer is not a list index: {ref.pointer}")
                index = int(token)
                if index >= len(value):
                    raise EvidenceError(f"evidence pointer does not resolve: {ref.pointer}")
                value = value[index]
            else:
                raise EvidenceError(f"evidence pointer descends into a scalar: {ref.pointer}")
        return _copy_json_value(value)

    def require_numeric(
        self, reference: EvidenceReference | Mapping[str, Any] | str
    ) -> float:
        value = self.resolve(reference)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EvidenceError("evidence reference must resolve to a numeric value")
        if not math.isfinite(float(value)):
            raise EvidenceError("evidence numeric value must be finite")
        return float(value)

    def kind_of(self, reference: EvidenceReference | Mapping[str, Any] | str) -> str:
        ref = EvidenceReference.from_value(reference)
        return str(self.record(ref.evidence_id)["kind"])

    def supports_threshold(
        self, reference: EvidenceReference | Mapping[str, Any] | str
    ) -> bool:
        ref = EvidenceReference.from_value(reference)
        self.require_numeric(ref)
        return self.kind_of(ref) in _THRESHOLD_KINDS

    def supports_requirement(
        self, reference: EvidenceReference | Mapping[str, Any] | str
    ) -> bool:
        ref = EvidenceReference.from_value(reference)
        self.resolve(ref)
        return self.kind_of(ref) in _THRESHOLD_KINDS


def _copy_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _copy_json_value(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_copy_json_value(child) for child in value]
    if isinstance(value, tuple):
        return [_copy_json_value(child) for child in value]
    return value
