"""Normalized, source-aware feature-lineage records and audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping


class Authority(str, Enum):
    """Evidence tiers used by the P pipeline."""

    SOURCE_EXPLICIT = "S0_source_explicit"
    DETERMINISTIC_GEOMETRY = "D1_deterministic_geometry"
    VERIFIED_REPLAY = "D2_verified_replay"
    CANDIDATE = "candidate"
    UNAVAILABLE = "unavailable"


class ProxyStatus(str, Enum):
    AUTHORITATIVE = "authoritative"
    PROXY = "proxy"
    UNAVAILABLE = "unavailable"
    CANDIDATE = "candidate"


_PROXY_AUTHORITIES = {
    Authority.DETERMINISTIC_GEOMETRY.value,
    Authority.CANDIDATE.value,
    Authority.UNAVAILABLE.value,
}


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if not isinstance(value, (list, tuple, set)):
        return []
    return sorted({item for item in value if isinstance(item, str) and item})


def _proxy_status(authority: str, value: Any) -> ProxyStatus:
    if isinstance(value, str):
        try:
            return ProxyStatus(value)
        except ValueError:
            pass
    if authority == Authority.VERIFIED_REPLAY.value or authority == Authority.SOURCE_EXPLICIT.value:
        return ProxyStatus.AUTHORITATIVE
    if authority == Authority.UNAVAILABLE.value:
        return ProxyStatus.UNAVAILABLE
    if authority == Authority.CANDIDATE.value:
        return ProxyStatus.CANDIDATE
    return ProxyStatus.PROXY


@dataclass(frozen=True)
class LineageRecord:
    """One source-feature to canonical-entity mapping.

    ``source_*`` and ``canonical_*`` IDs are deliberately separate.  A
    missing ID is retained as ``None`` and audited as unresolved rather than
    guessed from an array position or a CAD-kernel index.
    """

    record_id: str
    source_key: str
    source_record_id: str
    source_feature_id: str | None
    source_entity_id: str | None
    canonical_entity_id: str | None
    authority: str
    proxy_status: ProxyStatus
    mapping_status: str
    evidence_refs: tuple[str, ...] = ()
    geometric_signature: Mapping[str, Any] | None = None
    notes: tuple[str, ...] = ()

    @property
    def is_proxy(self) -> bool:
        return self.proxy_status in {
            ProxyStatus.PROXY,
            ProxyStatus.CANDIDATE,
            ProxyStatus.UNAVAILABLE,
        }

    @property
    def is_resolved(self) -> bool:
        return (
            self.mapping_status == "resolved"
            and self.source_entity_id is not None
            and self.canonical_entity_id is not None
        )

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["proxy_status"] = self.proxy_status.value
        payload["evidence_refs"] = list(self.evidence_refs)
        payload["notes"] = list(self.notes)
        return payload


def normalize_lineage_record(
    raw: Mapping[str, Any],
    *,
    default_source_key: str | None = None,
    default_source_record_id: str | None = None,
    default_authority: str = Authority.UNAVAILABLE.value,
) -> LineageRecord:
    """Normalize common source records without inferring missing mappings."""

    if not isinstance(raw, Mapping):
        raise TypeError("lineage record must be a mapping")
    source_key = _text(raw.get("source_key")) or default_source_key
    source_record_id = _text(raw.get("source_record_id")) or default_source_record_id
    record_id = _text(raw.get("record_id"))
    if not source_key or not source_record_id or not record_id:
        raise ValueError("record_id, source_key, and source_record_id are required")

    authority = _text(raw.get("authority")) or default_authority
    source_feature_id = _text(raw.get("source_feature_id")) or _text(raw.get("feature_id"))
    source_entity_id = _text(raw.get("source_entity_id")) or _text(raw.get("source_face_id"))
    canonical_entity_id = _text(raw.get("canonical_entity_id")) or _text(raw.get("canonical_face_id"))
    explicit_status = _text(raw.get("mapping_status"))
    if explicit_status:
        mapping_status = explicit_status
    elif source_entity_id and canonical_entity_id:
        mapping_status = "resolved"
    else:
        mapping_status = "unresolved"

    return LineageRecord(
        record_id=record_id,
        source_key=source_key,
        source_record_id=source_record_id,
        source_feature_id=source_feature_id,
        source_entity_id=source_entity_id,
        canonical_entity_id=canonical_entity_id,
        authority=authority,
        proxy_status=_proxy_status(authority, raw.get("proxy_status")),
        mapping_status=mapping_status,
        evidence_refs=tuple(_string_list(raw.get("evidence_refs"))),
        geometric_signature=raw.get("geometric_signature")
        if isinstance(raw.get("geometric_signature"), Mapping)
        else None,
        notes=tuple(_string_list(raw.get("notes"))),
    )


@dataclass(frozen=True)
class LineageAudit:
    records: tuple[LineageRecord, ...]
    collisions: tuple[dict[str, Any], ...]
    unresolved: tuple[dict[str, Any], ...]
    duplicate_record_ids: tuple[str, ...]
    counts: Mapping[str, int]

    def as_dict(self) -> dict[str, Any]:
        return {
            "records": [record.as_dict() for record in self.records],
            "collisions": list(self.collisions),
            "unresolved": list(self.unresolved),
            "duplicate_record_ids": list(self.duplicate_record_ids),
            "counts": dict(self.counts),
        }


def audit_lineage(records: Iterable[LineageRecord | Mapping[str, Any]]) -> LineageAudit:
    """Find collisions and unresolved mappings deterministically.

    A collision is reported for both fan-in (multiple source entities map to
    one canonical entity) and fan-out (one source entity maps to multiple
    canonical entities).  Neither case is silently deduplicated.
    """

    normalized = tuple(
        record if isinstance(record, LineageRecord) else normalize_lineage_record(record)
        for record in records
    )
    by_record_id: dict[str, int] = {}
    duplicate_ids: set[str] = set()
    for record in normalized:
        if record.record_id in by_record_id:
            duplicate_ids.add(record.record_id)
        by_record_id[record.record_id] = by_record_id.get(record.record_id, 0) + 1

    source_to_canonical: dict[str, set[str]] = {}
    canonical_to_source: dict[str, set[str]] = {}
    for record in normalized:
        if record.source_entity_id and record.canonical_entity_id:
            source_key = f"{record.source_key}:{record.source_record_id}:{record.source_entity_id}"
            source_to_canonical.setdefault(source_key, set()).add(record.canonical_entity_id)
            canonical_to_source.setdefault(record.canonical_entity_id, set()).add(source_key)

    collisions: list[dict[str, Any]] = []
    for source_id, canonical_ids in sorted(source_to_canonical.items()):
        if len(canonical_ids) > 1:
            record_ids = sorted(
                record.record_id
                for record in normalized
                if record.source_entity_id
                and f"{record.source_key}:{record.source_record_id}:{record.source_entity_id}" == source_id
            )
            collisions.append({
                "type": "source_fan_out",
                "source_entity_id": source_id,
                "canonical_entity_ids": sorted(canonical_ids),
                "record_ids": record_ids,
            })
    for canonical_id, source_ids in sorted(canonical_to_source.items()):
        if len(source_ids) > 1:
            record_ids = sorted(
                record.record_id
                for record in normalized
                if record.canonical_entity_id == canonical_id
                and f"{record.source_key}:{record.source_record_id}:{record.source_entity_id}" in source_ids
            )
            collisions.append({
                "type": "canonical_fan_in",
                "canonical_entity_id": canonical_id,
                "source_entity_ids": sorted(source_ids),
                "record_ids": record_ids,
            })

    unresolved: list[dict[str, Any]] = []
    for record in normalized:
        reasons = []
        if not record.source_entity_id:
            reasons.append("missing_source_entity_id")
        if not record.canonical_entity_id:
            reasons.append("missing_canonical_entity_id")
        if record.mapping_status != "resolved":
            reasons.append(record.mapping_status)
        if reasons:
            unresolved.append({"record_id": record.record_id, "reasons": sorted(set(reasons))})

    counts = {
        "records": len(normalized),
        "resolved": sum(record.is_resolved for record in normalized),
        "proxy": sum(record.is_proxy for record in normalized),
        "collisions": len(collisions),
        "unresolved": len(unresolved),
    }
    return LineageAudit(
        records=normalized,
        collisions=tuple(collisions),
        unresolved=tuple(unresolved),
        duplicate_record_ids=tuple(sorted(duplicate_ids)),
        counts=counts,
    )


def normalize_lineage_records(
    records: Iterable[LineageRecord | Mapping[str, Any]],
    *,
    default_source_key: str | None = None,
    default_source_record_id: str | None = None,
    default_authority: str = Authority.UNAVAILABLE.value,
) -> tuple[LineageRecord, ...]:
    """Normalize a batch while preserving input multiplicity for auditing."""

    return tuple(
        record
        if isinstance(record, LineageRecord)
        else normalize_lineage_record(
            record,
            default_source_key=default_source_key,
            default_source_record_id=default_source_record_id,
            default_authority=default_authority,
        )
        for record in records
    )


def is_promotable(record: LineageRecord) -> bool:
    """Return whether a record may support authoritative repair evidence."""

    return (
        record.proxy_status == ProxyStatus.AUTHORITATIVE
        and record.authority in {
            Authority.SOURCE_EXPLICIT.value,
            Authority.VERIFIED_REPLAY.value,
        }
        and record.is_resolved
    )
