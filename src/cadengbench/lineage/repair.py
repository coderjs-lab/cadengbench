"""Conservative repair decisions for lineage and mask audit outputs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from .records import LineageAudit, LineageRecord, is_promotable


def is_promotable_lineage(record: LineageRecord | Mapping[str, Any]) -> bool:
    """Never promote proxy, candidate, unavailable, collision, or unresolved data."""

    if not isinstance(record, LineageRecord):
        from .records import normalize_lineage_record

        record = normalize_lineage_record(record)
    return is_promotable(record)


def build_repair_decision_manifest(
    lineage: LineageAudit | Iterable[LineageRecord | Mapping[str, Any]],
    *,
    mask_audits: Iterable[Mapping[str, Any]] = (),
    adapter_statuses: Iterable[Mapping[str, Any]] = (),
    manifest_id: str = "lineage-repair-manifest",
) -> dict[str, Any]:
    """Build deterministic repair decisions without changing source authority.

    Decisions are recommendations only. A rejected proxy record is included
    in the manifest so downstream jobs cannot mistake omission for promotion.
    """

    if not isinstance(lineage, LineageAudit):
        from .records import audit_lineage

        lineage = audit_lineage(lineage)
    collision_records = {
        record_id
        for collision in lineage.collisions
        for record_id in collision.get("record_ids", [])
    }
    decisions: list[dict[str, Any]] = []
    for record in sorted(lineage.records, key=lambda item: item.record_id):
        promotable = is_promotable(record) and record.record_id not in collision_records
        if promotable:
            action, reason = "retain_authoritative", "authoritative resolved lineage"
        elif record.is_proxy:
            action, reason = "reject_promotion", "proxy or unavailable lineage cannot become authority"
        elif not record.is_resolved:
            action, reason = "repair_mapping", "mapping is unresolved"
        else:
            action, reason = "repair_collision", "mapping participates in a collision"
        decisions.append({
            "record_id": record.record_id,
            "action": action,
            "promotes_lineage": False,
            "source_authority": record.authority,
            "proxy_status": record.proxy_status.value,
            "reason": reason,
        })

    for audit in mask_audits:
        status = audit.get("blank_classification") or audit.get("status")
        if status in {"unresolved", "not_applicable"}:
            decisions.append({
                "record_id": f"mask:{audit.get('source', 'unknown')}",
                "action": "investigate_mask" if status == "unresolved" else "retain_not_applicable",
                "promotes_lineage": False,
                "source_authority": None,
                "proxy_status": None,
                "reason": f"mask status is explicitly {status}",
            })

    decisions.sort(key=lambda item: item["record_id"])
    return {
        "manifest_id": manifest_id,
        "schema_version": "cadengbench-p.lineage-repair-manifest.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "promotion_policy": {
            "proxy_lineage_promotable": False,
            "unresolved_lineage_promotable": False,
            "collision_lineage_promotable": False,
            "native_replay_required_for_replay_authority": True,
        },
        "lineage_audit": lineage.as_dict(),
        "adapter_statuses": [dict(status) for status in adapter_statuses],
        "decisions": decisions,
        "promoted_lineage_record_ids": [],
    }

