"""Source-aware feature lineage and visual mask audit helpers.

The package is intentionally independent of a CAD kernel.  Native replay is
represented by adapter contracts and explicit unavailable statuses; no helper
in this package treats a generated geometry proxy as source authority.
"""

from .adapters import (
    AdapterAvailability,
    ReplayAdapterContract,
    unavailable_replay_status,
)
from .matching import (
    GeometricMatch,
    geometric_signature_hash,
    match_geometric_signature,
    match_geometric_signatures,
    normalize_geometric_signature,
)
from .masks import audit_mask_coverage, classify_blank_mask, normalize_palette
from .records import (
    Authority,
    LineageAudit,
    LineageRecord,
    ProxyStatus,
    audit_lineage,
    normalize_lineage_record,
    normalize_lineage_records,
)
from .repair import build_repair_decision_manifest, is_promotable_lineage

__all__ = [
    "AdapterAvailability",
    "Authority",
    "GeometricMatch",
    "LineageAudit",
    "LineageRecord",
    "ProxyStatus",
    "ReplayAdapterContract",
    "audit_lineage",
    "audit_mask_coverage",
    "build_repair_decision_manifest",
    "classify_blank_mask",
    "geometric_signature_hash",
    "is_promotable_lineage",
    "match_geometric_signature",
    "match_geometric_signatures",
    "normalize_geometric_signature",
    "normalize_lineage_record",
    "normalize_lineage_records",
    "normalize_palette",
    "unavailable_replay_status",
]
