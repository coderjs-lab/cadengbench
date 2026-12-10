"""Kernel/replay adapter contracts with honest unavailable states."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping, Protocol


class AdapterAvailability(StrEnum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


class ReplayAdapter(Protocol):
    """Contract for an external native replay implementation.

    Implementations must return a signed/evidence-bearing result from the
    source-native environment. This package deliberately supplies no CAD
    kernel replay or prefix-replay implementation.
    """

    name: str

    def replay(self, source_record: Mapping[str, Any], prefix: int) -> Mapping[str, Any]:
        ...


@dataclass(frozen=True)
class ReplayAdapterContract:
    name: str
    availability: AdapterAvailability
    supports_prefix_replay: bool
    status: str
    reason: str
    result_authority: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "availability": self.availability.value,
            "supports_prefix_replay": self.supports_prefix_replay,
            "status": self.status,
            "reason": self.reason,
            "result_authority": self.result_authority,
        }


def unavailable_replay_status(
    adapter_name: str,
    *,
    reason: str,
    supports_prefix_replay: bool = False,
) -> ReplayAdapterContract:
    """Create an explicit unavailable contract instead of fabricating replay."""

    if not adapter_name or not reason:
        raise ValueError("adapter_name and reason are required")
    return ReplayAdapterContract(
        name=adapter_name,
        availability=AdapterAvailability.UNAVAILABLE,
        supports_prefix_replay=supports_prefix_replay,
        status="replay_unavailable",
        reason=reason,
        result_authority=None,
    )

