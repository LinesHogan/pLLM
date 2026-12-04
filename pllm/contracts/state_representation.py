"""Closed physical provider plans for versioned tensor state."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from pllm.contracts.state_ref import LayoutId


class StateDeviceKind(StrEnum):
    CPU = "cpu"
    CUDA = "cuda"


@dataclass(frozen=True, slots=True)
class StateProviderPlan:
    """Physical pages and capabilities reserved for one state resource."""

    resource: str
    device_kind: StateDeviceKind
    layout_id: LayoutId
    max_admitted_lineages: int
    # Pages per field, in layout order: older versions keep only the fields their readers pin.
    page_capacities: tuple[int, ...]
    reserved_bytes: int
    capabilities: tuple[str, ...] = ()
    host_bytes: int = 0
    # Dense fields planned for single-page destructive in-place overwrite (poison-on-abort).
    in_place_fields: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class StateRepresentationDecision:
    plans: tuple[StateProviderPlan, ...]
    reserved_bytes: int


__all__ = [
    "StateDeviceKind",
    "StateProviderPlan",
    "StateRepresentationDecision",
]
