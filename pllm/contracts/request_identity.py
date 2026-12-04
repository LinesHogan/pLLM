#!/usr/bin/env python3
"""Stable request identity resolved at the vLLM/private-API boundary."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class RequestKeyField(StrEnum):
    """Closed fields that can identify native request-scoped state."""

    REQUEST_ID = "request_id"
    PROMPT_INDEX = "prompt_index"
    SAMPLE_INDEX = "sample_index"
    ROUTE = "route"


_KEY_FIELD_BITS = {
    RequestKeyField.REQUEST_ID: 1,
    RequestKeyField.PROMPT_INDEX: 2,
    RequestKeyField.SAMPLE_INDEX: 4,
    RequestKeyField.ROUTE: 8,
}


def key_field_mask(fields: tuple[RequestKeyField, ...]) -> int:
    mask = 0
    for field in fields:
        mask |= _KEY_FIELD_BITS[field]
    return mask


def ordered_key_fields(
    fields: tuple[RequestKeyField, ...],
) -> tuple[RequestKeyField, ...]:
    """Return one exact canonical request-key declaration or reject it."""

    canonical = tuple(field for field in _KEY_FIELD_BITS if field in fields)
    if not fields or fields != canonical:
        raise ValueError("request key fields must be closed, sorted, and unique")
    return fields


@dataclass(frozen=True, slots=True)
class RequestIdentity:
    request_id: str
    prompt_index: int
    sample_index: int
    # User-computed routing value (regex, discriminator, tenant id); the framework
    # signs the key declaration and never interprets the value.
    route: str = ""


def prompt_rows(identities: Sequence[RequestIdentity], samples_per_prompt: int = 1) -> dict[str, int]:
    """Map prompt-major generate identities to their per-prompt input row."""
    return {identity.request_id: index // samples_per_prompt for index, identity in enumerate(identities)}
