"""One closed wire codec shared by source validation and execution boundaries."""

from __future__ import annotations

import io
import json
import pickle
from base64 import b64decode, b64encode
from collections.abc import Callable
from enum import IntEnum
from hashlib import sha256
from math import prod
from typing import Protocol, TypeVar

import torch
from cattrs import Converter
from cattrs.errors import ForbiddenExtraKeysError
from cattrs.gen import make_dict_unstructure_fn, override
from cattrs.strategies import configure_tagged_union

from pllm.contracts.semantic_graph import (
    HiddenInputSource,
    HostServiceInputSource,
    InputTokensInputSource,
    PackedRowsInputSource,
    PackedSamplerRowsInputSource,
    SamplerFeedbackInputSource,
    SemanticInputSource,
    StateSelectionInputSource,
    StepIdInputSource,
    TaskResultInputSource,
)
from pllm.contracts.tensor_layout import TensorFieldSpec

T = TypeVar("T")
_converter = Converter(forbid_extra_keys=True, detailed_validation=False)
_converter.register_unstructure_hook(
    TensorFieldSpec, make_dict_unstructure_fn(TensorFieldSpec, _converter, sparse_dim=override(omit_if_default=True))
)
_converter.register_unstructure_hook(torch.device, str)
_converter.register_structure_hook(torch.device, lambda value, _target: torch.device(str(value)))
_converter.register_unstructure_hook(IntEnum, lambda value: value.value)

_input_tags: dict[type[object], str] = {
    HiddenInputSource: "hidden",
    InputTokensInputSource: "input_tokens",
    StepIdInputSource: "step_id",
    PackedRowsInputSource: "packed_rows",
    PackedSamplerRowsInputSource: "packed_sampler_rows",
    SamplerFeedbackInputSource: "sampler_feedback",
    HostServiceInputSource: "host_service",
    StateSelectionInputSource: "state_selection",
    TaskResultInputSource: "result",
}
configure_tagged_union(SemanticInputSource, _converter, tag_generator=_input_tags.__getitem__, tag_name="kind")


def encode_boundary(value: object) -> str:
    try:
        return json.dumps(_converter.unstructure(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, AttributeError, KeyError, ValueError) as error:
        raise ValueError("invalid closed boundary value: " + str(error)) from error


def boundary_digest(*values: object) -> str:
    """Bind original typed parameters and cold facts with the same closed encoding."""
    return sha256(encode_boundary(values).encode("utf-8")).hexdigest()


def decode_boundary(payload: str, target: type[T]) -> T:
    """The caller supplies a statically bound type, never a type named by payload."""
    try:
        return _converter.structure(json.loads(payload), target)
    except (TypeError, AttributeError, KeyError, ValueError, ForbiddenExtraKeysError) as exc:
        raise ValueError("invalid closed boundary payload") from exc


class _Pickler(Protocol):
    def dump(self, obj: object, /) -> None: ...


def encode_pickle_b64(value: object, pickler: Callable[[io.BytesIO], _Pickler] = pickle.Pickler) -> str:
    """Frame a trusted process message using the sender's reduction rules."""
    buffer = io.BytesIO()
    pickler(buffer).dump(value)
    return b64encode(buffer.getvalue()).decode("ascii")


def decode_pickle_b64(payload: str) -> object:
    """Unpickle a message from a trusted peer."""
    return pickle.loads(b64decode(payload))


def encode_tensor_b64(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return b64encode(raw).decode("ascii")


def decode_tensor_b64(
    data: str, shape: tuple[int, ...], dtype: torch.dtype, *, max_bytes: int | None = None
) -> torch.Tensor:
    """Validate the frame before allocating writable CPU tensor storage."""
    size = prod(shape) * dtype.itemsize
    if any(dim < 0 for dim in shape) or len(data) != 4 * ((size + 2) // 3):
        raise ValueError("tensor byte count differs from its declared shape")
    if max_bytes is not None and size > max_bytes:
        raise ValueError("tensor exceeds the maximum byte count")
    raw = bytearray(b64decode(data, validate=True))
    if len(raw) != size:
        raise ValueError("tensor byte count differs from its declared shape")
    if not raw:
        return torch.empty(shape, dtype=dtype, device="cpu")
    return torch.frombuffer(raw, dtype=dtype).reshape(shape)
