"""Tensor-parallel admission proves placement through multi-output projection updates."""

import pytest
import torch

from pllm.contracts.parameter_overlay import Projection, ProjectionDelta, ProjectionShape
from pllm.execution.binding_base import Field
from pllm.execution.declaration import Dimensions
from pllm.execution.overlay_parallel import admit_update


def admit_chunk(update, arguments):
    target = Projection("down_proj", 0)
    dimensions = Dimensions(8, 32, (ProjectionShape(target, 4, 8, input_partitions=2),), tensor_parallel_size=2)

    admit_update(
        update,
        {"value": Field(lambda inputs, outputs: (outputs, inputs))},
        ProjectionDelta("weights", (target,)),
        dimensions,
        arguments,
        {},
        gradient=False,
        chunked=True,
    )


def admit(read, operand="input"):
    def update(w, x):
        return w + read(x), x

    admit_chunk(update, {"w": "value", "x": operand})


def test_rejects_shape_dependent_output_operand():
    def update(w, x, base):
        return (w if x.shape[-1] == 8 else base), x.float() @ w.T

    with pytest.raises(ValueError, match="not shard-local at output"):
        admit_chunk(update, {"w": "value", "x": "input", "base": "weight"})


@pytest.mark.parametrize(
    ("read", "operation"),
    (
        (lambda x: torch.full(x.shape, x.shape[-1], device=x.device).unbind(0)[-1], "full"),
        (lambda x: x.new_full(x.shape, x.shape[-1]).unbind(0)[-1], "new_full"),
        (lambda x: torch.full_like(x, x.shape[-1]).unbind(0)[-1], "full_like"),
        (lambda x: x.max(dim=-1).values.sum(), "max"),
        (lambda x: torch.var_mean(x, dim=-1)[0].sum(), "var_mean"),
        (lambda x: x.topk(1, dim=-1).values.sum(), "topk"),
        (lambda x: x.unbind(0)[1].sum(), "sum"),
    ),
)
def test_rejects_nonlocal_updates(read, operation):
    with pytest.raises(ValueError, match=rf"not shard-local at aten\.{operation}"):
        admit(read)


@pytest.mark.parametrize("read", (lambda x: x.unbind(0)[1], lambda x: x.split(1, dim=0)[1]))
def test_preserves_feature_shard_when_selecting_rows(read):
    admit(read)


def test_allows_tuple_reduction_of_replicated_target():
    admit(lambda x: x.max(dim=-1).values.sum(), operand="target")


def test_constant_fill_preserves_feature_shard():
    admit(lambda x: torch.full(x.shape, 3, device=x.device).unbind(0)[-1])
