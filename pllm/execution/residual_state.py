"""Execute immediate multi-field residual recurrences and verify chunk equivalence.

See residual_state_binding for compile-time validation and residual_state_schedule
for request scheduling; sparse_field owns entry-granular field versions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils._pytree import tree_map

from pllm.contracts.cross_step import RecurrenceGraph
from pllm.execution.cuda_graph import device_branch
from pllm.execution.model_sites import (
    DepthInput,
    Place,
    ResidualRewrite,
    ResultInput,
    SiteInput,
    StateInput,
    TensorTree,
)
from pllm.execution.module_graph import ModuleCall
from pllm.execution.overlay_task import join_tail, save_tail
from pllm.execution.sparse_field import SparseFieldPool, sparse_tensor, sparse_version
from pllm.execution.sparse_step import SparseStepProgram

StepUpdates = torch.Tensor | dict[str, torch.Tensor]
StepResult = tuple[torch.Tensor, StepUpdates]
SiteArgument = TensorTree | int | ModuleCall


def _slice_result(value: TensorTree, start: int, end: int) -> TensorTree:
    """Slice token tensors while preserving non-tensor leaves in auxiliary results."""

    def slice_leaf(item: TensorTree) -> TensorTree:
        return item[start:end] if isinstance(item, torch.Tensor) else item

    return tree_map(slice_leaf, value)


@dataclass(frozen=True)
class StepMemory:
    """Named carry fields with immediate token updates and an optional causal chunk rule."""

    fields: tuple[tuple[str, StateInput], ...]
    chunk: int = 1
    rule: Callable[..., StepResult] | None = None
    recurrence: RecurrenceGraph | None = None
    buffered: bool = False
    sparse_dims: tuple[tuple[str, int], ...] = ()
    sparse_program: SparseStepProgram | None = None

    @property
    def carry(self) -> StateInput:
        return self.fields[0][1]

    @property
    def carries(self) -> tuple[StateInput, ...]:
        return tuple(source for _, source in self.fields)

    def invariants(self, rewrite: ResidualRewrite) -> tuple[StateInput, ...]:
        return tuple(s for _, s in rewrite.inputs if isinstance(s, StateInput) and s not in self.carries)

    def bucket_sources(self, rewrite: ResidualRewrite) -> tuple[SiteInput, ...]:
        """Site inputs following the stream and branch in residual buckets."""
        return (*self.invariants(rewrite), *rewrite.results)

    def invoke(
        self,
        rewrite: ResidualRewrite,
        place: Place,
        state: dict[str, torch.Tensor],
        x: torch.Tensor,
        y: torch.Tensor,
        extras: Mapping[SiteInput, TensorTree],
        *,
        chunk: bool = False,
        writes: set[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        values = {source: state[name] for name, source in self.fields}
        kwargs: dict[str, SiteArgument] = {}
        for name, source in rewrite.inputs:
            if isinstance(source, DepthInput):
                kwargs[name] = rewrite.depth(place)
            elif isinstance(source, StateInput) and source in values:
                kwargs[name] = values[source]
            elif isinstance(source, StateInput) and source.module is not None:
                tensor = extras[source]
                assert isinstance(tensor, torch.Tensor)
                kwargs[name] = ModuleCall(source.module, tensor, False)
            else:
                kwargs[name] = extras[source]
        function = self.rule if chunk else rewrite.write
        assert function is not None
        output, updates = function(x, y, **kwargs)
        merged = merge_state(state, updates)
        for name, _ in self.sparse_dims:
            version = sparse_version(state[name])
            if version is not None and sparse_version(merged[name]) is None:
                merged[name] = sparse_tensor(version.pool.write_dense(version, merged[name]))
        if writes is not None:
            writes.update(updates if isinstance(updates, dict) else state)
        return output, merged

    def run(
        self,
        rewrite: ResidualRewrite,
        place: Place,
        state: dict[str, torch.Tensor],
        x: torch.Tensor,
        y: torch.Tensor,
        extras: Mapping[SiteInput, TensorTree] | None = None,
        *,
        use_chunks: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run one contiguous request span; immediate mode never retains an unfinished chunk."""
        if self.buffered:
            return self.run_buffered(rewrite, place, state, x, y, x.new_tensor(len(x), dtype=torch.long), extras or {})
        state = dict(state)
        for name, dim in self.sparse_dims:
            value = state[name]
            if sparse_version(value) is None and value.device.type == "cpu":
                pool = SparseFieldPool(value, dim, capacity=max(3 * value.shape[dim], 1))
                state[name] = sparse_tensor(pool.initial_version())
        outputs: list[torch.Tensor] = []
        start = 0
        while start < len(x):
            chunk = use_chunks and self.rule is not None and len(x) - start >= self.chunk and len(x) > 1
            width = self.chunk if chunk else 1
            inputs = {
                source: _slice_result(value, start, start + width) if isinstance(source, ResultInput) else value
                for source, value in (extras or {}).items()
            }
            output, updated = self.invoke(
                rewrite, place, state, x[start : start + width], y[start : start + width], inputs, chunk=chunk
            )
            outputs.append(output.clone())
            state = _own_replacements(state, updated)
            start += width
        return torch.cat(outputs) if outputs else x[:0], state

    def run_buffered(
        self,
        rewrite: ResidualRewrite,
        place: Place,
        state: dict[str, torch.Tensor],
        x: torch.Tensor,
        y: torch.Tensor,
        count: torch.Tensor,
        extras: Mapping[SiteInput, TensorTree],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Legacy chunk= semantics with separate dtype-preserving carry tensors."""
        length = state["_pending_length"]
        tails = (state["_pending_rows_x"], state["_pending_rows_y"])
        joined, _ = join_tail(tails, (x, y), length, self.chunk)
        valid = length + count
        trained = torch.div(valid, self.chunk, rounding_mode="floor") * self.chunk
        positions = torch.arange(len(x), device=x.device) + length
        outputs: list[torch.Tensor] = []
        written = (
            tuple(str(key) for key, _ in self.recurrence.write_contract.fields) if self.recurrence else tuple(state)
        )
        capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
        current = {k: v.clone() if k in written else v for k, v in state.items()}
        for start in range(0, len(joined[0]), self.chunk):
            rows = joined[0][start : start + self.chunk]
            readout = torch.zeros_like(rows)
            outputs.append(readout)
            active = (count > 0) & (valid > start)
            if not capturing and not x.is_meta and not bool(active):
                continue
            with device_branch(active, share_stream=True):
                output, updated = self.invoke(
                    rewrite,
                    place,
                    {k: v.clone() if k in written else v for k, v in current.items()},
                    rows,
                    joined[1][start : start + self.chunk],
                    extras,
                )
                readout.copy_(output)
                for key in written:
                    value = current[key]
                    value.copy_(torch.where(trained >= start + self.chunk, updated[key], value))
        current = {
            **current,
            **{k: state[k].clone() for k in ("_pending_rows_x", "_pending_rows_y", "_pending_length")},
        }
        save_tail(
            (current["_pending_rows_x"], current["_pending_rows_y"]), joined, current["_pending_length"], valid, trained
        )
        return torch.cat(outputs).index_select(0, positions), current


def merge_state(state: dict[str, torch.Tensor], updates: StepUpdates) -> dict[str, torch.Tensor]:
    """Keep omitted tensors by identity, including in-place updates made by the author."""
    if isinstance(updates, torch.Tensor) and len(state) == 1:
        updates = {next(iter(state)): updates}
    if not isinstance(updates, dict) or not updates.keys() <= state.keys():
        raise ValueError(
            "stateful residual must return (output, dict of declared fields); one field also accepts a tensor"
        )
    merged = dict(state)
    for name, value in updates.items():
        if (
            not isinstance(value, torch.Tensor)  # pyright: ignore[reportUnnecessaryIsInstance]
            or value.shape != state[name].shape
            or value.dtype != state[name].dtype
        ):
            raise ValueError(f"stateful residual field {name!r} must preserve its shape and dtype")
        merged[name] = value
    return merged


def _own_replacements(state: dict[str, torch.Tensor], updated: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Give each replaced field its own tensor before the next mutable invocation."""
    return {name: value if value is state[name] else value.clone() for name, value in updated.items()}


def check_chunk_rule_equivalence(
    step: Callable[..., StepResult],
    step_chunk: Callable[..., StepResult],
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    state: Mapping[str, torch.Tensor],
    inputs: Mapping[str, Any] | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> None:
    """Compare K token calls with one chunk call on CPU, including every terminal field.

    x and y contain exactly K rows. State keys name method arguments and returned
    fields. For aliases, use small wrappers mapping argument names to field names.
    Inputs are invariant keyword arguments. Samples are cloned before each path.
    This checks the supplied examples, not all possible values or chunk lengths.
    """
    if x.device.type != "cpu" or y.device.type != "cpu" or any(v.device.type != "cpu" for v in state.values()):
        raise ValueError("check_chunk_rule_equivalence requires CPU samples")
    if len(x) < 1 or len(x) != len(y):
        raise ValueError("chunk samples need the same positive token count")

    def clone_inputs() -> dict[str, Any]:
        return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in (inputs or {}).items()}

    sequential = {k: v.clone() for k, v in state.items()}
    outputs: list[torch.Tensor] = []
    kwargs = clone_inputs()
    for i in range(len(x)):
        output, updates = step(x[i : i + 1].clone(), y[i : i + 1].clone(), **sequential, **kwargs)
        sequential = _own_replacements(sequential, merge_state(sequential, updates))
        outputs.append(output.clone())
    chunk_state = {k: v.clone() for k, v in state.items()}
    output, updates = step_chunk(x.clone(), y.clone(), **chunk_state, **clone_inputs())
    chunk_state = merge_state(chunk_state, updates)
    try:
        torch.testing.assert_close(torch.cat(outputs), output, rtol=rtol, atol=atol)
        for key in state:
            torch.testing.assert_close(sequential[key], chunk_state[key], rtol=rtol, atol=atol, msg=f"carry {key}")
    except AssertionError as error:
        raise AssertionError(f"chunk_rule equivalence failed: {error}") from error
