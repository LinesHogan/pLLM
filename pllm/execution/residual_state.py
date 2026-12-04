"""Execute immediate multi-field residual recurrences and verify chunk equivalence.

See residual_state_binding for compile-time validation and residual_state_schedule
for request scheduling."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils._pytree import tree_map

from pllm.contracts.semantic_graph import TaskSymbol
from pllm.contracts.write_contract import IN_PLACE, FieldKey, FieldWriteMode, WriteContract
from pllm.execution.gated_transition import GatedTransition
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
from pllm.execution.sparse_step import SparseStepProgram

PENDING_FIELDS: tuple[str, str, str] = ("_pending_rows_x", "_pending_rows_y", "_pending_length")

StepUpdates = torch.Tensor | dict[str, torch.Tensor]
StepResult = tuple[torch.Tensor, StepUpdates]
SiteArgument = TensorTree | int | ModuleCall


def slice_result(value: TensorTree, start: int, end: int) -> TensorTree:
    """Slice token tensors while preserving non-tensor leaves in auxiliary results."""

    def slice_leaf(item: TensorTree) -> TensorTree:
        return item[start:end] if isinstance(item, torch.Tensor) else item

    return tree_map(slice_leaf, value)


@dataclass(frozen=True)
class StepMemory:
    """Named request-state fields updated per token or on completion of a buffered chunk."""

    fields: tuple[tuple[str, StateInput], ...]
    task: TaskSymbol
    chunk: int = 1
    rule: Callable[..., StepResult] | None = None
    write_contract: WriteContract | None = None
    gated: GatedTransition | None = None
    buffered: bool = False
    sparse_dims: tuple[tuple[str, int], ...] = ()
    sparse_program: SparseStepProgram | None = None

    @property
    def author_fields(self) -> tuple[tuple[str, StateInput], ...]:
        return tuple(pair for pair in self.fields if pair[0] not in PENDING_FIELDS) if self.buffered else self.fields

    @property
    def written_fields(self) -> dict[FieldKey, FieldWriteMode]:
        if self.write_contract is None:
            return {name: IN_PLACE for name, _ in self.fields}
        return dict(self.write_contract.fields)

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
        fields = self.author_fields
        author_state = {name: state[name] for name, _ in fields}
        values = {source: author_state[name] for name, source in fields}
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
        merged = merge_state(author_state, updates, buffered=self.buffered)
        if writes is not None:
            writes.update(updates if isinstance(updates, dict) else author_state)
        return output, {**state, **merged} if self.buffered else merged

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
            return self.run_buffered(rewrite, place, state, x, y, extras or {})
        outputs: list[torch.Tensor] = []
        start = 0
        while start < len(x):
            chunk = use_chunks and self.rule is not None and len(x) - start >= self.chunk and len(x) > 1
            width = self.chunk if chunk else 1
            inputs = {
                source: slice_result(value, start, start + width) if isinstance(source, ResultInput) else value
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
        extras: Mapping[SiteInput, TensorTree],
        *,
        count: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Read each chunk from its starting carry and commit only complete chunks."""
        if count is None and not len(x):
            return x[:0], state
        length = state["_pending_length"]
        tails = (state["_pending_rows_x"], state["_pending_rows_y"])
        joined, progress = join_tail(tails, (x, y), length, len(x) if count is None else count, self.chunk)
        written = self.written_fields
        current = {name: state[name] for name, _ in self.author_fields}
        outputs: list[torch.Tensor] = []
        for start in range(0, len(joined[0]), self.chunk):
            if count is None and not x.is_meta and not bool(progress.valid > start):
                break
            end = start + self.chunk
            output, updated = self.invoke(
                rewrite,
                place,
                {name: value.clone() if name in written else value for name, value in current.items()},
                joined[0][start:end],
                joined[1][start:end],
                extras,
            )
            outputs.append(output)
            current = {
                name: torch.where(progress.trained >= end, updated[name], value) if name in written else value
                for name, value in current.items()
            }
        current = cast_state_for_storage(current, state)
        # save_tail writes in place. Cloning protects make_fx and grad inputs and preserves the original
        # length used to index rows below.
        current.update((name, state[name].clone()) for name in PENDING_FIELDS)
        save_tail(
            (current["_pending_rows_x"], current["_pending_rows_y"]), joined, current["_pending_length"], progress
        )
        positions = torch.arange(len(x), device=x.device) + length
        rows = outputs[0] if len(outputs) == 1 else torch.stack(outputs).flatten(0, 1)
        return rows[positions], current


def cast_state_for_storage(updated: dict[str, torch.Tensor], state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Publish buffered accumulators at page precision after the last chunk."""
    return {
        name: value.to(state[name].dtype) if value.dtype != state[name].dtype else value
        for name, value in updated.items()
    }


def merge_state(
    state: dict[str, torch.Tensor], updates: StepUpdates, *, buffered: bool = False
) -> dict[str, torch.Tensor]:
    """Keep omitted tensors by identity, including in-place updates made by the author."""
    if isinstance(updates, torch.Tensor) and len(state) == 1:
        name = next(iter(state))
        # A buffered tensor return may accumulate at a different precision until the span is published.
        if buffered and updates.shape == state[name].shape:
            return {name: updates}
        updates = {name: updates}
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
