"""TensorExecutor: one tensor task's body over a fixed int64 row table, eager or captured, and how it writes its outputs.

TensorDeclaration.executables builds one per tensor task. Row-reading tasks gather every input through the
table and mask unselected rows on the device; tasks without row inputs evaluate directly.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field as dataclass_field, replace
from functools import partial
from typing import TypeVar

import numpy as np
import numpy.typing as npt
import torch

from pllm import _core
from pllm.contracts.backend_attachment import DecisionSpec
from pllm.contracts.packed_rows import PackedRows
from pllm.contracts.semantic_graph import StateResource, StateSelectionInputSource, TaskResultInputSource, TaskSymbol
from pllm.contracts.tensor_layout import LayoutFieldId
from pllm.contracts.write_contract import CopyOnly, WriteContract
from pllm.execution.cuda_stream import PinnedStaging
from pllm.execution.state_execution import StateTaskContext
from pllm.execution.step_capture import StepCapture
from pllm.execution.tensor_frame import (
    DecisionRows,
    FixedRows,
    ParameterGradients,
    RowIndex,
    RowPlan,
    TensorFrame,
    TensorMath,
    row_plan,
    training_observations,
)
from pllm.execution.tensor_program import ADAM, PageUpdate, PooledRoots, ResourceAccess, TaskOutput, TensorBatch
from pllm.execution.tensor_task import FieldWriter, TensorTask, field_writer_contract
from pllm.execution.torch_private import MemoryTrace, compiling_method, disable_current_modes, measure
from pllm.kernels.page_copy import copy_pages, gather_rows

Table = TypeVar("Table", torch.Tensor, npt.NDArray[np.int64])


def _tensor_argument(value: torch.Tensor) -> torch.Tensor:
    return value


def _warm_lookup(
    function: TensorMath,
    task: TensorTask,
    device: torch.device,
    host_inputs: frozenset[str],
    map_host: Callable[[torch.Tensor], torch.Tensor] | None,
    **inputs: torch.Tensor,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Compile on device samples while keeping the planning invocation shape-only."""
    with compiling_method("lookup", str(task.symbol)):
        with disable_current_modes():
            samples: dict[str, torch.Tensor] = {}
            host_samples: list[torch.Tensor] = []
            for name, value in inputs.items():
                host = name in host_inputs
                sample = torch.empty_strided(
                    value.shape, value.stride(), dtype=value.dtype, device="cpu" if host else device, pin_memory=host
                ).zero_()
                if host:
                    assert map_host is not None
                    # UVA views borrow their CPU storage until the device run completes.
                    host_samples.append(sample)
                    sample = map_host(sample)
                samples[name] = sample
            function(**task.arguments(samples))
            torch.cuda.current_stream(device).synchronize()
    return task.function(**task.arguments(inputs))


def _gather_field(pool: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Gather one field's state pages, filling padding slots with zero."""
    return pool.index_select(0, slots.clamp_min(0)).masked_fill(
        (slots < 0).reshape(-1, *(1 for _ in pool.shape[1:])), 0
    )


_cuda_gather: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.compile(  # pyright: ignore[reportUnknownMemberType]
    _gather_field, dynamic=True, fullgraph=True
)


@dataclass(frozen=True, slots=True)
class TableLayout:
    """One resource's segments in the shared int64 table, uploaded in one copy per step.

    rows          [6, R]   per row: sampler row, sample index, state (S: padding sink), version, packed row, active
    sources       [F, S+1] source page slot per field and state (-1: none)
    destinations  [F, S]   destination page slot per field and state (-1: do not write)
    row inputs    [K, 3]   address and strides of each token or sampler tensor
    """

    rows: int
    states: int
    fields: int
    row_inputs: int

    @property
    def shapes(self) -> tuple[tuple[int, ...], ...]:
        rows, states, fields = self.rows, self.states, self.fields
        return ((6, rows), (fields, states + 1), (fields, states), (self.row_inputs, 3))

    @property
    def size(self) -> int:
        return sum(math.prod(shape) for shape in self.shapes)

    def split(self, table: Table) -> tuple[Table, Table, Table, Table]:
        """Named views of `table` (a torch tensor or numpy array of `size` elements)."""
        views: list[Table] = []
        start = 0
        for shape in self.shapes:
            end = start + math.prod(shape)
            views.append(table[start:end].reshape(shape))
            start = end
        rows, sources, destinations, feedback = views
        return rows, sources, destinations, feedback


def reads_rows(task: TensorTask, tasks: Mapping[TaskSymbol, TensorTask]) -> bool:
    """Whether the task reads per-row inputs (hidden, feedback, request state), directly or upstream.

    Only such tasks have a fixed row table; the rest evaluate directly.
    """
    return task.decision or any(port.rowwise for item in task.dependencies(tasks) for port in item.ports.values())


@dataclass
class TensorExecutor:
    """One body and one result write for a tensor task, evaluated over masked fixed tables.

    Field writes (`@pllm.write`, imports) run in FieldWriteExecutor instead.
    """

    task: TensorTask
    tasks: Mapping[TaskSymbol, TensorTask]
    optimizer: PageUpdate | None = None
    capture: StepCapture | None = None
    device: torch.device = torch.device("cpu")
    filter_rows: bool = True
    all_rows: bool = False
    compiled: TensorMath | None = None
    reuse_results: bool = False
    table: torch.Tensor | None = None
    pools: tuple[torch.Tensor, ...] = ()
    results: tuple[torch.Tensor, ...] = ()
    decision_spec: DecisionSpec | None = None
    decision_buffer: torch.Tensor | None = None
    forward_weights: torch.Tensor | None = None
    gradients: torch.Tensor | None = None
    # Device [applied updates, trained rows] of the last training body.
    counters: torch.Tensor | None = None
    inputs: dict[str, torch.Tensor] = dataclass_field(default_factory=lambda: dict[str, torch.Tensor]())
    input_gradients: dict[tuple[str, str], torch.Tensor] = dataclass_field(
        default_factory=lambda: dict[tuple[str, str], torch.Tensor]()
    )
    hidden_inputs: Mapping[tuple[str, str, str], torch.Tensor] = dataclass_field(
        default_factory=lambda: dict[tuple[str, str, str], torch.Tensor]()
    )
    model_site_tasks: frozenset[TaskSymbol] = frozenset()
    pending_dependencies: tuple[TensorTask, ...] = ()
    staged_results: dict[tuple[TaskSymbol, str], torch.Tensor] = dataclass_field(
        default_factory=lambda: dict[tuple[TaskSymbol, str], torch.Tensor]()
    )
    active_rows: int = 0
    active_states: int = 0
    updated: tuple[int, ...] = ()
    read_fields: dict[StateResource, set[int]] = dataclass_field(init=False)
    row_input_names: tuple[str, ...] = ()
    row_input_values: tuple[torch.Tensor, ...] = ()
    resource_pools: dict[StateResource, dict[int, torch.Tensor]] = dataclass_field(
        default_factory=lambda: dict[StateResource, dict[int, torch.Tensor]]()
    )
    layouts: dict[StateResource, TableLayout] = dataclass_field(
        default_factory=lambda: dict[StateResource, TableLayout]()
    )
    staging: PinnedStaging = dataclass_field(default_factory=PinnedStaging)
    # Named segments bound to the fixed table; eager layouts are rebound each call.
    views: dict[StateResource, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = dataclass_field(
        default_factory=lambda: dict[StateResource, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]()
    )
    hidden_slots: torch.Tensor = dataclass_field(default_factory=lambda: torch.empty((0, 0), dtype=torch.long))
    rowwise: bool = dataclass_field(init=False, default=False)
    differentiates: bool = dataclass_field(init=False, default=False)
    differentiates_parameters: bool = dataclass_field(init=False, default=False)

    def __post_init__(self) -> None:
        self.rowwise = reads_rows(self.task, self.tasks)
        assert self.rowwise or self.optimizer is None
        dependencies = self.task.dependencies(self.tasks)
        self.read_fields = {}
        for task in dependencies:
            for port in task.ports.values():
                if port.field is not None and isinstance(port.source, StateSelectionInputSource):
                    self.read_fields.setdefault(port.source.resource, set()).add(port.field)
            for resource in task.policy.parameter_gradients:
                self.read_fields.setdefault(resource, set()).add(0)
        # Activation gradients need backward edges through staged dependencies. Only parameter gradients
        # need the separate float32 parameter leaf.
        self.differentiates = self.optimizer is not None or any(task.differentiable for task in dependencies)
        self.differentiates_parameters = self.optimizer is not None or any(
            task.policy.parameter_gradients for task in dependencies
        )
        self.row_input_names = tuple(
            sorted({port.row_input for task in dependencies for port in task.ports.values() if port.row_input})
        )
        assert self.capture is None or 8 * (6 * self.rows + self.state_count + 1) <= self.capture.budget.resident_bytes

    @property
    def rows(self) -> int:
        return self.capture.budget.input_shapes[0][0] if self.capture is not None else self.active_rows

    @property
    def state_count(self) -> int:
        return self.capture.states if self.capture is not None else self.active_states

    @property
    def paged(self) -> bool:
        """FP32 CUDA pages update through the paged AdamW kernel; others through Torch on gathered copies."""
        return self.device.type == "cuda" and self.pools[0].dtype == torch.float32

    @property
    def table_size(self) -> int:
        """Resource tables followed by one hidden slot column per bound locator."""
        return sum(layout.size for layout in self.layouts.values()) + len(self.hidden_inputs) * self.rows

    def _fill(self, host: npt.NDArray[np.int64], plan: RowPlan, layout: TableLayout) -> None:
        """Stage a RowPlan and row-input addresses into the zeroed fixed table."""
        assert (
            all(name == "input_tokens" for name in self.row_input_names[: layout.row_inputs]) or -1 not in plan.sampler
        )
        updated, slots = plan.writes if plan.writes is not None else ((), np.empty((0, layout.fields), dtype=np.int64))
        inputs = np.array(
            [
                (value.data_ptr(), value.stride(0), value.stride(1) if value.ndim > 1 else 1)
                for value in self.row_input_values[: layout.row_inputs]
            ],
            dtype=np.int64,
        ).reshape(-1, 3)
        _core.fill_table(
            host,
            plan.columns,
            plan.sources,
            np.asarray(updated, dtype=np.int64),
            slots,
            inputs,
            layout.rows,
            layout.states,
        )

    def _split(self) -> None:
        """Bind the table's resource views and hidden slot columns."""
        assert self.table is not None
        offset = 0
        for resource, layout in self.layouts.items():
            self.views[resource] = layout.split(self.table[offset : offset + layout.size])
            offset += layout.size
        self.hidden_slots = self.table[offset:].view(-1, self.rows)

    def _row_inputs(self, columns: torch.Tensor) -> dict[str, torch.Tensor]:
        locations = self.views[self.task.resource][3]
        return {
            name: gather_rows(location, columns[4] if name == "input_tokens" else columns[0], value)
            for name, location, value in zip(self.row_input_names, locations, self.row_input_values, strict=True)
        }

    def _frame(
        self, data: TensorFrame, batch: TensorBatch, borrowed: list[tuple[StateResource, int, torch.Tensor, int]]
    ) -> tuple[TensorFrame, TensorBatch]:
        tables: dict[StateResource, FixedRows] = {}
        resources: dict[StateResource, ResourceAccess] = {}
        for resource, layout in self.layouts.items():
            selected = batch.for_resource(resource) if resource else batch
            tables[resource], roots = self._resource_rows(
                resource, selected, layout, self.views[resource], self.resource_pools[resource], borrowed
            )
            resources[resource] = ResourceAccess(
                selected.selection, roots, selected.after_refs, selected.deferred, selected.reuse
            )
        table = tables.pop(self.task.resource)
        frame = replace(
            data,
            rows=PackedRows(data.rows.batch, np.repeat(data.rows.indices[:1], self.rows)),
            fixed=replace(table, resources=tables),
            input_gradients={},
            parameter_gradient_fields={},
        )
        return frame, replace(
            batch, roots=resources[self.task.resource].roots, resources=resources, results={}, observing=False
        )

    def _resource_rows(
        self,
        resource: StateResource,
        batch: TensorBatch,
        layout: TableLayout,
        views: tuple[torch.Tensor, ...],
        pools: dict[int, torch.Tensor],
        borrowed: list[tuple[StateResource, int, torch.Tensor, int]],
    ) -> tuple[FixedRows, PooledRoots]:
        columns, sources = views[0], views[1]
        # The eager optimizer updates gathered copies of its fields in place.
        copied = (
            set(range(ADAM))
            if resource == self.task.resource and self.optimizer is not None and not self.paged
            else set[int]()
        )
        reads = self.read_fields.get(resource, set()) | copied
        instance = batch.selection.instance
        gather = _cuda_gather if sources.is_cuda else _gather_field

        # A single-page instance has no alternate slot; borrow its pool instead of copying the network.
        def field_rows(field: int, slots: torch.Tensor) -> torch.Tensor:
            if field not in reads:
                return columns.new_empty((layout.states + 1, 0))
            pool = pools[field]
            if instance:
                if len(pool) == 1 and field not in copied and self.task.observe is None:
                    borrowed.append((resource, field, pool, pool._version))
                    return pool
                return pool.index_select(0, slots[:1])
            return gather(pool, slots)

        fields = tuple(field_rows(field, slots) for field, slots in enumerate(sources))
        rows = FixedRows(
            fields,
            layout.states,
            RowIndex(*columns[:5]),
            columns[5] > 0,
            {
                key: (pool, slots)
                for (key, pool), slots in zip(self.hidden_inputs.items(), self.hidden_slots, strict=True)
            },
            self._row_inputs(columns),
            leaf=fields[0].detach().to(torch.promote_types(fields[0].dtype, torch.float32)).requires_grad_(True)
            if self.differentiates_parameters and 0 in reads
            else None,
        )
        return rows, PooledRoots(resource, fields)

    def resident(self, capture_bytes: int) -> int:
        """Reserve graph residency for a captured body."""
        if self.capture is None:
            return 0
        return capture_bytes + 8 * self.table_size + sum(t.nbytes for t in self.staged_results.values())

    def warmup(
        self,
        data: TensorFrame,
        batch: TensorBatch,
        *,
        host_inputs: frozenset[str],
        map_host: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> None:
        """Exercise lookup compilation at binding using the planner's representative inputs."""
        task = self.task
        if self.compiled is not None:
            # Materialize raw tensors before adapting module parameters into callable arguments.
            task = replace(
                task,
                function=partial(_warm_lookup, self.compiled, task, self.device, host_inputs, map_host),
                ports={name: replace(port, adapt=_tensor_argument) for name, port in task.ports.items()},
            )
        executor = replace(self, task=task, compiled=None, resource_pools={}, layouts={}, views={}, staged_results={})
        measure(partial(executor.trace, data, batch))

    def execute_body(self, data: TensorFrame, batch: TensorBatch) -> None:
        """Evaluate the tensor task body with its staged inputs and result buffers."""
        task = (
            replace(self.task, function=self.compiled)
            if self.compiled is not None and MemoryTrace.active.get() is None
            else self.task
        )
        if not self.rowwise:
            task.evaluate(data, batch)
            self.results = tuple(batch.results[self.task.symbol, name] for name in self.task.outputs)
            return
        borrowed: list[tuple[StateResource, int, torch.Tensor, int]] = []
        frame, operands = self._frame(data, batch, borrowed)

        def verify_pages(authored: TensorTask) -> None:
            for resource, field, pool, before in borrowed:
                if pool._version != before:
                    name = next(
                        (
                            key
                            for key, port in authored.ports.items()
                            if port.field == field
                            and isinstance(port.source, StateSelectionInputSource)
                            and port.source.resource == resource
                        ),
                        str(field),
                    )
                    raise ValueError(
                        f"method `{authored.symbol}` mutates borrowed input `{name}` in place (immutable page {resource}.{field}); clone() before writing"
                    )

        sources: dict[tuple[str, str], torch.Tensor] = {}
        operands.results.update(self.staged_results)
        if self.capture is None:
            self.staged_results.clear()
        for dependency in self.pending_dependencies:
            sources |= dependency.evaluate(frame, operands)
            verify_pages(dependency)
        if self.optimizer is None:
            task.evaluate(frame, operands)
            verify_pages(task)
            self.forward_weights = (
                self.task.ports[self.task.policy.forward_rows].read(frame, operands)
                if self.task.policy.forward_rows
                else None
            )
            self.results = tuple(operands.results[self.task.symbol, name] for name in self.task.outputs)
            if self.decision_buffer is not None:
                # A view of a tap or state can be overwritten before commit. Capture the copy too.
                (value,) = self.results
                if (
                    value.shape != self.decision_buffer.shape
                    or value.dtype != self.decision_buffer.dtype
                    or value.device != self.decision_buffer.device
                ):
                    raise ValueError(f"@pllm.decision {task.symbol} changed its planned shape, dtype or device")
                self.decision_buffer.copy_(value)
                self.results = (self.decision_buffer,)
            return
        with torch.enable_grad():
            self.inputs, own = self.task.read(frame, operands)
            sources |= own
            trained, updates, last = self._selection(frame.table)
            result, derivatives = self.task.differentiate(self.inputs, sources, frame, trained)
            verify_pages(task)
        self.results = (result.detach(),)
        self.input_gradients = dict(zip(sources, (value.detach() for value in derivatives[1:]), strict=True))
        self.gradients = derivatives[0].detach()[: self.state_count].contiguous()
        self.counters = None if updates is None else torch.stack((updates.sum(), trained.sum()))
        _, slots, destinations, _ = self.views[self.task.resource]
        self.optimizer.staged(
            self.pools,
            frame.table.fields,
            slots,
            destinations,
            self.gradients,
            {field: self.inputs[key] for key, field in self.task.carries.items()},
            updates,
            last,
            paged=self.paged,
        )
        for key, value in operands.results.items():
            operands.results[key] = value.detach()

    def _selection(self, rows: FixedRows) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Which rows train, which states update and each state's last trained row (-1: none), on the device.

        `rows=` selects the trained rows; `update=` (or else the trained rows) selects the states whose optimizer
        fields change. Every other state publishes its fields unchanged, so selectors never sync the host.
        """
        policy, states = self.task.policy, rows.index.states
        trained = rows.active & self.inputs[policy.forward_rows] if policy.forward_rows else rows.active
        update_rows = self.inputs[policy.update_rows] if policy.update_rows in self.task.domains else None
        updates = None
        if policy.forward_rows or update_rows is not None:
            chosen = trained if update_rows is None else rows.active & update_rows
            count = states.new_zeros(rows.states + 1).index_add_(0, states, chosen.long())
            updates = count[: self.state_count] > 0
        last = None
        if self.task.carries:
            positions = torch.where(trained, torch.arange(len(states), device=states.device), -1)
            last = states.new_full((rows.states + 1,), -1).scatter_reduce_(0, states, positions, "amax")
            last = last[: self.state_count]
        return trained, updates, last

    def __call__(self, data: TensorFrame, batch: TensorBatch, context: StateTaskContext) -> TaskOutput:
        """Prepare operands, run the shared body or graph, then write invocation outputs."""
        scoped = self._scope(data, batch)
        if scoped is None:
            return TaskOutput()
        rows, selected, source_rows = scoped
        if self.reuse_results:
            return self._reuse(rows, selected, source_rows)
        if self.capture is not None:
            self.capture.order(selected.stream)
        capture_key = self._stage(rows, selected, context) if self.rowwise else ()
        if self.capture is None:
            self.execute_body(rows, selected)
        else:
            self._replay(rows, selected, capture_key)
        return self._output(data, batch, rows, selected, source_rows)

    def trace(self, data: TensorFrame, batch: TensorBatch) -> TaskOutput:
        """Run the body eagerly over a meta row table and without page writes, so planning can trace its
        memory, cost and result shapes."""
        scoped = self._scope(data, batch)
        if scoped is None:
            return TaskOutput()
        rows, selected, source_rows = scoped
        if self.reuse_results:
            return self._reuse(rows, selected, source_rows)
        if self.rowwise:
            self._inputs(rows, selected)
            plan = row_plan(rows, selected)
            self.updated = () if self.optimizer is None else tuple(plan.updated.tolist())
            self.table = torch.empty(self.table_size, device="meta", dtype=torch.long)
            self._split()
        self.execute_body(rows, selected)
        return self._output(data, batch, rows, selected, source_rows)

    def _scope(self, data: TensorFrame, batch: TensorBatch) -> tuple[TensorFrame, TensorBatch, int] | None:
        """The rows and states this task reads, and the row count before an export narrows them; None when it
        has no rows this step."""
        parent = batch
        if not self.task.resource:
            batch = batch.state_free()
        elif any(group.resource == self.task.resource for group in batch.selection.groups):
            batch = batch.for_resource(self.task.resource)
        rows = (
            data.step.rows.rows
            if self.all_rows
            else data.producer_rows(self.task.phase)
            if self.filter_rows
            else data.rows
        )
        # Multi-resource operations can arrive already scoped. Other tasks on this frame may select different roots.
        if rows != data.rows or batch.selection is not parent.selection or parent.resources:
            data = replace(data, rows=rows, plan=None)
        if not data.rows and self.task.phase is not None:
            return None
        source_rows = len(data.rows)
        prepared = data if self.task.export is None else self.task.export.prepare(data)
        if prepared is None or self.rowwise and not prepared.rows:
            return None
        return prepared, batch, source_rows

    def _reuse(self, data: TensorFrame, batch: TensorBatch, source_rows: int) -> TaskOutput:
        """Evaluate a sampler that reuses its producers' results directly, without a row table."""
        operands = batch
        if len(data.rows) < source_rows:
            inputs = dict(batch.results)
            for source in self.task.sources.values():
                assert isinstance(source, TaskResultInputSource)
                key = source.task, source.output
                if inputs[key].ndim and reads_rows(self.tasks[source.task], self.tasks):
                    inputs[key] = inputs[key][: len(data.rows)]
            operands = replace(batch, results=inputs)
        self.task.evaluate(data, operands)
        self.results = tuple(operands.results[self.task.symbol, name] for name in self.task.outputs)
        return self.write_outputs(data, batch, source_rows)

    def _stage(self, data: TensorFrame, batch: TensorBatch, context: StateTaskContext) -> tuple[int, ...]:
        """Stage the row table, with the private pages a training body writes; returns the hidden taps' capture key."""
        capture_key = self._inputs(data, batch)
        plan = row_plan(data, batch)
        self.updated = () if self.optimizer is None else tuple(plan.updated.tolist())
        if self.optimizer is not None:
            slots = context.owned_write_slots(batch.selection.refs.take(self.updated), copy_fields=CopyOnly(()))
            plan = replace(plan, writes=(self.updated, slots))
        self._prepare(plan, data, batch)
        return capture_key

    def _replay(self, data: TensorFrame, batch: TensorBatch, capture_key: tuple[int, ...]) -> None:
        assert self.capture is not None and self.table is not None
        table = self.table
        buffers = tuple(self.staged_results.values())
        if self.decision_spec is not None:
            if self.decision_buffer is None:
                self.decision_buffer = torch.empty(
                    self.decision_spec.shape(self.rows), dtype=self.decision_spec.dtype.torch, device=table.device
                )
            buffers = (*buffers, self.decision_buffer)
        self.capture.run(
            lambda: self.execute_body(data, batch),
            table,
            self.views[self.task.resource][2],
            capture_key,
            lambda: self.staging.copy_to(table),
            buffers,
        )

    def _output(
        self, frame: TensorFrame, parent: TensorBatch, data: TensorFrame, batch: TensorBatch, source_rows: int
    ) -> TaskOutput:
        """Write the body's outputs, with changed states numbered in the caller's selection."""
        if self.task.decision:
            result = self.results[0]
            if not result.ndim or result.shape[0] != self.rows:
                raise ValueError(
                    f"@pllm.decision {self.task.symbol} must return one value per row, got {tuple(result.shape)} for {self.rows} rows"
                )
        output = self.write_outputs(data, batch, source_rows)
        if self.task.decision:
            frame.decision = DecisionRows(
                data.rows.identities, tuple(data.rows.token_offsets.tolist()), batch.results[self.task.symbol, "value"]
            )
        frame.parameter_gradient_fields = data.parameter_gradient_fields
        if batch.selection is not parent.selection:
            positions = parent.selection.refs.positions(batch.selection.refs)
            output = replace(output, changed=tuple(positions[list(output.changed)].tolist()))
        return output

    def _inputs(self, data: TensorFrame, batch: TensorBatch) -> tuple[int, ...]:
        self.active_rows, self.active_states = len(data.rows), len(batch.roots)
        if not self.resource_pools or self.capture is None:
            resources = dict.fromkeys(
                (
                    self.task.resource,
                    *(
                        source.resource
                        for task in self.task.dependencies(self.tasks)
                        for source in task.sources.values()
                        if isinstance(source, StateSelectionInputSource)
                    ),
                )
            )
            for resource in resources:
                selected = batch.for_resource(resource) if resource else batch
                field_count = selected.roots.slot_matrix()[1].shape[1] if selected.roots else 0
                # Borrowing an unused field can claim a deferred copy or materialize a sparse pool.
                needed = (
                    range(field_count)
                    if self.optimizer is not None and resource == self.task.resource
                    else self.read_fields.get(resource, set())
                )
                pools = {
                    field: selected.roots.read_field_slots(field)[0] for field in sorted(needed) if field < field_count
                }
                if resource == self.task.resource:
                    states = self.state_count
                elif self.capture is None:
                    states = len(selected.roots)
                else:  # A captured reader of another resource: one instance root or one slot per row.
                    states = 1 if selected.selection.instance else self.rows
                self.resource_pools[resource] = pools
                self.layouts[resource] = TableLayout(
                    self.rows, states, field_count, len(self.row_input_names) if resource == self.task.resource else 0
                )
            self.pools = tuple(self.resource_pools[self.task.resource].values())
        taps = () if data.step.hidden is None else data.step.hidden_batch(batch.stream).taps
        self.hidden_inputs = {item.resource.locator_key: item.storage for item in taps}
        self.row_input_values = tuple(self._row_input(name, data, batch) for name in self.row_input_names)
        if batch.stream is not None:
            for value in self.row_input_values:
                value.record_stream(batch.stream)
        # A captured body bakes in each tap's address and shape; slices of one buffer share an address.
        tap_key = tuple(value for item in taps for value in (item.storage.data_ptr(), *item.storage.shape))
        return (*tap_key, *self._stage_results(batch))

    def _stage_results(self, batch: TensorBatch) -> tuple[int, ...]:
        dependencies = self.task.dependencies(self.tasks)
        needed = {self.task.symbol}
        pending: list[TensorTask] = []
        staged: dict[tuple[TaskSymbol, str], torch.Tensor] = {}
        addresses: list[int] = []
        for index, task in reversed(tuple(enumerate(dependencies))):
            if task.symbol not in needed:
                continue
            keys = tuple((task.symbol, name) for name in task.outputs)
            rowwise = reads_rows(task, self.tasks)
            # Re-evaluate when row geometry changes, when staging would sever backward edges, or when
            # export or training has effects beyond the cached rows.
            if (
                task is self.task
                or task.export is not None
                or task.training is not None
                or self.differentiates
                or task.phase != self.task.phase
                or (task.symbol in self.model_site_tasks) != self.all_rows
                or not all(key in batch.results for key in keys)
                or (
                    rowwise
                    and any(
                        value.ndim > 0 and len(value) != self.active_rows
                        for value in (batch.results[key] for key in keys)
                    )
                )
            ):
                needed.update(s.task for s in task.sources.values() if isinstance(s, TaskResultInputSource))
                if task is not self.task:
                    pending.append(task)
                continue
            for key in keys:
                value = batch.results[key]
                if batch.stream is not None and value.is_cuda:
                    value.record_stream(batch.stream)
                rows = rowwise and value.ndim > 0
                if self.capture is None:
                    staged[key] = value
                    continue
                shape = (self.rows, *value.shape[1:]) if rows else value.shape
                buffer = self.staged_results.get(key)
                if (
                    buffer is None
                    or buffer.shape != shape
                    or buffer.dtype != value.dtype
                    or buffer.device != value.device
                ):
                    buffer = value.new_empty(shape)
                if rows:
                    assert len(value) <= self.rows
                    buffer[len(value) :].zero_()
                    buffer[: len(value)].copy_(value)
                else:
                    buffer.copy_(value)
                staged[key] = buffer
                addresses.extend((index, buffer.data_ptr(), len(shape), *shape))
        self.pending_dependencies = tuple(reversed(pending))
        self.staged_results = staged
        return tuple(addresses)

    @staticmethod
    def _row_input(name: str, data: TensorFrame, batch: TensorBatch) -> torch.Tensor:
        if name == "input_tokens":
            assert data.step.input_tokens is not None
            return data.step.input_tokens
        assert batch.feedback is not None
        return batch.feedback.base_logits if name == "base_logits" else batch.feedback.sampled_tokens

    def _prepare(self, plan: RowPlan, data: TensorFrame, batch: TensorBatch) -> None:
        device = next(iter(self.hidden_inputs.values())).device if self.hidden_inputs else self.device
        size = self.table_size
        if self.table is None or self.table.numel() != size:
            self.table = torch.empty(size, dtype=torch.long, device=device)
            self._split()
        elif self.capture is None:
            self._split()
        with self.staging.fill(self.table) as host:
            offset = 0
            for resource, layout in self.layouts.items():
                selected = plan if resource == self.task.resource else RowPlan.build(data, batch.for_resource(resource))
                self._fill(host[offset : offset + layout.size], selected, layout)
                offset += layout.size
            taps = () if data.step.hidden is None else data.step.hidden.taps
            for tap in taps:
                host[offset : offset + self.rows] = tap.slots[0] if tap.slots.size else 0
                host[offset : offset + len(data.rows)] = tap.slots[plan.packed]
                offset += self.rows

    def write_outputs(self, data: TensorFrame, batch: TensorBatch, source_rows: int) -> TaskOutput:
        """Record results, gradients, losses and observations of the last body."""
        count = len(batch.roots) if self.optimizer is not None else len(data.rows)
        # Results without row inputs have no row axis to trim.
        values = tuple(
            retain_rows(
                result,
                count,
                copy=self.capture is not None or not (self.task.differentiable or self.reuse_results),
            )
            if self.rowwise
            else result
            for result in self.results
        )
        batch.results.update(((self.task.symbol, name), value) for name, value in zip(self.task.outputs, values))
        if self.optimizer is None:
            if self.task.export is not None:
                return self.task.export.output(values[0], data, batch, source_rows)
            if self.task.sampler_stage is not None:
                return self.task.sampler_output(data, batch, self.forward_weights)
            return TaskOutput()
        assert self.gradients is not None
        if batch.retain_gradients:
            data.input_gradients.update(
                (key, retain_rows(value, len(data.rows), copy=True)) for key, value in self.input_gradients.items()
            )
            data.parameter_gradient_fields = ParameterGradients(
                batch.selection.refs,
                retain_rows(self.gradients, len(batch.roots), copy=True),
                data.parameter_gradient_fields,
            )
        return TaskOutput(
            loss=values[0],
            changed=self.updated,
            loss_count=count,
            update_count=len(self.updated) if self.counters is None else 0,
            trained_rows=len(data.rows) if self.counters is None else 0,
            counters=None if self.counters is None else self.counters.clone(),
            observations=training_observations(data, batch, values[0], self.inputs),
        )


@dataclass
class FieldWriteExecutor:
    """Store a write's field values into the issued private pages of the written states, captured on CUDA.

    The values are staged into persistent buffers, one row per written state; the table holds each field's
    destination slots (-1: do not write).
    """

    writer: FieldWriter
    capture: StepCapture | None = None
    buffers: tuple[torch.Tensor, ...] = ()
    targets: tuple[torch.Tensor, ...] = ()
    bounds: tuple[torch.Tensor | None, ...] = ()
    table: torch.Tensor | None = None
    rows: torch.Tensor | None = None
    staging: PinnedStaging = dataclass_field(default_factory=PinnedStaging)
    write_contract: WriteContract | None = None

    def contract_for(self, shapes: tuple[tuple[int, ...], ...]) -> WriteContract:
        return field_writer_contract(self.writer, shapes)

    def resident(self, capture_bytes: int) -> int:
        """Reserve graph residency; import stores need only their table and staged values."""
        if self.capture is None:
            return 0
        if self.writer.source is None:
            # Import graphs only store into pages: every allocation is in the table and staging.
            assert self.table is not None
            return min(capture_bytes, sum(value.untyped_storage().nbytes() for value in (self.table, *self.buffers)))
        return capture_bytes

    def _store(self) -> None:
        assert self.table is not None and self.rows is not None
        for value, target, destinations, bounds in zip(
            self.buffers, self.targets, self.table, self.bounds, strict=True
        ):
            copy_pages(value, target, self.rows, destinations, bounds)

    def __call__(self, data: TensorFrame, batch: TensorBatch, context: StateTaskContext) -> TaskOutput:
        """Stage the selected states' values and destinations, then store them in one body or graph replay."""
        writer = self.writer
        selected = writer.select(data, batch.selection)
        if not selected:
            return TaskOutput()
        values = writer.values(data, batch, selected, validate=True)
        if self.capture is not None:
            self.capture.order(batch.stream)
        batch, updated = self._stage(batch, selected, values)
        table = self.table
        assert table is not None
        contract = self.write_contract
        assert contract is not None
        fields = tuple(LayoutFieldId(int(field)) for field, _ in contract.fields)
        # Every selected full field is stored below, so no deferred claim is needed. Partial fields
        # inherit their entire source page before the slice store; other fields remain shared.
        copies = tuple(LayoutFieldId(int(field)) for field, mode in contract.fields if mode.requires_pre_copy)
        write = context.prepare_owned_write(
            batch.selection.refs.take(updated), fields=(fields,) * len(updated), copy_fields=CopyOnly(copies)
        )
        slots = context.arena.slot_matrix(write, write.after_refs)[1]
        generations = context.arena.write_generations(write, writer.resource)
        for field in fields:
            context.arena.pools[writer.resource].invalidate_tail(field, slots[:, field], generations[:, field])
        with self.staging.fill(table) as destinations:
            destinations.fill(-1)
            destinations[:, : len(updated)] = slots[:, [view.field for view in writer.fields]].T
        if self.capture is None:
            self._store()
        else:
            self.capture.run(
                self._store,
                table,
                table,
                tuple(b.data_ptr() for b in self.bounds if b is not None),
                lambda: self.staging.copy_to(table),
                self.buffers,
            )
        return TaskOutput(changed=selected, update_count=len(selected))

    def trace(self, data: TensorFrame, batch: TensorBatch) -> TaskOutput:
        """Validate and store the values eagerly into no destination, so planning can trace the write."""
        selected = self.writer.select(data, batch.selection)
        if not selected:
            return TaskOutput()
        self._stage(batch, selected, self.writer.values(data, batch, selected, validate=True))
        self._store()
        return TaskOutput(changed=selected, update_count=len(selected))

    def _stage(
        self, batch: TensorBatch, selected: tuple[int, ...], values: tuple[torch.Tensor, ...]
    ) -> tuple[TensorBatch, tuple[int, ...]]:
        """Copy the values into the persistent buffers and bind the written pools; returns the written resource's
        batch and the selected states' positions in it."""
        parent = batch
        if any(group.resource == self.writer.resource for group in batch.selection.groups):
            batch = batch.for_resource(self.writer.resource)
        updated: tuple[int, ...] = tuple(batch.selection.refs.positions(parent.selection.refs.take(selected)).tolist())
        if self.write_contract is None:
            self.write_contract = self.contract_for(tuple(tuple(field.shape) for field in batch.roots[updated[0]]))
        states = len(batch.roots) if self.capture is None else self.capture.states
        self.targets = tuple(
            view.read(batch.roots.read_field_slots(view.field)[0], pooled=True) for view in self.writer.fields
        )
        if not self.buffers or len(self.buffers[0]) != states:
            self.buffers = tuple(target.new_zeros((states, *target.shape[1:])) for target in self.targets)
            self.table = values[0].new_full((len(self.writer.fields), states), -1, dtype=torch.long)
            self.rows = torch.arange(states, device=values[0].device)
        for buffer, value in zip(self.buffers, values, strict=True):
            assert len(value) == len(selected)
            buffer[: len(value)].copy_(value.detach())
        tails = batch.roots.tail_bounds()
        self.bounds = tuple((b := tails.get(view.field)) and b.values for view in self.writer.fields)
        return batch, updated


def retain_rows(value: torch.Tensor, count: int, *, copy: bool) -> torch.Tensor:
    """Own graph outputs; ordinary eager results retain their autograd edges."""
    value = value[:count] if value.ndim else value
    return value.detach().clone() if copy else value
