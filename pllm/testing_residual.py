"""Check immediate residual schedules and their chunk rules against CPU token execution."""

from dataclasses import replace

import torch
from torch.utils._pytree import tree_map

from pllm.contracts.write_contract import FieldKey
from pllm.execution.gated_transition import execute_gated_transition
from pllm.execution.model_sites import DepthInput, ResultInput, SiteInput, StateInput, TensorTree
from pllm.execution.module_graph import ModuleCall
from pllm.execution.ptts.page_bundle_planning import sparse_entry_capacity
from pllm.execution.ptts.sparse_entry_pool import SparseEntryPool
from pllm.execution.residual_state import StepMemory
from pllm.execution.residual_state_schedule import StepMemorySchedule
from pllm.execution.sparse_step_execution import SparseStepExecution
from pllm.execution.task_memory import seeded_site_state
from pllm.execution.tensor_declaration import TensorDeclaration


def _fresh(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value.clone() for name, value in state.items()}


def _rows(extras: dict[SiteInput, TensorTree], count: int, start: int = 0) -> dict[SiteInput, TensorTree]:
    def prefix(t: torch.Tensor) -> torch.Tensor:
        return t[start : start + count]

    return {
        source: tree_map(prefix, value) if isinstance(source, ResultInput) else value
        for source, value in extras.items()
    }


def _check_chunk(
    schedule: StepMemorySchedule,
    memory: StepMemory,
    state: dict[str, torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    extras: dict[SiteInput, TensorTree],
    alternate: dict[SiteInput, TensorTree],
) -> None:
    rewrite = schedule.rewrite
    place = rewrite.places[0]
    actual, terminal = memory.invoke(rewrite, place, _fresh(state), x.clone(), y.clone(), extras, chunk=True)
    for end in range(1, len(x)):

        def replace_suffix(t: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
            return torch.cat((t[:end], other[end:]))

        varied = {
            source: tree_map(replace_suffix, value, alternate[source]) if isinstance(source, ResultInput) else value
            for source, value in extras.items()
        }
        other, _ = memory.invoke(
            rewrite, place, _fresh(state), replace_suffix(x, x + 1), replace_suffix(y, y - 1), varied, chunk=True
        )
        torch.testing.assert_close(
            actual[:end], other[:end], rtol=0, atol=0, msg=f"chunk_rule prefix causality at row {end}"
        )
    expected, final = memory.run(rewrite, place, _fresh(state), x, y, extras, use_chunks=False)
    torch.testing.assert_close(actual, expected, msg="chunk_rule output equivalence")
    for name in final:
        torch.testing.assert_close(terminal[name], final[name], msg=f"chunk_rule terminal field {name}")


def _check_bucket(
    schedule: StepMemorySchedule,
    memory: StepMemory,
    state: dict[str, torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    extras: dict[SiteInput, TensorTree],
    lengths: tuple[int, ...],
) -> None:
    # Use private split slots so an incorrect scatter cannot change the oracle.
    width = x.shape[1]
    lanes = len(lengths)
    count = torch.tensor(lengths)
    src = torch.arange(lanes)
    dst = (src + lanes).masked_fill(count == 0, -1)
    assert memory.recurrence is not None
    writes = dict(memory.recurrence.write_contract.fields)
    destinations = [dst if name in writes else torch.full_like(dst, -1) for name in state]
    table = torch.stack([src * width, count, *([src] * len(state)), *destinations])
    schedule.pools = tuple(torch.stack([value] * lanes + [torch.ones_like(value)] * lanes) for value in state.values())
    schedule.rows = torch.arange(lanes * width)
    bucket = schedule.bucket
    sparse = None
    if program := memory.sparse_program:
        rows = schedule.rows.view(lanes, width)[torch.arange(width) < count[:, None]]
        table[0] = count.cumsum(0) - count
        entries: dict[str, SparseEntryPool] = {}
        for (name, _), values in zip(memory.fields, schedule.pools, strict=True):
            if name in program.writes:
                mode = program.writes[name]
                shape = tuple(values.shape[1:])
                capacity = sparse_entry_capacity(len(values), shape[mode.dim], len(rows) * (mode.max_writes or 0))
                pool = SparseEntryPool(shape, mode.dim, len(values), capacity, dtype=values.dtype)
                for slot, value in enumerate(values):
                    pool.init_dense_slot(slot, value)
                entries[name] = pool
        sparse = SparseStepExecution(schedule.rewrite, memory, program, entries, schedule.pools, rows)
        sparse.prepare(table.numpy(), lengths)
        bucket = sparse.bucket
    actual = torch.zeros_like(x)
    sources = (*memory.invariants(schedule.rewrite), *schedule.rewrite.results)
    bucket(
        table,
        count > 0,
        width,
        x.flatten(0, 1),
        y.flatten(0, 1),
        actual.flatten(0, 1),
        tuple(extras[source] for source in sources),
    )
    if sparse is not None:
        sparse.finish(abort=False)
        for name, pool in sparse.entries.items():
            field = sparse.fields.index(name)
            schedule.pools[field].copy_(pool.materialize(torch.arange(2 * lanes)))
    for lane, length in enumerate(lengths):
        final = _fresh(state)
        for token in range(length):
            expected, final = memory.run(
                schedule.rewrite,
                schedule.rewrite.places[0],
                final,
                x[lane, token : token + 1],
                y[lane, token : token + 1],
                _rows(extras, 1, lane * width + token),
                use_chunks=False,
            )
            torch.testing.assert_close(actual[lane, token : token + 1], expected, msg="padded counted readout")
        torch.testing.assert_close(actual[lane, length:], torch.zeros_like(actual[lane, length:]))
        for (name, value), pool in zip(state.items(), schedule.pools, strict=True):
            torch.testing.assert_close(pool[lane], value, msg=f"padded counted source {name}")
            if length and name in writes:
                torch.testing.assert_close(pool[lane + lanes], final[name], msg=f"padded counted field {name}")
            else:
                torch.testing.assert_close(pool[lane], final[name], msg=f"padded counted field {name}")
                torch.testing.assert_close(pool[lane + lanes], torch.ones_like(value))


def _check_warmup(
    memory: StepMemory,
    schedule: StepMemorySchedule,
    state: dict[str, torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    extras: dict[SiteInput, TensorTree],
) -> None:
    assert memory.recurrence is not None and memory.recurrence.gated is not None
    gated = memory.recurrence.gated
    pools: dict[FieldKey, torch.Tensor] = {key: state[str(key)][None].clone() for key in gated.state_fields}
    slots = torch.zeros((len(pools), 1), dtype=torch.long)
    args = [x[:1, :1], y[:1, :1]]
    first = _rows(extras, 1)
    for source in (*memory.invariants(schedule.rewrite), *schedule.rewrite.results):
        value = first[source]
        assert isinstance(value, torch.Tensor)
        args.append(value.unsqueeze(0))

    def closed(*args: torch.Tensor) -> torch.Tensor:
        return torch.tensor(False)

    execute_gated_transition(replace(gated, gate=closed), pools, slots, slots, tuple(args), speculative=True)
    for key, pool in pools.items():
        torch.testing.assert_close(pool[0], state[str(key)], rtol=0, atol=0, equal_nan=True)


def check_step_schedule(schedule: StepMemorySchedule, declaration: TensorDeclaration, seed: int) -> list[str]:
    """Compare mixed live lengths, inactive lanes and extracted branch warmup with CPU references."""
    memory = schedule.memory
    assert isinstance(memory, StepMemory)
    rewrite = schedule.rewrite
    width = max(4, memory.chunk)
    lengths = (max(3, memory.chunk), 1, 0)
    generator = torch.Generator().manual_seed(seed)
    dtype = declaration.dimensions.dtype.torch
    shape = (3, width, declaration.dimensions.hidden_size)
    x, y = (torch.randn(shape, generator=generator, dtype=dtype) for _ in range(2))

    def initial(source: StateInput) -> torch.Tensor:
        value = seeded_site_state(declaration, replace(source, module=None), None, seed)
        assert isinstance(value, torch.Tensor)
        return value

    state = {name: initial(source) for name, source in memory.fields}
    extras: dict[SiteInput, TensorTree] = {source: initial(source) for source in memory.invariants(rewrite)}
    for result in rewrite.results:
        producer = result.producer
        assert producer is not None
        kwargs: dict[str, torch.Tensor | ModuleCall | int] = {}
        for name, source in producer.inputs:
            if isinstance(source, StateInput):
                kwargs[name] = seeded_site_state(declaration, source, None, seed)
            elif isinstance(source, DepthInput):
                kwargs[name] = producer.source_layer
            else:
                kwargs[name] = x.flatten(0, 1)
        extras[result] = producer.function(**kwargs)

    checked: list[str] = []
    if memory.rule is not None:
        k = memory.chunk
        _check_chunk(schedule, memory, state, x[0, :k], y[0, :k], _rows(extras, k), _rows(extras, k, width))
        checked.append(f"{rewrite.name} chunk_rule equivalence and prefix causality")

    _check_bucket(schedule, memory, state, x, y, extras, lengths)
    checked.append(f"{rewrite.name} padded counted schedule")
    if memory.recurrence is not None and memory.recurrence.gated is not None:
        _check_warmup(memory, schedule, state, x, y, extras)
        checked.append(f"{rewrite.name} gated warmup")
    return checked
