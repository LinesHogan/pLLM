"""Version-read observations for the CPU schedule checker, independent of retained-pin selection."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from pllm.contracts.host_batch import StateImport
from pllm.contracts.packed_rows import PackedPhaseRow
from pllm.contracts.semantic_graph import (
    SamplerFeedbackInputSource,
    StateEffectKind,
    StateResource,
    StateScope,
    StateSelectionInputSource,
    TaskResultInputSource,
    TaskSymbol,
)
from pllm.contracts.state_ref import LineageId, StateRef
from pllm.execution.state_execution import StateExecution
from pllm.execution.step_input import StepInput
from pllm.execution.tensor_frame import TensorFrame
from pllm.execution.tensor_task import TensorTask

Point = tuple[str, int]
StateVersion = tuple[LineageId, int]


@dataclass
class VersionChecks:
    """Compare actual method reads with an independent history of step-entry publications."""

    history: list[dict[LineageId, StateRef]] = field(default_factory=lambda: [])
    expected: dict[tuple[TaskSymbol, str, str], int] = field(default_factory=lambda: {})
    lagged: frozenset[TaskSymbol] = frozenset()
    failures: list[str] = field(default_factory=lambda: [])
    values: dict[tuple[str, int, str], frozenset[tuple[str, int]]] = field(default_factory=lambda: {})
    sampler_versions: dict[Point, set[tuple[str, int]]] = field(default_factory=lambda: {})

    lineages: dict[tuple[str, StateResource], LineageId] = field(default_factory=lambda: {})
    published: dict[StateVersion, set[tuple[str, int]]] = field(default_factory=lambda: {})

    def begin(self, execution: StateExecution, value: StepInput) -> None:
        """Derive the permitted version before the executor selects its retained reader pages."""
        selection = execution.directory.select(value.rows.request_rows)
        entry = {ref.lineage_id: ref for ref in selection.refs}
        self.expected = {}
        self.sampler_versions.clear()
        self.lineages = {
            (row.identity.request_id, group.resource): selection.refs[int(index)].lineage_id
            for group in selection.groups
            for row, index in zip(selection.rows, group.state_indices, strict=True)
        }
        visibility = execution.arena.plan.timeline.visibility
        lag = 0 if visibility is None else visibility.lag
        self.lagged = frozenset(
            execution.arena.plan.semantic_graph.tasks[task.task_id].symbol
            for task in execution.plan.tasks
            if task.read_origin == "boundary" and lag
        )
        graph = execution.arena.plan.semantic_graph
        imported_state = graph.host_state(StateImport.schema) if isinstance(value.batch, StateImport) else None
        for task in execution.plan.tasks:
            symbol = execution.arena.plan.semantic_graph.tasks[task.task_id].symbol
            for group in selection.groups:
                for row, index in zip(selection.rows, group.state_indices, strict=True):
                    ref = selection.refs[int(index)]
                    if task.read_origin == "boundary" and lag:
                        # The oldest input of the last L steps the workload ran bounds visibility.
                        for before in self.history[-lag:]:
                            if ref.lineage_id in before:
                                ref = before[ref.lineage_id]
                                break
                    produced = any(
                        effect.resource == group.resource
                        and effect.kind is StateEffectKind.READ
                        and effect.version is not None
                        for effect in graph.tasks[task.task_id].effects
                    )
                    imported = (
                        produced
                        and imported_state is not None
                        and group.resource == imported_state.resource
                        and ref.version_id == 0
                    )
                    self.expected[symbol, str(group.resource), row.identity.request_id] = ref.version_id + int(imported)
        self.history.append(entry)

    def skip(self) -> None:
        """Forget the step just begun: the engine skips a step whose rows the workload does not read (prompt chunks,
        recomputed history), and publish_lag counts only the steps it runs."""
        self.history.pop()

    def record(self, task: TensorTask, data: TensorFrame, rows: Sequence[PackedPhaseRow]) -> None:
        """Inspect the version column used by the method, rather than trusting the planned distance."""
        for index, row in enumerate(rows):
            versions: set[tuple[str, int]] = set()
            point = row.identity.request_id, row.token_offset
            for name, source in task.sources.items():
                if isinstance(source, SamplerFeedbackInputSource) and task.ports[name].row_input == "sampled_tokens":
                    versions.update(self.sampler_versions.get(point, ()))
                if isinstance(source, StateSelectionInputSource) and data.fixed is not None:
                    resource = str(source.resource)
                    version = int(data.fixed.for_resource(source.resource).index.versions[index])
                    if task.symbol in self.lagged:
                        versions.add((f"{resource}@{row.token_offset}", version))
                    if not source.metadata:
                        versions.update(self.published.get((self.lineages[point[0], source.resource], version), ()))
                    expected = self.expected.get((task.symbol, resource, row.identity.request_id))
                    if expected is not None and version != expected:
                        self.failures.append(
                            f"[publish_lag / visibility] `{task.symbol}` request {row.identity.request_id!r}, "
                            f"state {resource!r} at token {row.token_offset} read version {version}; "
                            f"the declared timing permits version {expected}. "
                            "Report this message as a framework state-visibility bug."
                        )
                if isinstance(source, TaskResultInputSource):
                    versions.update(self.values.get((*point, f"method {source.task}.{source.output}"), ()))
            if (
                data.fixed is not None
                and task.training is not None
                and task.training.declaration.scope is StateScope.REQUEST
            ):
                # AdamW carries gradients from earlier draws into later versions, even after sampler reads realign.
                lineage = self.lineages[point[0], task.resource]
                version = int(data.fixed.for_resource(task.resource).index.versions[index])
                dependencies = self.published.get((lineage, version), set()) | versions
                if dependencies:
                    self.published.setdefault((lineage, version + 1), set()).update(dependencies)
            names = [f"method {task.symbol}.{name}" for name in task.outputs]
            if task.sampler_stage is not None:
                self.sampler_versions.setdefault(point, set()).update(versions)
                names.extend((f"sampler {task.symbol}", f"sampler weight {task.symbol}"))
            if task.decision:
                names.append(f"decision {task.symbol}")
            if task.export is not None:
                names.append(f"export {task.export.name}")
            for name in names:
                self.values[*point, name] = frozenset(versions)
