//! Select task points and lanes, and account the memory of the placed tasks.

use super::semantic_graph::{
    canonical_ascii_json, decode_graph, decode_timeline, validate_graph, ImplementationCandidate,
    InputSource, OutputKind, RequestKeyField, SemanticGraph, SemanticTask, StateEffectKind,
    StateScope, Timeline, VisibilityKind,
};
use super::state_representation::{
    check_decision, decode_decision as decode_state, StateRepresentationDecision,
};
use super::version_hazards;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct ScheduleDecision {
    pub(crate) tasks: Vec<PhysicalTask>,
    peak_memory_bytes: u64,
    recompute_rejection: Option<String>,
}

impl ScheduleDecision {
    pub(super) fn score(&self) -> [u64; 2] {
        [self.peak_memory_bytes, self.tasks.len() as u64]
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Lane {
    Main,
    Side,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ReadOrigin {
    Entry,
    Boundary,
    Latest,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct PhysicalTask {
    pub(crate) task_id: u32,
    pub(crate) implementation_id: String,
    pub(crate) anchor_id: u32,
    #[serde(default)]
    pub(crate) release_values: Vec<u32>,
    pub(crate) lane: Lane,
    pub(crate) read_origin: ReadOrigin,
    pub(crate) read_distance: u64,
}

fn error(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

fn task_index(graph: &SemanticGraph, symbol: &str) -> usize {
    graph
        .tasks
        .binary_search_by(|task| task.symbol.as_str().cmp(symbol))
        .expect("edges and results name declared tasks")
}

pub(super) struct GraphIndex {
    dependencies: Vec<(usize, usize, i64)>,
    pub(super) order: Vec<usize>,
    pub(super) windows: Vec<(u32, u32)>,
}

fn graph_index(
    graph: &SemanticGraph,
    timeline: &Timeline,
    state: Option<&StateRepresentationDecision>,
) -> Result<GraphIndex, String> {
    let anchors: HashMap<_, _> = (timeline.anchors.iter())
        .enumerate()
        .map(|(index, anchor)| (anchor.symbol.as_str(), index as u32))
        .collect();
    let anchor = |task: &SemanticTask, symbol: &str| {
        anchors.get(symbol).copied().ok_or_else(|| {
            format!(
                "task {} runs at anchor {symbol}, which this backend does not provide; \
                 move the operation to a phase the backend supports",
                task.symbol
            )
        })
    };
    // Declared phases name backend anchors in order, so every window is non-empty.
    let mut windows = graph
        .tasks
        .iter()
        .map(|task| {
            Ok((
                anchor(task, &task.timing.after)?,
                anchor(task, &task.timing.before)?,
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut predecessors = vec![BTreeSet::new(); graph.tasks.len()];
    for edge in graph.edges.iter().filter(|e| e.step_distance == 0) {
        predecessors[task_index(graph, &edge.target)].insert(task_index(graph, &edge.source));
    }
    for (consumer, task) in graph.tasks.iter().enumerate() {
        for input in &task.inputs {
            if let InputSource::Result { task: producer, .. } = &input.source {
                predecessors[consumer].insert(task_index(graph, producer));
            }
        }
    }
    version_hazards::dependencies(graph, state, &mut predecessors)?;
    let mut successors = vec![Vec::new(); graph.tasks.len()];
    for (target, sources) in predecessors.iter().enumerate() {
        for &source in sources {
            successors[source].push(target);
        }
    }
    let mut indegree: Vec<_> = predecessors.iter().map(BTreeSet::len).collect();
    let mut ready = BTreeSet::new();
    for (index, degree) in indegree.iter().enumerate() {
        if *degree == 0 {
            ready.insert(index);
        }
    }
    let mut order = Vec::with_capacity(graph.tasks.len());
    while let Some(index) = ready.pop_first() {
        order.push(index);
        for successor in &successors[index] {
            indegree[*successor] -= 1;
            if indegree[*successor] == 0 {
                ready.insert(*successor);
            }
        }
    }
    if order.len() != graph.tasks.len() {
        let waiting: Vec<_> = (graph.tasks.iter().zip(&indegree))
            .filter(|(_, &degree)| degree != 0)
            .map(|(task, _)| task.symbol.as_str())
            .collect();
        return Err(format!(
            "methods {waiting:?} wait on each other through results or state reads and writes; \
             remove one of the dependencies in the cycle"
        ));
    }
    let period = timeline.anchors.len() as i64;
    let mut dependencies: Vec<_> = predecessors
        .iter()
        .enumerate()
        .flat_map(|(v, parents)| parents.iter().map(move |&u| (u, v, 0_i64)))
        .collect();
    for edge in &graph.edges {
        dependencies.push((
            task_index(graph, &edge.source),
            task_index(graph, &edge.target),
            i64::from(edge.separation) - edge.step_distance * period,
        ));
    }
    for (id, task) in graph.tasks.iter().enumerate() {
        for input in &task.inputs {
            let point = match &input.source {
                // A hidden input is available once the completed forward is published.
                InputSource::Hidden { .. } => anchors
                    .get("state.publish")
                    .or_else(|| anchors.get("model.execute")),
                InputSource::SamplerFeedback => anchors.get("sampler.complete"),
                _ => None,
            };
            if let Some(&point) = point {
                windows[id].0 = windows[id].0.max(point);
            }
        }
    }
    windows = propagate(&windows, &dependencies)?;
    Ok(GraphIndex {
        order,
        windows,
        dependencies,
    })
}

/// Reduced uniform dependence graph: u(t) -> v(t+k) has weight d-k*M.
fn propagate(
    bounds: &[(u32, u32)],
    edges: &[(usize, usize, i64)],
) -> Result<Vec<(u32, u32)>, String> {
    let mut lo: Vec<_> = bounds.iter().map(|b| i64::from(b.0)).collect();
    let mut hi: Vec<_> = bounds.iter().map(|b| i64::from(b.1) - 1).collect();
    for pass in 0..=bounds.len() {
        let mut changed = false;
        for &(u, v, weight) in edges {
            let lower = lo[u] + weight;
            let upper = hi[v] - weight;
            if lower > lo[v] {
                lo[v] = lower;
                changed = true;
            }
            if upper < hi[u] {
                hi[u] = upper;
                changed = true;
            }
        }
        if lo.iter().zip(&hi).any(|(a, b)| a > b) {
            return Err(
                "a task reads a value (sampled tokens, hidden states or another task's \
                 result) that exists only after its phase ends; declare it in a later phase"
                    .into(),
            );
        }
        if !changed {
            return Ok(lo
                .iter()
                .zip(&hi)
                .map(|(&a, &b)| (a as u32, b as u32 + 1))
                .collect());
        }
        if pass == bounds.len() {
            return Err("placement constraints contain a contradictory cycle".into());
        }
    }
    unreachable!()
}

struct ValueUse {
    producer: usize,
    users: BTreeSet<usize>,
    bytes: u64,
    exported: bool,
}

struct Solution {
    tasks: Vec<PhysicalTask>,
    peak: u64,
}

#[derive(Clone)]
struct MemoryPlan {
    tasks: Vec<PhysicalTask>,
    peak: u128,
    bottleneck: Option<u32>,
}

fn place(
    graph: &SemanticGraph,
    timeline: &Timeline,
    index: &GraphIndex,
    state: Option<&StateRepresentationDecision>,
    implementations: &[&ImplementationCandidate],
) -> Result<Solution, String> {
    let mut order = index.order.clone();
    order.sort_by_key(|&id| index.windows[id].0);
    let mut tasks: Vec<_> = order
        .into_iter()
        .map(|id| PhysicalTask {
            task_id: id as u32,
            implementation_id: implementations[id].implementation_id.clone(),
            anchor_id: index.windows[id].0,
            release_values: Vec::new(),
            lane: Lane::Main,
            read_origin: ReadOrigin::Entry,
            read_distance: 0,
        })
        .collect();
    select_lanes(graph, timeline, &index.windows, &mut tasks);
    select_prefetch(graph, &mut tasks);
    let workspace = task_workspace(graph, timeline);
    let values = value_uses(graph, index, timeline);
    let evaluate =
        |tasks: &[PhysicalTask]| plan_memory(timeline, state, tasks, &workspace, &values);
    let budget = timeline.execution_peak_budget_bytes.unwrap_or(u64::MAX);
    let mut plan = evaluate(&tasks);
    if plan.peak > u128::from(budget) {
        // Keep the logical read boundary and distance when bringing tasks onto the main lane.
        for task in &mut tasks {
            task.lane = Lane::Main;
        }
        plan = evaluate(&tasks);
        if plan.bottleneck.is_some() {
            plan = shift_anchors(plan, index, &workspace, &values, evaluate);
        }
    }
    let peak = u64::try_from(plan.peak).map_err(|_| "placement memory envelope overflows u64")?;
    if peak > budget {
        return Err(format!(
            "pLLM execution needs {peak} bytes at its peak but only {budget} fit; lower \
             max_num_batched_tokens or raise ExecutionOptions.execution_peak_budget_bytes; \
             reduce device tables or explicitly declare placement=\"host\" for read-only lookup tables"
        ));
    }
    Ok(Solution {
        tasks: plan.tasks,
        peak,
    })
}

fn shift_anchors(
    mut plan: MemoryPlan,
    index: &GraphIndex,
    workspace: &[u64],
    values: &[ValueUse],
    evaluate: impl Fn(&[PhysicalTask]) -> MemoryPlan,
) -> MemoryPlan {
    let count = plan.tasks.len();
    let mut rank = vec![0; count];
    for (position, &id) in index.order.iter().enumerate() {
        rank[id] = position;
    }
    // Later shifts can raise the peak. Keep the lowest peak tried for the error if the budget is unreachable.
    let mut best_seen = plan.clone();
    // Every successful push advances at least one lower bound by one anchor.
    while let Some(anchor) = plan.bottleneck {
        let mut bounds = index.windows.clone();
        let mut contributions = vec![0_u128; count];
        let mut anchors = vec![0; count];
        let min_latest = plan
            .tasks
            .iter()
            .filter(|t| t.read_origin == ReadOrigin::Latest)
            .map(|t| t.anchor_id)
            .min();
        for task in &plan.tasks {
            let id = task.task_id as usize;
            anchors[id] = task.anchor_id;
            bounds[id].0 = task.anchor_id;
            if task.read_origin == ReadOrigin::Latest {
                // A shifted Latest task must still satisfy select_lanes' requirement that anchor_id + 1 < window.1.
                bounds[id].1 -= 1;
            } else if let Some(latest) = min_latest {
                if task.anchor_id < latest {
                    // Post-sample handoff switches to Latest before min_latest; pre-handoff tasks stay before it.
                    bounds[id].1 = bounds[id].1.min(latest);
                }
            }
            if task.anchor_id == anchor {
                contributions[id] = workspace[id] as u128;
            }
        }
        for value in values {
            if anchors[value.producer] <= anchor
                && (anchors[value.producer] == anchor
                    || value.exported
                    || value.users.iter().any(|&id| anchors[id] >= anchor))
            {
                contributions[value.producer] += value.bytes as u128;
            }
        }
        let mut best: Option<(MemoryPlan, u128)> = None;
        for (id, &bytes) in contributions.iter().enumerate() {
            if (anchors[id] != anchor && bytes == 0) || anchor + 1 >= bounds[id].1 {
                continue;
            }
            let mut pushed = bounds.clone();
            pushed[id].0 = anchor + 1;
            let Ok(windows) = propagate(&pushed, &index.dependencies) else {
                continue;
            };
            let mut shifted = plan.tasks.clone();
            for task in &mut shifted {
                task.anchor_id = windows[task.task_id as usize].0;
            }
            shifted.sort_by_key(|t| (t.anchor_id, rank[t.task_id as usize]));
            let candidate = evaluate(&shifted);
            if best.as_ref().is_none_or(|(other, weight)| {
                candidate.peak < other.peak || candidate.peak == other.peak && bytes > *weight
            }) {
                best = Some((candidate, bytes));
            }
        }
        let Some((next, _)) = best else { break };
        plan = next;
        if plan.peak < best_seen.peak {
            best_seen = plan.clone();
        }
    }
    best_seen
}

fn select_prefetch(graph: &SemanticGraph, tasks: &mut [PhysicalTask]) {
    // These values are consumed inside the model, whose first consuming site waits
    // on the side lane. Mutable state must still follow the ordinary version rules.
    for task in tasks {
        let semantic = &graph.tasks[task.task_id as usize];
        let token_lookup = semantic
            .inputs
            .iter()
            .any(|input| matches!(input.source, InputSource::InputTokens))
            && semantic.inputs.iter().all(|input| {
                matches!(
                    input.source,
                    InputSource::InputTokens | InputSource::StateSelection { .. }
                )
            });
        if (graph.model_results.contains(&semantic.symbol) || token_lookup)
            && semantic.effects.iter().all(|effect| {
                effect.kind == StateEffectKind::Read
                    && graph
                        .states
                        .iter()
                        .any(|state| state.resource == effect.resource && state.immutable)
            })
            && semantic.implementations.iter().any(|candidate| {
                candidate.implementation_id == task.implementation_id
                    && candidate
                        .required_capabilities
                        .iter()
                        .any(|cap| cap == "compute/cuda_graph@1")
            })
        {
            task.lane = Lane::Side;
        }
    }
}

fn select_lanes(
    graph: &SemanticGraph,
    timeline: &Timeline,
    windows: &[(u32, u32)],
    tasks: &mut [PhysicalTask],
) {
    use super::semantic_graph::StateEffectKind;
    let Some(source) = &timeline.visibility else {
        return;
    };
    let Some(model) = timeline
        .anchors
        .iter()
        .position(|a| a.symbol == "model.execute")
    else {
        return;
    };
    if source.lag == 0 && graph.model_reads.is_empty()
        || graph
            .tasks
            .iter()
            .any(|t| t.custom_forward.is_some() || t.visibility.is_some())
    {
        return;
    }
    let Some(mut first) = tasks.iter().position(|t| {
        graph.tasks[t.task_id as usize]
            .effects
            .iter()
            .any(|e| e.kind != StateEffectKind::Read)
    }) else {
        return;
    };
    // A pure producer's temporary results have no consumer on the model/sampler lane.
    if graph.tasks.iter().all(|t| {
        t.outputs.iter().all(|o| o.kind != OutputKind::Sampler)
            && t.inputs
                .iter()
                .all(|i| !matches!(i.source, InputSource::HostService { .. }))
    }) {
        first = 0;
    }
    if tasks[first].anchor_id as usize <= model
        || tasks[first..].iter().any(|t| {
            let semantic = &graph.tasks[t.task_id as usize];
            semantic
                .inputs
                .iter()
                .any(|i| matches!(i.source, InputSource::HostService { .. }))
                || semantic
                    .outputs
                    .iter()
                    .any(|o| o.kind == OutputKind::Sampler)
                || t.anchor_id + 1 >= windows[t.task_id as usize].1
        })
        || tasks[..first].iter().any(|t| {
            graph.tasks[t.task_id as usize]
                .math
                .as_ref()
                .is_some_and(|m| !m.input_gradients.is_empty() || !m.parameter_gradients.is_empty())
        })
    {
        return;
    }
    // Explicit cross-step task events keep every task on the main lane on this backend.
    let cross_step = graph.edges.iter().any(|edge| edge.step_distance != 0);
    let captured = !cross_step
        && tasks[first..].iter().all(|task| {
            let semantic = &graph.tasks[task.task_id as usize];
            semantic.math.is_none()
                || semantic.implementations.iter().any(|candidate| {
                    candidate.implementation_id == task.implementation_id
                        && candidate
                            .required_capabilities
                            .iter()
                            .any(|cap| cap == "compute/cuda_graph@1")
                })
        });
    for (position, task) in tasks.iter_mut().enumerate() {
        if position >= first {
            task.lane = if captured { Lane::Side } else { Lane::Main };
            task.read_origin = ReadOrigin::Latest;
        } else if graph.model_reads.is_empty() {
            task.read_origin = ReadOrigin::Boundary;
            task.read_distance = source.lag;
        }
    }
}

/// Size every value, workspace and reservation of the placed tasks, release temporaries after their last
/// use, and check the peak against the memory budget.
fn plan_memory(
    timeline: &Timeline,
    state: Option<&StateRepresentationDecision>,
    tasks: &[PhysicalTask],
    workspace: &[u64],
    values: &[ValueUse],
) -> MemoryPlan {
    let mut positions = vec![0; tasks.len()];
    for (position, task) in tasks.iter().enumerate() {
        positions[task.task_id as usize] = position;
    }
    let mut planned = tasks.to_vec();
    for task in &mut planned {
        task.release_values.clear();
    }
    let mut live = vec![0_u128; tasks.len()];
    let mut exported = 0_u128;
    for (id, value) in values.iter().enumerate() {
        let first = positions[value.producer];
        let last = if value.exported {
            tasks.len() - 1
        } else {
            value
                .users
                .iter()
                .map(|&user| positions[user])
                .chain([first])
                .max()
                .unwrap()
        };
        for bytes in &mut live[first..=last] {
            *bytes += value.bytes as u128;
        }
        if value.exported {
            exported += value.bytes as u128;
        } else {
            planned[last].release_values.push(id as u32);
        }
    }
    let resident = timeline
        .task_resources
        .iter()
        .map(|f| f.resident_bytes as u128)
        .sum::<u128>()
        + state.map_or(0, |s| s.reserved_bytes as u128);
    let side = side_workspace(tasks, values, &positions, workspace, &live);
    let mut peak = 0;
    let mut bottleneck = None;
    for anchor in 0..timeline.anchors.len() {
        let reserved = timeline.reserved_bytes.get(anchor).copied().unwrap_or(0) as u128 + resident;
        let bytes = anchor_bytes(anchor, tasks, values, &positions, workspace, &live);
        let total = reserved + bytes + side;
        if timeline
            .execution_peak_budget_bytes
            .is_some_and(|b| total > b as u128)
        {
            bottleneck.get_or_insert(anchor as u32);
        }
        peak = peak.max(total);
    }
    peak = peak.max(resident + exported);
    MemoryPlan {
        tasks: planned,
        peak,
        bottleneck,
    }
}

/// Each task's workspace from the measured task facts, indexed like `graph.tasks`.
fn task_workspace(graph: &SemanticGraph, timeline: &Timeline) -> Vec<u64> {
    let mut workspace = vec![0; graph.tasks.len()];
    for fact in &timeline.task_resources {
        let task = graph
            .tasks
            .binary_search_by(|task| task.symbol.cmp(&fact.task))
            .expect("workspace facts name declared tasks");
        workspace[task] = fact.workspace_bytes;
    }
    workspace
}

/// Every task output with its measured size and the tasks that keep it alive.
fn value_uses(graph: &SemanticGraph, index: &GraphIndex, timeline: &Timeline) -> Vec<ValueUse> {
    let mut values = Vec::new();
    for (producer, task) in graph.tasks.iter().enumerate() {
        for output in &task.outputs {
            let fact = timeline
                .value_resources
                .iter()
                .find(|fact| fact.task == task.symbol && fact.output == output.name);
            let mut users: BTreeSet<_> = graph.tasks.iter().enumerate().filter_map(|(user, task)|
                task.inputs.iter().any(|input| matches!(&input.source,
                    InputSource::Result { task, output: name } if task == &graph.tasks[producer].symbol && name == &output.name))
                    .then_some(user)).collect();
            // Autograd may save a consumer's inputs until its downstream gradient sink.
            for &user in &index.order {
                if graph.tasks[user].math.as_ref().is_some_and(|math| {
                    graph.tasks[user].inputs.iter().any(|input| {
                        math.input_gradients.contains(&input.name)
                            && matches!(&input.source, InputSource::Result { task, .. }
                            if users.iter().any(|&parent| &graph.tasks[parent].symbol == task))
                    })
                }) {
                    users.insert(user);
                }
            }
            values.push(ValueUse {
                producer,
                users,
                bytes: fact.map_or(0, |fact| fact.bytes),
                exported: output.kind != OutputKind::Temporary,
            });
        }
    }
    values
}

/// What the side lane holds at once: copies of the values it reads from the main lane, plus its largest
/// task's live values and workspace.
fn side_workspace(
    tasks: &[PhysicalTask],
    values: &[ValueUse],
    positions: &[usize],
    workspace: &[u64],
    live: &[u128],
) -> u128 {
    let copies = if tasks.iter().any(|t| t.read_origin == ReadOrigin::Latest) {
        values
            .iter()
            .filter(|v| {
                tasks[positions[v.producer]].read_origin != ReadOrigin::Latest
                    && (v.exported
                        || v.users
                            .iter()
                            .any(|&u| tasks[positions[u]].read_origin == ReadOrigin::Latest))
            })
            .map(|v| v.bytes as u128)
            .sum::<u128>()
    } else {
        0
    };
    copies
        + tasks
            .iter()
            .filter(|t| t.lane == Lane::Side)
            .map(|t| workspace[t.task_id as usize] as u128 + live[positions[t.task_id as usize]])
            .max()
            .unwrap_or(0)
}

/// The main lane's bytes at one anchor: its largest task's live values and workspace, or the values spanning
/// the anchor when no task runs there.
fn anchor_bytes(
    anchor: usize,
    tasks: &[PhysicalTask],
    values: &[ValueUse],
    positions: &[usize],
    workspace: &[u64],
    live: &[u128],
) -> u128 {
    let at: Vec<_> = tasks
        .iter()
        .enumerate()
        .filter(|(_, t)| t.anchor_id as usize == anchor)
        .collect();
    if at.is_empty() {
        // Values spanning an anchor still occupy storage when no task runs there.
        return values
            .iter()
            .filter(|v| {
                tasks[positions[v.producer]].anchor_id as usize <= anchor
                    && (v.exported
                        || v.users
                            .iter()
                            .any(|&u| tasks[positions[u]].anchor_id as usize >= anchor))
            })
            .map(|v| v.bytes as u128)
            .sum();
    }
    at.iter()
        .map(|(pos, t)| live[*pos] + workspace[t.task_id as usize] as u128)
        .max()
        .unwrap()
}

pub(super) fn compile(
    graph: &SemanticGraph,
    timeline: &Timeline,
    state: Option<&StateRepresentationDecision>,
) -> Result<ScheduleDecision, String> {
    debug_assert!(
        timeline
            .capabilities
            .windows(2)
            .all(|pair| pair[0] < pair[1]),
        "capabilities are sorted for binary search"
    );
    let index = graph_index(graph, timeline, state)?;
    fn choose<'a>(
        graph: &'a SemanticGraph,
        timeline: &Timeline,
        index: &GraphIndex,
        state: Option<&StateRepresentationDecision>,
        selected: &mut Vec<&'a ImplementationCandidate>,
        best: &mut Option<ScheduleDecision>,
        failure: &mut Option<String>,
    ) -> Result<(), String> {
        if selected.len() == graph.tasks.len() {
            match place(graph, timeline, index, state, selected) {
                Ok(solution) => {
                    let decision = build_decision(graph, selected, solution);
                    if best
                        .as_ref()
                        .is_none_or(|best| decision.score() < best.score())
                    {
                        *best = Some(decision);
                    }
                }
                Err(error) => *failure = Some(error),
            }
        } else {
            for candidate in &graph.tasks[selected.len()].implementations {
                if candidate
                    .required_capabilities
                    .iter()
                    .all(|cap| timeline.capabilities.binary_search(cap).is_ok())
                {
                    selected.push(candidate);
                    choose(graph, timeline, index, state, selected, best, failure)?;
                    selected.pop();
                }
            }
        }
        Ok(())
    }
    let mut best = None;
    let mut failure = None;
    choose(
        graph,
        timeline,
        &index,
        state,
        &mut Vec::new(),
        &mut best,
        &mut failure,
    )?;
    best.ok_or_else(|| failure.unwrap_or_else(|| unsupported_task(graph, timeline)))
}

/// Name a task none of whose implementations this backend can run, and what the first one lacks.
fn unsupported_task(graph: &SemanticGraph, timeline: &Timeline) -> String {
    let missing = |candidate: &ImplementationCandidate| -> Vec<String> {
        (candidate.required_capabilities.iter())
            .filter(|cap| timeline.capabilities.binary_search(cap).is_err())
            .cloned()
            .collect()
    };
    let task = (graph.tasks.iter())
        .find(|task| task.implementations.iter().all(|c| !missing(c).is_empty()))
        .expect("some task has no supported implementation");
    format!(
        "{}: this backend lacks {:?}; use a backend that provides it or remove {}",
        task.symbol,
        missing(&task.implementations[0]),
        task.symbol
    )
}

// Torch transitions are assumed deterministic. Initialization and execution support are separate
// from this structural eligibility fact; it does not enable preemption or prefix-cache hits.
fn recompute_rejection(graph: &SemanticGraph, planned: &[PhysicalTask]) -> Option<&'static str> {
    if graph.states.iter().any(|state| match state.scope {
        StateScope::Request => !state.key_fields.contains(&RequestKeyField::RequestId),
        StateScope::Instance => !state.immutable,
    }) {
        return Some(
            "use request-owned keys containing request_id and remove mutable instance state",
        );
    }
    if !graph.input_groups.is_empty()
        || graph
            .tasks
            .iter()
            .flat_map(|task| &task.inputs)
            .any(|input| matches!(&input.source, InputSource::HostService { service, .. } if service != "parameter.operands"))
    {
        return Some(
            "remove external feeds, imports and host inputs from the request state computation",
        );
    }
    for task in &graph.tasks {
        for input in &task.inputs {
            match input.source {
                InputSource::SamplerFeedback => {
                    return Some("remove sampler feedback dependencies")
                }
                InputSource::StepId | InputSource::StateSelection { metadata: true, .. } => {
                    return Some("remove reads of pllm.version and pllm.index");
                }
                _ => {}
            }
        }
        if task
            .custom_forward
            .as_ref()
            .is_some_and(|program| program.span)
        {
            return Some("use over=\"token\" in @pllm.custom_forward instead of over=\"span\"");
        }
    }
    if graph
        .tasks
        .iter()
        .filter_map(|task| task.visibility.as_ref())
        .any(|visibility| visibility.lag != 0 || visibility.policy == VisibilityKind::ForwardPinned)
        || planned.iter().any(|task| task.read_distance != 0)
        || graph.edges.iter().any(|edge| edge.step_distance != 0)
    {
        return Some(
            "use visibility=\"exact\" with zero publish lag and no cross-step dependencies",
        );
    }
    if graph.tasks.iter().any(|task| {
        task.visibility.is_none()
            && task.effects.iter().any(|effect| {
                effect.kind != StateEffectKind::Publish
                    && graph
                        .states
                        .iter()
                        .any(|state| state.resource == effect.resource && !state.immutable)
            })
    }) {
        return Some("use visibility=\"exact\" for request state reads and transitions instead of \"forward_pinned\"");
    }
    None
}

fn build_decision(
    graph: &SemanticGraph,
    implementations: &[&ImplementationCandidate],
    solution: Solution,
) -> ScheduleDecision {
    let plans: Vec<_> = solution
        .tasks
        .into_iter()
        .map(|mut task| {
            task.implementation_id = implementations[task.task_id as usize]
                .implementation_id
                .clone();
            task
        })
        .collect();
    let rejection = recompute_rejection(graph, &plans);
    ScheduleDecision {
        tasks: plans,
        peak_memory_bytes: solution.peak,
        recompute_rejection: rejection.map(str::to_owned),
    }
}

#[pyfunction]
#[pyo3(signature = (graph_json, timeline_json, state_json=None, state_page_budget_bytes=0))]
fn compile_schedule(
    graph_json: &str,
    timeline_json: &str,
    state_json: Option<&str>,
    state_page_budget_bytes: u64,
) -> PyResult<String> {
    let graph = decode_graph(graph_json).map_err(error)?;
    let timeline = decode_timeline(timeline_json).map_err(error)?;
    let state = state_json.map(decode_state).transpose().map_err(error)?;
    validate_graph(&graph).map_err(error)?;
    if let Some(state) = &state {
        check_decision(state, state_page_budget_bytes).map_err(error)?;
    }
    let decision = compile(&graph, &timeline, state.as_ref()).map_err(error)?;
    canonical_ascii_json(&decision).map_err(error)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(compile_schedule, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::compile;
    use crate::planning::semantic_graph::{decode_graph, decode_timeline};
    use serde_json::json;

    #[test]
    fn inline_memory_fallback_preserves_boundary_reads() {
        let mut graph = graph_fixture();
        graph.states = serde_json::from_value(
            json!([{"resource":"s", "scope":"request", "key_fields":["request_id"]}]),
        )
        .unwrap();
        graph.tasks[0].outputs[0].kind = super::OutputKind::Sampler;
        for (i, task) in graph.tasks.iter_mut().enumerate() {
            task.timing.after = if i == 0 {
                "model.execute"
            } else {
                "token.commit"
            }
            .into();
            task.timing.before = if i == 0 {
                "sampler.pre_draw"
            } else {
                "next.prepare"
            }
            .into();
            if i < 2 {
                task.effects = serde_json::from_value(json!([{
                    "resource":"s", "kind":if i==0 {"read"} else {"update"}
                }]))
                .unwrap();
            }
        }
        let mut timeline = decode_timeline(&json!({
            "capabilities":["compute/cuda@1"],
            "anchors":vec!["request.prepare","model.execute","state.publish","sampler.pre_draw","sampler.complete","token.commit","request.finish","next.prepare"]
                .into_iter().enumerate().map(|(i,s)| json!({"symbol":s,"ordinal":i})).collect::<Vec<_>>(),
            "visibility":{"policy":"step_lag","scope":"post_sampler","equations_digest":"retained-step-inputs@1","resources":[],"chunk_size":0,"tail":"transition","lag":2},
            "task_resources":(0..3).map(|i|json!({"task":format!("t{i}"),"workspace_bytes":16})).collect::<Vec<_>>(),
            "value_resources":(0..3).map(|i|json!({"task":format!("t{i}"),"output":"value","bytes":8})).collect::<Vec<_>>()
        }).to_string()).unwrap();
        let side = compile(&graph, &timeline, None).unwrap();
        assert_eq!(side.tasks[1].lane, super::Lane::Side);
        timeline.execution_peak_budget_bytes = Some(side.peak_memory_bytes - 1);
        let inline = compile(&graph, &timeline, None).unwrap();
        assert!(inline.tasks.iter().all(|t| t.lane == super::Lane::Main));
        assert_eq!(inline.tasks[0].read_distance, 2);
        assert_eq!(inline.tasks[0].read_origin, super::ReadOrigin::Boundary);
        assert_eq!(inline.tasks[1].read_origin, super::ReadOrigin::Latest);
        timeline.execution_peak_budget_bytes = Some(inline.peak_memory_bytes - 1);
        assert!(compile(&graph, &timeline, None).is_err());
        timeline.execution_peak_budget_bytes = None;
        graph.tasks[1].math = Some(serde_json::from_value(json!({"input_gradients":[],"parameter_gradients":[],"detached_inputs":[],"forward_rows":"","input_gradient_rows":"","parameter_gradient_rows":"","update_rows":"","reduction":"none"})).unwrap());
        let main = compile(&graph, &timeline, None).unwrap();
        assert!(main.tasks.iter().all(|t| t.lane == super::Lane::Main));
        assert_eq!(main.tasks[0].read_distance, 2);
        graph.tasks[1].implementations[0]
            .required_capabilities
            .push("compute/cuda_graph@1".into());
        timeline.capabilities.push("compute/cuda_graph@1".into());
        assert_eq!(
            compile(&graph, &timeline, None).unwrap().tasks[1].lane,
            super::Lane::Side
        );
    }

    #[test]
    fn uniform_windows_match_independent_enumeration() {
        let windows: Vec<_> = (0..4)
            .flat_map(|a| (a + 1..=4).map(move |b| (a, b)))
            .collect();
        for &a in &windows {
            for &b in &windows {
                for forward in [None, Some(-1), Some(0), Some(1), Some(2)] {
                    for backward in [None, Some(-1), Some(0), Some(1), Some(2)] {
                        let edges: Vec<_> = [(0, 1, forward), (1, 0, backward)]
                            .into_iter()
                            .filter_map(|(u, v, k)| k.map(|k| (u, v, -4 * k)))
                            .collect();
                        let legal: Vec<_> = (0..4)
                            .flat_map(|x| (0..4).map(move |y| [x, y]))
                            .filter(|x| {
                                a.0 <= x[0]
                                    && x[0] < a.1
                                    && b.0 <= x[1]
                                    && x[1] < b.1
                                    && edges
                                        .iter()
                                        .all(|&(u, v, w)| i64::from(x[v]) >= i64::from(x[u]) + w)
                            })
                            .collect();
                        let result = super::propagate(&[a, b], &edges);
                        assert_eq!(result.is_ok(), !legal.is_empty());
                        if !legal.is_empty() {
                            assert_eq!(
                                result.unwrap(),
                                (0..2)
                                    .map(|i| (
                                        legal.iter().map(|x| x[i]).min().unwrap(),
                                        legal.iter().map(|x| x[i]).max().unwrap() + 1
                                    ))
                                    .collect::<Vec<_>>()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn serial_memory_matches_allocation_intervals() {
        for mask in 0..8 {
            let mut graph = graph_fixture();
            let sizes = [3_u64, 5, 7];
            let scratch = [2_u64, 4, 1];
            let arcs: Vec<_> = [(0, 1), (0, 2), (1, 2)]
                .into_iter()
                .enumerate()
                .filter_map(|(i, e)| (mask & (1 << i) != 0).then_some(e))
                .collect();
            for &(u, v) in &arcs {
                graph.tasks[v].inputs.push(serde_json::from_value(json!({
                    "name": format!("from{u}"), "source": {"kind":"result", "task":format!("t{u}"), "output":"value"}
                })).unwrap());
            }
            let mut timeline = decode_timeline(&json!({
                "capabilities":[], "reserved_bytes":[9,9,9,9],
                "anchors":(0..4).map(|i| json!({"symbol":format!("a{i}"),"ordinal":i})).collect::<Vec<_>>(),
                "value_resources":(0..3).map(|i| json!({"task":format!("t{i}"),"output":"value","bytes":sizes[i]})).collect::<Vec<_>>(),
                "task_resources":(0..3).map(|i| json!({"task":format!("t{i}"),"workspace_bytes":scratch[i],"resident_bytes":1})).collect::<Vec<_>>()
            }).to_string()).unwrap();
            // Enumerate all legal anchor assignments, with topological rank breaking ties.
            let expected = (0..27)
                .map(|code| [code % 3, code / 3 % 3, code / 9])
                .filter(|a| arcs.iter().all(|&(u, v)| a[u] <= a[v]))
                .map(|a| {
                    let mut order = [0, 1, 2];
                    order.sort_by_key(|&u| (a[u], u));
                    let rank = |u| order.iter().position(|&v| v == u).unwrap();
                    order
                        .iter()
                        .map(|&task| {
                            let live = (0..3).filter(|&u| {
                                rank(u) <= rank(task)
                                    && (u == task
                                        || arcs
                                            .iter()
                                            .any(|&(from, to)| from == u && rank(to) >= rank(task)))
                            });
                            12 + scratch[task] + live.map(|u| sizes[u]).sum::<u64>()
                        })
                        .max()
                        .unwrap()
                })
                .min()
                .unwrap();
            timeline.execution_peak_budget_bytes = Some(expected);
            assert_eq!(
                compile(&graph, &timeline, None).unwrap().peak_memory_bytes,
                expected
            );
            timeline.execution_peak_budget_bytes = Some(expected - 1);
            assert!(compile(&graph, &timeline, None).is_err());
        }
    }

    #[test]
    fn anchor_shift_fallback_avoids_reserved_spike() {
        let mut graph = graph_fixture();
        graph.tasks[2].timing.after = "a2".into();
        graph.tasks[2].inputs = serde_json::from_value(json!([{
            "name":"v", "source":{"kind":"result","task":"t0","output":"value"}
        }]))
        .unwrap();
        let mut timeline = decode_timeline(&json!({
            "capabilities":[], "reserved_bytes":[0,16,0,0], "execution_peak_budget_bytes":16,
            "anchors":(0..4).map(|i| json!({"symbol":format!("a{i}"),"ordinal":i})).collect::<Vec<_>>(),
            "value_resources":[{"task":"t0","output":"value","bytes":8}]
        }).to_string()).unwrap();
        let plan = compile(&graph, &timeline, None).unwrap();
        assert_eq!(plan.peak_memory_bytes, 16);
        assert_eq!(
            plan.tasks
                .iter()
                .map(|t| (t.task_id, t.anchor_id))
                .collect::<Vec<_>>(),
            vec![(1, 0), (0, 2), (2, 2)]
        );
        // A trial can overflow u64 even when the shifted peak fits the declared budget.
        timeline.reserved_bytes[1] = u64::MAX;
        timeline.execution_peak_budget_bytes = Some(u64::MAX);
        assert_eq!(
            compile(&graph, &timeline, None).unwrap().peak_memory_bytes,
            u64::MAX
        );
        // When no shift fits the budget, report the lowest-peak plan rather than a worse later trial.
        let mut unresolvable = graph_fixture();
        unresolvable.tasks[0].timing.before = "a2".into();
        unresolvable.tasks[1].timing.before = "a1".into();
        unresolvable.tasks[2].timing.before = "a1".into();
        let unresolvable_timeline = decode_timeline(&json!({
            "capabilities":[], "reserved_bytes":[10,15,0,0], "execution_peak_budget_bytes":15,
            "anchors":(0..4).map(|i| json!({"symbol":format!("a{i}"),"ordinal":i})).collect::<Vec<_>>(),
            "task_resources":[{"task":"t0","workspace_bytes":10,"resident_bytes":0}]
        }).to_string()).unwrap();
        let error = compile(&unresolvable, &unresolvable_timeline, None).unwrap_err();
        assert!(error.contains("needs 20 bytes"), "{error}");
    }

    #[test]
    fn anchor_shift_keeps_boundary_readers_before_latest_handoff() {
        let mut graph = graph_fixture();
        graph.states = serde_json::from_value(json!([
            {"resource": "s", "scope": "request", "key_fields": ["request_id"]}
        ]))
        .unwrap();
        graph.tasks[0].outputs[0].kind = super::OutputKind::Sampler;
        graph.tasks[0].timing.after = "model.execute".into();
        graph.tasks[0].timing.before = "sampler.pre_draw".into();
        graph.tasks[1].timing.after = "sampler.complete".into();
        graph.tasks[1].timing.before = "request.finish".into();
        graph.tasks[1].effects =
            serde_json::from_value(json!([{"resource": "s", "kind": "read"}])).unwrap();
        graph.tasks[2].timing.after = "token.commit".into();
        graph.tasks[2].timing.before = "next.prepare".into();
        graph.tasks[2].effects =
            serde_json::from_value(json!([{"resource": "s", "kind": "update"}])).unwrap();
        let timeline = decode_timeline(&json!({
            "capabilities": ["compute/cuda@1"],
            "reserved_bytes": [0, 0, 0, 0, 100, 0, 0, 0],
            "execution_peak_budget_bytes": 100,
            "visibility": {"policy": "step_lag", "scope": "post_sampler", "equations_digest": "retained-step-inputs@1", "resources": [], "chunk_size": 0, "tail": "transition", "lag": 2},
            "anchors": [
                {"symbol": "request.prepare", "ordinal": 0},
                {"symbol": "model.execute", "ordinal": 1},
                {"symbol": "state.publish", "ordinal": 2},
                {"symbol": "sampler.pre_draw", "ordinal": 3},
                {"symbol": "sampler.complete", "ordinal": 4},
                {"symbol": "token.commit", "ordinal": 5},
                {"symbol": "request.finish", "ordinal": 6},
                {"symbol": "next.prepare", "ordinal": 7}
            ],
            "task_resources": [{"task": "t1", "workspace_bytes": 16, "resident_bytes": 0}]
        }).to_string()).unwrap();
        let state = super::decode_state(&json!({
            "reserved_bytes": 0,
            "plans": [{"resource": "s", "device_kind": "cpu", "layout_id": 0,
                "max_admitted_lineages": 1, "page_capacities": [4],
                "reserved_bytes": 0, "capabilities": ["state/exact_versions@1"]}]
        }).to_string()).unwrap();
        // Verify t1 gets Boundary (lag=2) and t2 gets Latest at anchor 5 under roomy budget,
        // and tight budget 100 rejects rather than shifting t1 onto anchor 5 (crossing handoff).
        let mut roomy = timeline.clone();
        roomy.execution_peak_budget_bytes = Some(200);
        let plan = compile(&graph, &roomy, Some(&state)).unwrap();
        assert_eq!(plan.tasks.iter().find(|t| t.task_id == 1).unwrap().read_origin, super::ReadOrigin::Boundary);
        assert_eq!(plan.tasks.iter().find(|t| t.task_id == 2).unwrap().read_origin, super::ReadOrigin::Latest);
        let error = compile(&graph, &timeline, Some(&state)).unwrap_err();
        assert!(error.contains("needs 116 bytes"), "{error}");
    }

    #[test]
    fn versioned_state_hazards_and_timing_match_oracle() {
        let timeline = decode_timeline(&json!({
            "capabilities": [],
            "anchors": (0..4).map(|i| json!({"symbol": format!("a{i}"), "ordinal": i})).collect::<Vec<_>>()
        }).to_string()).unwrap();
        let state = super::decode_state(
            &json!({
                "reserved_bytes": 32,
                "plans": [{"resource": "state",
                    "device_kind": "cpu", "layout_id": 0,
                    "max_admitted_lineages": 1, "page_capacities": [3],
                    "reserved_bytes": 32, "capabilities": ["state/exact_versions@1"]}]
            })
            .to_string(),
        )
        .unwrap();
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let mut valid = graph_fixture();
        valid.states = serde_json::from_value(json!([
            {"resource": "state", "scope": "instance", "key_fields": []}
        ]))
        .unwrap();
        // Enumerate full executions, maintaining values/current state independently
        // of the planner's dependency construction and topological search.
        for split in [false, true] {
            // pllm always names a publication's transition, so a split write is always a chain.
            for chain in [false, true].into_iter().filter(|&chain| chain || !split) {
                for retained in [false, true] {
                    for read_version in [None, Some(0), Some(1)] {
                        for order in permutations {
                            let mut graph = valid.clone();
                            let sources = [None, chain.then_some(0), read_version];
                            for task in 0..3 {
                                let rank = order.iter().position(|&i| i == task).unwrap();
                                graph.tasks[task].timing.after = format!("a{rank}");
                                graph.tasks[task].timing.before = format!("a{}", rank + 1);
                                graph.tasks[task].effects = serde_json::from_value(json!([{
                                    "resource": "state", "kind": match task {
                                        0 if split => "transition_maybe", 0 => "update",
                                        1 if split => "publish", 1 => "update_maybe", _ => "read"
                                    },
                                    "version": sources[task].map(|i| format!("t{i}"))
                                }]))
                                .unwrap();
                            }
                            let mut current = None;
                            let mut produced = [false; 3];
                            let mut expected = true;
                            for task in order {
                                if sources[task].is_some_and(|i| !produced[i]) {
                                    expected = false;
                                }
                                if task == 2 {
                                    // The private value is available before its publication;
                                    // the publication symbol names that same value afterward.
                                    let value = sources[task].map(|i| if split { 0 } else { i });
                                    if !retained && !(split && value == Some(0)) && value != current
                                    {
                                        expected = false;
                                    }
                                } else if split && task == 0 {
                                    produced[task] = true;
                                } else {
                                    let input = if split { None } else { sources[task] };
                                    if current != input {
                                        expected = false;
                                    }
                                    current = Some(if split { 0 } else { task });
                                    produced[task] = true;
                                }
                            }
                            let result = compile(&graph, &timeline, retained.then_some(&state));
                            assert_eq!(result.is_ok(), expected,
                                "split={split} chain={chain} retained={retained} read={read_version:?} order={order:?}: {result:?}");
                            if expected && split && retained {
                                valid = graph;
                            }
                        }
                    }
                }
            }
        }
        let mut cycle = valid;
        cycle.edges = serde_json::from_value(json!([{"source": "t1", "target": "t0"}])).unwrap();
        assert!(compile(&cycle, &timeline, Some(&state)).is_err());
    }

    #[test]
    fn placement_witness_and_memory_accounting_are_exact() {
        let mut graph = graph_fixture();
        graph.tasks[0].timing.before = "a1".into();
        for task in 1..3 {
            graph.tasks[task].timing.after = "a1".into();
            graph.tasks[task].inputs = serde_json::from_value(json!([{
                "name": "input", "source": {"kind": "result", "task": format!("t{}", task - 1), "output": "value"}
            }])).unwrap();
        }
        let timeline = decode_timeline(&json!({
            "capabilities": [], "execution_peak_budget_bytes": 100,
            "reserved_bytes": [0, 0, 24, 0],
            "anchors": (0..4).map(|anchor| json!({"symbol": format!("a{anchor}"), "ordinal": anchor})).collect::<Vec<_>>(),
            "value_resources": (0..3).map(|task| json!({"task": format!("t{task}"), "output": "value", "bytes": if task == 0 {8} else {32}})).collect::<Vec<_>>(),
            "task_resources": (0..3).map(|task| json!({"task": format!("t{task}"), "workspace_bytes": 16})).collect::<Vec<_>>()
        }).to_string()).unwrap();
        let decision = compile(&graph, &timeline, None).unwrap();
        assert_eq!(
            decision
                .tasks
                .iter()
                .map(|task| task.release_values.clone())
                .collect::<Vec<_>>(),
            vec![vec![], vec![0], vec![1, 2]]
        );
        let mut roomy = timeline.clone();
        roomy.execution_peak_budget_bytes = Some(200);
        graph.tasks[1].timing.before = "a2".into();
        graph.tasks[2].timing.after = "a2".into();
        graph.tasks[2].outputs[0].kind = super::super::semantic_graph::OutputKind::Host;
        let ordinary = compile(&graph, &roomy, None).unwrap();
        assert_eq!(ordinary.peak_memory_bytes, 104);
        for task in &mut graph.tasks[1..] {
            task.math = Some(serde_json::from_value(json!({"input_gradients": ["input"],
                "parameter_gradients": [], "detached_inputs": [], "forward_rows": "", "input_gradient_rows": "",
                "parameter_gradient_rows": "", "update_rows": "", "reduction": "none"})).unwrap());
        }
        let backward = compile(&graph, &roomy, None).unwrap();
        // The first value is saved by t1 for the gradient consumed at t2.
        // 8 + 32 + 32 output bytes, 16 workspace, and 24 backend reservation.
        assert_eq!(backward.peak_memory_bytes, 112);
        assert_eq!(
            backward
                .tasks
                .iter()
                .map(|task| task.release_values.clone())
                .collect::<Vec<_>>(),
            vec![vec![], vec![], vec![0, 1]]
        );
        roomy.execution_peak_budget_bytes = Some(111);
        assert!(compile(&graph, &roomy, None).is_err());
    }

    fn graph_fixture() -> crate::planning::semantic_graph::SemanticGraph {
        decode_graph(&json!({
            "workload_id": "oracle", "execution_parameters_digest": "a".repeat(64),
            "input_groups": [], "edges": [], "states": [],
            "tasks": (0..3).map(|i| json!({
                "symbol": format!("t{i}"), "timing": {"after": "a0", "before": "a3"},
                "inputs": [], "outputs": [{"name": "value", "kind": "temporary", "schema": ""}],
                "effects": [], "implementations": [{"implementation_id": "cpu", "required_capabilities": []}]
            })).collect::<Vec<_>>()
        }).to_string()).unwrap()
    }

    fn check_exhaustive_graphs() {
        use crate::planning::semantic_graph::{InputSource, SemanticEdge, TypedInput};
        let timeline = decode_timeline(&json!({
            "capabilities": [],
            "anchors": (0..4).map(|i| json!({"symbol": format!("a{i}"), "ordinal": i})).collect::<Vec<_>>()
        }).to_string()).unwrap();
        let windows = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let arcs = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)];
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for mask in 0..64 {
            let edges: Vec<_> = arcs
                .iter()
                .enumerate()
                .filter_map(|(bit, &arc)| (mask & (1 << bit) != 0).then_some(arc))
                .collect();
            let acyclic = permutations.iter().any(|order| {
                edges.iter().all(|(a, b)| {
                    order.iter().position(|i| i == a) < order.iter().position(|i| i == b)
                })
            });
            for window_code in 0..216 {
                let bounds = [
                    windows[window_code % 6],
                    windows[window_code / 6 % 6],
                    windows[window_code / 36],
                ];
                let mut graph = graph_fixture();
                for (task, (after, before)) in graph.tasks.iter_mut().zip(bounds) {
                    task.timing.after = format!("a{after}");
                    task.timing.before = format!("a{before}");
                }
                for &(a, b) in &edges {
                    if a < b {
                        graph.tasks[b].inputs.push(TypedInput {
                            name: format!("from{a}"),
                            source: InputSource::Result {
                                task: format!("t{a}"),
                                output: "value".into(),
                            },
                        });
                    } else {
                        graph.edges.push(SemanticEdge {
                            source: format!("t{a}"),
                            target: format!("t{b}"),
                            step_distance: 0,
                            separation: 0,
                        });
                    }
                }
                // Enumerate assignments independently; no planner index or placement helper.
                let expected = (0..27)
                    .map(|code| [code % 3, code / 3 % 3, code / 9])
                    .filter(|slots| {
                        acyclic
                            && bounds
                                .iter()
                                .enumerate()
                                .all(|(i, &(lo, hi))| lo <= slots[i] && slots[i] < hi)
                            && edges.iter().all(|&(a, b)| slots[a] <= slots[b])
                    })
                    .min();
                let actual = compile(&graph, &timeline, None);
                assert_eq!(
                    actual.is_ok(),
                    expected.is_some(),
                    "mask={mask}, windows={bounds:?}: {actual:?}"
                );
                if let Some(expected) = expected {
                    let decision = actual.unwrap();
                    let mut slots = [0; 3];
                    for task in &decision.tasks {
                        slots[task.task_id as usize] = task.anchor_id;
                    }
                    for task in 0..3 {
                        assert!(slots[task] >= expected[task]);
                        assert!(bounds[task].0 <= slots[task] && slots[task] < bounds[task].1);
                    }
                    for &(a, b) in &edges {
                        assert!(
                            decision.tasks.iter().position(|t| t.task_id == a as u32)
                                < decision.tasks.iter().position(|t| t.task_id == b as u32)
                        );
                    }
                }
            }
        }
        let mut graph = graph_fixture();
        graph.tasks[0].inputs.push(TypedInput {
            name: "self".into(),
            source: InputSource::Result {
                task: "t0".into(),
                output: "value".into(),
            },
        });
        assert!(compile(&graph, &timeline, None).is_err());
    }

    #[test]
    fn scheduler_matches_exhaustive_small_dag_oracle() {
        check_exhaustive_graphs();
        let graph = decode_graph(
            r#"{"workload_id":"esamp.request","execution_parameters_digest":"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd","tasks":[{"symbol":"predict","timing":{"after":"begin","before":"decode"},"inputs":[{"name":"hidden","source":{"kind":"hidden","layer":0,"site":"block_output","phase":"decode"}},{"name":"rows","source":{"kind":"packed_rows"}},{"name":"sampler_rows","source":{"kind":"packed_sampler_rows"}},{"name":"selection","source":{"kind":"state_selection","resource":"request_distiller","phase":"decode"}}],"outputs":[{"name":"guidance","kind":"sampler","schema":""},{"name":"loss_batch","kind":"temporary","schema":""}],"effects":[{"resource":"request_distiller","kind":"read"}],"implementations":[{"implementation_id":"esamp:cpu@1","required_capabilities":["cpu"]},{"implementation_id":"esamp:gpu@1","required_capabilities":["cuda"]}]},{"symbol":"train","timing":{"after":"decode","before":"end"},"inputs":[{"name":"loss_batch","source":{"kind":"result","task":"predict","output":"loss_batch"}},{"name":"selection","source":{"kind":"state_selection","resource":"request_distiller","phase":"decode"}}],"outputs":[],"effects":[{"resource":"request_distiller","kind":"update"}],"implementations":[{"implementation_id":"esamp:train@1","required_capabilities":[]}]}],"input_groups": [], "edges":[{"source":"predict","target":"train"}],"states":[{"resource":"request_distiller","scope":"request","key_fields":["request_id"]}]}"#,
        )
        .unwrap();
        let timeline = decode_timeline(
            r#"{"anchors":[{"symbol":"begin","ordinal":0},{"symbol":"decode","ordinal":1},{"symbol":"end","ordinal":2}],"capabilities":["cpu"]}"#,
        )
        .unwrap();
        let decision = compile(&graph, &timeline, None).unwrap();
        assert_eq!(
            graph.tasks[decision.tasks[0].task_id as usize].symbol,
            "predict"
        );
        assert_eq!(decision.tasks[0].task_id, 0);
        assert_eq!(decision.tasks[0].anchor_id, 0);
        assert_eq!(
            graph.tasks[decision.tasks[1].task_id as usize].symbol,
            "train"
        );
        assert_eq!(decision.tasks[1].task_id, 1);
        assert_eq!(decision.tasks[0].implementation_id, "esamp:cpu@1");
        assert_eq!(decision.tasks[1].anchor_id, 1);
    }
}
