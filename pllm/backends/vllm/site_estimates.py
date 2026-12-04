"""Shape-only inputs for explain's traces of the production model-site hooks.

Native normalization already belongs to the base model. Its stand-in returns the
same ports so only the hook's added math, gathers and copies are counted.
"""

from __future__ import annotations

import torch
from torch import Tensor

from pllm.backends.vllm.model_sites import ModelSites, SublayerBoundary
from pllm.execution.compile_facts import BackendCompileFacts
from pllm.execution.model_sites import ResidualRewrite, StateInput
from pllm.execution.tensor_declaration import TensorDeclaration
from pllm.execution.torch_private import KernelCountMode


def estimate_sites(binding: TensorDeclaration, facts: BackendCompileFacts) -> dict[str, tuple[int, int]]:
    """Trace added hook operators and eager staging copies once per decode step.

    Shared boundaries and retained values are charged to their first consumer.
    Body fusion is deliberately ignored, as with explain's logical byte counts.
    """
    if not binding.sites.rewrites:
        return {}
    sites = ModelSites.for_meta(binding, facts)
    rows = facts.max_admitted_lineages
    sample = torch.empty((rows, sites.hidden), dtype=facts.probe.tensor_dtype.torch, device="meta")
    stream = sample.new_empty((rows, sites.hidden * sites.streams))
    rewrites = binding.sites.rewrites
    counts = {rewrite.name: (0, 0) for rewrite in rewrites}
    for hook in sites.hooks:
        if isinstance(hook, SublayerBoundary):
            users = (hook.owner, hook.reader, hook.final)
            keeps = hook.keeps
            inputs = [sample] if hook.before is None else [sample, stream]
            outputs = [torch.empty_like(sample)]
            if hook.before is not None:
                outputs.append(torch.empty_like(stream if hook.final is None else sample))
        else:
            users = (hook.owner,)
            keeps = () if hook.keeps is None else (hook.keeps,)
            inputs = []
            outputs = [sample.new_empty((rows, hook.start + hook.width))]
        owner = next((user for user in users if user is not None), None)
        if owner is None:
            owner = next(
                (rewrite for rewrite in rewrites if any(source in rewrite.earlier for source in keeps)), rewrites[0]
            )
        hook.emit(inputs, outputs)  # Warm shape specializations outside the count.
        with KernelCountMode() as counter:
            hook.emit(inputs, outputs)
        graph, eager = counts[owner.name]
        counts[owner.name] = graph + counter.count, eager
    _estimate_staging(sites, binding, counts)
    return counts


def _rewrite_reads_state(rewrite: ResidualRewrite, source: StateInput) -> bool:
    if any(value == source for _, value in (*rewrite.inputs, *rewrite.read_inputs)):
        return True
    return any(
        value == source
        for result in rewrite.results
        if result.producer is not None
        for _, value in result.producer.inputs
    )


def _estimate_staging(
    sites: ModelSites,
    binding: TensorDeclaration,
    counts: dict[str, tuple[int, int]],
) -> None:
    for source in sites.state_inputs:
        name = next(rewrite.name for rewrite in binding.sites.rewrites if _rewrite_reads_state(rewrite, source))
        value = sites.state_values[source]
        with KernelCountMode() as counter:
            if source.request:
                for row in value:
                    row.copy_(torch.empty_like(row))
            else:
                value.copy_(torch.empty_like(value))
        graph, eager = counts[name]
        counts[name] = graph, eager + counter.count
    for source, value in sites.result_values.items():
        if source.producer is not None:
            continue
        assert isinstance(value, Tensor)
        name = next(rewrite.name for rewrite in binding.sites.rewrites if source in rewrite.results)
        with KernelCountMode() as counter:
            value.copy_(torch.empty_like(value))
        graph, eager = counts[name]
        counts[name] = graph, eager + counter.count
