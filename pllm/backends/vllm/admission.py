"""CPU admission and graph policy shared by engine creation and pllm.explain."""

from collections.abc import Iterator

from pllm.backends.vllm import compat
from pllm.backends.vllm.architecture import is_multimodal_wrapper, supports_attention_reads, uses_transformers
from pllm.backends.vllm.model_shape import ModelShape
from pllm.config import ModelConfig
from pllm.execution.compile_facts import BackendRequirements


def admit_architecture_requirements(architecture: str, requirements: BackendRequirements) -> None:
    """Reject programs that require a decoder interface the selected model does not expose."""
    if uses_transformers(architecture):
        for used, feature in (
            (requirements.position_states, "PositionState"),
            (requirements.custom_forward, "@pllm.custom_forward"),
            (requirements.custom_residual, "@pllm.custom_residual"),
        ):
            if used:
                raise ValueError(
                    f"{feature} requires native two-stream decoder layers. vLLM runs {architecture} through "
                    "Transformers with a single residual stream. Choose Qwen3ForCausalLM"
                )
    if not is_multimodal_wrapper(architecture):
        return
    reads = supports_attention_reads(architecture, requirements.kv_layouts)
    for used, feature in (
        (requirements.trains_in_forward, "@pllm.train_in_forward"),
        (requirements.has_parameter_targets, "parameter overlays"),
        (requirements.activation_layers, "ActivationPatch"),
        (requirements.custom_forward, "@pllm.custom_forward"),
        (requirements.custom_residual, "@pllm.custom_residual"),
        (requirements.kv_layouts and not reads, "KVLayout"),
        (requirements.custom_attention and not reads, "@pllm.custom_attention"),
        (requirements.position_states, "PositionState"),
        (requirements.causal_training, "causal training"),
        (requirements.shared_layer_groups, "SharedLayers"),
    ):
        if used:
            raise ValueError(
                f"{architecture} is a read-only multimodal wrapper. Remove {feature} or choose a supported text decoder"
            )


def model_hooks(requirements: BackendRequirements) -> bool:
    """Whether projections, residuals or attention need hooks in the model's graph."""
    return bool(
        requirements.has_parameter_targets
        or requirements.custom_residual
        or requirements.custom_attention
        or requirements.activation_layers
    )


def eager_reasons(
    config: ModelConfig, requirements: BackendRequirements, *, architecture: str | None = None
) -> Iterator[tuple[str, str]]:
    """Every model-eager cause, keyed by setting or public effect name in engine priority order."""
    if config.cuda_graphs is False:
        yield "cuda_graphs", "ModelConfig(cuda_graphs=False)"
    if requirements.custom_attention and is_multimodal_wrapper(
        ModelShape.of_config(config).architecture if architecture is None else architecture
    ):
        yield "custom_attention", "multimodal @pllm.custom_attention requires eager execution"
    if requirements.custom_forward:
        yield "custom_forward", "@pllm.custom_forward schedules model slices and owns their wave graphs"


def admit_workload(config: ModelConfig, requirements: BackendRequirements, *, architecture: str | None = None) -> str:
    """Reject unsupported engine settings and return the model forward eager reason."""
    compat.admit_parallel(config, requirements)
    # Like prefix caching, KV offload keys reused blocks by token prefix hash, which omits state and position.
    if config.enable_prefix_caching or config.kv_offload is not None:
        requirements.check_prefix_cache()
    if any(layout.keep != "all" for layout in requirements.kv_layouts) and (
        requirements.custom_forward or requirements.position_states
    ):
        raise ValueError("static KV layouts cannot accompany PositionState or @pllm.custom_forward (including kv_copy)")
    reason = next((reason for _, reason in eager_reasons(config, requirements, architecture=architecture)), "")
    if config.cuda_graphs is True and reason:
        raise ValueError(f'{reason}; set ModelConfig(cuda_graphs="auto") or cuda_graphs=False')
    return reason
