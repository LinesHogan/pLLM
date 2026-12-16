"""User limits and model configuration, before backend specialization."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, get_args

# vLLM's names for the weight dtype; its aliases "half" and "float" are not accepted.
ModelDType = Literal["bfloat16", "float16", "float32"]


@dataclass(frozen=True, slots=True)
class KVOffload:
    """Batched same-engine CPU offload of complete allocation pages."""

    connector: Literal["OffloadingConnector", "SimpleCPUOffloadConnector"] = "OffloadingConnector"
    cpu_bytes: int = 512 * 1024**2
    prompt_only: bool = False

    def __post_init__(self) -> None:
        if self.connector not in ("OffloadingConnector", "SimpleCPUOffloadConnector"):
            raise ValueError(
                "use OffloadingConnector or SimpleCPUOffloadConnector; LMCache does not support PositionState"
            )
        if self.cpu_bytes <= 0:
            raise ValueError("cpu_bytes must be positive, e.g. 512 * 1024**2")
        if self.prompt_only and self.connector == "SimpleCPUOffloadConnector":
            raise ValueError(
                "prompt_only needs OffloadingConnector; SimpleCPUOffloadConnector offloads completed request pages"
            )

    def options(self) -> dict[str, str | dict[str, int | bool]]:
        """Configure stock batched transfers with one complete allocation page per chunk."""
        return {
            "kv_connector": self.connector,
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": self.cpu_bytes,
                "blocks_per_chunk": 1,
                "offload_prompt_only": self.prompt_only,
            },
        }


@dataclass(frozen=True, slots=True)
class ExecutionOptions:
    """Framework execution policy; lag counts post-sampler steps hidden from readers.

    Post-filter guidance defaults to capacity K=4096. Choose capacities so the common
    case never takes the overflow path; smaller K is slower because overflow rows need
    top-K selection. In the measured ESamp beta=.5 corpus, the largest real nucleus was
    2,785 tokens, so K=4096 kept those rows on the simple path; throughput per capacity is
    recorded in doc/reference/measurements.toml. Other workloads may not fit the capacity.

    Capture pools are automatic unless cuda_graph_pool_budget_bytes sets a cap.
    Tensor tasks reserve their traced requirements; vLLM owns its model-graph pool,
    whose measured allocation is checked against an explicit cap after capture.
    explain reports task funding and excludes vLLM model-graph/activation pools.
    """

    # Host-fed training rows per state per step; decode rows are separate.
    max_host_training_rows: int = 1
    # Optional cap per task/model CUDA-graph pool; None sizes tasks from tracing and lets vLLM own model capture.
    cuda_graph_pool_budget_bytes: int | None = None
    # PTTS device state pages; zero uses backend-observed free capacity.
    state_page_budget_bytes: int = 0
    # PTTS pages, task workspace/outputs, anchor and capture reservations at peak.
    execution_peak_budget_bytes: int | None = None
    allow_numerical_transforms: bool = True
    # Deterministic preparation and funded stream overlap by default.
    # Only "measured" searches and times additional implementations.
    tuning: Literal["heuristic", "measured"] = "heuristic"
    publish_lag: int = 1
    # Guide the K highest-logit post-filter survivors; leave the tail unguided.
    # Peaked full-vocabulary rows use their true nucleus. None opts out to exact dense.
    # LM heads the bounded path cannot read (TP>1, quantized, scaled) select exact dense automatically.
    guidance_capacity: int | None = 4096
    # Allow single-page destructive in-place overwrites for proven request-local dense carries.
    # Cuts fast-weight VRAM in half; an aborted step poisons affected lineages instead of rolling back.
    allow_in_place_overwrite: bool = False

    def __post_init__(self) -> None:
        if self.guidance_capacity is not None and self.guidance_capacity not in (
            32,
            64,
            128,
            256,
            512,
            1024,
            2048,
            4096,
        ):
            raise ValueError("guidance_capacity must be None (exact) or a power of two from 32 through 4096")
        if self.publish_lag < 0:
            raise ValueError("publish_lag must be >= 0; use 0 for strict ordering")
        if self.tuning not in ("heuristic", "measured"):
            raise ValueError("tuning must be heuristic or measured")
        if self.max_host_training_rows < 1:
            raise ValueError("max_host_training_rows must be >= 1")
        if self.cuda_graph_pool_budget_bytes is not None and self.cuda_graph_pool_budget_bytes < 1:
            raise ValueError("cuda_graph_pool_budget_bytes must be positive")
        if type(self.allow_in_place_overwrite) is not bool:
            raise ValueError("allow_in_place_overwrite must be a bool")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    model: str
    dtype: ModelDType = "bfloat16"
    max_model_len: int = 512
    max_num_seqs: int = 8
    max_num_batched_tokens: int = 512
    gpu_memory_utilization: float = 0.5
    # KV cache size in bytes; None lets vLLM size it from the free GPU memory it measures at startup.
    kv_cache_memory_bytes: int | None = None
    seed: int = 0
    trust_remote_code: bool = False
    enable_prefix_caching: bool = False
    enable_chunked_prefill: bool = False
    generated_kv: Literal["reuse", "isolate"] = "isolate"
    revision: str | None = None
    multiprocessing: Literal["auto"] | bool = "auto"
    execution: ExecutionOptions = ExecutionOptions()
    # "auto" runs the model through vLLM's CUDA graphs when the workload supports them, else eagerly, with the reason
    # in diagnostics().eager_reason; True requires graphs (an unsupported workload raises), False runs eagerly.
    cuda_graphs: Literal["auto"] | bool = "auto"
    kv_offload: KVOffload | None = None
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    limit_mm_per_prompt: Mapping[str, int] | None = None
    mm_processor_kwargs: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        for name, options in (
            ("limit_mm_per_prompt", self.limit_mm_per_prompt),
            ("mm_processor_kwargs", self.mm_processor_kwargs),
        ):
            match options:
                case None:
                    continue
                case Mapping():
                    if any(type(key) is not str or not key.strip() for key in options):
                        raise ValueError(f"{name} requires non-empty string keys")
                case _:
                    raise ValueError(f"{name} must be a mapping")
        if self.limit_mm_per_prompt is not None and any(
            type(value) is not int or value < 0 for value in self.limit_mm_per_prompt.values()
        ):
            raise ValueError("limit_mm_per_prompt requires non-negative integers")
        if type(self.tensor_parallel_size) is not int or self.tensor_parallel_size < 1:
            raise ValueError("tensor_parallel_size must be an integer >= 1")
        if self.multiprocessing != "auto" and type(self.multiprocessing) is not bool:
            raise ValueError('multiprocessing must be "auto", True or False')
        if self.dtype not in get_args(ModelDType):
            raise ValueError(f'dtype must be "bfloat16", "float16" or "float32"; got {self.dtype!r}')
        if self.kv_cache_memory_bytes is not None and self.kv_cache_memory_bytes < 1:
            raise ValueError("kv_cache_memory_bytes must be positive, or None to let vLLM size the KV cache")
        if self.generated_kv not in ("reuse", "isolate"):
            raise ValueError('generated_kv must be "reuse" or "isolate"')

    def multimodal_options(self) -> dict[str, Any]:
        """Preserve vLLM's own defaults for omitted processor settings."""
        options: dict[str, Any] = {}
        if self.limit_mm_per_prompt is not None:
            options["limit_mm_per_prompt"] = dict(self.limit_mm_per_prompt)
        if self.mm_processor_kwargs is not None:
            options["mm_processor_kwargs"] = dict(self.mm_processor_kwargs)
        return options

    def uses_multiprocessing(self, *, async_engine: bool = False) -> bool:
        """Resolve 'auto' multiprocessing to False for TP=1 sync and True for TP>1 or async."""
        if self.multiprocessing == "auto":
            return async_engine or self.tensor_parallel_size > 1
        if async_engine and not self.multiprocessing:
            raise ValueError(
                "online serving runs vLLM's async multiprocess engine; omit multiprocessing=False or set True"
            )
        return self.multiprocessing or self.tensor_parallel_size > 1
