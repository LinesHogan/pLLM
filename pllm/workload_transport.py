"""Send a workload to another process: the EngineCore worker (make_llm with multiprocessing or tensor parallelism,
rebuilt in pllm.worker) and check_on_gpu's checking process.

cloudpickle carries classes and functions from __main__ or a notebook by value (custom operators and @triton.jit
functions are registered again from their Python functions) and importable ones by import path, so the receiving
process imports those modules itself, as in any Python multiprocessing: editing them between make_llm and the
worker's start is the author's responsibility. An object that must not travel as bytes, such as a template model,
defines `__reduce__` to rebuild itself there.
"""

import pickle

import cloudpickle
import triton

from pllm.contracts.codec import decode_pickle_b64, encode_pickle_b64
from pllm.execution.torch_private import (
    CustomOpDef,
    custom_op,
    define_custom_op,
    define_triton_kernel,
    triton_kernel,
)
from pllm.workload import Workload


class _Pickler(cloudpickle.Pickler):
    """cloudpickle, plus custom operators and @triton.jit functions from __main__ or a notebook: they hold locks, so
    they travel as their Python functions and are registered again in the receiving process."""

    def reducer_override(self, obj: object) -> object:
        if isinstance(obj, CustomOpDef):
            return define_custom_op, (custom_op(obj),)
        if isinstance(obj, triton.JITFunction):
            return define_triton_kernel, (triton_kernel(obj),)  # pyright: ignore[reportUnknownArgumentType]
        return super().reducer_override(obj)


def encode_workload(workload: Workload) -> str:
    """Serialize the workload for another process."""
    try:
        return encode_pickle_b64(workload, _Pickler)
    except (pickle.PicklingError, AttributeError, TypeError) as exc:
        raise ValueError(
            f"other processes receive the workload by pickling ({exc}); hold plain values, tensors and functions "
            "instead of locks, open files or live handles, or use tensor_parallel_size=1 with multiprocessing=False"
        ) from exc


def decode_workload(payload: str) -> Workload:
    """Rebuild the sender's workload."""
    workload = decode_pickle_b64(payload)
    assert isinstance(workload, Workload)
    return workload
