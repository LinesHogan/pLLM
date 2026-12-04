"""Send a workload to another process: the EngineCore worker (make_llm with multiprocessing or tensor parallelism,
rebuilt in pllm.worker) and check_on_gpu's checking process.

cloudpickle carries classes and functions from __main__ or a notebook by value (custom operators and @triton.jit
functions are registered again from their Python functions) and importable ones by import path, so the receiving
process imports those modules itself, as in any Python multiprocessing: editing them between make_llm and the
worker's start is the author's responsibility. An object that must not travel as bytes, such as a template model,
defines `__reduce__` to rebuild itself there.
"""

import dataclasses
import io
import pickle
import sys
import types
from base64 import b64decode, b64encode
from collections.abc import Iterable, Mapping
from typing import Any, cast

import cloudpickle
import torch
import triton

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
        buffer = io.BytesIO()
        _Pickler(buffer).dump(workload)
        return b64encode(buffer.getvalue()).decode("ascii")
    except (pickle.PicklingError, AttributeError, TypeError) as exc:
        raise ValueError(
            f"other processes receive the workload by pickling ({exc}); hold plain values, tensors and functions "
            "instead of locks, open files or live handles, or use tensor_parallel_size=1 with multiprocessing=False"
        ) from exc


def _unname_detached_globals(root: Workload) -> None:
    """Drop `__name__` from cloudpickled scopes detached from `sys.modules` so Dynamo guards the dict directly."""
    # PyTorch Dynamo's `get_globals_source_and_value` resolves `sys.modules[f_globals["__name__"]]`
    # whenever `"__name__"` is present, crashing when a `__main__`-defined workload runs in a child process.
    seen: set[int] = set()
    stack: list[object] = [root]
    while stack:
        obj = stack.pop()
        obj_id = id(obj)
        if obj_id in seen or isinstance(
            obj, (type(None), bool, int, float, str, bytes, types.ModuleType, torch.Tensor)
        ):
            continue
        seen.add(obj_id)
        if isinstance(obj, types.FunctionType):
            scope = obj.__globals__
            mod_name = scope.get("__name__")
            if isinstance(mod_name, str):
                module = sys.modules.get(mod_name)
                if module is None or module.__dict__ is not scope:
                    scope.pop("__name__", None)
                    stack.extend(scope.values())
            for cell in obj.__closure__ or ():
                try:
                    stack.append(cell.cell_contents)
                except ValueError:
                    pass
            if obj.__defaults__:
                stack.extend(obj.__defaults__)
            if obj.__kwdefaults__:
                stack.extend(obj.__kwdefaults__.values())
        elif isinstance(obj, types.MethodType):
            stack.append(obj.__func__)
            stack.append(obj.__self__)
        elif isinstance(obj, (classmethod, staticmethod)):
            stack.append(cast(classmethod[Any, Any, Any] | staticmethod[Any, Any], obj).__func__)
        elif isinstance(obj, property):
            stack.extend((obj.fget, obj.fset, obj.fdel))
        elif isinstance(obj, type):
            for cls in obj.__mro__:
                if cls is object or cls is Workload:
                    continue
                cls_mod = sys.modules.get(cls.__module__)
                if cls_mod is None or getattr(cls_mod, cls.__name__, None) is not cls:
                    stack.extend(cls.__dict__.values())
        elif isinstance(obj, (tuple, list, set, frozenset)):
            stack.extend(cast(Iterable[object], obj))
        elif isinstance(obj, dict):
            stack.extend(cast(Mapping[object, object], obj).values())
        elif dataclasses.is_dataclass(obj):
            stack.append(type(obj))
            for field in dataclasses.fields(obj):
                stack.append(getattr(obj, field.name))


def decode_workload(payload: str) -> Workload:
    """Rebuild the sender's workload."""
    workload = pickle.loads(b64decode(payload))
    assert isinstance(workload, Workload)
    _unname_detached_globals(workload)
    return workload
