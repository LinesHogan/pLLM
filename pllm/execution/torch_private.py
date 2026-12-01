"""Typed Torch API boundary for execution: tracing, module initialization, storage and memory accounting."""

from __future__ import annotations

import linecache
import re
import sys
import weakref
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, partial
from inspect import getclosurevars, unwrap
from pathlib import Path
from types import FunctionType, ModuleType
from typing import TYPE_CHECKING, ParamSpec, Protocol, TypedDict, TypeVar, cast
from uuid import UUID

import torch
import triton
from torch import _decomp
from torch._C._dynamo.guards import compute_overlapping_tensors
from torch._C._functorch import (
    _add_batch_dim,  # pyright: ignore[reportPrivateUsage]
    get_unwrapped,
    is_batchedtensor,
    is_functorch_wrapped_tensor,
    maybe_get_bdim,
    maybe_get_level,
)
from torch._dynamo.convert_frame import _bytecode_hooks  # pyright: ignore[reportPrivateUsage]
from torch._dynamo.utils import CleanupManager
from torch._functorch import compile_utils
from torch._higher_order_ops.triton_kernel_wrap import triton_kernel_wrapper_functional, triton_kernel_wrapper_mutation
from torch._library.custom_ops import CustomOpDef as CustomOpDef, _maybe_get_opdef  # pyright: ignore[reportPrivateUsage]
from torch._ops import OpOverload, OpOverloadPacket, _OpNamespace, _Ops  # pyright: ignore[reportPrivateUsage]
from torch._subclasses.fake_tensor import DynamicOutputShapeException, FakeTensor, FakeTensorMode as FakeTensorMode
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode
from torch.fx.graph import _PyTreeCodeGen  # pyright: ignore[reportPrivateUsage]
from torch.multiprocessing.reductions import StorageWeakRef
from torch.overrides import TorchFunctionMode
from torch.utils import _python_dispatch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_structure
from torch.utils.flop_counter import flop_registry

from pllm.kernels.page_copy import host_rows

if TYPE_CHECKING:
    from torch._C import _CUDAGraph  # pyright: ignore[reportPrivateUsage]

fork_rng: Callable[[list[int]], AbstractContextManager[None]] = torch.random.fork_rng  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
manual_seed: Callable[[int], torch.Generator] = torch.manual_seed  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
fx_graph_cse: Callable[[torch.fx.Graph], torch.fx.Graph] = compile_utils.fx_graph_cse  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]

CudaPoolHandle = torch.cuda._POOL_HANDLE  # pyright: ignore[reportPrivateUsage]
disable_current_modes = _python_dispatch._disable_current_modes  # pyright: ignore[reportPrivateUsage]


_Parameters = ParamSpec("_Parameters")
_Result = TypeVar("_Result")


def compile_math(function: Callable[_Parameters, _Result], *, dynamic: bool = False) -> Callable[_Parameters, _Result]:
    """Compile a tensor body for capture by its caller, with a separate method recompilation budget."""
    # Torch's overloads omit isolate_recompiles, which its runtime signature supports.
    return torch.compile(  # pyright: ignore[reportCallIssue, reportUnknownVariableType, reportUnknownMemberType]
        function,
        fullgraph=True,
        isolate_recompiles=True,
        dynamic=dynamic,
        options={
            "triton.cudagraphs": False,
            "emulate_precision_casts": True,
            "epilogue_fusion": False,
            "max_autotune_gemm_backends": "ATEN",
        },
    )


@contextmanager
def compiling_method(kind: str, name: str) -> Generator[None]:
    """Surface fullgraph failures at warmup with the author's method and opt-out."""
    try:
        yield
    except Exception as error:
        raise ValueError(
            f"{kind} method `{name}` cannot compile as one full graph: {error}\n"
            "Use traceable tensor operations (and fake/meta implementations for custom ops), "
            "or set ExecutionOptions(allow_numerical_transforms=False) to opt out of fusion."
        ) from error


def bytecode_hooks() -> set[int]:
    """Snapshot Dynamo hook handles so an engine handle can own every hook its model registers."""
    return set(_bytecode_hooks)


def compilation_cleanups() -> set[int]:
    """Snapshot Torch's compiled-code cleanup records without retaining code or tensors."""
    return set(CleanupManager.instance.values)


def remove_bytecode_hooks(hooks: tuple[int, ...]) -> None:
    """Remove one engine's Dynamo bytecode hooks; vLLM never removes them, and each holds its compiled model."""
    for key in hooks:
        _bytecode_hooks.pop(key, None)


def release_compilation(cleanups: tuple[int, ...]) -> None:
    """Release one engine's compiled-code module globals using Torch's cleanup records."""
    for key in cleanups:
        if key in CleanupManager.instance.values:
            CleanupManager.instance._remove_id(key)  # pyright: ignore[reportPrivateUsage]


def eager_carry_count(value: torch.Tensor) -> bool:
    """A concrete count may guard a version-sensitive eager write outside mapped or captured math."""
    if torch.compiler.is_compiling() or isinstance(value, FakeTensor) or is_functorch_wrapped_tensor(value):
        return False
    if value.is_cuda:
        with torch.cuda.device(value.device):
            return not torch.cuda.is_current_stream_capturing()
    return value.device.type == "cpu"


def _unwrapped(value: torch.Tensor) -> torch.Tensor:
    while is_functorch_wrapped_tensor(value):
        value = get_unwrapped(value)
    return value


def scan_storage(value: torch.Tensor) -> torch.UntypedStorage:
    """A mapped lane shares storage with its underlying tensor."""
    return _unwrapped(value).untyped_storage()


def _byte_span(value: torch.Tensor) -> tuple[int, int]:
    """Half-open byte interval touched by a strided tensor."""
    unit = value.element_size()
    first = stop = int(value.storage_offset()) * unit
    if value.numel():
        stop += unit
        for size, stride in zip(value.shape, value.stride(), strict=True):
            extent = (size - 1) * stride * unit
            first += min(0, extent)
            stop += max(0, extent)
    return first, stop


def _unbatch(value: torch.Tensor) -> torch.Tensor:
    while is_batchedtensor(value):
        value = get_unwrapped(value)
    return value


def _grad_root(value: torch.Tensor) -> torch.Tensor:
    value = _unbatch(value)
    base = value._base
    return base if base is not None and base.dtype == value.dtype and not value.is_leaf else value


def _rebase_scan_input(
    value: torch.Tensor, storage: torch.UntypedStorage, span: tuple[int, int], root: torch.Tensor
) -> bool:
    physical = _unwrapped(value)
    if physical.layout != torch.strided or physical.is_nested or physical.untyped_storage() != storage:
        return False
    first, stop = _byte_span(physical)
    if max(first, span[0]) >= min(stop, span[1]):
        return False
    # Storage identity alone says nothing about a detached, independently trained view.
    other = _grad_root(value)
    return not torch.is_grad_enabled() or not (root.requires_grad or other.requires_grad) or root is other


def _batch_strides(value: torch.Tensor) -> dict[int, tuple[int, int]]:
    """Size and byte stride of each hidden vmap dimension."""
    dims: dict[int, tuple[int, int]] = {}
    while is_batchedtensor(value):
        level, dim = maybe_get_level(value), maybe_get_bdim(value)
        value = get_unwrapped(value)
        dims[level] = value.size(dim), value.stride(dim) * value.element_size()
    return dims


def _through_view(value: torch.Tensor, source: torch.Tensor, root: torch.Tensor) -> bool:
    node, target, base = _unbatch(value).grad_fn, source.grad_fn, root.grad_fn
    while node is not None and node is not target and node is not base and len(node.next_functions) == 1:
        node = node.next_functions[0][0]
    return node is target


def _scan_base(views: list[torch.Tensor]) -> torch.Tensor:
    """Use the carry's own gradient edge for its views, or the common base for siblings."""
    source = _unbatch(min(views, key=torch.Tensor.element_size))
    root = _grad_root(source)
    if root is not source and not all(_through_view(value, source, root) for value in views):
        source = root
    if source.is_conj():
        source = source.conj()
    if source.is_neg():
        source = source._neg_view()  # pyright: ignore[reportPrivateUsage]
    return source


def _clone_scan_span(
    views: list[torch.Tensor], shape: tuple[int, ...], common: tuple[int, ...], first: int, stop: int, alignment: int
) -> torch.Tensor:
    source = _scan_base(views)
    unit = source.element_size()
    width = (stop - first) // unit
    backing = source.as_strided((*shape, width), (*tuple(s // unit for s in common), 1), first // unit)
    padded = (stop - first + alignment - 1) // alignment * alignment
    if width * unit == padded:
        return backing.clone(memory_format=torch.contiguous_format)
    return torch.nn.functional.pad(backing, (0, padded // unit - width))


@torch.compiler.allow_in_graph  # pyright: ignore[reportUnknownMemberType]
def private_scan_inputs(carry: torch.Tensor, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    """Clone the carry and rebase its input views onto the same private storage."""
    physical = _unwrapped(carry)
    if physical.layout != torch.strided or physical.is_nested:
        return (carry.clone(), *inputs)
    storage, span, root = physical.untyped_storage(), _byte_span(physical), _grad_root(carry)
    group = (carry, *inputs)
    aliases = [i for i, t in enumerate(inputs, start=1) if _rebase_scan_input(t, storage, span, root)]
    if not aliases:
        return (carry.clone(), *inputs)

    aliases.insert(0, 0)
    views = [group[i] for i in aliases]
    # Express view extents in bytes so dtype views retain their own offsets.
    # Common batch strides advance all views together. Different strides
    # (including a broadcast lane) need room for the relative displacement.
    dims = [_batch_strides(t) for t in views]
    sizes = {level: size for layout in dims for level, (size, _) in layout.items()}
    levels = sorted(sizes)
    shape = tuple(sizes[level] for level in levels)
    strides = [tuple(layout.get(level, (0, 0))[1] for level in levels) for layout in dims]
    alignment = max(t.element_size() for t in views)
    common = tuple(min(axis) // alignment * alignment for axis in zip(*strides, strict=True))
    offsets = [int(t.storage_offset()) * t.element_size() for t in views]
    spans = [_byte_span(t) for t in views]
    first = min(start for start, _ in spans) // alignment * alignment
    stop = max(
        end + sum((size - 1) * (stride - base) for size, stride, base in zip(shape, layout, common, strict=True))
        for (_, end), layout in zip(spans, strides, strict=True)
    )
    private = _clone_scan_span(views, shape, common, first, stop, alignment)
    result = list(group)
    for i, t, offset, layout in zip(aliases, views, offsets, strides, strict=True):
        size = t.element_size()
        typed = private if private.dtype == t.dtype else private.view(t.dtype)
        batch = tuple(s + (a - b) // size for s, a, b in zip(typed.stride(), layout, common))
        view = typed.as_strided((*shape, *t.shape), (*batch, *t.stride()), (offset - first) // size)
        if t.is_conj():
            view = view.conj()
        if t.is_neg():
            view = view._neg_view()  # pyright: ignore[reportPrivateUsage]
        for level in levels:
            view = _add_batch_dim(view, 0, level)
        result[i] = view
    return tuple(result)


@torch.compiler.allow_in_graph  # pyright: ignore[reportUnknownMemberType]
def next_scan_inputs(
    active: torch.Tensor, inputs: tuple[torch.Tensor, ...], private: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, ...]:
    """Later rows observe an accepted in-place update to their shared backing."""
    return tuple(t if p is t else torch.where(active, p, t) for t, p in zip(inputs, private, strict=True))


def counted_carry_write(
    source: torch.Tensor, target: torch.Tensor, trained: torch.Tensor, complete: bool | None
) -> bool:
    """A fresh destination always inherits. Skip empty updates to a saved view's version counter."""
    if complete is True or torch.compiler.is_compiling():
        return True
    trained = _unwrapped(trained)
    if complete is None and not eager_carry_count(trained):
        return True
    source, target = _unwrapped(source), _unwrapped(target)
    if target is not source and (
        target.untyped_storage() != source.untyped_storage()
        or not compute_overlapping_tensors([source, target], symbolic=False)
    ):
        return True
    if complete is not None:
        return complete
    # Outside vmap this is already a scalar. A mapped copy writes the version
    # counter shared by every lane, so skip it when every lane is inactive.
    return bool(trained if trained.ndim == 0 else trained.any())


class _WorkspaceScope(Protocol):
    def enter_op(self, may_use_blas: bool) -> None: ...
    def leave_op(self, success: bool) -> None: ...
    def close(self) -> None: ...


class ConditionalWorker(Protocol):
    """An exclusive CUDA stream and its captured cuBLAS workspaces."""

    def stream(self) -> int: ...
    def retain_graph(self) -> None: ...
    def workspaces(self) -> _WorkspaceScope: ...


# Torch tags pointwise and view operators. These other overload families use
# copy, indexing and initialization kernels, including their in-place variants.
_blas_free_aten = frozenset(
    "copy _to_copy _foreach_copy _reshape_copy split_copy unbind_copy narrow_copy split_with_sizes_copy "
    "clone contiguous cat stack empty empty_like empty_strided new_empty new_empty_strided fill full full_like "
    "new_full zero zeros zeros_like new_zeros ones ones_like new_ones arange index _unsafe_index index_select "
    "index_put _index_put_impl index_add index_copy index_fill gather scatter scatter_add scatter_reduce take "
    "take_along_dim masked_select masked_scatter masked_fill any all".split()
)
_blas_free_kernels = frozenset(
    "pllm::copy_pages pllm::append_tail pllm::clear_tail pllm::gather_rows pllm::host_rows "
    "pllm::routed_tap_copy pllm::masked_patch_add_into pllm::additive_prefix pllm::paged_adamw".split()
)


def _may_use_blas(func: Callable[..., object]) -> bool:
    if not isinstance(func, OpOverload):
        return func not in (triton_kernel_wrapper_mutation, triton_kernel_wrapper_functional)
    if func.namespace != "aten":
        return func.name() not in _blas_free_kernels
    name = func.name().removeprefix("aten::").partition(".")[0].removesuffix("_")
    return not (
        func.is_view
        or torch.Tag.pointwise in func.tags
        or torch.Tag.view_copy in func.tags
        or torch.Tag.inplace_view in func.tags
        or name in _blas_free_aten
    )


class _CapturedBlas(TorchDispatchMode):
    """Retain scratch on each stream before an operator can call a BLAS library."""

    supports_higher_order_operators = True

    @classmethod
    def ignore_compile_internals(cls) -> bool:
        # Keep the warmed executable selected during capture. Its runtime ATen
        # calls still pass through this mode.
        return True

    def __init__(self, scope: _WorkspaceScope) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.scope = scope

    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        self.scope.enter_op(_may_use_blas(func))
        try:
            result = func(*args, **(kwargs or {}))
        except BaseException:
            self.scope.leave_op(False)
            raise
        self.scope.leave_op(True)
        return result


@contextmanager
def captured_blas(worker: ConditionalWorker) -> Generator[None]:
    """Keep scratch owned from the first allocation through the last graph launch."""
    scope = worker.workspaces()
    with capture_cleanup(scope.close), _CapturedBlas(scope):
        yield


class _ChildCapture(Protocol):
    def child_id(self) -> int | None: ...
    def unwind(self) -> None: ...


class _PoolRegistration(Protocol):
    def recover(self, parent_capture: int) -> bool: ...


class _CudaGraphBindings(Protocol):
    def Worker(self) -> ConditionalWorker: ...
    def child_capture(self) -> _ChildCapture: ...
    def capture_id(self) -> int: ...
    def capture_pool(self) -> CudaPoolHandle: ...
    def mark_device(self, device: int, pool: CudaPoolHandle, capture: int) -> _PoolRegistration | None: ...
    def mark_host(self, device: int, pool: CudaPoolHandle, capture: int) -> _PoolRegistration: ...
    def release_device(self, device: int, pool: CudaPoolHandle) -> None: ...
    def release_host(self, pool: CudaPoolHandle) -> None: ...


@cache
def cuda_graph_bindings() -> _CudaGraphBindings:
    """Load the small C++ adapter against this installation's allocator and workspace interfaces."""
    module = load_graph_extension(Path(__file__).with_name("conditional_graph.cpp"), "pllm_conditional_graph")
    return cast(_CudaGraphBindings, module)


def _has_cuda_headers(includes: list[str]) -> bool:
    # CUDAContextLight.h pulls in the math libraries as well as the runtime.
    headers = (
        "cuda_runtime.h",
        "cuda_runtime_api.h",
        "crt/host_config.h",
        "nv/target",
        "cublas_v2.h",
        "cublasLt.h",
        "cusparse.h",
        "cusolverDn.h",
    )
    return all(any((Path(path) / name).is_file() for path in includes) for name in headers)


def load_graph_extension(source: Path, name: str) -> ModuleType:
    """Build a binding against the installed Torch and its matching CUDA runtime."""
    from torch.utils import cpp_extension

    nvidia = Path(torch.__file__).resolve().parent.parent / "nvidia"
    cuda = torch.version.cuda
    if cuda is None:
        raise RuntimeError("Install a CUDA build of Torch to capture conditional CUDA graphs.")
    major = cuda.split(".")[0]
    runtime_name = f"libcudart.so.{major}"
    toolkit = nvidia / f"cu{major}"
    runtime = toolkit / "lib" / runtime_name
    if runtime.is_file():
        includes = [str(toolkit / "include")]
    else:
        # CUDA 12 wheels split the headers across component packages. Their
        # sibling cu13/ directory may contain a completely different ABI.
        components = ("cuda_runtime", "cuda_nvcc", "cuda_cccl", "cublas", "cusolver", "cusparse")
        includes = [str(nvidia / component / "include") for component in components]
        runtime = nvidia / "cuda_runtime" / "lib" / runtime_name
    try:
        if not runtime.is_file() or not _has_cuda_headers(includes):
            toolkit_includes = cpp_extension.include_paths("cuda", False)  # pyright: ignore[reportUnknownMemberType]
            # Torch omits the compiler's implicit include directory on Debian.
            if cpp_extension.CUDA_HOME == "/usr":
                toolkit_includes.append("/usr/include")
            for path in toolkit_includes:
                header = Path(path) / "cuda.h"
                if header.is_file():
                    version = re.search(r"^#define CUDA_VERSION\s+(\d+)", header.read_text(), re.MULTILINE)
                    if version and int(version[1]) // 1000 != int(major):
                        raise RuntimeError(f"Set CUDA_HOME to a CUDA {major} toolkit.")
                    break
            includes = [*includes, *toolkit_includes] if runtime.is_file() else toolkit_includes
            if not _has_cuda_headers(includes):
                raise RuntimeError("Install the CUDA runtime, compiler, CCCL, cuBLAS, cuSPARSE and cuSOLVER headers.")
        if runtime.is_file():
            cuda_libraries = [str(runtime), f"-Wl,-rpath,{runtime.parent}"]
        else:
            lib_dirs = cpp_extension.library_paths("cuda", False)
            cuda_libraries = [flag for path in lib_dirs for flag in (f"-L{path}", f"-Wl,-rpath,{path}")]
            cuda_libraries.append(f"-l:{runtime_name}")
        return cpp_extension.load(  # pyright: ignore[reportUnknownMemberType,reportReturnType]
            name=f"{name}_{torch.version.git_version}_cu{cuda.replace('.', '')}",
            sources=[str(source)],
            extra_include_paths=includes,
            extra_ldflags=["-ltorch_cuda", "-lc10_cuda", *cuda_libraries],
            with_cuda=False,
        )
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(
            "To capture conditional CUDA graphs, install a C++ compiler, Ninja and matching CUDA headers."
        ) from error


@contextmanager
def _on_capture_failure(cleanup: Callable[[BaseException], None]) -> Generator[None]:
    try:
        yield
    except BaseException as failure:
        try:
            cleanup(failure)
        except BaseException as error:
            failure.add_note(f"CUDA conditional capture cleanup also failed: {error}")
        raise


@contextmanager
def capture_cleanup(cleanup: Callable[[], None]) -> Generator[None]:
    """Run capture cleanup on exit and preserve the body's error if cleanup also fails."""
    with _on_capture_failure(lambda _: cleanup()):
        yield
    cleanup()


def _release_reference(release: Callable[[], None]) -> None:
    # The root graph owns a reference throughout. Torch's nonfinal decrements
    # cannot throw after modifying the count, so a failed release may be retried.
    with _on_capture_failure(lambda _: release()):
        release()


@dataclass(frozen=True)
class _ConditionalPool:
    device: int
    handle: CudaPoolHandle
    bindings: _CudaGraphBindings

    @contextmanager
    def switch(self, capture: int, parent_capture: int) -> Generator[Callable[[], None]]:
        device = self.bindings.mark_device(self.device, self.handle, capture)
        host = self.bindings.mark_host(self.device, self.handle, capture)

        def settle(registration: _PoolRegistration, release: Callable[[], None], failed: bool) -> None:
            if not failed or registration.recover(parent_capture):
                _release_reference(release)

        def finish(failed: bool) -> None:
            release_host = partial(self.bindings.release_host, self.handle)
            with capture_cleanup(partial(settle, host, release_host, failed)):
                if device is not None:
                    settle(device, partial(self.bindings.release_device, self.device, self.handle), failed)

        def complete() -> None:
            finish(False)
            # Torch installed its stock filter on the child (or restored parent).
            # Route native allocations through the workspace guard between switches.
            if device is not None:
                self.bindings.mark_device(self.device, self.handle, self.bindings.capture_id())

        with _on_capture_failure(lambda _: finish(True)):
            yield complete
        complete()


@contextmanager
def conditional_node(
    graph: _CUDAGraph, predicate: torch.Tensor, expected_pool: CudaPoolHandle | None
) -> Generator[None]:
    """Balance both allocator references across every conditional child/parent scope switch."""
    bindings = cuda_graph_bindings()
    pool = _ConditionalPool(torch.cuda.current_device(), bindings.capture_pool(), bindings)
    assert expected_pool is None or expected_pool == pool.handle

    parent = torch.cuda.current_stream(pool.device)
    parent_capture = bindings.capture_id()
    child = bindings.child_capture()

    def restore() -> None:
        with torch.cuda.device(pool.device):
            torch.cuda.set_stream(parent)

    def finish(child_capture: int) -> None:
        def unwind_unmarked(_: BaseException) -> None:
            # Marker setup failed before Torch's end call. A successful native
            # unwind reopens each allocator just like a successful end.
            child.unwind()
            complete_switch()

        with torch.cuda.device(pool.device), capture_cleanup(restore), ExitStack() as cleanup:
            with _on_capture_failure(unwind_unmarked):
                cleanup.enter_context(pool.switch(child_capture, parent_capture))
            with _on_capture_failure(lambda _: child.unwind()):
                graph.end_capture_to_conditional_node()  # pyright: ignore[reportUnknownMemberType]

    with ExitStack() as node:

        def entered() -> None:
            capture = child.child_id()
            if capture is None:
                with capture_cleanup(restore):
                    child.unwind()
            else:
                node.enter_context(capture_cleanup(partial(finish, capture)))

        with pool.switch(parent_capture, parent_capture) as complete_switch, capture_cleanup(entered):
            graph.begin_capture_to_if_node(predicate)  # pyright: ignore[reportUnknownMemberType]
        yield


@dataclass(frozen=True)
class CustomOp:
    """Torch's registered author functions, decoded for signing and diagnostics."""

    name: str
    schema: str
    functions: tuple[tuple[str, Callable[..., object]], ...]
    cpu: bool
    autograd: bool
    vmap: bool


def custom_op(value: object) -> CustomOp | None:
    """Read CustomOpDef internals only at this Torch boundary; require pure, shape-known math."""
    if not isinstance(value, CustomOpDef):
        return None
    schema = value._opoverload._schema  # pyright: ignore[reportPrivateUsage]
    name = value._qualname  # pyright: ignore[reportPrivateUsage]
    mutated = tuple(arg.name for arg in schema.arguments if arg.alias_info is not None and arg.alias_info.is_write)
    if mutated:
        raise ValueError(
            f"{name} mutates {', '.join(mutated)}; kernels called from workload math must return new tensors "
            "(mutates_args=()); change state only through pLLM effects"
        )
    attributes: dict[str, Callable[..., object] | None] = vars(value)
    if attributes["_abstract_fn"] is None:
        raise ValueError(f"{name} has no fake implementation; add @{name.split('::')[-1]}.register_fake")
    kernels: dict[str | None, Callable[..., object]] = value.__dict__["_backend_fns"]
    registrations = (
        ("implementation", attributes["_init_fn"]),
        ("fake", attributes["_abstract_fn"]),
        ("backward", attributes["_backward_fn"]),
        ("setup_context", attributes["_setup_context_fn"]),
        ("vmap", attributes["_vmap_fn"]),
    )
    functions: list[tuple[str, Callable[..., object]]] = [
        (key, function) for key, function in registrations if function is not None
    ]
    for device, wrapper in kernels.items():
        function = unwrap(wrapper)
        assert isinstance(function, FunctionType)
        functions.append((f"kernel:{device}", getclosurevars(function).nonlocals["fn"]))
    return CustomOp(
        name,
        str(schema),
        tuple(functions),
        "cpu" in kernels or None in kernels,
        any(key == "backward" for key, _ in functions),
        any(key == "vmap" for key, _ in functions),
    )


def define_custom_op(op: CustomOp) -> CustomOpDef:
    """Register `op` again in this process through torch.library's public calls (another process sent it by value).

    An operator this process already defines, because it imported the defining module, is reused.
    """
    existing = _maybe_get_opdef(op.name)
    if existing is not None:
        return existing
    functions = dict(op.functions)
    implementation = functions.pop("implementation")
    kernels = {
        key.removeprefix("kernel:"): function for key, function in functions.items() if key.startswith("kernel:")
    }
    devices = (
        None if "None" in kernels else tuple(device for device, kernel in kernels.items() if kernel is implementation)
    )
    defined = torch.library.custom_op(  # pyright: ignore[reportUnknownMemberType]
        op.name, implementation, mutates_args=(), device_types=devices, schema=op.schema[len(op.name) :]
    )
    assert isinstance(defined, CustomOpDef)
    for device, kernel in kernels.items():
        if kernel is not implementation:
            defined.register_kernel(device, kernel)  # pyright: ignore[reportUnknownMemberType]
    defined.register_fake(functions["fake"])  # pyright: ignore[reportUnknownMemberType]
    if "backward" in functions:
        defined.register_autograd(functions["backward"], setup_context=functions.get("setup_context"))  # pyright: ignore[reportUnknownMemberType,reportArgumentType]
    if "vmap" in functions:
        defined.register_vmap(functions["vmap"])  # pyright: ignore[reportUnknownMemberType,reportArgumentType]
    _publish(implementation, defined)
    return defined


def _publish(function: Callable[..., object], value: object) -> None:
    """Dynamo guards a global it calls through the defining module (G['__import___main__'].name); in the receiving
    process __main__ is another script, so the rebuilt object is placed there under its name too."""
    module = sys.modules[function.__module__]
    if not hasattr(module, function.__name__):
        setattr(module, function.__name__, value)


@dataclass(frozen=True)
class TritonKernel:
    """A @triton.jit function as triton.jit needs it in another process: the Python function, the source lines it
    was compiled from (a notebook cell has no file to read them from) and its public jit options."""

    function: FunctionType
    source: tuple[str, ...]
    first_line: int
    version: int | None
    repr: Callable[..., str] | None
    launch_metadata: Callable[..., object] | None
    do_not_specialize: tuple[int | str, ...]
    do_not_specialize_on_alignment: tuple[int | str, ...]
    debug: bool | None
    noinline: bool | None


def triton_kernel(kernel: triton.JITFunction[..., object]) -> TritonKernel:
    """Read a jit function's source and options (attributes of this Triton release)."""
    try:
        return TritonKernel(
            kernel.fn,
            tuple(kernel.raw_src),
            kernel.starting_line_number,
            kernel.version,
            kernel._repr,  # pyright: ignore[reportPrivateUsage]
            kernel.launch_metadata,
            tuple(kernel.do_not_specialize),
            tuple(kernel.do_not_specialize_on_alignment),
            kernel.debug,
            kernel.noinline,
        )
    except AttributeError as error:
        raise ValueError(
            f"this Triton release does not expose what sending @triton.jit {kernel.__name__} to another process "
            "needs; move it into an importable .py module"
        ) from error


def define_triton_kernel(kernel: TritonKernel) -> triton.JITFunction[..., object]:
    """Compile-ready triton.jit of a function another process sent by value; its source lines are made readable."""
    filename = kernel.function.__code__.co_filename
    if not linecache.getlines(filename):
        lines = ["\n"] * (kernel.first_line - 1) + list(kernel.source)
        linecache.cache[filename] = (sum(map(len, lines)), None, lines, filename)
    defined = triton.jit(
        kernel.function,
        version=kernel.version,
        repr=kernel.repr,
        launch_metadata=kernel.launch_metadata,
        do_not_specialize=kernel.do_not_specialize,
        do_not_specialize_on_alignment=kernel.do_not_specialize_on_alignment,
        debug=kernel.debug,
        noinline=kernel.noinline,
    )
    _publish(kernel.function, defined)
    return defined


def custom_op_definition(target: object) -> CustomOpDef | None:
    """Resolve a traced operator through Torch's own definitions, without a pLLM registry."""
    return _maybe_get_opdef(target.name()) if isinstance(target, OpOverload) else None


def set_tuple_output(body: torch.fx.GraphModule, output: torch.fx.Node, operands: tuple[torch.fx.Node, ...]) -> None:
    """Keep make_fx's pytree contract consistent when a rewrite changes output arity."""
    codegen = body.graph._codegen  # pyright: ignore[reportPrivateUsage]
    assert isinstance(codegen, _PyTreeCodeGen)
    codegen.pytree_info = codegen.pytree_info._replace(out_spec=tree_structure(operands))
    output.args = (operands,)


def dispatcher_namespace(value: object) -> str | None:
    """Distinguish Torch dispatcher handles from ordinary imported modules and callables."""
    if isinstance(value, _Ops):
        return ""
    if isinstance(value, _OpNamespace):
        return value.name
    if isinstance(value, OpOverload):
        return value.namespace
    if isinstance(value, OpOverloadPacket):
        return value._qualified_op_name.split("::")[0]  # pyright: ignore[reportPrivateUsage]
    return None


@contextmanager
def fixed_shapes() -> Generator[None]:
    """Explain why data-dependent control flow and custom-op outputs cannot be planned or captured."""
    try:
        yield
    except GuardOnDataDependentSymNode as error:
        raise ValueError(
            "methods run inside CUDA graphs, so Python cannot branch on tensor values (if, while or break on a "
            "tensor); run a fixed number of steps and select rows with torch.where, or in a custom_forward stop "
            "rows with layers(..., active=mask)"
        ) from error
    except (RuntimeError, DynamicOutputShapeException) as error:
        if isinstance(error, DynamicOutputShapeException) or "dynamic" in str(error).lower() or "get_ctx" in str(error):
            raise ValueError(
                "methods run inside CUDA graphs, so outputs need shapes fixed by the inputs; "
                "return a fixed-size tensor and a tensor mask instead of ctx.new_dynamic_size()"
            ) from error
        raise


class CustomOpTrace(TorchDispatchMode):
    """Collect opaque calls during shape tracing; their fake bodies cannot prove host-sync freedom."""

    def __init__(self) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.calls: list[tuple[CustomOpDef, int | None, int]] = []

    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        definition = custom_op_definition(func)
        with fixed_shapes():
            result = func(*args, **(kwargs or {}))
        if definition is not None and isinstance(func, OpOverload) and func.namespace != "pllm":
            formula = flop_registry.get(func.overloadpacket)
            flops = None if formula is None else int(formula(*args, **(kwargs or {}), out_val=result))
            size = sum(
                value.numel() * value.element_size()
                for value in tree_leaves((args, kwargs, result))
                if isinstance(value, torch.Tensor)
            )
            self.calls.append((definition, flops, size))
        return result


class KernelCountMode(TorchDispatchMode):
    """Count shape-traced device operators that can do work, before compiler fusion.

    Views and uninitialized allocations launch no kernels. Opaque operators count
    once; libraries may implement one operator with several kernels. This is a
    source-operation estimate, not a CUDA launch measurement.
    """

    supports_higher_order_operators = True

    def __init__(self) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.count = 0

    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        keywords = kwargs or {}
        result = func(*args, **keywords)
        if func is triton_kernel_wrapper_mutation:
            self.count += 1
            return result
        if not isinstance(func, OpOverload):
            return result
        if func.namespace == "aten" and func.name().removeprefix("aten::").removeprefix("new_").startswith("empty"):
            return result
        if torch.Tag.inplace_view in func.tags:
            return result
        inputs = tuple(value for value in tree_leaves((args, keywords)) if isinstance(value, torch.Tensor))
        if (func.overloadpacket is torch.ops.aten._to_copy and inputs[0].device.type == "cpu") or (
            func.overloadpacket is torch.ops.aten.copy_ and inputs[1].device.type == "cpu"
        ):
            return result  # Host uploads are transfers, not device kernels.
        outputs = tuple(value for value in tree_leaves(result) if isinstance(value, torch.Tensor))
        writes = tuple(
            value
            for index, argument in enumerate(func._schema.arguments)  # pyright: ignore[reportPrivateUsage]
            if argument.alias_info is not None and argument.alias_info.is_write
            for value in tree_leaves(args[index] if index < len(args) else keywords.get(argument.name))
            if isinstance(value, torch.Tensor)
        )
        fresh = tuple(
            value for value in outputs if all(value.untyped_storage() != source.untyped_storage() for source in inputs)
        )
        # copy_(self) and copying an identical view are no-ops, including norm
        # kernels returning the input buffers they have already updated.
        if func.overloadpacket is torch.ops.aten.copy_ and len(inputs) >= 2:
            left, right = inputs[:2]
            if (
                left.untyped_storage() == right.untyped_storage()
                and left.storage_offset() == right.storage_offset()
                and left.shape == right.shape
                and left.stride() == right.stride()
            ):
                return result
        self.count += any(value.device.type != "cpu" and value.numel() for value in (*fresh, *writes))
        return result


class HostGather(TorchFunctionMode):
    """Materialize declared host tables' row reads before compiled tensor arithmetic."""

    def __init__(self, tables: tuple[torch.Tensor, ...]) -> None:
        self.tables = tables

    def __torch_function__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        keywords = kwargs or {}
        if func in (torch.nn.functional.embedding, torch.embedding, torch.ops.aten.embedding.default):
            weight, index = (1, 0) if func is torch.nn.functional.embedding else (0, 1)
            source = args[weight] if len(args) > weight else keywords["weight"]
            key = "input" if func is torch.nn.functional.embedding else "indices"
            indices = args[index] if len(args) > index else keywords[key]
            if any(source is table for table in self.tables):
                assert isinstance(source, torch.Tensor) and isinstance(indices, torch.Tensor)
                return host_rows(source, indices)
        source = args[0] if args else keywords.get("input", keywords.get("self"))
        if any(source is table for table in self.tables):
            assert isinstance(source, torch.Tensor)
            if func in (torch.Tensor.__getitem__, torch.ops.aten.index.Tensor):
                indices = tree_leaves(args[1] if len(args) > 1 else keywords["indices"])
                if len(indices) == 1 and isinstance(indices[0], torch.Tensor):
                    return host_rows(source, indices[0])
            if func in (torch.index_select, torch.Tensor.index_select, torch.ops.aten.index_select.default):
                indices = args[2] if len(args) > 2 else keywords["index"]
                assert isinstance(indices, torch.Tensor)
                return host_rows(source, indices)
            result = func(*args, **keywords)
            # Planning already restricts host-table operations to views and row reads.
            if isinstance(result, torch.Tensor):
                self.tables = (*self.tables, result)
            return result
        return func(*args, **keywords)


class GatherTrace(TorchDispatchMode):
    """Validate mapped tables' row reads and count their logical transfer bytes during planning."""

    def __init__(self, tables: tuple[tuple[str, torch.Tensor, bool], ...]) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.tables = {StorageWeakRef(tensor.untyped_storage()): (name, host) for name, tensor, host in tables}
        self.bytes: dict[str, int] = {}

    def check_outputs(self, values: tuple[torch.Tensor, ...]) -> None:
        """A helper must materialize gathered rows before exposing its output to a consumer."""
        for value in values:
            table = self.tables.get(StorageWeakRef(value.untyped_storage()))
            if table is not None and table[1]:
                raise ValueError(f'{table[0]}: gather host rows before returning a result, or use placement="device"')

    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        reads = [
            (value, *self.tables[StorageWeakRef(value.untyped_storage())])
            for value in tree_leaves((args, kwargs))
            if isinstance(value, torch.Tensor) and StorageWeakRef(value.untyped_storage()) in self.tables
        ]
        result = func(*args, **(kwargs or {}))
        if not reads:
            return result
        name = str(func)
        views = (
            "aten.view.default",
            "aten.reshape.default",
            "aten.slice.Tensor",
            "aten.select.int",
            "aten.detach.default",
            "aten.alias.default",
            "aten.unsqueeze.default",
        )
        if name in views:
            return result
        gathers = ("aten.index.Tensor", "aten.index_select.default", "aten.embedding.default")
        for tensor, resource, host in reads:
            row_gather = name in gathers and tensor.ndim == 2
            if name == "aten.index.Tensor":
                indices = tree_leaves(args[1])
                row_gather = row_gather and len(indices) == 1 and isinstance(indices[0], torch.Tensor)
            elif name == "aten.index_select.default":
                row_gather = row_gather and args[1] == 0
            if host and not row_gather:
                raise ValueError(
                    f'{resource}: placement="host" supports row gathers only (got {name}); '
                    'gather rows before tensor math, or use placement="device"'
                )
            if row_gather:
                assert isinstance(result, torch.Tensor)
                self.bytes[resource] = self.bytes.get(resource, 0) + result.numel() * result.element_size()
        return result


def register_gradient_hook(tensor: torch.Tensor, hook: Callable[[torch.Tensor], torch.Tensor]) -> None:
    tensor.register_hook(hook)  # pyright: ignore[reportUnknownMemberType]


def tensor_decompositions(operators: tuple[OpOverload, ...]) -> dict[OpOverload, Callable[..., torch.Tensor]]:
    """Torch decompositions for fake tracing without AOT's CUDA RNG initialization."""
    return {  # pyright: ignore[reportReturnType,reportUnknownVariableType]
        **_decomp.core_aten_decompositions(),  # pyright: ignore[reportUnknownMemberType]
        **_decomp.get_decompositions(operators),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
    }


def check_functional_aten(target: object, *, per_token: bool = False) -> None:
    definition = custom_op_definition(target)
    if definition is not None:
        op = custom_op(definition)
        assert op is not None
        if per_token and not op.vmap:
            raise ValueError(
                f"{op.name} runs in a per-token cell under torch.vmap; register a batching rule "
                '(register_vmap) or call it with over="span"'
            )
        return
    if (
        not isinstance(target, OpOverload)
        or target.namespace != "aten"
        or target._schema.is_mutable  # pyright: ignore[reportPrivateUsage]
        or torch.Tag.nondeterministic_seeded in target.tags
    ):
        raise ValueError(f"export requires deterministic functional ATen operators, got {target}")


def tensor_node_metadata(node: torch.fx.Node) -> FakeTensor | None:
    value: object = node.meta.get("val")
    return value if isinstance(value, FakeTensor) else None


def load_tensor_fields(path: Path, fields: tuple[str, ...]) -> tuple[torch.Tensor, ...]:
    """Decode a weights-only checkpoint into the caller's explicit tensor field order."""
    payload: object = torch.load(path, map_location="cpu", weights_only=True)
    tensors = (
        tuple(t for f in fields if isinstance(t := payload.get(f), torch.Tensor))  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if isinstance(payload, dict)
        else ()
    )
    if len(tensors) != len(fields):
        raise ValueError(f"checkpoint {path.name} must map {fields} to tensors")
    return tensors


def cuda_device_uuid(device: torch.device) -> str:
    return str(UUID(str(torch.cuda.get_device_properties(device).uuid)))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]


CudaStorageHandle = tuple[int, bytes, int, int, bytes, int, bytes, bool]


def share_cuda_storage(tensor: torch.Tensor) -> CudaStorageHandle:
    return tensor.untyped_storage()._share_cuda_()  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType]


def open_cuda_storage(handle: CudaStorageHandle) -> torch.UntypedStorage:
    return torch.UntypedStorage._new_shared_cuda(*handle)  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType]


class _PoolSegment(TypedDict):
    device: int
    total_size: int


def cuda_graph_pool_bytes(pool: tuple[int, int], device: int) -> int:
    """Decode PyTorch allocator facts at the foreign-data boundary, only in cold planning."""
    assert torch.cuda.get_allocator_backend() == "native" and pool != (0, 0)
    segments: list[_PoolSegment] = torch.cuda.memory_snapshot(pool, False)  # pyright: ignore[reportUnknownMemberType,reportAssignmentType]
    return sum(s["total_size"] for s in segments if s["device"] == device)


@dataclass(frozen=True)
class MemoryUsage:
    """Task peak, retained allocations and conservative capture reservation, in bytes."""

    workspace: int
    output: int
    capture: int = 0


class MemoryTrace(TorchDispatchMode):
    """Follow storage lifetimes, including aliases and autograd's saved tensors."""

    active: ContextVar["MemoryTrace | None"] = ContextVar("memory_trace", default=None)

    def __init__(self) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.sizes: dict[StorageWeakRef, int] = {}
        self.live = 0
        self.peak = 0
        self.small_allocations = 0
        self.large_allocations = 0
        self.oversize_allocations = 0

    def _capture_allocation(self, size: int) -> None:
        # Bound a private native allocator pool without assuming any reuse. Small requests use
        # 2 MiB segments, medium requests 20 MiB; each fills at least half a segment before
        # another is needed. Oversize requests get individually rounded 2 MiB segments.
        if size <= 1 << 20:
            self.small_allocations += size
        elif size < 10 << 20:
            self.large_allocations += size
        else:
            self.oversize_allocations += (size + (2 << 20) - 1) // (2 << 20) * (2 << 20)

    @property
    def capture_bytes(self) -> int:
        """Conservative no-reuse reservation, including each used pool's unfinished segment."""
        return (
            (2 * self.small_allocations + (2 << 20) if self.small_allocations else 0)
            + (2 * self.large_allocations + (20 << 20) if self.large_allocations else 0)
            + self.oversize_allocations
        )

    def _forget(self, ref: StorageWeakRef) -> None:
        self.live -= self.sizes.pop(ref)

    def _remember(self, values: object, owned: bool) -> None:
        for value in tree_leaves(values):
            if isinstance(value, torch.Tensor):
                storage = value.untyped_storage()
                ref = StorageWeakRef(storage)
                if ref in self.sizes:
                    continue
                size = (storage.nbytes() + 511) // 512 * 512
                if owned:
                    self._capture_allocation(size)
                # Native large-pool reuse can keep an unsplit tail of up to 1 MiB.
                size += (1 << 20) if size > (1 << 20) else 0
                self.sizes[ref] = size if owned else 0
                self.live += self.sizes[ref]
                # Torch keeps a storage's Python object as long as its bytes, so this runs exactly at the free;
                # keeping the total incremental makes tracing linear in the number of operations.
                weakref.finalize(storage, self._forget, ref)

    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        self._remember((args, kwargs), False)
        result = func(*args, **(kwargs or {}))
        self._remember(result, True)
        self.peak = max(self.peak, self.live)
        return result

    @classmethod
    def reserve(cls, size: int) -> None:
        """Include an executable's opaque workspace at the call's live frontier."""
        trace = cls.active.get()
        if trace is not None:
            trace.peak = max(trace.peak, trace.live + size)
            trace._capture_allocation(size)


def blas_workspace_bytes() -> int:
    """Read the current CUDA device's configured BLAS scratch at GPU planning boundaries."""
    return torch.backends.cuda.cublas_workspace_size() + torch.backends.cuda.cublaslt_workspace_size()


def measure(function: Callable[[], object]) -> MemoryUsage:
    """Trace the actual callable; keep its return alive while measuring retained storage."""
    with torch.inference_mode(False), MemoryTrace() as trace:
        token = MemoryTrace.active.set(trace)
        try:
            _result = function()
            return MemoryUsage(trace.peak, trace.live, trace.capture_bytes)
        finally:
            MemoryTrace.active.reset(token)
