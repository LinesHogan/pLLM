"""Typed Torch API boundary for execution: tracing, module initialization, storage and memory accounting."""

from __future__ import annotations

import linecache
import math
import re
import sys
import weakref
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, lru_cache, partial
from inspect import getclosurevars, unwrap
from itertools import combinations, product
from pathlib import Path
from types import FunctionType, ModuleType
from typing import TYPE_CHECKING, ParamSpec, Protocol, TypedDict, TypeVar, cast
from uuid import UUID

import torch
import triton
from torch import _decomp
from torch._C._functorch import (
    get_unwrapped,
    is_batchedtensor,
    is_functorch_wrapped_tensor,
    maybe_get_bdim,
    maybe_get_level,
)
from torch._dynamo import nonstrict_trace
from torch._dynamo.comptime import ComptimeContext, comptime
from torch._dynamo.convert_frame import _bytecode_hooks  # pyright: ignore[reportPrivateUsage]
from torch._dynamo.exc import UserError, UserErrorType
from torch._dynamo.guards import GuardBuilder, _get_closure_vars, install_guard  # pyright: ignore[reportPrivateUsage]
from torch._dynamo.utils import CleanupManager
from torch._dynamo.variables.builder import GraphArg
from torch._functorch import compile_utils
from torch._guards import Guard, GuardBuilderBase, TracingContext
from torch._higher_order_ops.triton_kernel_wrap import triton_kernel_wrapper_functional, triton_kernel_wrapper_mutation
from torch._library.custom_ops import CustomOpDef as CustomOpDef, _maybe_get_opdef  # pyright: ignore[reportPrivateUsage]
from torch._ops import OpOverload, OpOverloadPacket, _OpNamespace, _Ops  # pyright: ignore[reportPrivateUsage]
from torch._subclasses.fake_tensor import (
    DynamicOutputShapeException,
    FakeTensor,
    FakeTensorMode as FakeTensorMode,
    is_fake,
)
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode
from torch.fx.graph import _PyTreeCodeGen  # pyright: ignore[reportPrivateUsage]
from torch.multiprocessing.reductions import StorageWeakRef
from torch.overrides import TorchFunctionMode
from torch.utils import _python_dispatch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map, tree_structure
from torch.utils.flop_counter import flop_registry

from pllm.kernels.page_copy import host_rows

if TYPE_CHECKING:
    from torch._C import _CUDAGraph  # pyright: ignore[reportPrivateUsage]

    from pllm.execution.sparse_field import SparseFieldVersion, VersionCell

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


def _unwrapped(value: torch.Tensor) -> torch.Tensor:
    while is_functorch_wrapped_tensor(value):
        value = get_unwrapped(value)
    return value


def needs_serial_scan(value: torch.Tensor) -> bool:
    """Fused scan kernels have no autograd or functorch transform rules."""
    return (
        is_functorch_wrapped_tensor(value)
        or (torch.is_grad_enabled() and value.requires_grad)
        or torch.autograd.forward_ad.unpack_dual(value).tangent is not None  # pyright: ignore[reportUnknownMemberType]
    )


def scan_storage(value: torch.Tensor) -> torch.UntypedStorage:
    """A mapped lane shares storage with its underlying tensor."""
    return _unwrapped(value).untyped_storage()


def memory_overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Check storage byte ranges, including distinct storages backed by the same external memory."""
    if torch.compiler.is_compiling() or a.device != b.device or a.is_meta:
        return False
    a, b = _unwrapped(a), _unwrapped(b)
    if is_fake(a) or is_fake(b) or not a.numel() or not b.numel():
        return False
    left, right = a.untyped_storage(), b.untyped_storage()
    start, other = left.data_ptr(), right.data_ptr()
    return start < other + right.nbytes() and other < start + left.nbytes()


def publish_carry(target: torch.Tensor, updated: torch.Tensor) -> None:
    """Write matching coordinates once when the destination broadcasts a storage element."""
    if target.numel() and any(
        size > 1 and stride == 0 for size, stride in zip(target.shape, target.stride(), strict=True)
    ):
        unique = tuple(slice(0, 1) if stride == 0 else slice(None) for stride in target.stride())
        updated = updated.expand_as(target)
        if updated.stride() != target.stride():
            coords = torch.view_as_real(updated.resolve_conj()) if updated.is_complex() else updated
            first = coords[unique]
            agrees = (coords == first) | (coords.isnan() & first.isnan())
            if not torch.compiler.is_compiling():
                agrees = _unwrapped(agrees)
            torch.ops.aten._assert_async.msg(agrees.all(), "carry update must agree across expanded destination axes")
        target, updated = target[unique], updated[unique]
    if memory_overlaps(target, updated) or (torch.compiler.is_compiling() and target.stride() != updated.stride()):
        updated = updated.clone()
    target.copy_(updated)


def _carry_storage(value: torch.Tensor) -> tuple[torch.UntypedStorage, dict[int, int]]:
    # vmap hides each lane dimension from shape and stride. Its stride still
    # determines which elements a lane addresses when arguments use different in_dims.
    lane_strides: dict[int, int] = {}
    while is_functorch_wrapped_tensor(value):
        dim, level = maybe_get_bdim(value), maybe_get_level(value)
        value = get_unwrapped(value)
        if dim >= 0 and value.size(dim) > 1 and value.stride(dim):
            lane_strides[level] = value.stride(dim)
    return value.untyped_storage(), lane_strides


def _carry_addresses_match(source: torch.Tensor, target: torch.Tensor) -> bool:
    return (
        (not source.numel() or source.storage_offset() == target.storage_offset())
        and source.is_conj() == target.is_conj()
        and source.is_neg() == target.is_neg()
        and _carry_storage(source) == _carry_storage(target)
    )


_traced_carry_addresses_match = nonstrict_trace(_carry_addresses_match)


def _input_storage_layout(*inputs: torch.Tensor) -> tuple[tuple[int, int, bool, bool], ...]:
    # Derived views can depend on absolute offsets (as_strided) and view bits.
    groups: dict[torch.UntypedStorage, int] = {}
    return tuple(
        (groups.setdefault(scan_storage(t), len(groups)), int(t.storage_offset()), t.is_conj(), t.is_neg())
        for t in inputs
    )


def has_positive_stride_overlap(carry: torch.Tensor) -> bool:
    """Check whether positive-stride dimensions have intersecting spans."""
    if carry.is_contiguous() or carry.ndim <= 1 or carry.numel() <= 1:
        return False
    dims = tuple((s, n) for s, n in zip(carry.stride(), carry.shape, strict=True) if s > 0 and n > 1)
    return _positive_stride_spans_intersect(dims)


def _positive_stride_spans_intersect(dims: tuple[tuple[int, int], ...]) -> bool:
    for i, (stride, _) in enumerate(dims):
        # Several smaller strides can reach this dimension even when no single one does.
        extent = sum((n - 1) * s for j, (s, n) in enumerate(dims) if i != j and s <= stride)
        if extent >= stride:
            return True
    return False


def relative_storage_offsets(shape: tuple[int, ...], strides: tuple[int, ...]) -> set[int]:
    """Enumerate the storage offsets addressed by a strided view, relative to its first element."""
    # Symbolic strides must be concrete before their offsets can be hashed.
    strides = tuple(map(int, strides))
    return {sum(i * s for i, s in zip(index, strides, strict=True)) for index in product(*map(range, shape))}


@lru_cache(maxsize=256)
def _layout_has_overlap(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    if 0 in shape:
        return False
    if any(s == 0 and n > 1 for s, n in zip(strides, shape, strict=True)):
        return True
    dims = tuple((s, n) for s, n in zip(strides, shape, strict=True) if s > 0 and n > 1)
    if len(dims) <= 1 or not _positive_stride_spans_intersect(dims):
        return False
    for (s0, n0), (s1, n1) in combinations(dims, 2):
        # The smallest equal displacement uses s1/g steps on axis 0 and s0/g on axis 1.
        g = math.gcd(s0, s1)
        if s1 // g < n0 and s0 // g < n1:
            return True
    if len(dims) == 2:
        return False
    # More logical indices than slots guarantees a collision, as in a typical unfold.
    span = 1 + sum((n - 1) * s for s, n in dims)
    numel = math.prod(shape)
    return bool(numel > span or len(relative_storage_offsets(shape, strides)) < numel)


@nonstrict_trace
def tensor_has_overlap(tensor: torch.Tensor) -> bool:
    """Check whether distinct logical indices address the same storage element."""
    shape, strides = tuple(tensor.shape), tuple(tensor.stride())
    if is_fake(_unwrapped(tensor)):
        # Dynamic dimensions are unhashable. Evaluate their predicates while tracing.
        return _layout_has_overlap.__wrapped__(shape, strides)
    return _layout_has_overlap(shape, strides)


def _tracks_autograd(value: torch.Tensor, forward_only: bool = False) -> bool:
    while True:
        if not forward_only and torch.is_grad_enabled() and value.requires_grad:
            return True
        # A batching layer has no unpack_dual rule. Its underlying tensor owns the tangent.
        if not is_batchedtensor(value) and torch.autograd.forward_ad.unpack_dual(value).tangent is not None:  # pyright: ignore[reportUnknownMemberType]
            return True
        if not is_functorch_wrapped_tensor(value):
            return False
        value = get_unwrapped(value)


@nonstrict_trace
def carry_versions(value: torch.Tensor) -> tuple[int, int]:
    """Snapshot the version counters of a private carry and its forward tangent."""
    tangent_version = -1
    while True:
        if not is_batchedtensor(value):
            tangent = torch.autograd.forward_ad.unpack_dual(value).tangent  # pyright: ignore[reportUnknownMemberType]
            if tangent is not None:
                tangent_version = _unwrapped(tangent)._version
        if not is_functorch_wrapped_tensor(value):
            return value._version, tangent_version
        value = get_unwrapped(value)


_OVERLAPPING_MUTATION = (
    "ChunkUpdate cannot mutate an internally overlapping carry in place while autograd is active. "
    "Clone the carry before scanning or return an out-of-place update."
)


class _CarryMutationError(UserError, ValueError):
    """A user error that Dynamo can propagate from a fullgraph trace."""


def _reject_compiled_mutation(context: ComptimeContext) -> None:
    raise _CarryMutationError(UserErrorType.INVALID_INPUT, _OVERLAPPING_MUTATION)


def reject_carry_mutation() -> None:
    """Report an invalid authored step before a private update can be published."""
    if torch.compiler.is_compiling():
        comptime(_reject_compiled_mutation)
    raise ValueError(_OVERLAPPING_MUTATION)


def _install_carry_guard(builder: GuardBuilderBase, guard: Guard, *, code: str) -> None:
    assert isinstance(builder, GuardBuilder)
    builder.add_python_lambda_leaf_guard_to_root(
        [code],
        [code],
        {
            **_get_closure_vars(),
            "addresses": _carry_addresses_match,
            "layout": _input_storage_layout,
            "tracks_autograd": _tracks_autograd,
        },
    )


def _tensor_inputs(context: ComptimeContext, roots: set[torch.fx.Node]) -> list[GraphArg]:
    if any(node.op != "placeholder" for node in roots):
        for node in reversed(context.graph().nodes):
            if node in roots and node.op != "placeholder":
                roots.remove(node)
                roots.update(node.all_input_nodes)
    return [node.meta["grapharg"] for node in roots if isinstance(node.meta["example_value"], torch.Tensor)]


@nonstrict_trace
def _traced_tracks_autograd(carry: torch.Tensor) -> bool:
    return _tracks_autograd(carry) or vars(carry).get("pllm_input_tracks_ad") is True


def _autograd_inputs(context: ComptimeContext, carry: torch.fx.Node) -> dict[torch.fx.Node, bool]:
    """Map contributing placeholders to whether only a forward tangent can reach the carry."""
    # Dynamo emits grad-mode changes as nodes. Views can retain their base's
    # requires_grad under no_grad, and forward AD is independent of grad mode.
    no_grad: set[torch.fx.Node] = set()
    inference: set[torch.fx.Node] = set()
    grad_enabled = bool(TracingContext.get().global_context.global_state["grad_enabled"][1])  # pyright: ignore[reportUnknownMemberType]
    inference_mode = torch.is_inference_mode_enabled()
    modes: list[tuple[bool, bool]] = []
    for node in context.graph().nodes:
        if node.target is torch._C._set_grad_enabled:  # pyright: ignore[reportPrivateUsage]
            grad_enabled = bool(node.args[0])
        elif node.target is torch.autograd.grad_mode._enter_inference_mode:  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
            modes.append((grad_enabled, inference_mode))
            inference_mode = bool(node.args[0])
            grad_enabled = not inference_mode
        elif node.target is torch.autograd.grad_mode._exit_inference_mode:  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
            grad_enabled, inference_mode = modes.pop()
        elif inference_mode:
            inference.add(node)
        elif not grad_enabled:
            no_grad.add(node)
        if node is carry:
            break

    roots = {carry: False}
    for node in reversed(context.graph().nodes):
        if node not in roots:
            continue
        value = node.meta.get("example_value")
        if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex()):
            if node.op == "placeholder":
                continue
            name = node.target if isinstance(node.target, str) else getattr(node.target, "__name__", "")
            base_name = name.split(".")[0]
            fresh_inference = node in inference and _unwrapped(value)._base is None
            breaks_grad = (
                base_name in ("detach", "detach_", "stop_gradient")
                or base_name.startswith("new_")
                or base_name.endswith("_like")
            )
            if not breaks_grad and not fresh_inference:
                forward_only = roots[node] or (node in no_grad and _unwrapped(value)._base is None)
                # The second argument supplies only shape or type metadata.
                parents = node.all_input_nodes
                if base_name in ("view_as", "expand_as", "reshape_as", "type_as"):
                    data = node.kwargs.get("self", node.args[0] if node.args else None)
                    if isinstance(data, torch.fx.Node):
                        parents = [data]
                for parent in parents:
                    roots[parent] = roots.get(parent, True) and forward_only
        elif isinstance(value, (tuple, list)):
            for parent in node.all_input_nodes:
                roots[parent] = roots.get(parent, True) and roots[node]
        del roots[node]
    return roots


def _guard_input_autograd(context: ComptimeContext) -> None:
    # Dynamo fake inputs omit externally attached tangents and the physical
    # requires_grad flag of a BatchedTensor passed to an already compiled body.
    node = cast(torch.fx.Proxy, context.get_local("carry").as_proxy()).node
    current_level = cast(int, vars(torch.autograd.forward_ad)["_current_level"])
    tracks = False
    for parent, forward_only in _autograd_inputs(context, node).items():
        arg: GraphArg = parent.meta["grapharg"]
        value = cast(torch.Tensor, arg.example)
        if not is_functorch_wrapped_tensor(value) and current_level < 0:
            continue
        source = arg.source
        assert source is not None
        active = _tracks_autograd(value, forward_only)
        code = f"tracks_autograd({source.name}, {forward_only!r}) == {active!r}"
        install_guard(source.make_guard(partial(_install_carry_guard, code=code)))
        tracks |= active and not _tracks_autograd(cast(torch.Tensor, arg.fake_tensor), forward_only)  # pyright: ignore[reportUnknownMemberType]
    vars(node.meta["example_value"])["pllm_input_tracks_ad"] = tracks


def tracks_autograd(carry: torch.Tensor) -> bool:
    """Check for reverse gradients or forward tangents at any mapped lane depth."""
    if torch.compiler.is_compiling():
        comptime(_guard_input_autograd)
        return _traced_tracks_autograd(carry)
    return _tracks_autograd(carry)


def _guard_carry_inputs(context: ComptimeContext) -> None:
    # Dynamo's tensor guards cover shape and strides. Storage sharing can change
    # on a cache hit, so guard the fact used to omit or emit the mutation as well.
    roots: set[torch.fx.Node] = set()
    for name in ("source", "target"):
        node = cast(torch.fx.Proxy, context.get_local(name).as_proxy()).node
        # These views preserve the first address, even when the caller rotates pool slots.
        while node.op == "call_method" and node.target in ("view", "view_as", "detach"):
            parent = node.all_input_nodes[0]
            if node.meta["example_value"].dtype != parent.meta["example_value"].dtype:
                break  # dtype views can change offsets measured in elements.
            node = parent
        roots.add(node)
    direct = all(node.op == "placeholder" for node in roots)
    if direct and len(roots) == 1:
        return
    inputs = _tensor_inputs(context, roots)
    if not inputs:
        return
    sources = [arg.source for arg in inputs if arg.source is not None]
    assert len(sources) == len(inputs)
    names = ", ".join(source.name for source in sources)
    values = [cast(torch.Tensor, arg.example) for arg in inputs]
    code = (
        f"addresses({names}) == {_carry_addresses_match(*values)!r}"
        if direct and len(values) == 2
        else f"layout({names}) == {_input_storage_layout(*values)!r}"
    )
    install_guard(sources[0].make_guard(partial(_install_carry_guard, code=code)))


def same_carry_view(source: torch.Tensor, target: torch.Tensor) -> bool:
    """Compare the elements a carry read and write address, including mapped lanes."""
    if source is target:
        return True
    if source.shape != target.shape or source.dtype != target.dtype or source.device != target.device:
        return False
    if source.numel() and any(
        size > 1 and left != right
        for size, left, right in zip(source.shape, source.stride(), target.stride(), strict=True)
    ):
        return False
    if torch.compiler.is_compiling():
        comptime(_guard_carry_inputs)
        return _traced_carry_addresses_match(source, target)
    return _carry_addresses_match(source, target)


def counted_carry_write(
    source: torch.Tensor, target: torch.Tensor, trained: torch.Tensor, complete: bool | None
) -> bool:
    """A fresh destination always inherits. Skip empty updates to a saved view's version counter."""
    if complete is True or not same_carry_view(source, target):
        return True
    if complete is False:
        return False
    if not torch.compiler.is_compiling():
        trained = _unwrapped(trained)
        if isinstance(trained, FakeTensor):
            raise RuntimeError("Tracing an implicit carry write needs a known chunk completion or a private page")
        if trained.is_meta:
            return True
        if trained.is_cuda:
            with torch.cuda.device(trained.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Capturing an implicit carry write needs a known chunk completion or a private page"
                    )
    # Outside vmap this is already a scalar. A mapped copy writes the version
    # counter shared by every lane, so skip it when every lane is inactive.
    return bool(trained.any())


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


def _is_full_slice(args: tuple[object, ...], shape: tuple[int, ...]) -> bool:
    axis = cast(int, args[1]) if len(args) > 1 else 0
    start = args[2] if len(args) > 2 else 0
    end = cast(int, args[3]) if len(args) > 3 else shape[axis]
    stride = args[4] if len(args) > 4 else 1
    return start == 0 and end >= shape[axis] and stride == 1


def _single_axis_ids(indices: object, dim: int) -> torch.Tensor | None:
    if not isinstance(indices, (tuple, list)):
        return None
    items = cast(tuple[object, ...] | list[object], indices)
    if len(items) != dim + 1 or any(index is not None for index in items[:-1]):
        return None
    ids = items[-1]
    if isinstance(ids, torch.Tensor) and ids.ndim == 1 and ids.dtype in (torch.int32, torch.int64):
        return ids
    return None


def _aliases_sparse(tensor: torch.Tensor, target: _SparseFieldTensor) -> bool:
    if isinstance(tensor, _SparseFieldTensor):
        return tensor.cell is target.cell
    dense = target.cell.dense
    return (
        dense is not None
        and tensor.device == dense.device
        and tensor.layout == torch.strided
        and tensor.untyped_storage().data_ptr() == dense.untyped_storage().data_ptr()
    )


class _SparseFieldTensor(torch.Tensor):
    """Internal tensor adapter; unsupported operators receive a safe dense value."""

    cell: VersionCell

    @staticmethod
    def __new__(
        cls: type[_SparseFieldTensor], version: SparseFieldVersion, cell: VersionCell | None = None
    ) -> _SparseFieldTensor:
        pool = version.pool
        return torch.Tensor._make_wrapper_subclass(
            cls, pool.shape, dtype=pool.entries.dtype, device=pool.entries.device, requires_grad=False
        )

    def __init__(self, version: SparseFieldVersion, cell: VersionCell | None = None) -> None:
        from pllm.execution.sparse_field import VersionCell

        self.cell = VersionCell(version) if cell is None else cell

    @property
    def version(self) -> SparseFieldVersion:
        return self.cell.sync()

    @classmethod
    def _from_cell(cls, cell: VersionCell) -> _SparseFieldTensor:
        return cls(cell.version, cell)

    @classmethod
    def _try_alias_or_clone(
        cls, func: object, value: _SparseFieldTensor, args: tuple[object, ...]
    ) -> _SparseFieldTensor | None:
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return cls._from_cell(value.cell)
        if func == torch.ops.aten.clone.default:
            return cls(value.cell.pool.fork(value.cell.sync()))
        if func == torch.ops.aten.slice.Tensor and _is_full_slice(args, tuple(value.shape)):
            return cls._from_cell(value.cell)
        return None

    @classmethod
    def _try_sparse_read(cls, func: object, value: _SparseFieldTensor, args: tuple[object, ...]) -> torch.Tensor | None:
        # An escaped view may mutate dense storage at any time. Read it directly without
        # allocating a fresh version of the full table just to gather a few entries.
        if value.cell.dense_escaped:
            return None
        pool = value.cell.pool
        if func == torch.ops.aten.index_select.default:
            dim = cast(int, args[1])
            if -value.ndim <= dim < value.ndim and dim % value.ndim == pool.dim:
                ids = cast(torch.Tensor, args[2])
                entries = pool.read_entries(value.cell.sync(), ids.reshape(1) if ids.ndim == 0 else ids)
                return entries.movedim(0, pool.dim).contiguous()
        if func == torch.ops.aten.index.Tensor:
            ids = _single_axis_ids(args[1], pool.dim)
            if ids is not None:
                entries = pool.read_entries(value.cell.sync(), pool.normalize_ids(ids, negative=True))
                return entries.movedim(0, pool.dim).contiguous()
        return None

    @classmethod
    def _try_sparse_write(
        cls, func: object, value: _SparseFieldTensor, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> _SparseFieldTensor | None:
        pool = value.cell.pool
        if func in (torch.ops.aten.index_copy.default, torch.ops.aten.index_copy_.default):
            dim = cast(int, args[1])
            if not -value.ndim <= dim < value.ndim or dim % value.ndim != pool.dim:
                return None
            ids, source = cast(torch.Tensor, args[2]), cast(torch.Tensor, args[3])
            if ids.dtype != torch.long:
                return None
            if func == torch.ops.aten.index_copy_.default and (
                _aliases_sparse(ids, value) or _aliases_sparse(source, value)
            ):
                return None
            if ids.ndim == 0:
                ids = ids.reshape(1)
            if value.ndim == 1 and source.ndim == 0 and ids.numel() == 1:
                source = source.reshape(1)
            if ids.ndim != 1 or source.ndim != value.ndim:
                return None
            entries = source.movedim(pool.dim, 0)
            if entries.shape != (len(ids), *pool.entry_shape):
                return None
            updated = pool.write_entries(value.cell.sync(), ids, entries)
            if func == torch.ops.aten.index_copy_.default:
                value.cell.set_version(updated)
                return value
            return cls(updated)
        if func in (torch.ops.aten.index_put.default, torch.ops.aten.index_put_.default):
            indices, source = args[1], cast(torch.Tensor, args[2])
            accumulate = args[3] if len(args) > 3 else kwargs.get("accumulate", False)
            ids = None if accumulate else _single_axis_ids(indices, pool.dim)
            if ids is None:
                return None
            if func == torch.ops.aten.index_put_.default and (
                _aliases_sparse(ids, value) or _aliases_sparse(source, value)
            ):
                return None
            ids = pool.normalize_ids(ids, negative=True)
            shape = list(pool.shape)
            shape[pool.dim] = len(ids)
            entries = source.expand(shape).movedim(pool.dim, 0)
            updated = pool.write_entries(value.cell.sync(), ids, entries)
            if func == torch.ops.aten.index_put_.default:
                value.cell.set_version(updated)
                return value
            return cls(updated)
        return None

    @classmethod
    def _try_copy(cls, func: object, value: _SparseFieldTensor, args: tuple[object, ...]) -> _SparseFieldTensor | None:
        if func != torch.ops.aten.copy_.default:
            return None
        pool = value.cell.pool
        source = args[1]
        if isinstance(source, cls) and source.cell.pool is pool:
            value.cell.set_version(pool.fork(source.cell.sync()))
        else:
            dense = cast(torch.Tensor, _dense_sparse(source)).expand(pool.shape).to(pool.entries.dtype)
            value.cell.set_version(pool.write_dense(value.cell.sync(), dense))
        return value

    @classmethod
    def __torch_dispatch__(
        cls,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        kwargs = kwargs or {}
        value = args[0] if args else None
        if isinstance(value, cls):
            for handler in (
                lambda: cls._try_alias_or_clone(func, value, args),
                lambda: cls._try_sparse_read(func, value, args),
                lambda: cls._try_sparse_write(func, value, args, kwargs),
                lambda: cls._try_copy(func, value, args),
            ):
                handled = handler()
                if handled is not None:
                    return handled
        return _dispatch_dense_sparse(func, args, kwargs)


def _dispatch_dense_sparse(func: Callable[..., object], args: tuple[object, ...], kwargs: dict[str, object]) -> object:
    schema: torch.FunctionSchema | None = getattr(func, "_schema", None)
    if schema is None:
        return func(*tree_map(_dense_sparse, args), **tree_map(_dense_sparse, kwargs))
    written: set[VersionCell] = set()
    write_aliases: dict[str, object] = {}
    for index, argument in enumerate(schema.arguments):
        alias = argument.alias_info
        if alias is None:
            continue
        value = args[index] if index < len(args) else kwargs.get(argument.name)
        for leaf in tree_leaves(value):
            if isinstance(leaf, _SparseFieldTensor):
                leaf.cell.materialize(writable=alias.is_write, escaped=not alias.is_write)
                if alias.is_write:
                    written.add(leaf.cell)
        if alias.is_write:
            for name in alias.after_set:
                write_aliases[name] = value

    result = func(*tree_map(_dense_sparse, args), **tree_map(_dense_sparse, kwargs))
    for cell in written:
        cell.sync()

    if not write_aliases or not schema.returns:
        return result
    outputs = (result,) if len(schema.returns) == 1 else cast(tuple[object, ...], result)
    restored: list[object] = []
    for ret, output in zip(schema.returns, outputs, strict=True):
        alias = ret.alias_info
        if alias is not None and alias.is_write:
            output = next((write_aliases[name] for name in alias.after_set if name in write_aliases), output)
        restored.append(output)
    return restored[0] if len(restored) == 1 else tuple(restored)


def _dense_sparse(value: object) -> object:
    return value.cell.materialize() if isinstance(value, _SparseFieldTensor) else value


def sparse_tensor(version: SparseFieldVersion) -> torch.Tensor:
    """Borrow a version through the tensor protocol used by authored methods."""
    return _SparseFieldTensor(version.fork())


def sparse_version(value: torch.Tensor) -> SparseFieldVersion | None:
    """Inspect executor storage without adding an author-facing container API."""
    return value.cell.sync().fork() if isinstance(value, _SparseFieldTensor) else None


def sparse_allocations(value: torch.Tensor) -> tuple[tuple[int, int], tuple[int, int] | None]:
    """Inspect a page's map and cached dense storage without reconciling or allocating."""
    assert isinstance(value, _SparseFieldTensor)
    dense = value.cell.dense
    cached = None if dense is None else (dense.untyped_storage().data_ptr(), dense.untyped_storage().nbytes())
    return value.cell.version.map_allocation, cached
