"""Conservative contract discovery for authored callables and simple forwarding methods."""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable, Mapping
from functools import partial
from types import FunctionType
from typing import Any

from pllm.contracts.write_contract import FieldKey, OpContract, WriteContract, WriteKind, get_op_contract


def _forwarded_call(function: FunctionType) -> tuple[ast.FunctionDef, ast.Call] | None:
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError):
        return None
    match tree.body:
        case [ast.FunctionDef() as definition]:
            match definition.body:
                case [ast.Return(value=ast.Call() as call)] | [
                    ast.Expr(value=ast.Constant()),
                    ast.Return(value=ast.Call() as call),
                ]:
                    return definition, call
                case _:
                    return None
        case _:
            return None


def _forwarded_arguments(helper: Callable[..., Any], call: ast.Call) -> tuple[inspect.Signature, dict[str, str]] | None:
    args: list[str] = []
    kwargs: dict[str, str] = {}
    for arg in call.args:
        match arg:
            case ast.Name(id=name):
                args.append(name)
            case _:
                return None
    for keyword in call.keywords:
        match keyword:
            case ast.keyword(arg=str() as key, value=ast.Name(id=name)):
                kwargs[key] = name
            case _:
                return None
    try:
        signature = inspect.signature(helper)
        bound = signature.bind(*args, **kwargs)
    except (TypeError, ValueError):
        return None
    return signature, {name: value for name, value in bound.arguments.items() if isinstance(value, str)}


def _unwrap_descriptor(raw: staticmethod[Any, Any] | classmethod[Any, Any, Any]) -> Callable[..., Any]:
    return raw.__func__


def authored_write_contract(
    fn: Callable[..., Any] | None, fields: Mapping[str, FieldKey], *, resource: str = ""
) -> WriteContract | None:
    """Use explicit promises, or a sole return of a directly referenced contracted call.

    Other statements, computed arguments, dynamic dispatch and unavailable source retain
    the conservative fallback. Merely mentioning a helper cannot certify surrounding code.
    """
    if fn is None:
        return None
    contract = get_op_contract(fn)
    if contract is not None:
        return contract.bind(fields, resource=resource)
    if isinstance(fn, partial):
        # Bound arguments can hide a state field or predicate; do not infer through them.
        return None
    owner, function = (fn.__self__, fn.__func__) if inspect.ismethod(fn) else (None, fn)
    if not inspect.isfunction(function):
        return None
    parsed = _forwarded_call(function)
    if parsed is None:
        return None
    definition, call = parsed
    closure = inspect.getclosurevars(function)
    helper: Callable[..., Any] | None = None
    match call.func:
        case ast.Name(id=name):
            names: dict[str, Any] = {**closure.globals, **closure.nonlocals}
            candidate = names.get(name)
            helper = candidate if callable(candidate) else None
        case ast.Attribute(value=ast.Name(id=name), attr=attr) if (
            owner is not None and definition.args.args and name == definition.args.args[0].arg
        ):
            # Do not invoke descriptors or properties during discovery.
            raw = inspect.getattr_static(owner, attr, None)
            if isinstance(raw, (staticmethod, classmethod)):
                # inspect.getattr_static narrows descriptors with erased type parameters.
                helper = _unwrap_descriptor(raw)  # pyright: ignore[reportUnknownArgumentType]
            elif inspect.isfunction(raw):
                helper = raw.__get__(owner)
            elif callable(raw):
                helper = raw
        case _:
            return None
    contract = get_op_contract(helper)
    if contract is None or helper is None:
        return None
    arguments = _forwarded_arguments(helper, call)
    if arguments is None:
        return None
    signature, forwarded = arguments
    modes: dict[str, WriteKind]
    if isinstance(contract.writes, str):
        mode = contract.writes
        modes = {value: mode for value in forwarded.values() if value in fields}
    else:
        entries = contract.writes.items() if isinstance(contract.writes, Mapping) else contract.writes
        if any(name not in forwarded or forwarded[name] not in fields for name, _ in entries):
            return None
        modes = {forwarded[name]: mode for name, mode in entries}
    if not modes:
        return None
    gate = contract.when
    if gate is not None and gate in signature.parameters:
        if gate not in forwarded:
            return None
        gate = forwarded[gate]
    return OpContract(modes, gate, contract.dim, contract.max_writes).bind(fields, resource=resource)
