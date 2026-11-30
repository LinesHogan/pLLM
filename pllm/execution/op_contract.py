"""Conservative contract discovery for authored callables and simple forwarding methods."""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Mapping
from functools import partial
from typing import Any, cast

from pllm.contracts.write_contract import FieldKey, OpContract, WriteContract, WriteKind, get_op_contract


def authored_write_contract(fn: object, fields: Mapping[str, FieldKey], *, resource: str = "") -> WriteContract | None:
    """Use explicit promises, or a sole return of a directly referenced contracted call.

    Other statements, computed arguments, dynamic dispatch and unavailable source retain
    the conservative fallback. Merely mentioning a helper cannot certify surrounding code.
    """
    contract = get_op_contract(fn)
    if contract is not None:
        return contract.bind(fields, resource=resource)
    if isinstance(fn, partial):
        # Bound arguments can hide a state field or predicate; do not infer through them.
        return None
    owner = fn.__self__ if inspect.ismethod(fn) else None
    function = fn.__func__ if inspect.ismethod(fn) else fn
    if not inspect.isfunction(function):
        return None
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError):
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    body = tree.body[0].body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Return) or not isinstance(body[0].value, ast.Call):
        return None
    call = body[0].value
    closure = inspect.getclosurevars(function)
    names: dict[str, Any] = {**closure.globals, **closure.nonlocals}
    if isinstance(call.func, ast.Name):
        helper = names.get(call.func.id)
    elif (
        owner is not None
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and tree.body[0].args.args
        and call.func.value.id == tree.body[0].args.args[0].arg
    ):
        # Do not invoke descriptors or properties during discovery.
        helper = inspect.getattr_static(owner, call.func.attr, None)
        if isinstance(helper, (staticmethod, classmethod)):
            helper = cast(Any, helper).__func__
        elif inspect.isfunction(helper):
            helper = helper.__get__(owner)
    else:
        return None
    contract = get_op_contract(helper)
    if contract is None or not callable(helper):
        return None
    if any(not isinstance(arg, ast.Name) for arg in call.args) or any(
        keyword.arg is None or not isinstance(keyword.value, ast.Name) for keyword in call.keywords
    ):
        return None
    try:
        signature = inspect.signature(helper)
        bound = signature.bind(
            *(arg.id for arg in call.args if isinstance(arg, ast.Name)),
            **{kw.arg: kw.value.id for kw in call.keywords if kw.arg is not None and isinstance(kw.value, ast.Name)},
        )
    except (TypeError, ValueError):
        return None
    forwarded = {name: value for name, value in bound.arguments.items() if isinstance(value, str)}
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
