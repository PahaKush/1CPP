# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Тип результата функции BSL в одной проекции кода, для своих и внешних вызовов."""

from __future__ import annotations

from . import bsl_parser
from .ast_utils import compile_side
from .context import ModuleKind, method_views
from .platform_data import CHAIN_METHODS, method_result_type, platform_type_names
from .symbols import Symbols


def member_chain(expr, external):
    """Экспорт общего модуля может сам называться Выбрать."""
    chain = []
    while isinstance(expr, bsl_parser.Method) and not (external and id(expr) in external):
        name = CHAIN_METHODS.get(expr.name.lower())
        if name is None:
            break
        chain.append((name, len(expr.args)))
        expr = expr.obj
    return expr, chain


def member_type(expr, types: dict[str, str | None], returns, active: str, external=None) -> str | None:
    expr, chain = member_chain(expr, external)
    if external and id(expr) in external:
        kind = external[id(expr)]
    elif isinstance(expr, bsl_parser.New) and expr.type_name:
        kind = platform_type_names().get(expr.type_name.lower())
    elif isinstance(expr, bsl_parser.Name):
        kind = types.get(expr.name.lower())
    elif isinstance(expr, bsl_parser.Call) and (result := returns.get(expr.name.lower())):
        kind, modes, required, total = result
        if not required <= len(expr.args) <= total or any(mode not in modes for mode in active):
            return None
    else:
        return None
    for name, argc in reversed(chain):
        kind = method_result_type(kind, name, argc)
    return kind


def method_symbols(method, visible, outer):
    params = {p.name.lower(): p for p in method.params} if method else {}
    local = frozenset(n.lower() for decl in method.body if isinstance(decl, bsl_parser.Var)
                      for n, _ in decl.names) if method else frozenset()
    return Symbols(params, local, visible, outer)


def _result_type(body, symbols, active, app_names):
    """Все пути возвращают результат одного конструктора. Неполная ветка оставляет тип неизвестным."""
    start = 0
    while start < len(body) and isinstance(body[start], bsl_parser.Var):
        start += 1
    pending = [body[start:] if start else body]
    found = set()
    while pending:
        block = pending.pop()
        if (len(block) == 2 and isinstance(block[0], bsl_parser.Assign)
                and isinstance(target := block[0].target, bsl_parser.Name) and symbols.is_local(target.name)
                and isinstance(block[1], bsl_parser.Return) and isinstance(block[1].expr, bsl_parser.Name)
                and block[1].expr.name.lower() == target.name.lower()):
            key = target.name.lower()
            if app_names and key not in symbols.declared:
                active = "".join(k for k in active if key not in app_names.get(k, ()))
                if not active:
                    return None
            found.add(member_type(block[0].value, {}, {}, ""))
            continue
        if len(block) != 1:
            return None
        stmt = block[0]
        if isinstance(stmt, bsl_parser.Return):
            found.add(member_type(stmt.expr, {}, {}, ""))
        elif isinstance(stmt, bsl_parser.If) and stmt.else_body:
            pending.extend(branch for _, branch, _, _ in stmt.branches)
            pending.append(stmt.else_body)
        else:
            return None
    if len(found) == 1 and (name := found.pop()):
        return name, active
    return None


def method_index(items, kind: ModuleKind, modes: str, default=None):
    """Однозначные объявления одной проекции для проверки параметров и результатов."""
    methods = {}
    for m in items:
        if not isinstance(m, bsl_parser.MethodDecl):
            continue
        key = m.name.lower()
        if key in methods:
            methods[key] = None
            continue
        side = compile_side(m.directives, default)
        methods[key] = m, side, method_views(side, modes, kind.directives, command=kind.command)
    return methods


def returned_types(items, kind: ModuleKind, methods, *, exports=False, app_names=()):
    """Результат собственной функции в данной проекции. Асинх возвращает обещание."""
    globals_ = {n.lower() for decl in items if isinstance(decl, bsl_parser.Var) for n, _ in decl.names}
    app_names = dict(app_names)
    returns = {}
    for key, target in methods.items():
        if target is None:
            continue
        m, _, active = target
        if not m.is_func or m.is_async or (exports and not m.export):
            continue
        symbols = method_symbols(m, globals_, kind.attrs)
        result = _result_type(m.body, symbols, active, app_names)
        if not result:
            continue
        name, active = result
        required = max((i for i, p in enumerate(m.params, 1) if p.default is None), default=0)
        returns[key] = name, active, required, len(m.params)
    return returns
