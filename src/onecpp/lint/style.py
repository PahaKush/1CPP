# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Опциональные правила стиля для исходного модуля 1C++ до склейки имён."""

from __future__ import annotations

from ..context import directives_split
from ..nodes import BinOp, PreprocIf, RegionMark, Ternary, UnaryOp, VarDecl
from ..preproc import active_body, guard_active
from ..semantic import Prepared, is_suppressed, method_modes, module_vars_of
from .common import children
from .diagnostics import Diagnostic


def _first_statement(body, symbols):
    for stmt in body:
        if isinstance(stmt, RegionMark):
            continue
        if isinstance(stmt, PreprocIf):
            branch = active_body(stmt.branches, stmt.else_body, symbols)
            stmt = _first_statement(branch, symbols)
        if stmt is not None and stmt.line:
            return stmt
    return None


def _order(module, context):
    """Секции уже разделены парсером. Сравниваем позиции только в совместимых ветках."""
    if not module.variables and not module.body:
        return
    seen = set()
    for _, symbols in method_modes(module, None, context, False):
        first = _first_statement(module.body, symbols)
        boundary = (first.line, first.col) if first else None
        for method in module.methods:
            if not method.line or not guard_active(method.preproc, symbols):
                continue
            pos = method.line, method.col
            if first and pos > (first.line, first.col) and pos not in seen:
                seen.add(pos)
                yield Diagnostic("W501", f"метод {method.name} объявлен после начала тела модуля", *pos)
            if boundary is None or pos < boundary:
                boundary = pos
        if boundary is None:
            continue
        for decl in module.variables:
            pos = decl.line, decl.col
            if pos > boundary and pos not in seen and guard_active(decl.preproc, symbols):
                seen.add(pos)
                yield Diagnostic("W501", "объявите Перем модуля до методов и тела модуля", *pos)


def _param_position(param):
    return param.name_position if param.name_position[0] else (param.line, param.col)


def _parameters(method):
    optional = None
    for param in method.params:
        if param.default is not None:
            optional = optional or param
        elif optional is not None:
            yield Diagnostic("W502", f"обязательный параметр {param.name} после параметра "
                             f"{optional.name} со значением по умолчанию", *_param_position(param))


def _locals(method):
    for param in method.params:
        yield param.name, _param_position(param), "параметр"
    for decl in method.body:
        if isinstance(decl, VarDecl):
            for i, (name, _) in enumerate(decl.names):
                pos = decl.name_positions[i] if i < len(decl.name_positions) else (decl.line, decl.col)
                yield name, pos, "локальная Перем"


def _shadowing(prepared):
    module, ctx = prepared.module, prepared.context
    # Общий список возможных свойств из --context не описывает конкретную форму или объект.
    has_own = ctx is not None and ctx.complete and ctx.kind in ("Form", "ObjectModule")
    if not module.variables and not has_own:
        return
    form = directives_split(module, ctx) if prepared.form is None else prepared.form
    for method in module.methods:
        visible = module_vars_of(module, method, context=ctx, form=form) if module.variables else set()
        own = frozenset()
        if has_own and method_modes(module, method, ctx, form, for_checks=False):
            own = ctx.own_for(method)
        if not visible and not own:
            continue
        for name, pos, kind in _locals(method):
            key = name.lower()
            if key in visible:
                target = "Перем модуля"
            elif key in own:
                target = "реквизит или свойство формы" if ctx.form else "реквизит или свойство объекта"
            else:
                continue
            yield Diagnostic("W504", f"{kind} {name} скрывает {target} в методе {method.name}", *pos)


def _mixed_logic(module):
    """Одна диагностика на выражение. Аргументы, элементы коллекций и вставки строки независимы."""
    roots = [module]
    while roots:
        root = roots.pop()
        if not isinstance(root, (BinOp, UnaryOp, Ternary)):
            roots.extend(children(root))
            continue
        pending = [root]
        first = {}
        while pending:
            node = pending.pop()
            if isinstance(node, (BinOp, UnaryOp)) and node.spelling:
                word = node.spelling.isalpha()
                op = node.line, node.col, node.spelling
                if word not in first or op < first[word]:
                    first[word] = op
            for child in children(node):
                if isinstance(child, (BinOp, UnaryOp, Ternary)):
                    pending.append(child)
                else:
                    roots.append(child)
        if len(first) == 2:
            (_, _, start), (line, col, other) = sorted(first.values())
            yield Diagnostic("W503", f"в выражении смешаны «{start}» и «{other}». "
                             "Запишите логические операции только словами или только знаками", line, col)


def style_warnings(prepared: Prepared) -> list[Diagnostic]:
    module = prepared.module
    issues = list(_order(module, prepared.context))
    for method in module.methods:
        issues.extend(_parameters(method))
    issues.extend(_shadowing(prepared))
    issues.extend(_mixed_logic(module))
    return [d for d in issues if not is_suppressed(module, d.code, d.line)]
