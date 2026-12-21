# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Общие правила для интерполяции, базы индекса и члена, Продолжить внутри Попытка."""

from __future__ import annotations

from .ast_utils import transform
from .nodes import (
    ContinueStmt,
    FuncCall,
    IfStmt,
    InterpString,
    Module,
    Node,
    PreprocIf,
    StringLit,
    SwitchStmt,
    Ternary,
    TryStmt,
)

TEMPLATE_MAX_PARAMS = 10


def value_base(base: Node, member: bool, at_head: bool) -> bool:
    return isinstance(base, Ternary) and (not member or at_head)


def _copy_pos(dst: Node, src: Node) -> Node:
    dst.line, dst.col = src.line, src.col
    return dst


def lower_interpolation(node: InterpString) -> Node:
    parts = [p for p in node.parts if not (isinstance(p, str) and p == "")]
    if not any(isinstance(p, Node) for p in parts):
        return _copy_pos(StringLit("".join(parts)), node)
    return _template_call(parts, node)


def _template_call(parts: list, node: Node) -> Node:
    template, args = [], []
    for i, p in enumerate(parts):
        if isinstance(p, str):
            template.append(p.replace("%", "%%"))
            continue
        if len(args) == TEMPLATE_MAX_PARAMS - 1 and sum(isinstance(q, Node) for q in parts[i:]) > 1:
            args.append(_template_call(parts[i:], node))
            template.append(f"%{TEMPLATE_MAX_PARAMS}")
            break
        args.append(p)
        after = parts[i + 1] if i + 1 < len(parts) else ""
        template.append(f"%({len(args)})" if isinstance(after, str) and after[:1].isdigit() else f"%{len(args)}")
    # и у текста — строка $"…": по ней W313 и W315 в тексте и «// 1cpp-ignore» на этой строке
    return _copy_pos(FuncCall("СтрШаблон", [_copy_pos(StringLit("".join(template)), node), *args]), node)


def lower(module: Module) -> Module:
    """Понижение сахара, общее для обоих бэкендов (идемпотентно)."""

    def fn(n: Node) -> Node:
        return lower_interpolation(n) if isinstance(n, InterpString) else n

    return transform(module, fn)


def continue_in_try(stmts: list[Node], in_try: bool = False) -> bool:
    """Есть ли Продолжить этого цикла внутри Попытка или Исключение (вложенные циклы — свои).
    Такой Для (;;) транслятор выводит с шагом в начале итерации (emit_cfor_head_step)."""
    for s in stmts:
        if isinstance(s, ContinueStmt) and in_try:
            return True
        if isinstance(s, TryStmt) and (continue_in_try(s.body, True) or continue_in_try(s.handler, True)):
            return True
        if isinstance(s, (IfStmt, PreprocIf)) and any(
            continue_in_try(b, in_try) for b in [*(b for _, b in s.branches), s.else_body or []]
        ):
            return True
        if isinstance(s, SwitchStmt) and any(continue_in_try(b, in_try) for b in [*(b for _, b in s.cases), s.default_body or []]):
            return True
    return False
