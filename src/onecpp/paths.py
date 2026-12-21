# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Общие пути для анализа потока 1C++ и проверок запросов в обоих языках."""

from dataclasses import dataclass, field
from decimal import Decimal

from .nodes import (
    ArrayLit,
    AssignStmt,
    BinOp,
    BoolLit,
    CForStmt,
    ForEachStmt,
    Node,
    NumberLit,
    RangeForStmt,
    StructLit,
    UnaryOp,
    VarRef,
)


def branch_states(stmt, state, condition, block):
    """Следующее условие видит изменения предыдущего по ложному пути."""
    outs = []
    for cond, body, *_ in stmt.branches:
        yes, state = condition(cond, state)
        outs.append(block(body, yes))
    outs.append(block(stmt.else_body, state) if stmt.else_body is not None else state)
    return outs


@dataclass
class LoopPaths:
    """Прервать обходит шаг цикла. Продолжить проходит через него."""

    breaks: list = field(default_factory=list)
    continues: list = field(default_factory=list)

    def exits(self, before, after, *, first: bool | None, forever: bool = False):
        if first is False:
            return [before]
        if forever:
            return self.breaks
        return [*self.breaks, after] if first else [*self.breaks, before, after]


def literal_number(node: Node) -> Decimal | None:
    if isinstance(node, NumberLit):
        return Decimal(node.value)
    if isinstance(node, UnaryOp) and node.op in ("-", "+") and isinstance(node.operand, NumberLit):
        # +0 — тоже число со знаком, как в парсере и трансляторе: 1 / +0, Новый Массив(+0), М[+0]
        value = Decimal(node.operand.value)
        return value.copy_negate() if node.op == "-" else value
    return None


def loop_variable(s: Node) -> str | None:
    """Переменная цикла: Для (Э : М) — Э, Для (i = 0; …) — i."""
    if isinstance(s, ForEachStmt):
        return s.var
    if isinstance(s, (CForStmt, RangeForStmt)) and isinstance(s.init, AssignStmt) and isinstance(s.init.target, VarRef):
        return s.init.target.name
    return None


def cfor_bounds(s: CForStmt):
    """Привести сравнение счётчика с числом к записи со счётчиком слева."""
    var = loop_variable(s)
    c = s.cond
    flipped = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "==": "==", "!=": "!="}
    if var is None or not isinstance(c, BinOp) or c.op not in flipped:
        return None
    start = literal_number(s.init.expr)
    if isinstance(c.left, VarRef) and c.left.name.lower() == var.lower():
        op, bound = c.op, literal_number(c.right)
    elif isinstance(c.right, VarRef) and c.right.name.lower() == var.lower():
        op, bound = flipped[c.op], literal_number(c.left)
    else:
        return None
    if start is not None and bound is not None:
        return start, op, bound
    return None


def first_iteration(s: Node) -> bool | None:
    """Истина или ложь только при известном результате первой проверки."""
    if isinstance(s, ForEachStmt):
        if isinstance(s.iterable, ArrayLit):
            return bool(s.iterable.elements)
        if isinstance(s.iterable, StructLit):
            return bool(s.iterable.items)
        return None
    if isinstance(s, RangeForStmt):
        start, stop = literal_number(s.init.expr), literal_number(s.stop)
        return start <= stop if start is not None and stop is not None else None
    if isinstance(s.cond, BoolLit):
        return s.cond.value
    if not isinstance(s, CForStmt):
        return None
    bounds = cfor_bounds(s)
    if bounds is None:
        return None
    a, op, b = bounds
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "!=": a != b, "==": a == b}[op]
