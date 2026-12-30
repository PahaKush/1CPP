# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Уточнение типов по структурам и метаданным для обоих деревьев."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from . import bsl_parser as b
from . import nodes as c
from .ast_utils import byref_cells
from .lexer import EVALUATE_WORDS, EXECUTE_WORDS
from .metadata_types import METADATA_ROOTS
from .platform_data import THIS_OBJECT, global_argument_effects, method_write_args, structure_keys

if TYPE_CHECKING:
    from .symbols import Symbols

_NAMES = (b.Name, c.VarRef)
_METHODS = (b.Method, c.MethodCall)
_PROPS = (b.Prop, c.PropAccess)
_ASSIGN = (b.Assign, c.AssignStmt)
_SIMPLE_VALUES = (*_NAMES, b.Lit, *c.LITERALS)


def _string(node):
    if isinstance(node, c.StringLit):
        return node.value
    return node.text if isinstance(node, b.Lit) and node.kind == "str" else None


def _simple_value(node):
    return (isinstance(node, _SIMPLE_VALUES)
            or isinstance(node, (b.New, c.NewObj)) and node.type_name is not None and not node.args)


def structure_args(expr):
    if isinstance(expr, (b.New, c.NewObj)) and (expr.type_name or "").lower() in (
        "структура", "structure", "фиксированнаяструктура", "fixedstructure",
    ):
        return expr.args or ()
    return ()


def structure_guard(block, index, cond, local):
    """Для С.Свойство("К", Х) найти именно выражение, переданное в конструктор под ключом К."""
    if not isinstance(cond, _METHODS):
        return None
    method = cond.name if isinstance(cond, b.Method) else cond.method
    if (method.lower() not in ("свойство", "property") or len(cond.args) != 2
            or not isinstance(cond.obj, _NAMES) or not local(cond.obj.name)
            or not isinstance(cond.args[1], _NAMES) or not local(cond.args[1].name)
            or (key := _string(cond.args[0])) is None):
        return None
    for i in range(index - 1, -1, -1):
        stmt = block[i]
        if not isinstance(stmt, _ASSIGN) or not isinstance(stmt.target, _NAMES):
            break
        expr = stmt.value if isinstance(stmt, b.Assign) else stmt.expr
        if stmt.target.name.lower() != cond.obj.name.lower():
            # Перезапись локальной переменной не меняет уже заполненное поле.
            if local(stmt.target.name) and _simple_value(expr):
                continue
            break
        args = structure_args(expr)
        if not args or (names := _string(args[0])) is None:
            break
        keys = [v.lower() for v in structure_keys(names)]
        key = key.strip().lower()
        if keys.count(key) != 1 or len(args) < len(keys) + 1:
            break
        value = args[1 + keys.index(key)]
        if isinstance(value, _NAMES) and not all(_simple_value(arg) for arg in args[1:]):
            break  # другой аргумент мог подменить ячейку
        return cond.args[1].name.lower(), value
    return None


class CallBindings:
    """Знач защищает ячейку аргумента от замены только при согласии всех вариантов вызова."""

    def __init__(self, own):
        self.own = own
        self.by_value: dict[int, frozenset[int]] = {}

    def bind(self, call, methods):
        methods = tuple(methods)
        if not call.args or not methods:
            return
        positions = frozenset(i for i in range(len(call.args))
                              if all(i < len(m.params) and m.params[i].by_val for m in methods))
        if positions:
            self.by_value[id(call)] = positions

    def written_names(self, call, receiver_type=None):
        """Передаётся ячейка ветки условного выражения. Поле аргумента не заменяет владельца."""
        args = getattr(call, "args", ()) or ()
        if not args:
            return
        if isinstance(call, (b.Call, c.FuncCall)) and call.name.lower() not in self.own:
            args = global_argument_effects(call.name).written(args)
        elif receiver_type and isinstance(call, _METHODS):
            name = call.method if isinstance(call, c.MethodCall) else call.name
            args = method_write_args(receiver_type, name, args)
        by_value = self.by_value.get(id(call), ())
        for i, arg in enumerate(args):
            if i not in by_value:
                for cell in byref_cells(arg, (b.Tern, c.Ternary)):
                    if isinstance(cell, _NAMES):
                        yield cell.name.lower()


def metadata_results(body, nodes, ctx, symbols: Symbols, active, bindings: CallBindings, *, linked=(), call_modes=None):
    """Привязка внешних получателей. BSL уже разделён на проекции, в 1C++ учитываем условие вызова."""
    if not active:
        return {}
    if not isinstance(nodes, Sequence):
        nodes = tuple(nodes)
    calls = []
    schema = bool(ctx.metadata_member)
    top_level = {id(stmt) for stmt in body}
    writes = set()
    blocked = set()
    for n in nodes:
        if isinstance(n, (b.Goto, b.Label, b.Execute)):
            schema = False
        if isinstance(n, (b.Call, c.FuncCall)) and n.name.lower() in EXECUTE_WORDS | EVALUATE_WORDS:
            schema = False
        if isinstance(n, (*_ASSIGN, c.AugAssign)) and isinstance(n.target, _NAMES):
            key = n.target.name.lower()
            if key in writes or id(n) not in top_level or isinstance(n, c.AugAssign):
                blocked.add(key)
            writes.add(key)
        elif isinstance(n, (b.ForEach, b.ForTo, c.ForEachStmt)):
            blocked.add(n.var.lower())
        elif isinstance(n, (*_METHODS, b.Call, c.FuncCall, b.New, c.NewObj)):
            blocked.update(bindings.written_names(n))
            if isinstance(n, _METHODS) and isinstance(n.obj, _NAMES):
                mod = n.obj.name.lower()
                if mod in ctx.config_names and mod not in linked:
                    calls.append((mod, n))

    hidden = symbols.shadow | writes | blocked
    results = {}
    if ctx.common_result:
        for mod, call in calls:
            if mod in hidden or mod in symbols.outer:
                continue
            modes = call_modes(call) if call_modes else active
            name = call.method if isinstance(call, c.MethodCall) else call.name
            if modes and (t := ctx.common_result(mod, name.lower(), len(call.args), modes)):
                results[id(call)] = t

    if not schema:
        return results
    roots = {name: folder for name, folder in METADATA_ROOTS.items()
             if folder in ("Catalogs", "Documents") and name not in symbols.outer}
    roots.update(ctx.attribute_types)
    object_names = THIS_OBJECT if ctx.kind == "ObjectModule" and ctx.attribute_types else frozenset()
    root_names = roots.keys() | object_names
    if not any(isinstance(n, _NAMES) and n.name.lower() in root_names for n in nodes):
        return results
    known = {key: t for key, t in roots.items() if key not in hidden}
    object_names = object_names - hidden
    cache = {}

    def infer(expr):
        chain = []
        while isinstance(expr, (*_METHODS, *_PROPS)) and id(expr) not in cache:
            chain.append(expr)
            expr = expr.obj
        t = known.get(expr.name.lower()) if isinstance(expr, _NAMES) else cache.get(id(expr))
        while chain:
            node = chain.pop()
            count = len(node.args) if isinstance(node, _METHODS) else None
            key = (node.method if isinstance(node, c.MethodCall) else
                   node.prop if isinstance(node, c.PropAccess) else node.name)
            if count is None and isinstance(node.obj, _NAMES) and node.obj.name.lower() in object_names:
                # Одноимённый параметр скрывает Цена, но не ЭтотОбъект.Цена.
                t = ctx.attribute_types.get(key.lower())
            else:
                t = ctx.metadata_member(t, key.lower(), count, active) if t else None
            cache[id(node)] = t
        return t

    # Оба обхода дают оператор раньше его аргументов и индексов. Тип единственной
    # записи верхнего уровня виден только со следующего оператора.
    pending = None
    for n in nodes:
        if pending and id(n) in top_level:
            name, t = pending
            known[name] = t
            pending = None
        if isinstance(n, _ASSIGN) and isinstance(n.target, _NAMES):
            name = n.target.name.lower()
            if name not in blocked and not symbols.may_alias(name):
                value = n.value if isinstance(n, b.Assign) else n.expr
                if t := infer(value):
                    pending = name, t
        elif isinstance(n, (*_PROPS, *_METHODS, *_NAMES)):
            if (t := infer(n)) and t not in ("Catalogs", "Documents") and "." not in t:
                results[id(n)] = t
    return results
