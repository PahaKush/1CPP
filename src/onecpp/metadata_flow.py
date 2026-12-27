# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Типы из метаданных для обоих деревьев. Объекты базы в ВМ не создаются."""

from __future__ import annotations

from collections.abc import Sequence

from . import bsl_parser as b
from . import nodes as c
from .lexer import EVALUATE_WORDS, EXECUTE_WORDS
from .metadata_types import METADATA_ROOTS
from .platform_data import THIS_OBJECT, global_argument_effects

_NAMES = (b.Name, c.VarRef)
_METHODS = (b.Method, c.MethodCall)
_PROPS = (b.Prop, c.PropAccess)
_ASSIGN = (b.Assign, c.AssignStmt)


def written_arguments(call, own):
    """Возможная замена аргумента при выводе типа. Свои методы скрывают одноимённые глобальные."""
    args = getattr(call, "args", ()) or ()
    if isinstance(call, (b.Call, c.FuncCall)) and call.name.lower() not in own:
        return global_argument_effects(call.name).written(args)
    return args


def metadata_results(body, nodes, ctx, shadow, active, own, *, local):
    """Однократные прямые присваивания. Для поиска корней, записей и типов нужны повторные обходы."""
    if not ctx.metadata_member or not active:
        return {}
    if not isinstance(nodes, Sequence):
        nodes = tuple(nodes)
    roots = {name: folder for name, folder in METADATA_ROOTS.items() if folder in ("Catalogs", "Documents")}
    roots.update(ctx.attribute_types)
    object_names = THIS_OBJECT if ctx.kind == "ObjectModule" and ctx.attribute_types else frozenset()
    root_names = roots.keys() | object_names
    if not any(isinstance(n, _NAMES) and n.name.lower() in root_names for n in nodes):
        return {}
    direct = {id(stmt) for stmt in body if isinstance(stmt, _ASSIGN)}
    writes = set()
    blocked = set()
    for n in nodes:
        if isinstance(n, (b.Goto, b.Label, b.Execute)):
            return {}
        if isinstance(n, (b.Call, c.FuncCall)) and n.name.lower() in EXECUTE_WORDS | EVALUATE_WORDS:
            return {}
        if isinstance(n, (*_ASSIGN, c.AugAssign)) and isinstance(n.target, _NAMES):
            key = n.target.name.lower()
            if key in writes or id(n) not in direct:
                blocked.add(key)
            writes.add(key)
        elif isinstance(n, (b.ForEach, b.ForTo, c.ForEachStmt)):
            blocked.add(n.var.lower())
        elif isinstance(n, (*_METHODS, b.Call, c.FuncCall, b.New, c.NewObj)):
            args = list(written_arguments(n, own))
            while args:
                arg = args.pop()
                if isinstance(arg, _NAMES):
                    blocked.add(arg.name.lower())
                elif isinstance(arg, (b.Tern, c.Ternary)):
                    args.extend((arg.then, arg.other))

    # Локальная Перем и параметр Знач скрывают реквизит или коллекцию менеджеров.
    # Их собственный тип можно установить по единственной прямой записи.
    hidden = shadow | writes | blocked
    known = {key: t for key, t in roots.items() if key not in hidden}
    object_names = object_names - hidden
    blocked.update((shadow | ctx.outer_names) - local)
    cache = {}
    results = {}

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

    for n in nodes:
        if isinstance(n, _ASSIGN) and isinstance(n.target, _NAMES):
            name = n.target.name.lower()
            if name not in blocked:
                value = n.value if isinstance(n, b.Assign) else n.expr
                if t := infer(value):
                    known[name] = t
        elif isinstance(n, (*_PROPS, *_METHODS, *_NAMES)):
            if (t := infer(n)) and t not in ("Catalogs", "Documents") and "." not in t:
                results[id(n)] = t
    return results
