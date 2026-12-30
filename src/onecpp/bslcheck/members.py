# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""B018: обращения к методам и свойствам значений известных типов BSL."""

from __future__ import annotations

import re
from bisect import bisect_left
from functools import lru_cache
from itertools import pairwise
from typing import TYPE_CHECKING

from .. import bsl_parser
from ..ast_utils import compile_side
from ..bsl_lexer import Tok
from ..bsl_results import member_chain, member_type, method_index, method_symbols, returned_types
from ..context import DEFAULT_METHOD_DIRECTIVES, NO_CONTEXT_DIRECTIVES, ModuleKind, method_views
from ..lexer import EVALUATE_WORDS
from ..metadata_flow import CallBindings, metadata_results, structure_args, structure_guard
from ..metadata_types import METADATA_ROOTS
from ..platform_data import (
    QUERY_TYPES,
    guard_type,
    platform_members,
    platform_type_names,
    preserves_args,
    receiver_type,
)
from ..symbols import Symbols
from .diagnostics import Diagnostic

if TYPE_CHECKING:
    from ..bsl_views import PreprocLine


def _branch_fact(cond, block, index, symbols, facts):
    if isinstance(cond, bsl_parser.Bin) and cond.op in ("=", "<>"):
        for value, name in ((cond.left, cond.right), (cond.right, cond.left)):
            if (isinstance(value, bsl_parser.Call) and value.name.lower() in ("типзнч", "typeof")
                    and len(value.args) == 1 and isinstance(value.args[0], bsl_parser.Name)
                    and isinstance(name, bsl_parser.Call) and name.name.lower() in ("тип", "type")
                    and len(name.args) == 1 and isinstance(name.args[0], bsl_parser.Lit) and name.args[0].kind == "str"):
                return value.args[0].name.lower(), guard_type(name.args[0].text)
    if index and (guard := structure_guard(block, index, cond, lambda name: not symbols.may_alias(name))):
        key, value = guard
        return key, member_type(value, {}, {}, "", facts)
    return None, None


def _kind(value):
    return "Булево" if isinstance(value, bool) else value


def _logical(expr):
    return isinstance(expr, bsl_parser.Bin) and expr.op in ("И", "Или")


def _shared_types(paths):
    """На выход влияют только пути, по которым исполнение продолжается."""
    live = [path for path in paths if path is not None]
    if not live:
        return None
    shared = live[0].copy()
    for path in live[1:]:
        for key, value in list(shared.items()):
            other = path.get(key)
            if other != value:
                if _kind(other) == _kind(value):
                    shared[key] = _kind(value)
                else:
                    del shared[key]
    return shared


def _guarded_receivers(body, nodes, symbols: Symbols, bindings, tracked, dependents, assigned_type):
    """Тип получателя в точке обращения. Переход на метку может обойти проверку."""
    b = bsl_parser
    if not tracked and not any(isinstance(n, (b.If, b.ForTo, b.While)) or _logical(n) for n in nodes):
        return {}, None
    facts = {}
    reached = set()

    def forget(state, key):
        # Смена источника снимает уточнение по всей цепочке запроса на этом пути.
        pending = [key]
        if symbols.params and symbols.may_alias(key):
            pending.extend(name for name in state if symbols.possible_alias(name, key))
        while pending:
            name = pending.pop()
            if state.pop(name, None) is not None:
                pending.extend(dependents.get(name, ()))

    def inspect(expr, state, *, writes_only=False):
        if not state and writes_only:
            return
        # До вызова могли отработать аргументы. Не полагаемся на порядок вычисления
        # частей выражения, если хотя бы одна из них способна заменить ячейку.
        calls = []
        uses = []
        conditions = []
        written = set()
        for n in b.nodes(expr, stop_at=None if writes_only else _logical):
            if not writes_only and _logical(n):
                conditions.append(n)
                continue
            if isinstance(n, b.Assign) and isinstance(n.target, b.Name):
                written.add(n.target.name.lower())
            elif isinstance(n, (b.ForEach, b.ForTo)):
                written.add(n.var.lower())
            if not writes_only and isinstance(n, (b.Method, b.Prop)):
                reached.add(id(n))
                if isinstance(n.obj, b.Name):
                    uses.append(n)
            if isinstance(n, (b.Call, b.Method, b.New, b.Await)):
                if isinstance(n, b.Call) and n.name.lower() not in bindings.own and preserves_args(n.name):
                    continue
                calls.append(n)
        for call in calls:
            # Вложенный вызов или предыдущая итерация могут заменить сам получатель.
            kind = None
            if not writes_only and len(calls) == 1 and isinstance(call, b.Method) and call.args:
                kind = _kind(assigned_type(call.obj, state))
            for name in bindings.written_names(call, kind):
                forget(state, name)
        for cond in conditions:
            merged = _shared_types(condition(cond, state))
            state.clear()
            state.update(merged)
        for use in uses:
            key = use.obj.name.lower()
            if key in state and (not symbols.may_alias(key) or all(call is use for call in calls)):
                facts[id(use.obj)] = _kind(state[key])
        if calls:
            written.update(key for key in state if symbols.may_alias(key))
        for key in written:
            forget(state, key)

    def condition(expr, state, *, first=False, block=(), index=0):
        """Состояния при истине и лжи. При первом входе в Пока обязательна только вычисляемая часть."""
        if isinstance(expr, b.Un) and expr.op == "Не":
            yes, no = condition(expr.operand, state, first=first)
            return no, yes
        if _logical(expr):
            # Длинная цепочка левоассоциативна. К следующему операнду доходит только один исход.
            parts = []
            left = expr
            while _logical(left) and left.op == expr.op:
                parts.append(left.right)
                left = left.left
            yes, no = condition(left, state, first=first, block=block, index=index)
            for right in reversed(parts):
                if first and yes is not None and no is not None:
                    break
                if expr.op == "И":
                    if yes is None:
                        break
                    yes, other = condition(right, yes, first=first)
                    no = _shared_types([no, other])
                else:
                    if no is None:
                        break
                    other, no = condition(right, no, first=first)
                    yes = _shared_types([yes, other])
            return yes, no
        inspect(expr, state)
        if isinstance(expr, b.Lit) and expr.kind in ("true", "false"):
            return (state, None) if expr.kind == "true" else (None, state)
        if isinstance(expr, b.Name) and isinstance(flag := state.get(expr.name.lower()), bool):
            return (state, None) if flag else (None, state)
        key, t = _branch_fact(expr, block, index, symbols, facts)
        if not t:
            return state.copy(), state
        yes, no = state.copy(), state
        if isinstance(expr, b.Bin) and key in state:
            if _kind(state[key]) == t:
                no = None
            else:
                yes = None
        else:
            yes[key] = t
        return (no, yes) if isinstance(expr, b.Bin) and expr.op == "<>" else (yes, no)

    def visit(block, state):
        for i, stmt in enumerate(block):
            if isinstance(stmt, b.If):
                paths = []
                for j, (cond, branch, _, _) in enumerate(stmt.branches):
                    yes, state = condition(cond, state, block=block, index=i if not j else 0)
                    if yes is not None:
                        paths.append(visit(branch, yes))
                    if state is None:
                        break
                if state is not None:
                    paths.append(visit(stmt.else_body or (), state))
                state = _shared_types(paths)
            elif isinstance(stmt, b.Try):
                # Исключение возможно после любой записи в теле.
                failure = state.copy()
                inspect(stmt.body, failure, writes_only=True)
                state = _shared_types([visit(stmt.body, state), visit(stmt.handler, failure)])
            elif isinstance(stmt, b.While):
                enter, done = condition(stmt.cond, state.copy(), first=True)
                if enter is None:
                    state = done
                    continue
                inspect(stmt.body, state, writes_only=True)
                enter, done = condition(stmt.cond, state)
                state = _shared_types([enter, done])
                if enter is not None:
                    visit(stmt.body, enter)
            elif isinstance(stmt, (b.ForEach, b.ForTo)):
                # Коллекция и границы вычисляются только один раз.
                if isinstance(stmt, b.ForEach):
                    inspect(stmt.coll, state)
                    forget(state, stmt.var.lower())
                else:
                    inspect(stmt.start, state)
                    # К вычислению верхней границы счётчику уже присвоено начало.
                    key = stmt.var.lower()
                    known = not symbols.may_alias(key) or key in state
                    forget(state, key)
                    if known and _literal_type(stmt.start) == "Число":
                        state[key] = "Число"
                    inspect(stmt.stop, state)
                    forget(state, key)
                # Повторный вход и выход возможны после любой итерации.
                inspect(stmt.body, state, writes_only=True)
                visit(stmt.body, state.copy())
            else:
                if isinstance(stmt, b.Assign) and isinstance(stmt.target, b.Name):
                    key = stmt.target.name.lower()
                    for arg in structure_args(stmt.value):
                        if isinstance(arg, b.Name) and arg.name.lower() in state:
                            facts[id(arg)] = _kind(state[arg.name.lower()])
                    inspect(stmt.value, state)
                    t = assigned_type(stmt.value, state) if key in tracked else None
                    forget(state, key)
                    if t is not None:
                        state[key] = stmt.value.kind == "true" if isinstance(stmt.value, b.Lit) and t == "Булево" else t
                else:
                    inspect(stmt, state)
                if isinstance(stmt, (b.Return, b.Raise, b.Break, b.Continue)):
                    return None
            if state is None:
                break
        return state

    visit(body, {})
    return facts, reached


@lru_cache(maxsize=1)
def member_constructor_re():
    """Новый один из типов data/bsl_members.txt: список не зашит и растёт вместе с файлом."""
    names = "|".join(re.escape(name) for name in sorted(platform_type_names(), key=len, reverse=True))
    return re.compile(rf"(?i)(?:новый|new)\s+(?:{names})(?!\w)")


_LITERAL_TYPES = {"str": "Строка", "num": "Число", "true": "Булево", "false": "Булево", "date": "Дата"}


def _literal_type(value):
    if isinstance(value, bsl_parser.Lit):
        return _LITERAL_TYPES.get(value.kind)
    if (isinstance(value, bsl_parser.Un) and value.op in ("+", "-")
            and isinstance(value.operand, bsl_parser.Lit) and value.operand.kind == "num"):
        return "Число"
    return None


def _service_constructor(node):
    if node.type_name:
        return node.type_name, len(node.args or ())
    arg = node.args[0]
    if isinstance(arg, bsl_parser.Call) and arg.name.lower() in ("тип", "type") and len(arg.args) == 1:
        arg = arg.args[0]
    if isinstance(arg, bsl_parser.Lit) and arg.kind == "str":
        return arg.text, 0 if len(node.args) == 1 else None
    return "", None


def _member_rules(toks: list[Tok], kind: ModuleKind, modes: str, *, services, config=None, pre: tuple[PreprocLine, ...] = ()
                  ) -> list[Diagnostic]:
    """B018 по AST BSL. Для локальных значений нужен тип в точке чтения.
    У реквизита тип может задать сама схема."""
    type_names = platform_type_names()
    # Не разбираем каждый модуль с литералами. Достаточно совпадения имени
    # слева от «=» и перед точкой, область и правую часть проверим на дереве.
    receivers = {t.low for t, dot in pairwise(toks) if dot.text == "." and t.kind == "ident"}
    candidates = [t.line for t, name in pairwise(toks)
                  if t.low in ("новый", "new") and (services or name.low in type_names) or t.low in ("типзнч", "typeof")
                  or name.text == "=" and t.low in receivers]
    qualified = config is not None and config.common_result is not None and not pre
    if qualified:
        candidates.extend(t.line for t, dot in pairwise(toks)
                          if t.low in config.attribute_types or dot.text == "."
                          and (t.low in config.config_names or t.low in METADATA_ROOTS))
        candidates.sort()
    if not candidates:
        return []
    try:
        items = bsl_parser.parse_projected(toks, pre)
    except bsl_parser.BslError:
        # Отказ разбора потока не мешает результатам токенных проверок.
        return []
    out: list[Diagnostic] = []
    module_vars: dict[str, set[str]] = {}
    default = DEFAULT_METHOD_DIRECTIVES.get(kind.default_method) if kind.directives else None
    own = method_index(items, kind, modes, default)
    app_names = ((k, config.app_vars_for({k})) for k in modes) if config else ()
    returns = {} if pre else returned_types(items, kind, own, app_names=app_names)
    for item in items:
        if isinstance(item, bsl_parser.Var):
            side = compile_side(item.directives, default)
            scopes = kind.variable_views(side, modes)
            if not scopes:
                continue
            for name, _ in item.names:
                module_vars.setdefault(name.lower(), set()).update(scopes)

    def add(node, message):
        line, col = node.name_position
        out.append(Diagnostic(line, col, "B018", message))

    bodies = [(item, item.body) for item in items if isinstance(item, bsl_parser.MethodDecl)]
    bindings = CallBindings(own)
    bodies.append((None, [item for item in items if not isinstance(item, (bsl_parser.MethodDecl, bsl_parser.Var))]))
    for method, body in bodies:
        side, active = None, modes
        if method is not None:
            i = bisect_left(candidates, method.line)
            if not returns and (i == len(candidates) or candidates[i] > method.end):
                continue
            if kind.directives or kind.contexts is not None or kind.modes is not None:
                side = compile_side(method.directives, default)
                active = method_views(side, modes, kind.directives, command=kind.command)
                if not active:
                    continue
        outer = config.app_vars_for(set(active)) if config is not None else frozenset()
        visible = frozenset()
        if not kind.directives or side not in NO_CONTEXT_DIRECTIVES:
            visible = frozenset(name for name, scopes in module_vars.items()
                                if side == "наклиентенасервере" or not scopes.isdisjoint(active))
            outer = outer | kind.attrs
        symbols = method_symbols(method, visible, outer)
        types: dict[str, str | None] = {}
        nodes = list(bsl_parser.nodes(body))
        for n in nodes:
            if pre or not isinstance(n, bsl_parser.Call) or not n.args or not (target := own.get(n.name.lower())):
                continue
            callee, target_side, views = target
            if kind.directives and not kind.command and target_side == "наклиентенасервере":
                continue
            if side in NO_CONTEXT_DIRECTIVES and target_side not in NO_CONTEXT_DIRECTIVES:
                continue
            if active and all(k in views for k in active):
                bindings.bind(n, (callee,))
        external = {}
        if qualified:
            # В справочнике экспорта известны только виды полной проверки конфигурации.
            checked = "".join(k for k in active if k in config.modes)
            external = metadata_results(body, nodes, config, symbols, checked, bindings)
        if services:
            for n in nodes:
                if isinstance(n, bsl_parser.New):
                    name, count = _service_constructor(n)
                    if service := services.get(name.lower()):
                        external[id(n)] = service.name
                        if message := service.constructor_error(count):
                            out.append(Diagnostic(*n.name_position, "B021", message))

        def assigned_type(expr, state, active=active, external=external):
            return _literal_type(expr) or member_type(expr, state, returns, active, external)

        statements = {id(n.expr) for n in nodes if isinstance(n, bsl_parser.CallStmt)}
        # Метки и неразделённые ветки препроцессора могут обойти присваивание.
        # Только для такого потока оставляем проверку согласия записей всей области.
        fallback = any(isinstance(n, (bsl_parser.Goto, bsl_parser.Label, bsl_parser.Pre)) for n in nodes)
        tracked = set()
        dependents = {}
        reached = None
        for n in nodes:
            if isinstance(n, bsl_parser.Assign) and isinstance(n.target, bsl_parser.Name):
                key = n.target.name.lower()
                if not symbols.may_alias(key):
                    source, chain = member_chain(n.value, external)
                    if not fallback:
                        tracked.add(key)
                        if chain and isinstance(source, bsl_parser.Name):
                            dependents.setdefault(source.name.lower(), set()).add(key)
                        continue
                    t = assigned_type(n.value, {})
                    if chain or key in symbols.params or t in QUERY_TYPES:
                        t = None
                    types[key] = t if types.get(key, t) == t else None
            elif fallback and isinstance(n, (bsl_parser.ForEach, bsl_parser.ForTo)):
                types[n.var.lower()] = None
            elif isinstance(n, bsl_parser.Execute) or isinstance(n, bsl_parser.Call) and n.name.lower() in EVALUATE_WORDS:
                types.clear()
                break
            elif fallback and isinstance(n, (bsl_parser.Call, bsl_parser.Method)):
                for name in bindings.written_names(n):
                    types[name] = None
        else:
            if not fallback:
                facts, reached = _guarded_receivers(body, nodes, symbols, bindings, tracked, dependents, assigned_type)
                external.update(facts)
        for n in nodes:
            if not isinstance(n, (bsl_parser.Method, bsl_parser.Prop)):
                continue
            if reached is not None and id(n) not in reached:
                continue
            t = receiver_type(member_type(n.obj, types, returns, active, external))
            if t in ("Число", "Строка", "Булево", "Дата"):
                add(n, f"Значение не является значением объектного типа ({n.name}): здесь {t}")
                continue
            service = services.get(t.lower()) if t and services else None
            info = service.members if service else platform_members().get(t or "")
            if isinstance(n, bsl_parser.Method):
                if info is None:
                    continue
                key = n.name.lower()
                if key not in info.methods:
                    if info.methods_complete:
                        add(n, f"Метод объекта не обнаружен ({n.name}): у значения типа {t} такого метода нет — "
                               "1С сообщит при выполнении")
                    continue
                _, lo, hi, is_func = info.methods[key]
                if not is_func and id(n) not in statements:
                    add(n, f"Обращение к процедуре объекта как к функции ({n.name}): метод типа {t} не "
                           "возвращает значение — 1С сообщит при выполнении")
                if len(n.args) > hi:
                    add(n, f"Слишком много фактических параметров ({n.name}): у метода типа {t} не больше "
                           f"{hi}, передано {len(n.args)} — 1С сообщит при выполнении")
                elif len(n.args) < lo:
                    add(n, f"Недостаточно фактических параметров ({n.name}): у метода типа {t} не меньше "
                           f"{lo}, передано {len(n.args)} — 1С сообщит при выполнении")
            elif info is not None and info.missing_property(n.name):
                add(n, f"Поле объекта не обнаружено ({n.name}): у значения типа {t} такого свойства нет — "
                        "1С сообщит при выполнении")
    return out
