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
from ..bsl_results import member_type, method_index, query_chain, returned_types
from ..context import DEFAULT_METHOD_DIRECTIVES, NO_CONTEXT_DIRECTIVES, ModuleKind, method_views
from ..lexer import EVALUATE_WORDS
from ..metadata_flow import CallBindings, metadata_results
from ..metadata_types import METADATA_ROOTS
from ..platform_data import QUERY_TYPES, platform_members, platform_type_names, preserves_args
from ..symbols import Symbols
from .diagnostics import Diagnostic

if TYPE_CHECKING:
    from ..bsl_views import PreprocLine


def _branch_fact(cond, previous, symbols):
    if isinstance(cond, bsl_parser.Bin) and cond.op in ("=", "<>"):
        for value, name in ((cond.left, cond.right), (cond.right, cond.left)):
            if (isinstance(value, bsl_parser.Call) and value.name.lower() in ("типзнч", "typeof")
                    and len(value.args) == 1 and isinstance(value.args[0], bsl_parser.Name)
                    and isinstance(name, bsl_parser.Call) and name.name.lower() in ("тип", "type")
                    and len(name.args) == 1 and isinstance(name.args[0], bsl_parser.Lit) and name.args[0].kind == "str"):
                return value.args[0].name.lower(), platform_type_names().get(name.args[0].text.lower())
    # Только что созданная локальная структура. Между конструктором и проверкой нет вызовов или записей.
    if (isinstance(cond, bsl_parser.Method) and cond.name.lower() in ("свойство", "property")
            and isinstance(cond.obj, bsl_parser.Name) and len(cond.args) == 2
            and isinstance(cond.args[0], bsl_parser.Lit) and cond.args[0].kind == "str"
            and isinstance(cond.args[1], bsl_parser.Name) and not symbols.may_alias(cond.args[1].name)
            and isinstance(previous, bsl_parser.Assign) and isinstance(previous.target, bsl_parser.Name)
            and previous.target.name.lower() == cond.obj.name.lower() and not symbols.may_alias(cond.obj.name)
            and isinstance(previous.value, bsl_parser.New)
            and (previous.value.type_name or "").lower() in ("структура", "structure")):
        args = previous.value.args or []
        if args and isinstance(args[0], bsl_parser.Lit) and args[0].kind == "str":
            keys = [key.strip().lower() for key in args[0].text.split(",")]
            key = cond.args[0].text.strip().lower()
            if keys.count(key) == 1 and len(args) == len(keys) + 1:
                return cond.args[1].name.lower(), member_type(args[1 + keys.index(key)], {}, {}, "")
    return None, None


def _shared_types(paths):
    """На выход влияют только пути, по которым исполнение продолжается."""
    live = [path for path in paths if path is not None]
    if not live:
        return None
    return {key: t for key, t in live[0].items() if all(path.get(key) == t for path in live[1:])}


def _guarded_receivers(body, nodes, symbols: Symbols, bindings, tracked, dependents, assigned_type):
    """Тип получателя в точке обращения. Переход на метку может обойти проверку."""
    b = bsl_parser
    if not tracked and not any(isinstance(n, (b.If, b.ForTo)) for n in nodes):
        return {}
    facts = {}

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
        if not state:
            return
        # До вызова могли отработать аргументы. Не полагаемся на порядок вычисления
        # частей выражения, если хотя бы одна из них способна заменить ячейку.
        calls = []
        uses = []
        written = set()
        for n in b.nodes(expr):
            if isinstance(n, b.Assign) and isinstance(n.target, b.Name):
                written.add(n.target.name.lower())
            elif isinstance(n, (b.ForEach, b.ForTo)):
                written.add(n.var.lower())
            if not writes_only and isinstance(n, (b.Method, b.Prop)) and isinstance(n.obj, b.Name):
                uses.append(n)
            if isinstance(n, (b.Call, b.Method, b.New, b.Await)):
                if isinstance(n, b.Call) and n.name.lower() not in bindings.own and preserves_args(n.name):
                    continue
                calls.append(n)
        for call in calls:
            # Вложенный вызов или предыдущая итерация могут заменить сам получатель.
            kind = None
            if not writes_only and len(calls) == 1 and isinstance(call, b.Method) and call.args:
                kind = assigned_type(call.obj, state)
            for name in bindings.written_names(call, kind):
                forget(state, name)
        for use in uses:
            key = use.obj.name.lower()
            if key in state and (not symbols.may_alias(key) or all(call is use for call in calls)):
                facts[id(use.obj)] = state[key]
        if calls:
            written.update(key for key in state if symbols.may_alias(key))
        for key in written:
            forget(state, key)

    def visit(block, state):
        for i, stmt in enumerate(block):
            if isinstance(stmt, b.If):
                paths = []
                for j, (cond, branch, _, _) in enumerate(stmt.branches):
                    inspect(cond, state)
                    yes = state.copy()
                    key, t = _branch_fact(cond, block[i - 1] if i and not j else None, symbols)
                    if t:
                        if isinstance(cond, b.Bin) and cond.op == "<>":
                            state[key] = t
                        else:
                            yes[key] = t
                    paths.append(visit(branch, yes))
                paths.append(visit(stmt.else_body or (), state))
                state = _shared_types(paths)
            elif isinstance(stmt, b.Try):
                # Исключение возможно после любой записи в теле.
                failure = state.copy()
                inspect(stmt.body, failure, writes_only=True)
                state = _shared_types([visit(stmt.body, state), visit(stmt.handler, failure)])
            elif isinstance(stmt, (b.While, b.ForEach, b.ForTo)):
                # Первый раз заголовок вычисляется до возможных записей в теле.
                if isinstance(stmt, b.While):
                    inspect(stmt.cond, state)
                elif isinstance(stmt, b.ForEach):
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
                    inspect(stmt.value, state)
                    t = assigned_type(stmt.value, state) if key in tracked else None
                    forget(state, key)
                    if t:
                        state[key] = t
                else:
                    inspect(stmt, state)
                if isinstance(stmt, (b.Return, b.Raise, b.Break, b.Continue)):
                    return None
            if state is None:
                break
        return state

    visit(body, {})
    return facts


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
    returns = {} if pre else returned_types(items, kind, own)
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
        params = {p.name.lower(): p for p in method.params} if method else {}
        local = frozenset(name.lower() for item in body if isinstance(item, bsl_parser.Var) for name, _ in item.names)
        outer = config.app_vars_for(set(active)) if config is not None else frozenset()
        visible = frozenset()
        if not kind.directives or side not in NO_CONTEXT_DIRECTIVES:
            visible = frozenset(name for name, scopes in module_vars.items()
                                if side == "наклиентенасервере" or not scopes.isdisjoint(active))
            outer = outer | kind.attrs
        symbols = Symbols(params, local, visible, outer)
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
        for n in nodes:
            if isinstance(n, bsl_parser.Assign) and isinstance(n.target, bsl_parser.Name):
                key = n.target.name.lower()
                if not symbols.may_alias(key):
                    source, chain = query_chain(n.value, external)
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
                external.update(_guarded_receivers(body, nodes, symbols, bindings, tracked, dependents, assigned_type))
        for n in nodes:
            if not isinstance(n, (bsl_parser.Method, bsl_parser.Prop)):
                continue
            t = member_type(n.obj, types, returns, active, external)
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
