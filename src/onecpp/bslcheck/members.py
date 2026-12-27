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
from ..bsl_results import member_type, query_chain, returned_types
from ..context import DEFAULT_METHOD_DIRECTIVES, NO_CONTEXT_DIRECTIVES, ModuleKind, method_views
from ..lexer import EVALUATE_WORDS
from ..metadata_flow import metadata_results, written_arguments
from ..metadata_types import METADATA_ROOTS
from ..platform_data import QUERY_TYPES, platform_members, platform_type_names, preserves_args
from .diagnostics import Diagnostic

if TYPE_CHECKING:
    from ..bsl_views import PreprocLine


def _branch_fact(cond, previous, outer):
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
            and isinstance(cond.args[1], bsl_parser.Name) and cond.args[1].name.lower() not in outer
            and isinstance(previous, bsl_parser.Assign) and isinstance(previous.target, bsl_parser.Name)
            and previous.target.name.lower() == cond.obj.name.lower() and cond.obj.name.lower() not in outer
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


def _guarded_receivers(body, nodes, outer, own, queries, dependents, assigned_type):
    """Тип получателя в точке обращения. Переход на метку может обойти проверку."""
    b = bsl_parser
    # В резервном потоке Pre разделяет несовместимые пути. Их нельзя обходить как один блок.
    if not queries and not any(isinstance(n, (b.If, b.ForTo)) for n in nodes):
        return {}
    if any(isinstance(n, (b.Goto, b.Label, b.Pre)) for n in nodes):
        return {}
    facts = {}

    def forget(state, key):
        # Смена источника снимает уточнение по всей цепочке запроса на этом пути.
        pending = [key]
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
                if isinstance(n, b.Call) and n.name.lower() not in own and preserves_args(n.name):
                    continue
                calls.append(n)
                for arg in written_arguments(n, own):
                    for x in _bsl_byref_names(arg):
                        forget(state, x.name.lower())
        for use in uses:
            key = use.obj.name.lower()
            if key in state and (key not in outer or all(call is use for call in calls)):
                facts[id(use.obj)] = state[key]
        if calls:
            written.update(outer.intersection(state))
        for key in written:
            forget(state, key)

    def visit(block, state):
        for i, stmt in enumerate(block):
            if isinstance(stmt, b.If):
                paths = []
                for j, (cond, branch, _, _) in enumerate(stmt.branches):
                    inspect(cond, state)
                    yes = state.copy()
                    key, t = _branch_fact(cond, block[i - 1] if i and not j else None, outer)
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
                    if (key not in outer or key in state) and _literal_type(stmt.start) == "Число":
                        state[key] = "Число"
                    else:
                        forget(state, key)
                    inspect(stmt.stop, state)
                    forget(state, key)
                # Повторный вход и выход возможны после любой итерации.
                inspect(stmt.body, state, writes_only=True)
                visit(stmt.body, state.copy())
            else:
                if isinstance(stmt, b.Assign) and isinstance(stmt.target, b.Name):
                    key = stmt.target.name.lower()
                    inspect(stmt.value, state)
                    t = assigned_type(stmt.value, state) if key in queries else None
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


def _bsl_byref_names(arg):
    """Только переменная сама аргументом или ветками ?: — не любое имя внутри вычисления."""
    stack = [arg]
    while stack:
        node = stack.pop()
        if isinstance(node, bsl_parser.Name):
            yield node
        elif isinstance(node, bsl_parser.Tern):
            stack.extend((node.other, node.then))


_LITERAL_TYPES = {"str": "Строка", "num": "Число", "true": "Булево", "false": "Булево", "date": "Дата"}


def _literal_type(value):
    if isinstance(value, bsl_parser.Lit):
        return _LITERAL_TYPES.get(value.kind)
    if (isinstance(value, bsl_parser.Un) and value.op in ("+", "-")
            and isinstance(value.operand, bsl_parser.Lit) and value.operand.kind == "num"):
        return "Число"
    return None


def _member_rules(toks: list[Tok], kind: ModuleKind, modes: str, *, config=None, pre: tuple[PreprocLine, ...] = ()
                  ) -> list[Diagnostic]:
    """B018 по AST BSL. Для цепочки запроса нужен тип в точке чтения, для прочих локальных
    значений обычно требуется согласие всех записей. У реквизита тип может задать сама схема."""
    type_names = platform_type_names()
    # Не разбираем каждый модуль с литералами. Достаточно совпадения имени
    # слева от «=» и перед точкой, область и правую часть проверим на дереве.
    receivers = {t.low for t, dot in pairwise(toks) if dot.text == "." and t.kind == "ident"}
    candidates = [t.line for t, name in pairwise(toks)
                  if t.low in ("новый", "new") and name.low in type_names or t.low in ("типзнч", "typeof")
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
    returns = {} if pre else returned_types(items, kind, modes, default)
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
    own = {method.name.lower() for method, _ in bodies}
    bodies.append((None, [item for item in items if not isinstance(item, (bsl_parser.MethodDecl, bsl_parser.Var))]))
    for method, body in bodies:
        side, active = None, modes
        params = set()
        if method is not None:
            i = bisect_left(candidates, method.line)
            if not returns and (i == len(candidates) or candidates[i] > method.end):
                continue
            params = {p.name.lower() for p in method.params}
            if kind.directives or kind.contexts is not None or kind.modes is not None:
                side = compile_side(method.directives, default)
                active = method_views(side, modes, kind.directives, command=kind.command)
                if not active:
                    continue
        local = {name.lower() for item in body if isinstance(item, bsl_parser.Var) for name, _ in item.names}
        if config is not None:
            params.update(config.app_vars_for(set(active)) - local)
        if not kind.directives or side not in NO_CONTEXT_DIRECTIVES:
            visible = {name for name, scopes in module_vars.items()
                       if scopes and (side == "наклиентенасервере" or not scopes.isdisjoint(active))}
            params.update((visible | kind.attrs) - local)
        types: dict[str, str | None] = {}
        nodes = list(bsl_parser.nodes(body))
        by_value = {p.name.lower() for p in method.params if p.by_val} if method else set()
        external = {}
        if qualified:
            # В справочнике экспорта известны только виды полной проверки конфигурации.
            checked = "".join(k for k in active if k in config.modes)
            shadow = {p.name.lower() for p in method.params} if method else set()
            shadow.update(module_vars)
            shadow.update(local)
            external.update(metadata_results(body, nodes, config, shadow, checked, own, local=local | by_value))
            hidden = params | shadow
            hidden.update(n.target.name.lower() for n in nodes
                          if isinstance(n, bsl_parser.Assign) and isinstance(n.target, bsl_parser.Name))
            hidden.update(n.var.lower() for n in nodes if isinstance(n, (bsl_parser.ForEach, bsl_parser.ForTo)))
            hidden.update(x.name.lower() for call in nodes if isinstance(call, (bsl_parser.Call, bsl_parser.Method))
                          for arg in written_arguments(call, own) for x in _bsl_byref_names(arg))
            for n in nodes:
                if isinstance(n, bsl_parser.Method) and isinstance(n.obj, bsl_parser.Name):
                    mod = n.obj.name.lower()
                    if mod not in hidden and mod in config.config_names:
                        result = config.common_result(mod, n.name.lower(), len(n.args), checked)
                        if result:
                            external[id(n)] = result

        def assigned_type(expr, state, active=active, external=external):
            return _literal_type(expr) or member_type(expr, state, returns, active, external)

        statements = {id(n.expr) for n in nodes if isinstance(n, bsl_parser.CallStmt)}
        queries = set()
        dependents = {}
        for n in nodes:
            if isinstance(n, bsl_parser.Assign) and isinstance(n.target, bsl_parser.Name):
                key = n.target.name.lower()
                if key not in params:
                    # Наличие присваивания на каждом пути проверит обход веток.
                    source, chain = query_chain(n.value, external)
                    if chain:
                        queries.add(key)
                        if isinstance(source, bsl_parser.Name):
                            dependents.setdefault(source.name.lower(), set()).add(key)
                        continue
                    t = assigned_type(n.value, {})
                    if t in QUERY_TYPES:
                        queries.add(key)
                    types[key] = t if types.get(key, t) == t else None
            elif isinstance(n, (bsl_parser.ForEach, bsl_parser.ForTo)):
                types[n.var.lower()] = None
            elif isinstance(n, bsl_parser.Execute) or isinstance(n, bsl_parser.Call) and n.name.lower() in EVALUATE_WORDS:
                types.clear()
                break
            elif isinstance(n, (bsl_parser.Call, bsl_parser.Method)):
                for arg in written_arguments(n, own):
                    for x in _bsl_byref_names(arg):
                        types[x.name.lower()] = None
        else:
            # Не восстанавливаем из будущих записей ни результат, ни сам запрос.
            for key in queries:
                types.pop(key, None)
            external.update(_guarded_receivers(body, nodes, params - by_value, own, queries, dependents, assigned_type))
        for n in nodes:
            if not isinstance(n, (bsl_parser.Method, bsl_parser.Prop)):
                continue
            t = member_type(n.obj, types, returns, active, external)
            if t in ("Число", "Строка", "Булево", "Дата"):
                add(n, f"Значение не является значением объектного типа ({n.name}): здесь {t}")
                continue
            info = platform_members().get(t or "")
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
