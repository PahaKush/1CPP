# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Опциональные проверки дорогих операций и контекста 1С."""

from ..ast_utils import LOOPS, eval_touched, walk
from ..context import NO_CONTEXT_DIRECTIVES
from ..nodes import AugAssign, BinOp, CForStmt, FuncCall, MethodCall, VarRef, WhileStmt
from ..paths import first_iteration
from ..platform_data import FUNCTION_RESULT_TYPES, QUERY_EXECUTE_METHODS
from ..semantic import form_side
from .common import literal_number

_SERVER = {"насервере", "насерверебезконтекста"}
_FORM = {"этаформа", "thisform", "объект", "object", "элементы", "items", "параметры", "parameters",
         "этотобъект", "thisobject", "команды", "commands", "модифицированность", "modified"}
_MODAL = {"вопрос", "doquerybox", "предупреждение", "warning", "открытьформумодально",
          "openformmodal", "openformmodally"}
_WRITE = {"обработкапроведения", "posting", "передзаписью", "beforewrite", "призаписи", "onwrite"}
_READ = {"найтипокоду", "найтипонаименованию", "получитьобъект", "findbycode", "findbydescription", "getobject"}


def _repeated(nodes, flow):
    repeated, skipped = set(), set()
    for loop in nodes:
        if not isinstance(loop, LOOPS) or id(loop) in skipped:
            continue
        first = first_iteration(loop)
        if first is False:
            skipped.update(id(n) for n in walk(loop.body))
            if isinstance(loop, CForStmt):
                skipped.update(id(n) for n in walk(loop.step))
            continue
        if id(loop) in repeated:
            continue
        # Один проход внутреннего цикла всё равно повторяется вместе с внешним.
        once = first is True and flow.iteration_count(loop) == 1
        parts = [] if once else [loop.body]
        if isinstance(loop, (CForStmt, WhileStmt)):
            parts.append(loop.cond)
        if isinstance(loop, CForStmt) and not once:
            parts.append(loop.step)
        repeated.update(id(n) for n in walk(parts))
    return repeated - skipped


def _needs_context(a, scope, ctx, flow):
    if flow.skip and not (ctx and ctx.complete):
        return True  # Неизвестное имя может оказаться реквизитом формы.
    fields = (_FORM | scope.visible_module | (ctx.own_vars if ctx else set())) - scope.shadow
    for node in scope.nodes:
        if isinstance(node, VarRef) and node.name.lower() in fields:
            return True
        if isinstance(node, FuncCall):
            if eval_touched(node) != frozenset():
                return True
            if a.user_method(node):
                if any(form_side(m) not in NO_CONTEXT_DIRECTIVES for m in a.bound[id(node)]):
                    return True
            else:
                if node.name.lower() not in FUNCTION_RESULT_TYPES and node.name.lower() not in {"сообщить", "message"}:
                    return True
    return False


def _form_rules(a, scope, ctx, side, flow):
    method = scope.method
    if side == "наклиентенасервере":
        a.add("W706", method, "проверьте необходимость &НаКлиентеНаСервере и доступ к контексту формы")
    if side not in _SERVER or method.name.lower() in a.handlers:
        return
    if side == "насервере" and not _needs_context(a, scope, ctx, flow):
        a.add("W704", method, "явных обращений к форме нет. Проверьте возможность &НаСервереБезКонтекста")
    key = method.name.lower()
    effects = a.effects[key]
    mutated = effects["mutates_pos"]
    if mutated and flow.read_types and len(a.variants[key]) == 1:
        # Уточнение по месту чтения не меняет консервативные эффекты для других методов.
        direct = a.mutated_objects(scope.body, scope.params, reads=flow.read_types)
        mutated = {i for i, p in enumerate(method.params) if p.name.lower() in direct}
        mutated.update(a.shared_mutations(key))
    changed = effects["writes_pos"] | mutated
    for i, p in enumerate(method.params):
        if not p.by_val and i not in changed:
            a.add("W705", p, f"серверный метод не меняет {p.name}. Проверьте возможность передачи с Знач")


def performance_rules(a, scope, types, flow):
    def kind(e):
        return flow.read_types.get(id(e)) or a.expr_type(e, types, reads=flow.read_types)

    def server_call(callee):
        if ctx and callee.origin and callee.origin[0].lower() in ctx.server_calls:
            return True
        owner = a.context_of(callee)
        split = owner.directives_split if owner else a.form
        return split and form_side(callee) in _SERVER

    m = scope.method
    ctx = a.context_of(m)
    form = ctx.form if ctx else a.form
    side = None
    if m and (form or m.directive):
        side = form_side(m)
    client = side == "наклиенте" or (not side and ctx and ctx.modes and set(ctx.modes) <= set("TW"))
    if m and form:
        _form_rules(a, scope, ctx, side, flow)
    repeated = _repeated(scope.nodes, flow)
    name = (m.origin[1] if m.origin else m.name).lower() if m else ""
    writing = name in _WRITE and (not ctx or ctx.kind in ("", "ObjectModule", "RecordSetModule"))
    for n in scope.nodes:
        if isinstance(n, (BinOp, AugAssign)) and n.op in ("+", "-"):
            left, right = (n.left, n.right) if isinstance(n, BinOp) else (n.target, n.expr)
            if literal_number(right) == 1 and kind(left) == "Дата":
                a.add("W707", n, "единица в арифметике дат означает секунду")
        if isinstance(n, FuncCall):
            key = n.name.lower()
            if method := a.user_method(n):
                if client and id(n) in repeated and all(server_call(c) for c in a.bound[id(n)]):
                    a.add("W701", n, f"вызов сервера {method.display_name(n.name)} в цикле")
            elif client and key in ("текущаядата", "currentdate"):
                a.add("W708", n, "ТекущаяДата на клиенте зависит от часов пользователя")
            elif client and key in _MODAL:
                a.add("W710", n, f"синхронный диалог {n.name} в клиентском коде")
            elif writing and key in ("записать", "write"):
                a.add("W709", n, "повторная запись из обработчика записи объекта")
        if not isinstance(n, MethodCall):
            continue
        key = n.method.lower()
        base = n.obj.name.lower() if isinstance(n.obj, VarRef) else ""
        if writing and key in ("записать", "write") and base in ("этотобъект", "thisobject") and base not in scope.shadow:
            a.add("W709", n, "повторная запись этого объекта из обработчика записи")
        if id(n) not in repeated:
            continue
        if client and ctx and base in ctx.server_calls and base not in scope.shadow | scope.visible_module:
            a.add("W701", n, f"вызов сервера {n.obj.name}.{n.method} в цикле")
        elif key in QUERY_EXECUTE_METHODS and kind(n.obj) == "Запрос":
            a.add("W702", n, "выполнение запроса в цикле")
        elif key in _READ:
            a.add("W703", n, f"проверьте стоимость {n.method} в цикле")
