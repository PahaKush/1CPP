# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Дополнительные проверки достижимых путей (--audit)."""

from __future__ import annotations

import re
from collections import defaultdict

from ..ast_utils import CALLS, has_statements, walk
from ..bsl_lexer import tokenize
from ..lexer import EVALUATE_WORDS, EXECUTE_WORDS
from ..nodes import (
    ACCESSES,
    ASSIGNMENTS,
    AssignStmt,
    AugAssign,
    BinOp,
    FuncCall,
    IfStmt,
    MethodCall,
    NewObj,
    Node,
    StringLit,
    SwitchStmt,
    Ternary,
    TryStmt,
    UnaryOp,
    VarRef,
)
from ..platform_data import method_argument_outputs, platform_type_names
from .common import expr_key

# Факты о значении должны быть верны на всех путях. Для транзакции достаточно
# одного пути. Глубина меняется только явными вызовами в этом методе.
UNREACHABLE = ("недостижимо для аудита",)
EMPTY, USED, TX = "пустое значение", "разыменовано", "открытая транзакция"
_DYNAMIC = EXECUTE_WORDS | EVALUATE_WORDS
_BEGIN = {"начатьтранзакцию", "begintransaction"}
_CLOSE = {"зафиксироватьтранзакцию", "committransaction", "отменитьтранзакцию", "rollbacktransaction"}


EXTERNAL, CONSTANT = "внешний текст", "постоянная строка"
KIND = "тип значения"
UNDEF = "Неопределено"


def merged_kinds(live, common):
    """Объединяем только конкретный тип и Неопределено. Отсутствие факта означает произвольный тип."""
    changed = [{x[1]: x[2] for x in state - common if isinstance(x, tuple) and x[0] == KIND}
               for state in live]
    for name in set.intersection(*(set(d) for d in changed)):
        kinds = frozenset().union(*(d[name] for d in changed))
        if len(kinds - {UNDEF}) == 1:
            yield KIND, name, kinds


def known_kinds(state, name):
    return next((x[2] for x in state if isinstance(x, tuple) and x[:2] == (KIND, name)), frozenset())


def narrow(a, e, name, yes, no):
    eq, ne = (yes, no) if e.op == "==" else (no, yes)
    calls = [v for v in (e.left, e.right) if isinstance(v, FuncCall)]
    kind = UNDEF
    if calls:
        if any(a.user_method(v) for v in calls) or len(calls) != 2:
            return yes, no
        label = next(v for v in calls if v.name.lower() in ("тип", "type")).args[0].value.lower()
        basic = {v.lower(): v for v in ("Число", "Строка", "Дата", "Булево", UNDEF)}
        kind = platform_type_names().get(label) or basic.get(label) or {
            "number": "Число", "string": "Строка", "date": "Дата", "boolean": "Булево", "undefined": UNDEF
        }.get(label)
    if kind:
        old = known_kinds(eq, name)
        remove = {(KIND, name, old)}
        eq = (eq - remove) | {(KIND, name, frozenset({kind}))}
        if kind in old:
            ne -= remove
            if len(old) > 1:
                ne |= {(KIND, name, old - {kind})}
    return (eq, ne) if e.op == "==" else (ne, eq)


def depths(state):
    """(TX, глубина, условие или None). Достаточно одного возможного пути."""
    return {x for x in state or () if isinstance(x, tuple) and x[0] == TX}


class Audit:
    def __init__(self, analyzer, types):
        self.a = analyzer
        self.types = types
        self.property_results = {}
        self.counters = []
        self.handlers = []

    def property_guard(self, prev, stmt, scope):
        """С.Свойство сразу после создания локальной структуры, как для B018."""
        if not (isinstance(stmt, IfStmt) and isinstance(prev, AssignStmt) and isinstance(prev.target, VarRef)
                and isinstance(prev.expr, NewObj) and prev.expr.type_name.lower() in ("структура", "structure")
                and prev.expr.args and isinstance(prev.expr.args[0], StringLit)):
            return
        cond = stmt.branches[0][0]
        if not (isinstance(cond, MethodCall) and cond.method.lower() in ("свойство", "property")
                and isinstance(cond.obj, VarRef) and cond.obj.name.lower() == prev.target.name.lower()
                and scope.is_local(cond.obj.name.lower()) and len(cond.args) == 2
                and isinstance(cond.args[0], StringLit) and isinstance(cond.args[1], VarRef)
                and scope.is_local(cond.args[1].name.lower())):
            return
        keys = [v.strip().lower() for v in prev.expr.args[0].value.split(",")]
        key = cond.args[0].value.lower()
        if keys.count(key) == 1 and len(prev.expr.args) == len(keys) + 1:
            kind = self.a.expr_type(prev.expr.args[1 + keys.index(key)], {})
            if kind:
                self.property_results[id(cond)] = cond.args[1].name.lower(), kind

    def statement(self, stmt):
        if self.counters and isinstance(stmt, ASSIGNMENTS):
            self.check_write(stmt.target)

    def check_write(self, target):
        if isinstance(target, VarRef) and target.name.lower() in self.counters:
            self.a.add("W603", target, f"изменение счётчика диапазона {target.name} в теле цикла")

    def raise_point(self, state, node=None):
        if UNREACHABLE in state:
            return
        if self.handlers:
            if self.handlers[-1] is None:
                self.handlers[-1] = set()
            self.handlers[-1].update(depths(state))
        elif node and depths(state):
            self.a.add("W607", node, "исключение покидает метод без явной отмены транзакции")

    @staticmethod
    def text_source(e, state):
        if isinstance(e, StringLit):
            return CONSTANT
        if isinstance(e, VarRef):
            return next((tag for tag in (EXTERNAL, CONSTANT) if (tag, e.name.lower()) in state), None)
        if isinstance(e, (BinOp, AugAssign)) and e.op == "+":
            left, right = (e.target, e.expr) if isinstance(e, AugAssign) else (e.left, e.right)
            parts = {Audit.text_source(arg, state) for arg in (left, right)}
            if EXTERNAL in parts:
                return EXTERNAL
            return CONSTANT if parts == {CONSTANT} else None
        if isinstance(e, AugAssign):
            return None
        if any(isinstance(v, VarRef) and (EXTERNAL, v.name.lower()) in state for v in walk(e)):
            return EXTERNAL
        return None

    def expression(self, e, state):
        if (isinstance(e, FuncCall) and e.args and e.name.lower() in _DYNAMIC
                and not self.a.user_method(e)):
            origin = self.text_source(e.args[0], state)
            if origin == EXTERNAL:
                self.a.add("W613", e, f"{e.name} получает текст из параметра экспорта или обработчика")
            elif origin != CONSTANT:
                self.a.add("W614", e, f"{e.name} получает вычисляемый текст. Проверьте происхождение строки")
        if self.handlers and isinstance(e, (*CALLS, *ACCESSES, BinOp, UnaryOp, Ternary)):
            self.raise_point(state)
        if self.counters:
            if isinstance(e, FuncCall):
                for arg in self.a.out_args(e):
                    self.check_write(arg)
            elif isinstance(e, MethodCall):
                kind = self.a.expr_type(e.obj, self.types)
                if method_argument_outputs(kind, e.method):
                    for arg in self.a.overwritten(e, self.types):
                        self.check_write(arg)
        if isinstance(e, (*ACCESSES, MethodCall)) and isinstance(e.obj, VarRef):
            name = e.obj.name.lower()
            if (EMPTY, name) in state:
                self.a.add("W604", e.obj, f"обращение к {e.obj.name} в ветке, где значение равно Неопределено")
            return state | {(USED, name)}
        return state

    def transaction(self, expr, state):
        if UNREACHABLE in state or not isinstance(expr, FuncCall):
            return state
        key = self.a.platform_calls.get(id(expr))
        if key in _BEGIN:
            if self.handlers:
                self.a.add("W606", expr, "НачатьТранзакцию внутри Попытки. Если вход не удастся, отменять будет нечего")
            old = depths(state)
            opened = {(TX, d + 1, guard) for _, d, guard in old}
            # Ветка, где прежнего условного входа не было, тоже открывает транзакцию.
            if not any(guard is None for _, _, guard in old):
                opened.add((TX, 1, None))
            return (state - old) | opened
        if key in _CLOSE:
            old = depths(state)
            return (state - old) | {(TX, d - 1, guard) for _, d, guard in old if d > 1}
        return state

    @staticmethod
    def repeat_transactions(before, after, count):
        """Постоянное изменение глубины на прямом пути без ветвления."""
        old, new = depths(before), depths(after)
        if any(guard is not None for _, _, guard in old | new):
            return after
        start = max((d for _, d, _ in old), default=0)
        end = max((d for _, d, _ in new), default=0)
        total = start + (end - start) * count
        return (after - new) | ({(TX, total, None)} if total > 0 else set())

    def exit(self, node, state):
        if UNREACHABLE not in state and depths(state):
            self.a.add("W605", node, "возможен выход без явной фиксации или отмены транзакции в этом методе")


def handler_node(s):
    return Node(line=s.handler_position[0], col=s.handler_position[1]) if s.handler_position[0] else s


def audit_scope(a, scope, flow, end):
    m = scope.method
    if end is not None and UNREACHABLE not in end and m and m.is_func:
        a.add("W601", m, f"возможен выход из функции {m.name} без Возврат. Результат будет Неопределено")
    if end is not None and UNREACHABLE not in end and (m or scope.body):
        flow.audit.exit(m or scope.body[-1], end)
    for s in scope.nodes:
        if isinstance(s, SwitchStmt):
            bodies = {}
            for body in [b for _, b in s.cases] + [s.default_body]:
                if not body:
                    continue
                key = expr_key(body)
                if key in bodies:
                    a.add("W610", body[0], f"тело ветки Выбор повторяет строку {bodies[key]}")
                else:
                    bodies[key] = body[0].line
        if (isinstance(s, BinOp) and s.op in ("-", "/", "%") and isinstance(s.left, VarRef)
                and isinstance(s.right, VarRef) and s.left.name.lower() == s.right.name.lower()):
            caveat = ". Учитывайте деление на ноль" if s.op != "-" else ""
            a.add("W611", s, f"слева и справа от {s.op} одна переменная {s.left.name}{caveat}")
        if isinstance(s, TryStmt) and not s.explained and not has_statements(s.handler):
            a.add("W602", handler_node(s), "пустое Исключение. Обработайте ошибку или поясните её пропуск")


def _unknown_execution(call):
    if call.name.lower() not in _DYNAMIC:
        return False
    if len(call.args) != 1 or not isinstance(call.args[0], StringLit):
        return True
    # У простого Выполнить("...") имена известны, даже если эффекты записи неизвестны.
    # Вложенный вызов может получить произвольный код. Методы после точки и комментарии пропускаем.
    tokens, _ = tokenize(call.args[0].value)
    return any(t.low in _DYNAMIC and (i == 0 or tokens[i - 1].text != ".") for i, t in enumerate(tokens))


def audit_private(a):
    """Только статическая оценка. Строковые ссылки, события и неизвестное выполнение сохраняют имена."""
    def owner(m):
        # В склейке каждый исходный модуль имеет свою область закрытых имён.
        return m.origin[0] if m and m.origin else None

    calls = set(a.handlers)
    reads = set()
    words = defaultdict(set)
    unknown = set()
    for scope in a.scopes():
        module = owner(scope.method)
        for n in scope.nodes:
            if isinstance(n, StringLit):
                words[module].update(re.findall(r"\w+", n.value.lower()))
            if isinstance(n, VarRef) and id(n) not in scope.assignment_targets:
                reads.add(n.name.lower())
            if isinstance(n, FuncCall):
                if _unknown_execution(n):
                    unknown.add(module)
                calls.update(m.name.lower() for m in a.bound.get(id(n), ()) if m is not scope.method)
    for m in a.module.methods:
        module = owner(m)
        if module in unknown:
            continue
        name = m.origin[1] if m.origin else m.name
        if name.lower().startswith("тест_") or name.lower() in {
            "лаб", "обработкапроведения", "обработкаудаленияпроведения", "posting", "undoposting"
        }:
            continue
        if not (m.export or m.extension or m.name.lower() in calls or name.lower() in words[module]):
            a.add("W608", m, f"у закрытого метода {name} нет статических вызовов из других методов")
    if None in unknown:
        return
    used = reads | words[None]
    for decl in a.module.variables:
        for i, (name, export) in enumerate(decl.names):
            if not export and name.lower() not in used:
                line, col = decl.name_positions[i] if i < len(decl.name_positions) else (decl.line, decl.col)
                a.add("W609", Node(line=line, col=col), f"закрытая переменная модуля {name} нигде не читается")
