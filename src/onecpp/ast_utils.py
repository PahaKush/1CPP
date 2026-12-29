# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Примитивы дерева 1C++ — нижний слой над nodes: обход, перестройка, узлы-вызовы, что трогает Выполнить и Вычислить,
директивы компиляции."""

from __future__ import annotations

from dataclasses import fields, replace

from .errors import CompileError, too_deep
from .lexer import BUILTIN_EXPRESSION_ONLY, EVALUATE_WORDS, EXECUTE_WORDS, evaluated_names
from .nodes import (
    AwaitExpr,
    BreakStmt,
    CForStmt,
    ContinueStmt,
    ForEachStmt,
    FuncCall,
    FuncDecl,
    IfStmt,
    IndexAccess,
    MethodCall,
    Module,
    NewDynamic,
    NewObj,
    Node,
    Param,
    PreprocIf,
    PropAccess,
    RangeForStmt,
    RegionMark,
    ReturnStmt,
    StringLit,
    SwitchStmt,
    Ternary,
    ThrowStmt,
    TryStmt,
    VarRef,
    WhileStmt,
)

# вызовы: могут поменять переменные модуля и поля; Новый(…) — конструктор, Ждать — точка приостановки
CALLS = (FuncCall, MethodCall, NewObj, NewDynamic, AwaitExpr)
LOOPS = (WhileStmt, CForStmt, RangeForStmt, ForEachStmt)


def identifier_position(node: FuncDecl | Param | ForEachStmt) -> tuple[int, int]:
    """Позиция имени, для синтетического узла без неё — начало объявления."""
    pos = node.var_position if isinstance(node, ForEachStmt) else node.name_position
    return pos if pos[0] else (node.line, node.col)


def switch_needs_snapshot(node: SwitchStmt) -> bool:
    """Метка с вызовом или Ждать может изменить переменную до сравнения с ней."""
    return isinstance(node.expr, VarRef) and any(
        isinstance(n, CALLS) for values, _ in node.cases for n in walk(values)
    )


def has_statements(body: list[Node]) -> bool:
    """Есть хотя бы один оператор в любой ветке, кроме разметки областей и #Если."""
    return any(not isinstance(n, (RegionMark, PreprocIf)) for n in walk(body))


def sub_bodies(s: Node) -> list[list[Node]]:
    """Вложенные блоки оператора в порядке текста."""
    if isinstance(s, (IfStmt, PreprocIf)):
        return [b for _, b in s.branches] + ([s.else_body] if s.else_body else [])
    if isinstance(s, LOOPS):
        return [s.body]
    if isinstance(s, SwitchStmt):
        return [b for _, b in s.cases] + ([s.default_body] if s.default_body else [])
    if isinstance(s, TryStmt):
        return [s.body, s.handler]
    return []


def check_placement(module: Module) -> None:
    """Проверяет управляющие операторы во всех ветках, включая ветки препроцессора."""
    stack = [(module.body, None, False, False), (module.methods, None, False, False)]
    while stack:
        body, method, in_loop, in_handler = stack.pop()
        # Итератор позволяет сначала проверить вложенный блок, затем продолжить внешний.
        stmts = iter(body)
        for s in stmts:
            message = None
            if isinstance(s, (BreakStmt, ContinueStmt)) and not in_loop:
                word = "Прервать" if isinstance(s, BreakStmt) else "Продолжить"
                message = f"{word} допустим только внутри цикла"
            elif isinstance(s, ReturnStmt):
                if method is None:
                    message = "Возврат допустим только внутри процедуры или функции"
                elif not method.is_func and s.expr is not None:
                    message = "Процедура не может возвращать значение"
                elif method.is_func and s.expr is None:
                    message = "Функция должна возвращать значение: Возврат без выражения — только в процедуре"
            elif isinstance(s, ThrowStmt) and s.expr is None and s.args is None and not in_handler:
                message = "ВызватьИсключение без выражения допустим только внутри Исключение, не в теле Попытка"
            if message:
                raise CompileError(message, s.line, s.col)
            if isinstance(s, FuncDecl):
                stack.extend(((stmts, method, in_loop, in_handler), (s.body, s, False, False)))
                break
            if isinstance(s, TryStmt):
                stack.extend(((stmts, method, in_loop, in_handler), (s.handler, method, in_loop, True),
                              (s.body, method, in_loop, False)))
                break
            if bodies := sub_bodies(s):
                stack.append((stmts, method, in_loop, in_handler))
                stack.extend((b, method, in_loop or isinstance(s, LOOPS), in_handler) for b in reversed(bodies))
                break


def language_builtin_call(n: Node) -> bool:
    """Вызов встроенной функции языка (Сред, КодСимвола, Цел…): только в выражении, аргументы — значения, ничего не
    пишет (lexer.BUILTIN_EXPRESSION_ONLY). Свой метод с таким именем 1С и 1C++ не компилируют."""
    return isinstance(n, FuncCall) and n.name.lower() in BUILTIN_EXPRESSION_ONLY


def check_var_list(names, positions, error: type[CompileError] = CompileError) -> None:
    """Повтор в одном списке не зависит от того, для какого клиента видна Перем."""
    seen = set()
    for (name, _), pos in zip(names, positions, strict=True):
        if name.lower() in seen:
            raise error(f"Переменная {name} уже объявлена в этом списке", *pos)
        seen.add(name.lower())


# Директивы компиляции метода переносятся в BSL без изменения.
_DIRECTIVES_RU = ("НаКлиенте", "НаСервере", "НаСервереБезКонтекста", "НаКлиентеНаСервереБезКонтекста",
                  "НаКлиентеНаСервере")
_DIRECTIVES_EN = ("AtClient", "AtServer", "AtServerNoContext", "AtClientAtServerNoContext", "AtClientAtServer")
COMPILE_DIRECTIVES = {name.lower(): name for name in (*_DIRECTIVES_RU, *_DIRECTIVES_EN)}
VAR_DIRECTIVES = frozenset({"наклиенте", "насервере"})  # у Перем модуля формы (directive_key)
_DIRECTIVE_KEY = {**{ru.lower(): ru.lower() for ru in _DIRECTIVES_RU},
                  **{en.lower(): ru.lower() for ru, en in zip(_DIRECTIVES_RU, _DIRECTIVES_EN, strict=True)}}


def directive_name(text: str) -> str:
    """Имя аннотации BSL без & и аргументов. Допустимость аргументов проверяется отдельно."""
    return text[1:].partition("(")[0].rstrip().lower()


def directive_key(name: str) -> str:
    """Контекст директивы без языка: &AtClient и &НаКлиенте — одна директива (в BSL — как написано)."""
    return _DIRECTIVE_KEY.get(name.lower(), name.lower())


def compile_side(directives, default: str | None = None) -> str | None:
    for text, _ in reversed(directives):
        name = directive_name(text)
        if name in COMPILE_DIRECTIVES:
            return directive_key(name)
    return default


_CHILD_FIELDS: dict[type, tuple[str, ...]] = {}


def child_fields(cls: type) -> tuple[str, ...]:
    """Поля узла, где могут быть потомки, — без служебных (compare=False): строк line, col, ends, а у модуля и метода —
    комментариев, описания, веток #Если вокруг, подавлений анализатора; по классу, один раз."""
    names = _CHILD_FIELDS.get(cls)
    if names is None:
        names = _CHILD_FIELDS[cls] = tuple(f.name for f in fields(cls) if f.compare)
    return names


def children(node, node_type=Node):
    """Непосредственные дочерние узлы в порядке текста."""
    for name in child_fields(type(node)):
        stack = [getattr(node, name)]
        while stack:
            v = stack.pop()
            if isinstance(v, node_type):
                yield v
            elif isinstance(v, (list, tuple)):
                stack.extend(reversed(v))


def walk(node):
    """Обход дерева в порядке текста, сверху вниз и слева направо.
    Явный стек устраняет повторную передачу узлов через цепочку вложенных генераторов.
    Узел отдаётся до чтения его полей."""
    stack = [node]
    pop, push = stack.pop, stack.append
    while stack:
        v = pop()
        if isinstance(v, Node):
            yield v
            for name in reversed(child_fields(type(v))):
                push(getattr(v, name))
        elif isinstance(v, (list, tuple)):
            stack.extend(reversed(v))


def transform(node, fn):
    """Обходит дерево снизу вверх, заменяя узлы результатом fn(узел). Исходное дерево не
    меняется: узел, у которого поменялся потомок, копируется (dataclasses.replace), остальное
    переиспользуется: после parse() и lint() того же дерева в нём по-прежнему $"…", а не СтрШаблон."""
    try:
        return _transform(node, fn)
    except RecursionError:
        raise too_deep() from None


def _transform(node, fn):
    if isinstance(node, list):
        return [_transform(x, fn) for x in node]
    if isinstance(node, tuple):
        return tuple(_transform(x, fn) for x in node)
    if not isinstance(node, Node):
        return node
    changes = {}
    for name in child_fields(type(node)):
        old = getattr(node, name)
        new = _transform(old, fn)
        if not same(old, new):
            changes[name] = new
    return fn(replace(node, **changes) if changes else node)


def same(a, b) -> bool:
    """Те же объекты (списки и кортежи — поэлементно)."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return a is b


def byref_cells(arg: Node, ternary=Ternary) -> list[Node]:
    if not isinstance(arg, ternary):
        return [arg]
    cells = []
    pending = [arg]
    while pending:
        cell = pending.pop()
        if isinstance(cell, ternary):
            pending.extend((cell.other, cell.then))
        else:
            cells.append(cell)
    return cells


def chain_head(node: Node) -> Node:
    """Начало цепочки .Имя, .Метод() и [Индекс]: у цели присваивания и вызова-оператора — то, что стоит в начале
    оператора."""
    while isinstance(node, (MethodCall, PropAccess, IndexAccess)):
        node = node.obj
    return node


def eval_touched(n: Node) -> frozenset[str] | None:
    if isinstance(n, FuncCall):
        key = n.name.lower()
        if key in EXECUTE_WORDS:
            return None
        if key in EVALUATE_WORDS:
            return evaluated_names(n.args[0].value if len(n.args) == 1 and isinstance(n.args[0], StringLit) else None)
    return frozenset()
