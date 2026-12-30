# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Общее для правил анализатора: константы, литералы и их типы, пути к значениям (path_key), область — метод или тело
модуля (Scope), помощники циклов и форма операторов (вложенные тела, выход из блока, исходы)."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from decimal import Decimal
from functools import cached_property

from .. import runtime as rt
from ..ast_utils import CALLS, LOOPS, byref_cells, chain_head, child_fields, children, walk
from ..ast_utils import sub_bodies as sub_bodies
from ..configuration import deprecation_text
from ..nodes import (
    ACCESSES,
    ArrayLit,
    AssignStmt,
    AugAssign,
    BinOp,
    BoolLit,
    BreakStmt,
    CForStmt,
    ContinueStmt,
    DateLit,
    ForEachStmt,
    FuncDecl,
    IfStmt,
    IndexAccess,
    MethodCall,
    Module,
    NewObj,
    Node,
    NullLit,
    NumberLit,
    PreprocIf,
    PropAccess,
    RangeForStmt,
    RegionMark,
    ReturnStmt,
    StringLit,
    StructLit,
    SwitchStmt,
    Ternary,
    ThrowStmt,
    TryStmt,
    UnaryOp,
    UndefLit,
    VarDecl,
    VarRef,
    WhileStmt,
)
from ..paths import literal_number, loop_variable
from ..platform_data import GLOBAL_CONTEXT_1C, platform_members, platform_type_names
from ..symbols import scope_symbols

PRIMITIVES = {"Число", "Строка", "Булево", "Дата"}
EMPTY_TYPES = {"Неопределено", "NULL"}
NON_OBJECTS = PRIMITIVES | EMPTY_TYPES
# больше-меньше 1С сравнивает у совпадающих примитивных типов — «(Булево, Число, Строка, Дата)» в самом тексте ошибки:
# дата с датой — можно («ДатаПубликации <= '20140101'»)
ORDERABLE = {"Число", "Строка", "Булево", "Дата"}
COLLECTIONS = {"Массив", "Структура", "Соответствие"}
NON_ITERABLE = {"Запрос", "ОписаниеТипов"}
BOOL_ERR = "Преобразование значения к типу Булево не может быть выполнено"
UNUSED_RESULT_METHODS = {
    "Массив": {"количество", "вграница", "найти", "получить"},
    "Структура": {"количество"},
    "Соответствие": {"количество", "получить"},
    "ФиксированныйМассив": {"количество", "вграница", "найти", "получить"},
    "ФиксированнаяСтруктура": {"количество"},
    "ФиксированноеСоответствие": {"количество", "получить"},
    "ТаблицаЗначений": {"количество", "найти", "итог", "получить", "индекс"},
    "СписокЗначений": {"количество", "найтипозначению", "найтипоидентификатору", "получить", "индекс"},
    "ОписаниеТипов": {"содержиттип", "привестизначение", "типы"},
    "Запрос": {"найтипараметры"},
}
FILLED = {"значениезаполнено", "valueisfilled"}
TYPEOF = {"типзнч", "typeof"}
UNDEF_CHECKS = FILLED | TYPEOF
UNDEFINED_ARGS = {
    ("стрнайти", 2): ("Ошибка при вызове метода контекста ({name})",
                      "пропустите аргумент: СтрНайти(С, П,, Позиция), или НаправлениеПоиска.СНачала"),
    ("сред", 2): (rt.NUMBER_ERR, "длину не передавайте: Сред(С, Начало) — пропуск у Сред тоже ошибка компиляции"),
    ("окр", 1): (rt.NUMBER_ERR, "разрядность не передавайте: Окр(Х) — пропуск у Окр тоже ошибка компиляции"),
}
# W313: \n, \t, \r по привычке C — но не в пути (C:\new, \temp: дальше буква или цифра)
C_ESCAPE = re.compile(r"\\([ntr])(?![a-z0-9])")
# W315: продолжение многострочной строки по-BSL — отступ и «|»
BSL_CONTINUATION = re.compile(r"[ \t]*\|")
# Методы коллекций, которые только меняют её (для W304 «в коллекцию только пишут»)
MUTATORS = {"добавить", "вставить", "установить", "удалить", "очистить"}


# ---------- литералы ----------


def method_deprecation(m: FuncDecl) -> str | None:
    """Пометка «устарел» у своего метода: &Устарела (её пояснение) или первая строка описания «// Устарела. …», как в
    БСП (configuration.deprecation_text); None — не устарел."""
    return m.deprecated if m.deprecated is not None else deprecation_text(m.doc)


def diagnostic_number(value: Decimal) -> str:
    """Ограничиваем длину пояснения, сохраняя знак и точное сравнение в самом правиле."""
    whole, fraction = rt.decimal_fixed_digits(value)
    if whole + fraction <= 60:
        try:
            return rt.present(value)
        except rt.EmulatorLimit:
            pass
    return "-…" if value < 0 else "…" if value else "0"


def literal_type(node: Node) -> str | None:
    if literal_number(node) is not None:
        return "Число"
    if isinstance(node, StringLit):
        return "Строка"
    if isinstance(node, BoolLit):
        return "Булево"
    if isinstance(node, DateLit):
        return "Дата"
    if isinstance(node, UndefLit):
        return "Неопределено"
    if isinstance(node, NullLit):
        return "NULL"
    if isinstance(node, ArrayLit):
        return "Массив"
    if isinstance(node, StructLit):
        return "Структура"
    if isinstance(node, NewObj):
        key = rt.TYPE_ALIASES.get(node.type_name.lower(), node.type_name.lower())
        collections = {"массив": "Массив", "структура": "Структура", "соответствие": "Соответствие"}
        if key in collections:
            return collections[key]

        return platform_type_names().get(key, "Объект")
    return None


def platform_method_table(t: str | None) -> dict | None:
    """Сигнатуры методов встроенной коллекции runtime или типа из справки (bsl_members.txt)."""
    if t in rt.METHOD_TABLES:
        return rt.METHOD_TABLES[t]
    info = platform_members().get(t or "")
    return info.methods if info is not None else None


def platform_method(kind, table, key):
    """Русское имя и сигнатура из таблицы ВМ или платформы."""
    key = rt.METHOD_ALIASES.get(key, key)
    entry = table.get(key)
    if entry and kind not in rt.METHOD_TABLES:
        key = entry[0].lower()
    return key, entry


def reads_receiver(kind, key, argc):
    return key in UNUSED_RESULT_METHODS.get(kind, ()) or (
        kind in ("Структура", "ФиксированнаяСтруктура") and key == "свойство" and argc == 1)


BY_VALUE = frozenset({"ОписаниеТипов", "УникальныйИдентификатор", "КвалификаторыЧисла", "КвалификаторыСтроки",
                      "КвалификаторыДаты", "КвалификаторыДвоичныхДанных", "ДвоичныеДанные"})


def reference_type(t: str | None) -> bool:
    """Объект, для которого = и <> сравнивают ссылку, а не содержимое (встроенные и типы из справки). Кроме BY_VALUE:
    одинаковые описания типов, идентификаторы, квалификаторы, двоичные данные равны."""
    return t in COLLECTIONS or t not in BY_VALUE and platform_method_table(t) is not None


def non_numeric_type(t: str | None) -> bool:
    """Тип исключает приведение к числу. None означает, что тип неизвестен."""
    return t in EMPTY_TYPES or t == "Объект" or t in COLLECTIONS or platform_method_table(t) is not None


def not_a_number(node: Node) -> bool:
    if isinstance(node, StringLit):
        try:
            rt.parse_number(node.value)
        except rt.OneCError:
            return True
        except rt.EmulatorLimit:
            return False  # Предел эмулятора не доказывает ошибку в 1С.
        return False
    return non_numeric_type(literal_type(node))


def not_a_boolean(node: Node) -> bool:
    if isinstance(node, StringLit):
        # пробельные символы по краям — те же, что срезает эмулятор (runtime.to_bool): "Да" + U+3000 — Истина
        return node.value.strip(rt.WHITESPACE_1C).lower() not in rt.BOOL_WORDS
    t = literal_type(node)
    return t == "Дата" or non_numeric_type(t)


def date_arithmetic_error(op: str, tl: str | None, tr: str | None) -> int | None:
    if op in ("*", "/", "%"):
        return 0 if tl == "Дата" else 1 if tr == "Дата" else None
    if op == "+" and tr == "Дата" and tl in ("Дата", "Число", "Булево"):
        return 1
    if op == "-" and tr == "Дата" and tl in ("Число", "Булево", "Строка"):
        return 1
    return None


def is_true(node: Node | None) -> bool:
    return isinstance(node, BoolLit) and node.value


def conditions(nodes) -> list[tuple[Node, str]]:
    """Выражения, которые 1С приводит к Булево: условия Если, Пока, Для, ?: и операнды && и ||. nodes — узлы тела
    (Scope.nodes, Analyzer.nodes)."""
    conds: list[tuple[Node, str]] = []
    for n in nodes:
        if isinstance(n, IfStmt):
            conds += [(c, "Если") for c, _ in n.branches]
        elif isinstance(n, WhileStmt):
            conds.append((n.cond, "Пока"))
        elif isinstance(n, CForStmt) and n.cond is not None:
            conds.append((n.cond, "Для"))
        elif isinstance(n, Ternary):
            conds.append((n.cond, "?"))
        elif isinstance(n, BinOp) and n.op in ("&&", "||"):
            conds += [(n.left, n.op), (n.right, n.op)]
    return conds


def under(p: tuple, q: tuple) -> bool:
    """Путь p — это q или внутри него (С.А.Б внутри С.А); элемент той же коллекции — тоже: индексы могут совпасть."""
    while p[0] in ("p", "i"):
        if p == q or p[0] == "i" and q[0] == "i" and p[1] == q[1]:
            return True
        p = p[1]
    return p == q


def path_root(q: tuple) -> str:
    """Переменная в начале пути: М у М[0].А."""
    while q[0] in ("p", "i"):
        q = q[1]
    return q[1]


def path_key(n: Node) -> tuple | None:
    """Одно и то же место: Х, С.А, М[0], М["к"], М[i], С.А[0] — без вызовов и вычислений в пути
    (аргументы вычисляются до вызова, так что М[i] в двух аргументах — один элемент)."""
    if isinstance(n, VarRef):
        return ("v", n.name.lower())
    if isinstance(n, PropAccess):
        base = path_key(n.obj)
        return ("p", base, n.prop.lower()) if base else None
    if isinstance(n, IndexAccess):
        base = path_key(n.obj)
        if base is None:
            return None
        if literal_number(n.index) is not None:
            return ("i", base, literal_number(n.index))
        if isinstance(n.index, StringLit):
            return ("i", base, "s:" + n.index.value)
        if isinstance(n.index, VarRef):
            return ("i", base, ("v", n.index.name.lower()))
    return None


def augmented_type(t: str | None, op: str) -> str | None:
    """Тип после Х op= …: коллекция остаётся (операция на ней падает, нового значения нет), число —
    число, строка после + — строка, после - * / % — число («5» - 1 = 4) или ошибка: строка, оставшаяся
    строкой и после -=, дала бы ложный W204 на С < 5."""
    if non_numeric_type(t) or t == "Число" or t == "Дата" and op in ("+", "-"):
        return t
    if t == "Строка":
        return "Строка" if op == "+" else "Число"
    return None


def walk_until(node, stop):
    """Как walk, но внутрь узлов, для которых stop истинно, не заходит (и их самих не отдаёт)."""
    if isinstance(node, (list, tuple)):
        for x in node:
            yield from walk_until(x, stop)
        return
    if not isinstance(node, Node) or stop(node):
        return
    yield node
    for name in child_fields(type(node)):
        yield from walk_until(getattr(node, name), stop)


# ---------- одна область: метод или тело модуля ----------


@dataclass
class Scope:
    method: FuncDecl | None
    body: list[Node]
    shadow: set[str]  # параметры и локальные Перем
    module_vars: set[str]
    outer: frozenset[str] = frozenset()  # имена снаружи модуля: --extern и имена выгрузки (реквизиты, свойства…)
    nodes: tuple | None = field(default=None, kw_only=True, repr=False, compare=False)

    def __post_init__(self) -> None:
        # все узлы тела по порядку текста — один обход на область: правил, которые их перебирают, больше двадцати, и
        # обход каждым заново занимал больше половины времени анализатора
        if self.nodes is None:
            self.nodes = tuple(walk(self.body))
        self.visible_module = self.module_vars - self.shadow if self.method else set(self.module_vars)
        # реквизит и Перем … Экспорт приложения без своей Перем — общая ячейка, как Перем модуля (onecpp.symbols)
        self.visible_outer = self.outer - self.shadow if self.method else set(self.outer)
        # перекрытое параметром или своей Перем (shadow — и у пробного прохода без параметра, param_flow) — не общее
        self.symbols = scope_symbols(self.body, self.method.params if self.method else (), self.visible_module,
                                     self.visible_outer)
        self.params = self.symbols.params
        self.declared = self.symbols.declared

    @cached_property
    def assignment_targets(self) -> set[int]:
        """Ячейки простых присваиваний. Цель составного присваивания ещё и читается."""
        return {id(n.target) for n in self.nodes if isinstance(n, AssignStmt) and isinstance(n.target, VarRef)}

    @cached_property
    def range_initializers(self) -> set[int]:
        """Счётчик читается неявно, а запись «i = i» обязательна при старте с текущего значения."""
        return {id(n.init) for n in self.nodes if isinstance(n, RangeForStmt)}

    @cached_property
    def node_order(self) -> dict[int, int]:
        return {id(node): i for i, node in enumerate(self.nodes)}

    @cached_property
    def read_index(self) -> ReadIndex:
        return ReadIndex(self)

    @cached_property
    def input_parameters(self) -> frozenset[str]:
        """Параметры, которые могут сохранять значение вызывающего."""
        return frozenset(key for key in self.params if not assigned_first(self.body, key))

    def is_local(self, name: str) -> bool:
        key = name.lower()
        if key in GLOBAL_CONTEXT_1C and key not in self.shadow:
            return False  # Символы без своей Перем — свойство глобального контекста (Символы = 1 — W201, не тип Число)
        return self.symbols.is_local(key)


def property_out_cells(n: Node) -> list[VarRef]:
    if not (isinstance(n, MethodCall) and len(n.args) == 2
            and rt.METHOD_ALIASES.get(n.method.lower(), n.method.lower()) == "свойство"):
        return []
    return [c for c in byref_cells(n.args[1]) if isinstance(c, VarRef)]


def is_property_out(n: Node) -> bool:
    return bool(property_out_cells(n))


def navigates_from(e: Node, key: str) -> bool:
    """x[2], Узел.Следующий, С.Хвост(), М[0].Поле — путь по структуре от переменной key (и в ветках ?:)."""
    if isinstance(e, Ternary):
        return navigates_from(e.then, key) or navigates_from(e.other, key)
    head = chain_head(e)
    return head is not e and isinstance(head, VarRef) and head.name.lower() == key


def navigated_params(m: FuncDecl) -> set[str]:
    """Параметры по ссылке, которые метод переприсваивает переходом по структуре от них самих:
    x = x[2], Узел = Узел.Следующий — так обходят дерево и список."""
    params = {p.name.lower() for p in m.params if not p.by_val}
    return {
        n.target.name.lower() for n in walk(m.body)
        if isinstance(n, AssignStmt) and isinstance(n.target, VarRef) and n.target.name.lower() in params
        and navigates_from(n.expr, n.target.name.lower())
    }


SET_ACTION = frozenset({"установитьдействие", "setaction"})
ACTION = frozenset({"действие", "action"})
ATTACHED_PREFIX = "подключаемый_"


def attached_handlers(module: Module) -> frozenset[str]:
    """Свои методы, которые форма вызывает как обработчики, назначенные из кода: имя строкой в
    Элемент.УстановитьДействие("Событие", "Имя") или Команда.Действие = "Имя" этого модуля и имя с префиксом
    Подключаемый_ — по стандарту 1С так называют обработчики, назначаемые программно (БСП собирает имя: "Подключаемый_"
    + Обработчик + "Локализация"). Сигнатуру задаёт событие."""
    out = {m.name.lower() for m in module.methods if m.name.lower().startswith(ATTACHED_PREFIX)}
    for n in walk(module):
        if isinstance(n, MethodCall) and n.method.lower() in SET_ACTION and len(n.args) == 2 \
                and isinstance(n.args[1], StringLit):
            out.add(n.args[1].value.lower())
        elif isinstance(n, AssignStmt) and isinstance(n.target, PropAccess) and n.target.prop.lower() in ACTION \
                and isinstance(n.expr, StringLit):
            out.add(n.expr.value.lower())
    return frozenset(out)


def root_name(n: Node) -> str | None:
    """Переменная в начале пути: С у С.Под.Флаг, М у М[0].Поле, сама переменная; у вызова и выражения — None."""
    while isinstance(n, ACCESSES):
        n = n.obj
    return n.name.lower() if isinstance(n, VarRef) else None


RAISING_EXPRESSIONS = (*CALLS, *ACCESSES, BinOp, UnaryOp, Ternary)
_RAISING_NODES = (*RAISING_EXPRESSIONS, ThrowStmt, AugAssign, *LOOPS)


class ReadIndex:
    """Интервалы [начало, конец) в Scope.nodes и позиции чтений для W317, W326, W334.

    Строится при первом вопросе о чтении. Вложенные блоки ссылаются на родителя,
    списки чтений хранят каждое вхождение один раз на проекцию, независимо от глубины.
    """

    def __init__(self, scope: Scope):
        nodes = self.nodes = scope.nodes
        self.order = scope.node_order
        self.stop = [0] * len(nodes)
        self.parent = {}
        self.resets = {}
        self.raises = []
        self.reads = {}
        self.visible = {}
        self.by_loop = {}
        # В обратном порядке границы детей уже известны. Считаем по вхождениям:
        # в ручном AST одна ссылка может оказаться сразу в двух позициях.
        self.last = {}
        ends = [None] * len(nodes)
        for i in reversed(range(len(nodes))):
            node = nodes[i]
            last = (node.line, node.col) if node.line else (0, 0)
            end = i + 1
            for _ in children(node):
                last = max(last, ends[end])
                ends[end] = None
                end = self.stop[end]
            self.stop[i], ends[i] = end, last
            if isinstance(node, LOOPS):
                self.last[i] = last
        del ends

        loops, each = {}, {}
        for i, n in enumerate(nodes):
            if isinstance(n, _RAISING_NODES):
                self.raises.append(i)
            for body in sub_bodies(n):
                for stmt in body:
                    self.parent[id(stmt)] = (n, body)
                    if isinstance(stmt, AssignStmt) and isinstance(stmt.target, VarRef):
                        self.resets.setdefault((id(body), stmt.target.name.lower()), []).append(self.order[id(stmt)])
            if isinstance(n, RangeForStmt):
                self.parent[id(n.init)] = (n, None)
            if isinstance(n, CForStmt):
                for part in (n.init, n.step):
                    if part is not None:
                        self.parent[id(part)] = (n, None)
            var = loop_variable(n)
            if var is not None:
                # Обход начинает владеть именем после вычисления коллекции, счётчик — после init.
                start = self.stop[i + 1]
                for owners in (loops, each) if isinstance(n, ForEachStmt) else (loops,):
                    stack = owners.setdefault(var.lower(), [])
                    while stack and self.stop[stack[-1][1]] <= i:
                        stack.pop()
                    stack.append((start, i))
            if isinstance(n, VarRef) and id(n) not in scope.assignment_targets:
                key = n.name.lower()
                self.reads.setdefault(key, []).append(i)
                owner = self._owner(each.get(key), i)
                self.visible.setdefault((key, owner), []).append(i)
                host = self._owner(loops.get(key), i)
                if host is not None:
                    self.by_loop.setdefault(host, []).append(i)

    def _owner(self, stack, i):
        if stack:
            while stack and self.stop[stack[-1][1]] <= i:
                stack.pop()
            for start, owner in reversed(stack):
                if start <= i:
                    return owner
        return None

    def _ancestors(self, node):
        while (item := self.parent.get(id(node))) is not None:
            parent, body = item
            yield parent, body, node
            node = parent

    def _other_branches(self, parent, body):
        if isinstance(parent, (IfStmt, SwitchStmt, PreprocIf)):
            for other in sub_bodies(parent):
                if other and other is not body:
                    yield self.order[id(other[0])], self.stop[self.order[id(other[-1])]]

    @staticmethod
    def _between(positions, start, end, skip=()):
        """Вхождения по порядку, без прохода по пропускаемым блокам."""
        i = bisect_left(positions, start)
        for lo, hi in skip:
            while i < len(positions) and positions[i] < min(lo, end):
                yield positions[i]
                i += 1
            i = bisect_left(positions, hi, i)
        while i < len(positions) and positions[i] < end:
            yield positions[i]
            i += 1

    def _repeat_start(self, loop):
        """Первая повторяемая часть цикла в порядке узлов дерева."""
        start = self.order[id(loop)] + 1
        if isinstance(loop, RangeForStmt):
            return self.stop[self.stop[start]]  # обе границы
        if isinstance(loop, ForEachStmt) or isinstance(loop, CForStmt) and loop.init is not None:
            return self.stop[start]  # коллекция или инициализатор
        return start

    def read_later(self, a, key, write_only, host=None):
        """Позднейшее чтение вне соседних веток или чтение на следующем шаге объемлющего цикла.
        Следующий обход по key читает ещё старое значение в заголовке, в теле уже своё."""
        if key not in self.reads:
            return False

        def used(positions):
            return any(self.nodes[i] is not a.target and id(self.nodes[i]) not in write_only for i in positions)

        owners = [None]
        skip = []
        for parent, body, _ in self._ancestors(a):
            p = self.order[id(parent)]
            if isinstance(parent, ForEachStmt) and parent.var.lower() == key:
                owners.append(p)
            if isinstance(parent, LOOPS) and parent is not host:
                if used(self._between(self.reads[key], self._repeat_start(parent), self.stop[p])):
                    return True
            skip.extend(self._other_branches(parent, body))
        start = self.stop[self.order[id(a)]]
        skip.sort()
        return any(used(self._between(self.visible.get((key, owner), ()), start, len(self.nodes), skip))
                   for owner in owners)

    def _reset(self, body, stmt, key):
        """Первая безусловная перезапись после stmt в том же блоке, не читающая старое значение."""
        writes = self.resets.get((id(body), key), ())
        for j in range(bisect_right(writes, self.order[id(stmt)]), len(writes)):
            i = writes[j]
            if next(self._between(self.reads.get(key, ()), i, self.stop[i]), None) is None:
                return i
        return None

    def read_after(self, host, loop, key):
        """Чтение затёртого элемента обхода до его перезаписи или на следующем шаге промежуточного цикла."""
        reads = self.by_loop.get(self.order[id(host)], ())
        if not reads:
            return False
        reset_at = None
        skip, carried = [], []
        for parent, body, stmt in self._ancestors(loop):
            if reset_at is None:
                reset_at = self._reset(body, stmt, key)
            if reset_at is not None and isinstance(parent, TryStmt) and body is parent.body:
                # После получения элемента исключение может обойти запись, в том числе в её правой части.
                if next(self._between(self.raises, self._repeat_start(loop), self.stop[reset_at]), None) is not None:
                    reset_at = None
            if parent is host:
                break
            if isinstance(parent, LOOPS):
                carried.append(parent)
            skip.extend(self._other_branches(parent, body))

        reset = None if reset_at is None else (self.nodes[reset_at].line, self.nodes[reset_at].col)
        pos = self.order[id(loop)]
        for i in self._between(reads, self.stop[pos], len(self.nodes), sorted(skip)):
            at = self.nodes[i].line, self.nodes[i].col
            if at > self.last[pos] and (reset is None or at < reset):
                return True
        for parent in carried:
            p = self.order[id(parent)]
            if reset is not None and reset <= self.last[p]:
                continue
            if next(self._between(reads, self._repeat_start(parent), self.stop[p], [(pos, self.stop[pos])]), None) is not None:
                return True
        return False


def assigned_first(body: list[Node], key: str) -> bool:
    """Присваивает ли метод переменную оператором прямо в теле раньше любого её упоминания: дальше в ней — своё значение."""
    for s in body:
        if isinstance(s, AssignStmt) and isinstance(s.target, VarRef) and s.target.name.lower() == key:
            return not any(isinstance(x, VarRef) and x.name.lower() == key for x in walk(s.expr))
        if any(isinstance(x, VarRef) and x.name.lower() == key or isinstance(x, ForEachStmt) and x.var.lower() == key
               for x in walk(s)):
            return False
    return False


def expr_key(n):
    """Выражение для сравнения условий (W318): имена без учёта регистра (А > 1 и а > 1 — одно), числа по значению (1 и
    1.0, -1 и -1.0), строки как есть."""
    v = literal_number(n) if isinstance(n, Node) else None
    if v is not None:
        return ("n", v)
    if isinstance(n, (list, tuple)):
        return tuple(expr_key(x) for x in n)
    if not isinstance(n, Node):
        return n
    if isinstance(n, DateLit):
        return type(n).__name__, n.value
    if isinstance(n, VarDecl):
        return type(n).__name__, tuple((name.lower(), export) for name, export in n.names)
    if isinstance(n, StructLit):
        return type(n).__name__, tuple((key.lower(), expr_key(value)) for key, value in n.items)
    return (type(n).__name__, *(
        getattr(n, f).lower() if f in ("name", "prop", "method", "type_name", "var") and isinstance(getattr(n, f), str)
        else expr_key(getattr(n, f)) for f in child_fields(type(n))))


def constant_key(n: Node) -> tuple | None:
    """Значение литерала для сравнения Кейс: число по значению (1 и 1.0 — одно), строка как есть, Булево,
    Неопределено, NULL, дата по значению ('20260101' и '2026.01.01' — одна); не литерал — None."""
    v = literal_number(n)
    if v is not None:
        return ("n", v)
    if isinstance(n, StringLit):
        return ("s", n.value)
    if isinstance(n, BoolLit):
        return ("b", n.value)
    if isinstance(n, UndefLit):
        return ("u",)
    if isinstance(n, NullLit):
        return ("null",)
    if isinstance(n, DateLit):
        return ("d", n.value)
    return None


def may_raise(nodes) -> bool:
    """Может ли здесь случиться исключение: вызов, Новый, поле, индекс, арифметика и сравнение (тип не тот), ?:. Чтение
    переменной и литерал — нет (неопределённое имя 1С не скомпилирует). Для Попытка: путь в обработчик — только из таких
    мест (W302, W322)."""
    return any(isinstance(x, RAISING_EXPRESSIONS) for x in walk(nodes))


def safe_prefix(body: list) -> int:
    """Сколько операторов в начале тела Попытка выполнится до любого исключения: присваивания переменной, которым
    бросить нечем (Х = А; Х = 1;) — обработчик видит их результат. Метки областей не прерывают префикс."""
    for k, s in enumerate(body):
        if not (isinstance(s, RegionMark) or (
                isinstance(s, AssignStmt) and isinstance(s.target, VarRef) and not may_raise([s.expr]))):
            return k
    return len(body)


def exits(stmts, in_try: bool = False, nested: bool = False) -> bool:
    """Есть ли выход из цикла: Возврат — всегда; ВызватьИсключение — если его не перехватит
    Попытка внутри цикла; Прервать — если не из вложенного цикла."""
    for s in stmts or []:
        if isinstance(s, ReturnStmt):
            return True
        if isinstance(s, ThrowStmt) and not in_try:
            return True
        if isinstance(s, BreakStmt) and not nested:
            return True
        if isinstance(s, LOOPS) and exits(s.body, in_try, nested=True):
            return True
        if isinstance(s, (IfStmt, PreprocIf)) and (
            any(exits(b, in_try, nested) for _, b in s.branches) or exits(s.else_body, in_try, nested)
        ):
            return True
        if isinstance(s, SwitchStmt) and (
            any(exits(b, in_try, nested) for _, b in s.cases) or exits(s.default_body, in_try, nested)
        ):
            return True
        if isinstance(s, TryStmt) and (exits(s.body, True, nested) or exits(s.handler, in_try, nested)):
            return True
    return False


def onescript_or_trap(e: Node) -> bool:
    if not (isinstance(e, BinOp) and e.op == "&&"):
        return False
    cmp = e.left
    while isinstance(cmp, BinOp) and cmp.op == "&&":
        cmp = cmp.left
    return (isinstance(cmp, BinOp) and cmp.op in ("<", ">", "<=", ">=", "==", "!=")
            and isinstance(cmp.left, BinOp) and cmp.left.op in ("+", "-", "*")
            and any(not isinstance(x, (NumberLit, StringLit, BoolLit)) and not isinstance(x, BinOp)
                    for x in walk(cmp.left) if x is not cmp.left))


def statement_lists(body: list[Node]):
    """Все списки операторов метода: сам метод и вложенные блоки (W322)."""
    yield body
    for s in body:
        for sub in sub_bodies(s):
            yield from statement_lists(sub)


PROCEEDS = frozenset({"fall", "inner", "throw"})  # исходы, после которых выполняется то, что ниже


def outcomes(stmts, in_try: bool = False, nested: bool = False) -> set[str]:
    """Чем может кончиться блок в теле цикла (W312): exit — выход из цикла (Возврат, Прервать этого цикла,
    ВызватьИсключение вне Попытка в цикле), cont — Продолжить этого цикла, inner — Прервать или Продолжить вложенного
    цикла (дальше — код после него), throw — исключение в Попытка (дальше — обработчик), fall — дошёл до конца."""
    res: set[str] = set()
    for s in stmts or []:
        if isinstance(s, ReturnStmt):
            o = {"exit"}
        elif isinstance(s, ThrowStmt):
            o = {"throw" if in_try else "exit"}
        elif isinstance(s, (BreakStmt, ContinueStmt)):
            o = {"inner"} if nested else {"exit" if isinstance(s, BreakStmt) else "cont"}
        elif isinstance(s, LOOPS):
            o = {"fall"} | outcomes(s.body, in_try, nested=True) & {"exit", "throw"}  # может не выполниться ни разу
        elif isinstance(s, (IfStmt, PreprocIf)):
            o = set().union(*(outcomes(b, in_try, nested) for _, b in s.branches))
            o |= outcomes(s.else_body, in_try, nested) if s.else_body is not None else {"fall"}
        elif isinstance(s, SwitchStmt):
            o = set().union(*(outcomes(b, in_try, nested) for _, b in s.cases))
            o |= outcomes(s.default_body, in_try, nested) if s.default_body is not None else {"fall"}
        elif isinstance(s, TryStmt):
            # ошибка может случиться в любом операторе тела — обработчик возможен всегда
            o = outcomes(s.body, True, nested) - {"throw"} | outcomes(s.handler, in_try, nested)
        else:
            o = {"fall"}
        if in_try and not isinstance(s, (TryStmt, PreprocIf)):
            # Вложенные блоки уже учтены со своими обработчиками. Проверяем
            # только сам оператор, включая условия и выражение Возврат.
            if isinstance(s, IfStmt):
                expr = [cond for cond, _ in s.branches]
            elif isinstance(s, SwitchStmt):
                expr = [s.expr, *(values for values, _ in s.cases)]
            elif isinstance(s, LOOPS):
                expr = [getattr(s, name) for name in child_fields(type(s)) if name != "body"]
            else:
                expr = s
            if may_raise(expr):
                o.add("throw")
        res |= o - {"fall"}
        if "fall" not in o:
            return res
    return res | {"fall"}


def leaves_loop(rest: list[tuple]) -> bool:
    """После оператора цикл кончается на каждом пути: блоки ниже по порядку (свой, потом объемлющие) — ни один путь
    не дойдёт до конца тела или Продолжить. Обработчик Попытка (четвёртый элемент «handler») — не следующий блок:
    туда ведёт ВызватьИсключение из блоков до него, а дойдя до конца тела Попытка, путь его минует."""
    for k, (stmts, nested, in_try, *mark) in enumerate(rest):
        if mark:
            continue
        o = outcomes(stmts, in_try, nested)
        if "cont" in o:
            return False
        if "throw" in o:
            h = next((i for i in range(k + 1, len(rest)) if rest[i][3:]), None)
            if h is not None:
                if not leaves_loop([rest[h][:3], *rest[h + 1:]]):
                    return False
                o = o - {"throw"}  # путь через обработчик цикл покидает
        if not o & PROCEEDS:
            return True
    return False
