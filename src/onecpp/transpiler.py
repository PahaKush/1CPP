# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Бэкенд №1: транспилятор 1C++ в код встроенного языка 1С (BSL).

Порядок в выходном модуле — как требует 1С: объявления Перем, затем методы
(включая служебные функции компилятора), затем тело программы.
"""

from __future__ import annotations

import itertools
import re

from .ast_utils import chain_head, switch_needs_snapshot
from .context import ModuleContext, helper_directive
from .errors import too_deep
from .lowering import continue_in_try, value_base
from .nodes import (
    LITERALS,
    ArrayLit,
    AssignStmt,
    AugAssign,
    AwaitExpr,
    BinOp,
    BoolLit,
    BreakStmt,
    CForStmt,
    ContinueStmt,
    DateLit,
    ExprStmt,
    ForEachStmt,
    FuncCall,
    FuncDecl,
    IfStmt,
    IndexAccess,
    MethodCall,
    NewDynamic,
    NewObj,
    Node,
    NullLit,
    NumberLit,
    PreprocIf,
    PropAccess,
    RangeForStmt,
    RegionMark,
    ReturnStmt,
    SkippedArg,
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
from .parser import parse
from .preproc import render as render_preproc
from .preproc import transition_lines
from .semantic import Prepared, module_vars_of, prepare
from .symbols import Symbols, scope_symbols

# Приоритеты операций в 1С (чем больше, тем сильнее связывает).
# Важно: Не в 1С слабее сравнения («Не А = Б» — это «Не (А = Б)»).
PREC = {
    "||": 1,
    "&&": 2,
    "!": 3,
    "==": 4, "!=": 4, "<": 4, ">": 4, "<=": 4, ">=": 4,
    "+": 5, "-": 5,
    "*": 6, "/": 6, "%": 6,
    "neg": 7,
}
ATOM = 9
CMP_OPS = {"==", "!=", "<", ">", "<=", ">="}
BSL_OPS = {"==": "=", "!=": "<>", "&&": "И", "||": "Или"}
HELPER_PREFIX = "_1cpp"
POSTFIX_BASES = (VarRef, FuncCall, MethodCall, PropAccess, IndexAccess)


# Строки BSL, которые закрывают блок: комментарий перед ними — с отступом тела блока (place_comments)
CLOSERS = ("Иначе", "ИначеЕсли", "КонецЕсли", "КонецЦикла", "Исключение", "КонецПопытки", "КонецПроцедуры",
           "КонецФункции")


def is_simple(node: Node) -> bool:
    """Узел, который можно вычислять повторно без побочных эффектов."""
    return isinstance(node, (*LITERALS, VarRef))


def encode_string(value: str, pad: str) -> str:
    """Литерал 1С: кавычки удваиваются, перевод строки продолжается через |."""
    body = value.replace('"', '""').replace("\n", "\n" + pad + "|")
    return f'"{body}"'


class SrcLine(str):
    """Строка BSL, помнящая строку исходника 1C++, из которой получена (0 — служебная)."""

    src: int
    comment_indent: str | None

    def __new__(cls, text: str, src: int, comment_indent: str | None = None):
        obj = super().__new__(cls, text)
        obj.src = src
        obj.comment_indent = comment_indent
        return obj


class BSLTranspiler:
    def __init__(self, indent: str = "    ", keep_comments: bool = False, form: bool | None = None,
                 outer_names: frozenset[str] = frozenset(), context: ModuleContext | None = None):
        """Шапка и описания методов сохраняются всегда. keep_comments включает комментарии внутри методов
        и у объявлений Перем модуля. Отдельные комментарии между методами и в теле модуля пропускаются.
        Без описателя form=True задаёт форму, False — обычный модуль, None — определение по директивам.
        Для команды нужен описатель CommandModule. outer_names — известные внешние имена. context — описатель модуля
        для разрешения имён и директив, по умолчанию берётся из подготовленного модуля."""
        self.indent_unit = indent
        self.keep_comments = keep_comments
        self.own_form = form
        self.own_outer = frozenset(n.lower() for n in outer_names)
        self.own_context = context
        self.context = context
        self.reset()

    def outer_for(self, m: FuncDecl | None) -> set[str]:
        """Записываемые имена снаружи, которые видит метод m (None — тело модуля): свои (outer конструктора) и
        описателя (ModuleContext.outer_for — в методе формы «…БезКонтекста» реквизитов нет)."""
        return set(self.own_outer) | (set(self.context.outer_for(m)) if self.context is not None else set())

    def reset(self) -> None:
        """Состояние одной трансляции: повторный transpile() на том же объекте не должен
        тащить служебные функции и счётчики предыдущей."""
        self.level = 0
        self.tmp_counter = 0
        self.array_arities: set[int] = set()
        self.object_helper = False
        self.loops: list[Node] = []
        self.head_step: set[int] = set()  # циклы Для (;;), где шаг — в начале итерации
        self.prepared: Prepared | None = None
        self.src_line = 0
        self.current_line = 0  # строка последнего начатого оператора — для too_deep
        self.source_map: list[int] = []  # строка BSL (с 1, индекс + 1) -> строка 1C++ (0 — служебная)
        self.module_vars: set[str] = set()
        self.visible_vars: set[str] = set()  # Перем модуля, которые видит текущий метод (semantic.sees_var)
        self.method: FuncDecl | None = None
        self.symbols: Symbols = scope_symbols([])  # таблица имён текущего метода или тела модуля (onecpp.symbols)
        self.stmt_head: int | None = None  # id узла в начале оператора (at_head)
        self.comments: list = []  # Module.comments, если keep_comments

    @property
    def warnings(self) -> list[str]:
        """W100 и W323 последнего модуля (Prepared.warnings) — считаются при первом чтении."""
        return list(self.prepared.warnings) if self.prepared is not None else []

    def source_line(self, bsl_line: int) -> int:
        """Строка исходника 1C++ для строки BSL; 0 — служебная строка (функции компилятора,
        обвязка запуска): ошибка в обвязке точки входа не приписывается последнему методу модуля."""
        return self.source_map[bsl_line - 1] if 1 <= bsl_line <= len(self.source_map) else 0

    def may_alias(self, name: str) -> bool:
        """Может ли переменная быть той же ячейкой, что и другая с другим именем: параметр по ссылке (вызов Ф(Х, Х))
        или общая ячейка — Перем модуля, реквизит, — переданная в него (Symbols.may_alias). Локальные — не могут."""
        return self.method is not None and self.symbols.may_alias(name)

    def array_alias(self, target: str, element: str) -> bool:
        target, element = target.lower(), element.lower()
        if target == element or self.may_alias(target) and self.may_alias(element):
            return True
        if self.method is None or self.context is not None and self.context.complete:
            return False
        # При вставке BSL в модуль без описателя неявное имя может оказаться его реквизитом.
        for param, other in ((target, element), (element, target)):
            p = self.symbols.params.get(param)
            if p is not None and not p.by_val and other not in self.symbols.params and other not in self.symbols.declared:
                return True
        return False

    def pad(self) -> str:
        return self.indent_unit * self.level

    def new_tmp(self, kind: str) -> str:
        self.tmp_counter += 1
        return f"{HELPER_PREFIX}{kind}{self.tmp_counter}"

    # ---------- выражения ----------

    def emit_args(self, args: list[Node]) -> str:
        return ", ".join(self.emit_expr(a) for a in args)

    def emit_expr(self, node: Node, parent: int = 0) -> str:
        text, prec = self._expr(node)
        return f"({text})" if prec < parent else text

    def emit_postfix_base(self, node: Node, member: bool = False) -> str:
        """Объект перед .Имя, .Метод() и [Индекс]. Непустой литерал массива — уже вызов
        служебной функции; остальное (Новый, {...}, [], выражение в скобках, ?(...))
        оборачивается вызовом _1cppВыражение(...)."""
        if isinstance(node, POSTFIX_BASES) or (isinstance(node, ArrayLit) and node.elements):
            return self.emit_expr(node, ATOM)
        if isinstance(node, Ternary) and not value_base(node, member, id(node) == self.stmt_head):
            return self.emit_expr(node, ATOM)
        self.object_helper = True
        return f"{HELPER_PREFIX}Выражение({self.emit_expr(node)})"

    def _expr(self, node: Node) -> tuple[str, int]:
        if isinstance(node, NumberLit):
            return node.value, ATOM
        if isinstance(node, StringLit):
            return encode_string(node.value, self.pad()), ATOM
        if isinstance(node, BoolLit):
            return ("Истина" if node.value else "Ложь"), ATOM
        if isinstance(node, UndefLit):
            return "Неопределено", ATOM
        if isinstance(node, NullLit):
            return "NULL", ATOM
        if isinstance(node, DateLit):
            return node.text, ATOM
        if isinstance(node, AwaitExpr):
            # Ждать — слабее всех операций: (Ждать Ф()) + 1, а не Ждать Ф() + 1, чей смысл зависел бы от приоритета 1С
            return "Ждать " + self.emit_expr(node.operand, PREC["neg"]), 0
        if isinstance(node, SkippedArg):
            return "", ATOM  # Ф(1, , 3) — пропуск уходит в BSL пропуском, а не Неопределено
        if isinstance(node, VarRef):
            return node.name, ATOM
        if isinstance(node, UnaryOp):
            if node.op == "!":
                return "Не " + self.emit_expr(node.operand, PREC["=="]), PREC["!"]
            inner = self.emit_expr(node.operand, PREC["neg"])
            if (isinstance(node.operand, UnaryOp) and node.operand.op in "-+") or isinstance(node.operand, Ternary):
                inner = f"({inner})"
            return node.op + inner, PREC["neg"]
        if isinstance(node, BinOp):
            p = PREC[node.op]
            left_prec = p + 1 if node.op in CMP_OPS else p
            left = self.emit_expr(node.left, left_prec)
            right = self.emit_expr(node.right, p + 1)
            if node.op in "+-*/%" and isinstance(node.right, UnaryOp) and node.right.op in "-+":
                right = f"({right})"  # А - (-Б)
            return f"{left} {BSL_OPS.get(node.op, node.op)} {right}", p
        if isinstance(node, Ternary):
            return f"?({self.emit_expr(node.cond)}, {self.emit_expr(node.then)}, {self.emit_expr(node.other)})", ATOM
        if isinstance(node, ArrayLit):
            if not node.elements:
                return "Новый Массив()", ATOM
            n = len(node.elements)
            self.array_arities.add(n)
            return f"{HELPER_PREFIX}Массив{n}({self.emit_args(node.elements)})", ATOM
        if isinstance(node, StructLit):
            if not node.items:
                return "Новый Структура()", ATOM
            keys = ", ".join(k for k, _ in node.items)
            values = ", ".join(self.emit_expr(v) for _, v in node.items)
            return f'Новый Структура("{keys}", {values})', ATOM
        if isinstance(node, NewObj):
            return f"Новый {node.type_name}({self.emit_args(node.args)})", ATOM
        if isinstance(node, NewDynamic):
            return f"Новый({self.emit_args(node.args)})", ATOM
        if isinstance(node, FuncCall):
            return f"{node.name}({self.emit_args(node.args)})", ATOM
        if isinstance(node, MethodCall):
            return f"{self.emit_postfix_base(node.obj, True)}.{node.method}({self.emit_args(node.args)})", ATOM
        if isinstance(node, PropAccess):
            return f"{self.emit_postfix_base(node.obj, True)}.{node.prop}", ATOM
        if isinstance(node, IndexAccess):
            return f"{self.emit_postfix_base(node.obj)}[{self.emit_expr(node.index)}]", ATOM
        raise ValueError(f"Неизвестный узел выражения: {node!r}")

    # ---------- операторы ----------

    def line(self, text: str) -> list[str]:
        return [SrcLine(self.pad() + text, self.src_line)]

    def end_line(self, node: Node, k: int, text: str) -> list[str]:
        """Строка, которая закрывает k-й блок оператора (Иначе, КонецЕсли, КонецЦикла, Исключение…): её строка
        исходника — «}» этого блока (Node.ends), — по ней комментарий в конце блока встаёт перед ней (place_comments)."""
        src = node.ends[k] if 0 <= k < len(node.ends) else self.src_line
        return [SrcLine(self.pad() + text, src)]

    def commented_else(self, node: IfStmt | SwitchStmt) -> bool:
        """Пояснение внутри пустой ветки сохраняет Иначе в BSL."""
        return bool(node.else_line and node.ends and any(
            node.else_line <= line < node.ends[-1] for line, _, _ in self.comments))

    def body(self, stmts: list[Node]) -> list[str]:
        self.level += 1
        try:
            out: list[str] = []
            for s in stmts:
                out.extend(self.emit_stmt(s))
            return out
        finally:
            self.level -= 1

    def loop_body(self, loop: Node, stmts: list[Node]) -> list[str]:
        self.loops.append(loop)
        try:
            return self.body(stmts)
        finally:
            self.loops.pop()

    def emit_target(self, target: Node) -> str:
        return self.at_head(target, lambda: self.emit_expr(target, ATOM))

    def at_head(self, node: Node, emit):
        """Начало оператора (цель присваивания, вызов-оператор): ?(…) здесь 1С не компилирует и с .Имя."""
        saved = self.stmt_head
        self.stmt_head = id(chain_head(node))
        try:
            return emit()
        finally:
            self.stmt_head = saved

    def emit_stmt(self, node: Node) -> list[str]:
        """Оператор -> строки BSL; на время разбора строка исходника — строка оператора."""
        saved = self.src_line
        if node.line:
            self.src_line = self.current_line = node.line
        try:
            return self._emit_stmt(node)
        finally:
            self.src_line = saved

    def _emit_stmt(self, node: Node) -> list[str]:
        if isinstance(node, AssignStmt):
            return self.emit_assign(node)
        if isinstance(node, AugAssign):
            return self.emit_aug(node)
        if isinstance(node, ExprStmt):
            return self.line(self.at_head(node.expr, lambda: self.emit_expr(node.expr)) + ";")
        if isinstance(node, ReturnStmt):
            return self.line(f"Возврат {self.emit_expr(node.expr)};" if node.expr else "Возврат;")
        if isinstance(node, BreakStmt):
            return self.line("Прервать;")
        if isinstance(node, ContinueStmt):
            out: list[str] = []
            loop = self.loops[-1]
            if isinstance(loop, CForStmt) and loop.step is not None and id(loop) not in self.head_step:
                # Продолжить в 1С прыгает на проверку условия Пока — шаг выполняем сами,
                # иначе Для (i = 0; i < 10; i++) с Продолжить зациклится (3.1).
                out.extend(self.emit_stmt(loop.step))
            return out + self.line("Продолжить;")
        if isinstance(node, IfStmt):
            return self.emit_if(node)
        if isinstance(node, PreprocIf):
            return self.emit_preproc(node)
        if isinstance(node, RegionMark):  # с начала строки, как в БСП
            return [SrcLine(f"#Область {node.name}" if node.name is not None else "#КонецОбласти",
                            self.src_line, self.pad())]
        if isinstance(node, WhileStmt):
            return (
                self.line(f"Пока {self.emit_expr(node.cond)} Цикл")
                + self.loop_body(node, node.body)
                + self.end_line(node, 0, "КонецЦикла;")
            )
        if isinstance(node, ForEachStmt):
            return (
                self.line(f"Для Каждого {node.var} Из {self.emit_expr(node.iterable)} Цикл")
                + self.loop_body(node, node.body)
                + self.end_line(node, 0, "КонецЦикла;")
            )
        if isinstance(node, RangeForStmt):
            start = self.emit_expr(node.init.expr)
            stop = self.emit_expr(node.stop)
            return (self.line(f"Для {node.init.target.name} = {start} По {stop} Цикл")
                    + self.loop_body(node, node.body) + self.end_line(node, 0, "КонецЦикла;"))
        if isinstance(node, CForStmt):
            if node.step is not None and continue_in_try(node.body):
                return self.emit_cfor_head_step(node)
            out = self.emit_stmt(node.init) if node.init is not None else []
            cond = self.emit_expr(node.cond) if node.cond is not None else "Истина"
            out += self.line(f"Пока {cond} Цикл")
            out += self.loop_body(node, node.body)
            if node.step is not None:
                self.level += 1
                out += self.emit_stmt(node.step)
                self.level -= 1
            return out + self.end_line(node, 0, "КонецЦикла;")
        if isinstance(node, SwitchStmt):
            return self.emit_switch(node)
        if isinstance(node, TryStmt):
            return (
                self.line("Попытка")
                + self.body(node.body)
                + self.end_line(node, 0, "Исключение")
                + self.body(node.handler)
                + self.end_line(node, 1, "КонецПопытки;")
            )
        if isinstance(node, ThrowStmt):
            if node.args is not None:
                return self.line(f"ВызватьИсключение({self.emit_args(node.args)});")
            if node.expr is None:
                return self.line("ВызватьИсключение;")
            text = self.emit_expr(node.expr)
            if text.startswith("("):
                return self.line(f"ВызватьИсключение({text});")
            return self.line(f"ВызватьИсключение {text};")
        if isinstance(node, VarDecl):
            return self.line(self.emit_var_decl(node))
        raise ValueError(f"Неизвестный оператор: {node!r}")

    def emit_cfor_head_step(self, node: CForStmt) -> list[str]:
        """Для (;;) с Продолжить внутри Попытка/Исключение: шаг — в начале итерации.

        Обычно шаг выводится и перед каждым Продолжить, но внутри Попытка он оказался бы под
        её обработчиком (ошибка шага перехватывалась бы ею), а внутри Исключение — при ещё
        текущей ошибке. В байт-коде Продолжить сначала выходит из Попытка (EndTry/EndCatch),
        потом выполняет шаг. Здесь — так же: Продолжить просто идёт на
        начало, а шаг выполняется там, кроме первой итерации."""
        out = self.emit_stmt(node.init) if node.init is not None else []
        first = self.new_tmp("Первый")
        out += self.line(f"{first} = Истина;")
        out += self.line("Пока Истина Цикл")
        self.level += 1
        out += self.line(f"Если {first} Тогда")
        self.level += 1
        out += self.line(f"{first} = Ложь;")
        self.level -= 1
        out += self.line("Иначе")
        self.level += 1
        out += self.emit_stmt(node.step)
        self.level -= 1
        out += self.line("КонецЕсли;")
        if node.cond is not None:
            out += self.line(f"Если Не ({self.emit_expr(node.cond)}) Тогда")
            self.level += 1
            out += self.line("Прервать;")
            self.level -= 1
            out += self.line("КонецЕсли;")
        self.level -= 1
        self.head_step.add(id(node))
        out += self.loop_body(node, node.body)
        return out + self.end_line(node, 0, "КонецЦикла;")  # строка «}»: комментарий в конце тела — до неё

    def emit_assign(self, node: AssignStmt) -> list[str]:
        target, expr = node.target, node.expr
        if (
            isinstance(target, VarRef)
            and isinstance(expr, ArrayLit)
            and all(
                isinstance(e, LITERALS)
                or isinstance(e, VarRef) and not self.array_alias(target.name, e.name)
                for e in expr.elements
            )
        ):
            # Читаемая развёртка из спецификации. Только когда элементы не читают саму
            # переменную: иначе Х = Массив(Х) положил бы массив сам в себя. Это же бывает и
            # при разных именах, если оба — параметры по ссылке или Перем модуля: Ф(Х, Х) с
            # А = [Б, 10] — тогда через _1cppМассивN, он читает Б до записи.
            out = self.line(f"{target.name} = Новый Массив();")
            for e in expr.elements:
                out += self.line(f"{target.name}.Добавить({self.emit_expr(e)});")
            return out
        return self.line(f"{self.emit_target(target)} = {self.emit_expr(expr)};")

    def emit_aug(self, node: AugAssign) -> list[str]:
        """Х += Е -> Х = Х + Е; объект и индекс вычисляются один раз."""
        out: list[str] = []
        target = node.target
        if isinstance(target, PropAccess) and not is_simple(target.obj):
            tmp = self.new_tmp("Объект")
            out += self.line(f"{tmp} = {self.emit_expr(target.obj)};")
            target = PropAccess(VarRef(tmp), target.prop)
        elif isinstance(target, IndexAccess):
            obj, index = target.obj, target.index
            if not is_simple(obj):
                tmp = self.new_tmp("Объект")
                out += self.line(f"{tmp} = {self.emit_expr(obj)};")
                obj = VarRef(tmp)
            if not is_simple(index):
                tmp = self.new_tmp("Индекс")
                out += self.line(f"{tmp} = {self.emit_expr(index)};")
                index = VarRef(tmp)
            target = IndexAccess(obj, index)
        value = BinOp(target, node.op, node.expr)
        return out + self.line(f"{self.emit_target(target)} = {self.emit_expr(value)};")

    def line_at(self, src: int, text: str) -> list[str]:
        """Строка BSL со своей строкой исходника (условие ИначеЕсли, значение Кейс), а не
        строкой начала Если/Выбор: ошибка в условии — в его строке."""
        return [SrcLine(self.pad() + text, src or self.src_line)]

    def emit_if(self, node: IfStmt) -> list[str]:
        out: list[str] = []
        for i, (cond, body) in enumerate(node.branches):
            kw = "Если" if i == 0 else "ИначеЕсли"
            # ИначеЕсли — строка условия: в «} ИначеЕсли (…) {» она же строка «}», а ИначеЕсли на своей строке ошибку
            # в условии и комментарий между «}» и ИначеЕсли относит к своей строке, не к «}»
            src = (cond.line or (node.ends[i - 1] if i - 1 < len(node.ends) else 0)) if i else 0
            out += self.line_at(src, f"{kw} {self.emit_expr(cond)} Тогда")
            out += self.body(body)
        if node.else_body or self.commented_else(node):
            out += self.line_at(node.else_line, "Иначе")
            out += self.body(node.else_body)
        return out + self.end_line(node, len(node.branches) - (0 if node.else_body is not None else 1), "КонецЕсли;")

    def emit_preproc(self, node: PreprocIf) -> list[str]:
        """Директивы — с начала строки, как в БСП; операторы веток — на уровне окружающего кода."""
        out: list[str] = []

        def directive(k: int, text: str) -> SrcLine:
            at = node.ends[k - 1] if 0 < k <= len(node.ends) else self.src_line
            return SrcLine(text, at or self.src_line, self.pad())

        for i, (cond, body) in enumerate(node.branches):
            out.append(directive(i, f"{'#Если' if i == 0 else '#ИначеЕсли'} {render_preproc(cond)} Тогда"))
            for s in body:
                out += self.emit_stmt(s)
        k = len(node.branches)
        if node.else_body is not None:
            out.append(directive(k, "#Иначе"))
            k += 1
            for s in node.else_body:
                out += self.emit_stmt(s)
        return out + [directive(k, "#КонецЕсли")]

    def emit_switch(self, node: SwitchStmt) -> list[str]:
        out: list[str] = []
        subject = node.expr
        if not is_simple(subject) or switch_needs_snapshot(node):
            # Выражение Выбор вычисляется один раз.
            tmp = self.new_tmp("Выбор")
            out += self.line(f"{tmp} = {self.emit_expr(subject)};")
            subject = VarRef(tmp)
        target = self.emit_expr(subject, PREC["=="] + 1)
        if not node.cases:
            for s in node.default_body or []:
                out += self.emit_stmt(s)
            return out
        for i, (vals, body) in enumerate(node.cases):
            kw = "Если" if i == 0 else "ИначеЕсли"
            parts = [f"{target} = {self.emit_expr(v, PREC['=='] + 1)}" for v in vals]
            cond = parts[0] if len(parts) == 1 else " Или ".join(f"({p})" for p in parts)
            out += self.line_at(vals[0].line, f"{kw} {cond} Тогда")
            out += self.body(body)
        if node.default_body or self.commented_else(node):
            out += self.line_at(node.else_line, "Иначе")
            out += self.body(node.default_body)
        return out + self.end_line(node, len(node.ends) - 1, "КонецЕсли;")

    def emit_var_decl(self, node: VarDecl) -> str:
        names = ", ".join(f"{n} Экспорт" if export else n for n, export in node.names)
        return f"Перем {names};"

    def emit_method(self, node: FuncDecl) -> list[str]:
        kw, end = ("Функция", "КонецФункции") if node.is_func else ("Процедура", "КонецПроцедуры")
        params = []
        for p in node.params:
            text = ("Знач " if p.by_val else "") + p.name
            if p.default is not None:
                text += " = " + self.emit_expr(p.default)
            params.append(text)
        header = ("Асинх " if node.is_async else "") + f"{kw} {node.name}({', '.join(params)})" + (
            " Экспорт" if node.export else "")
        self.src_line = node.line
        self.method = node
        self.visible_vars = (module_vars_of(self.prepared.module, node, context=self.context, form=self.prepared.form)
                             if self.prepared is not None else set(self.module_vars))
        self.symbols = scope_symbols(node.body, node.params, self.visible_vars, self.outer_for(node))
        try:
            inside = []
            if self.keep_comments and node.ends:
                last = node.comment_end if node.comment_end is not None else node.ends[0]
                inside = [c for c in self.comments if (node.head_line or node.line) <= c[0] <= last]
            mark, prefix, rest = self.method_prefix(node, inside)
            out = self.line(header) + self.body(node.body) + self.end_line(node, 0, end)
            return mark + prefix + (self.place_comments(out, rest) if rest else out)
        finally:
            self.src_line = 0
            self.method = None
            self.symbols = scope_symbols([])
            self.visible_vars = set()

    def place_comments(self, lines: list[SrcLine], comments: list) -> list[SrcLine]:
        """Комментарии исходника 1C++ внутри метода — в его BSL (keep_comments: пояснения и указания АПК вида
        «// АПК:277-выкл» в модулях БСП). У каждой строки BSL есть строка исходника (у закрытия
        блока — строка его «}»): комментарий в конце строки кода — в конец первой строки BSL из той же строки, отдельный —
        перед первой строкой BSL ниже него, с её отступом (перед КонецЕсли, Иначе… — с отступом блока)."""
        out = list(lines)
        for line, text, own in comments:
            if not own:
                k = next((i for i, x in enumerate(out) if getattr(x, "src", 0) == line), None)
                # Несколько аннотаций и заголовок могут делить строку. Пояснение идёт за последней частью.
                while (k is not None and k + 1 < len(out) and out[k].lstrip().startswith("&")
                       and getattr(out[k + 1], "src", 0) == line):
                    k += 1
                if k is None:
                    # строка внутри многострочного оператора (конец текста запроса «…"; // …»): в конец оператора,
                    # который на ней стоит, — с ближайшим началом не ниже этой строки (не шаг Для (;;) в конце тела:
                    # его строка — заголовок цикла, выше)
                    best = max((x.src for x in out[1:] if 0 < getattr(x, "src", 0) <= line
                                and not x.lstrip().startswith("//")), default=0)
                    k = next((i for i, x in enumerate(out) if i and getattr(x, "src", 0) == best), None) if best else None
                if k is not None:
                    out[k] = SrcLine(out[k] + " " + text, out[k].src, out[k].comment_indent)
                    continue
            srcs = [getattr(x, "src", 0) for x in out]
            k = next((i for i, s in enumerate(srcs) if i and s > line), len(out) - 1)
            # строки не на своём месте — шаг Для (;;) перед Продолжить и в конце тела (строка исходника — заголовок,
            # выше всего, что до них): комментарий перед Продолжить или перед «}» — выше шага. Наибольшая строка
            # исходника выше — накопленным максимумом, один проход на комментарий
            highest = list(itertools.accumulate(srcs, max))
            while k > 1 and 0 < srcs[k - 1] < highest[k - 2]:
                k -= 1
            nxt = out[k]
            indent = nxt[: len(nxt) - len(nxt.lstrip())]
            word = re.match(r"\w+", nxt.lstrip())
            if word is not None and word.group() in CLOSERS:  # слово целиком: ИначеРезультат = 1 — не Иначе
                indent += self.indent_unit
            elif nxt.comment_indent is not None:
                indent = nxt.comment_indent
            out.insert(k, SrcLine(indent + text, line))
        return out

    def method_prefix(self, node: FuncDecl, comments):
        """Привязать хвост к последней аннотации строки до переноса «Устарела.» в начало описания."""
        rows = [(node.doc_lines[i] if i < len(node.doc_lines) else 0, 0, text)
                for i, text in enumerate(node.doc)]
        mark = self.deprecation_comment(node)
        # Только описание метода образует единый блок с пометкой «Устарела.».
        docs = []
        if mark:
            docs = [SrcLine(text, line) for line, _, text in rows]
            rows.clear()
        if node.directive:
            at = node.directive_line or node.head_line or node.line
            rows.append((at, node.directive_col, self.pad() + f"&{node.directive}"))
        if node.extension:
            annotation, target = node.extension
            rows.append((node.extension_line, node.extension_col, f'&{annotation}("{target}")'))
        rest = []
        tails = []
        for line, text, own in comments:
            if line >= node.line:
                rest.append((line, text, own))
            elif own:
                rows.append((line, 0, text))
            else:
                tails.append((line, text))

        prefix = []
        annotations = []
        for line, col, text in sorted(rows, key=lambda row: row[:2]):
            if col:
                annotations.append((line, col, prefix, len(prefix)))
            prefix.append(SrcLine(text, line))
        if mark:
            annotations.append((node.deprecated_line, node.deprecated_col, mark, 0))
            annotations.append((*node.deprecated_end_position, mark, -1))
        annotations.sort(key=lambda row: row[:2])
        for line, text in tails:
            # Строка может заканчиваться внутри многострочной аннотации.
            for start, _, group, i in reversed(annotations):
                if start <= line:
                    group[i] = SrcLine(group[i] + " " + text, group[i].src)
                    break
        return mark + docs, prefix, rest

    def deprecation_comment(self, node: FuncDecl) -> list[SrcLine]:
        """EDT и BSL Language Server узнают устаревший метод по первой строке описания."""
        if node.deprecated is None:
            return []
        lines = [s.strip() for s in node.deprecated.splitlines()] or [""]
        first = f"{node.deprecated_word}." + (f" {lines[0]}" if lines[0] else "")
        start = node.deprecated_line or node.line
        out = [SrcLine(self.pad() + f"// {first}", start)]
        for i, text in enumerate(lines[1:], 1):
            out.append(SrcLine(self.pad() + f"// {text}".rstrip(), (node.deprecated_text_line or start) + i))
        return out

    def emit_array_helper(self, n: int) -> list[str]:
        # Локальная переменная — только с префиксом _1cpp: обычное имя (Результат) в 1С
        # разрешилось бы в Перем модуля пользователя и затёрло её.
        params = ", ".join(f"Знач Э{i}" for i in range(1, n + 1))
        res = f"{HELPER_PREFIX}Элементы"
        out = [f"Функция {HELPER_PREFIX}Массив{n}({params})", f"{self.indent_unit}{res} = Новый Массив();"]
        out += [f"{self.indent_unit}{res}.Добавить(Э{i});" for i in range(1, n + 1)]
        return out + [f"{self.indent_unit}Возврат {res};", "КонецФункции"]

    def emit_object_helper(self) -> list[str]:
        value = f"{HELPER_PREFIX}Значение"
        return [
            f"Функция {HELPER_PREFIX}Выражение(Знач {value})",
            f"{self.indent_unit}Возврат {value};",
            "КонецФункции",
        ]

    def transpile(self, ast, extra_methods: str = "", extra_body: str = "") -> str:
        """Модуль 1С. ast — дерево (Module, плоский список parse_program()) или подготовленный модуль
        (semantic.prepare: lower и проверки не повторяются; описатель — context конструктора, без него — подготовленного).
        extra_methods / extra_body — готовый BSL обвязки: методы встают перед телом модуля (как требует 1С), строки
        тела — в конец. Карта строк — в self.source_map (служебные строки дают 0)."""
        try:
            return self._transpile(ast, extra_methods, extra_body)
        except RecursionError:
            raise too_deep(self.current_line) from None

    def _transpile(self, ast, extra_methods: str, extra_body: str) -> str:
        prepared = prepare(ast, self.own_context, extern=self.own_outer, form=self.own_form)
        module = prepared.module
        self.reset()
        self.context = prepared.context
        self.prepared = prepared
        self.module_vars = {name.lower() for d in module.variables for name, _ in d.names}
        self.comments = module.comments if self.keep_comments else []
        methods: list[list[str]] = []
        # Перем модуля в #Область и #Если (ОписаниеПеременных в БСП, под «#Если Сервер … Тогда» в модуле объекта):
        # директивы остаются открытыми — методы продолжают ту же вложенность, как в исходном тексте
        trailing = {line: text for line, text, own in self.comments if not own}
        comments_by_line = {line: text for line, text, _ in self.comments} if module.variables else {}

        def boundaries(previous, following, fallback=0):
            return [SrcLine(text + (" " + trailing[line] if line in trailing else ""), line or fallback)
                    for text, line in transition_lines(previous, following)]

        var_lines: list[str] = []
        guard: tuple = ()
        markers = sorted(module.markers, key=lambda mk: mk[0])
        mi = 0
        for v in module.variables:
            # Пустые блоки перед очередной Перем принадлежат секции переменных.
            while mi < len(markers) and markers[mi][0] == 0 and markers[mi][1][-1][0].line < v.line:
                nest = markers[mi][1]
                var_lines.extend(boundaries(guard, nest, v.line))
                guard = nest
                mi += 1
            transitions = boundaries(guard, v.nest, v.line)
            last = v.comment_end if v.comment_end is not None else v.line
            tail = trailing.get(last) if last >= v.line else None
            decl = []
            if v.directive:
                line = v.directive_line or v.line
                note = trailing.get(line) if line < v.line else None
                decl.append(SrcLine(f"&{v.directive}" + (" " + note if note else ""), line))
            if comments_by_line:
                # Промежуточные пояснения свёрнутого списка остаются перед объявлением.
                start = v.directive_line + 1 if v.directive_line and v.directive_line < v.line else v.line
                stop = last if tail else last + 1
                decl.extend(SrcLine(comments_by_line[i], i) for i in range(start, stop)
                            if i in comments_by_line)
            decl.append(SrcLine(self.emit_var_decl(v) + (" " + tail if tail else ""), v.line))
            var_lines.extend(transitions)
            var_lines.extend(decl)
            guard = v.nest
        first = markers[mi][1] if mi < len(markers) and markers[mi][0] == 0 else (
            module.methods[0].nest if module.methods else None)
        if first is not None:
            # открытым остаётся только общее с первым методом (#Если Сервер … вокруг всего модуля), область
            # ОписаниеПеременных закрывается сразу за Перем
            keep = 0
            while keep < min(len(guard), len(first)) and guard[keep][0] is first[keep][0] \
                    and guard[keep][1] == first[keep][1]:
                keep += 1
            # Одна цепочка может начаться с Перем в одной ветке и продолжиться методом в следующей.
            if (keep < min(len(guard), len(first)) and guard[keep][0] is first[keep][0]
                    and guard[keep][1] < first[keep][1]):
                keep += 1
            var_lines += boundaries(guard, guard[:keep])
            guard = guard[:keep]

        def move(target: tuple, line: int) -> None:
            # #Если / #ИначеЕсли / #Иначе / #КонецЕсли и #Область / #КонецОбласти между методами — отдельным
            # куском, через пустую строку; закрытие и следующее открытие — тоже через пустую строку, как в БСП
            nonlocal guard
            lines = boundaries(guard, target, line)
            while lines:
                k = next((i + 1 for i in range(len(lines) - 1)
                          if lines[i].startswith(("#КонецЕсли", "#КонецОбласти"))
                          and lines[i + 1].startswith(("#Если", "#Область"))), len(lines))
                methods.append(lines[:k])
                lines = lines[k:]
            guard = target

        for index, m in enumerate(module.methods):
            while mi < len(markers) and markers[mi][0] == index:  # пустые #Область и #Если перед методом
                move(markers[mi][1], m.line)
                mi += 1
            move(m.nest, m.line)
            methods.append(self.emit_method(m))
        for _, nest in markers[mi:]:
            move(nest, 0)
        self.symbols = scope_symbols(module.body, (), self.module_vars, self.outer_for(None))
        move((), 0)
        body: list[str] = []
        for s in module.body:
            body.extend(self.emit_stmt(s))
        helpers = [self.emit_array_helper(n) for n in sorted(self.array_arities)]
        if self.object_helper:
            helpers.append(self.emit_object_helper())
        if helpers and (directive := helper_directive(module, prepared.context, prepared.form)):
            helpers = [[directive, *h] for h in helpers]
        methods += helpers
        if extra_methods.strip():
            methods.append(extra_methods.strip("\n").split("\n"))
        # Сохраняем шапку файла, включая уведомления об авторских правах.
        out: list[str] = [SrcLine(text, 0) for text in module.header] + ([""] if module.header else [])
        out += var_lines
        if out and out[-1] != "":
            out.append("")
        for m in methods:
            out.extend(m)
            out.append("")
        out.extend(body)
        if extra_body.strip():
            out.extend(extra_body.strip("\n").split("\n"))
        text = "\n".join(out).rstrip() + "\n"
        self.source_map = []
        for item in out:
            self.source_map += [getattr(item, "src", 0)] * (item.count("\n") + 1)
        return text


def transpile(code_or_module) -> str:
    """Удобная обёртка: текст 1C++ (или Module, или подготовленный модуль semantic.prepare) -> текст модуля 1С."""
    module = parse(code_or_module) if isinstance(code_or_module, str) else code_or_module
    return BSLTranspiler().transpile(module)
