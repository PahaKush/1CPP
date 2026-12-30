# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Бэкенд №2: компилятор 1C++ в байт-код стековой машины в стиле ВМ 1С."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from decimal import Decimal

from .ast_utils import CALLS, LOOPS, byref_cells, chain_head, switch_needs_snapshot, walk
from .context import directives_split
from .dynamic_bsl import Goto, Label, parse_fragment
from .errors import CompileError, too_deep
from .lexer import EXECUTE_WORDS
from .lowering import value_base
from .nodes import (
    LITERALS,
    LVALUES,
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
from .platform_data import (
    GLOBAL_CONTEXT_1C,
    GLOBAL_FUNCTION_NAMES_1C,
    dynamic_absent_values,
    platform_context,
    platform_values,
)
from .preproc import VM_SYMBOLS, guard_active, guard_text
from .runtime import EXACT, EmulatorLimit, OneCError, builtin_arity, date_from_value, to_utf16
from .semantic import (
    analyzed_module,
    check_calls,
    check_constructors,
    first_reads,
    form_side,
    method_table,
    prepare,
    undeclared_reads,
    visible_var,
)
from .symbols import method_shadow

BIN_OPS = {
    "+": "Add", "-": "Sub", "*": "Mul", "/": "Div", "%": "Mod",
    "==": "Cmp", "!=": "Neq", ">=": "Gte", "<=": "Lte", ">": "Gt", "<": "Lt",
}


@dataclass
class Instr:
    op: str
    arg: object = 0
    comment: str = ""
    col: int = 0
    position: tuple[int, int] | None = None  # обращение на продолжении оператора


@dataclass
class ParamInfo:
    name: str
    by_val: bool
    default: int | None  # индекс константы или None (тогда Неопределено)
    default_kind: str = ""  # для Истина/Ложь/Неопределено/NULL без константы

    @property
    def optional(self) -> bool:
        return self.default is not None or bool(self.default_kind)


@dataclass
class MethodInfo:
    name: str
    is_func: bool
    params: list[ParamInfo]
    export: bool
    entry: int = 0
    exit: int = 0
    locals: list[str] = field(default_factory=list)
    mod_slots: tuple[int, ...] = ()  # ячейки Перем, видимые методу и его динамическому BSL
    origin: tuple[str, str] | None = None
    is_async: bool = False

    @property
    def required(self) -> int:
        """Обязательных аргументов — до последнего параметра без умолчания (как semantic.required_args)."""
        return max((i + 1 for i, p in enumerate(self.params) if not p.optional), default=0)


@dataclass
class Program:
    constants: list[tuple[str, object, str]]  # (тип, значение, как показать)
    module_vars: list[str]
    methods: list[MethodInfo]
    main_locals: list[str]
    main_entry: int
    code: list[Instr]
    warnings: list[str] = field(default_factory=list)
    linked_modules: tuple[str, ...] = ()

    def method_index(self, name: str) -> int:
        for i, m in enumerate(self.methods):
            if m.name.lower() == name.lower():
                return i
        raise KeyError(name)

    def listing(self) -> str:
        out = ["=== ТАБЛИЦА КОНСТАНТ (Const) ==="]
        for i, (kind, _, shown) in enumerate(self.constants):
            out.append(f"  [{i}] {kind:<6} : {shown}")
        if self.methods:
            out.append("\n=== ТАБЛИЦА МЕТОДОВ МОДУЛЯ (Meth) ===")
            for i, m in enumerate(self.methods):
                kind = "Функция" if m.is_func else "Процедура"
                exp = ", Экспорт" if m.export else ""
                out.append(f"  [{i}] {kind:<9} {m.name} (параметров: {len(m.params)}, точка входа: {m.entry}{exp})")
                out.append(f"      локальные (Var): {', '.join(f'[{j}] {v}' for j, v in enumerate(m.locals)) or '—'}")
        out.append("\n=== ПЕРЕМЕННЫЕ МОДУЛЯ (Var тела модуля; LdModVar — только Перем) ===")
        mod = {v.lower() for v in self.module_vars}
        for i, v in enumerate(self.main_locals):
            if v.startswith("0&"):
                out.append(f"  [{i}] {v[2:]}  (Перем, &НаКлиенте)")
            else:
                out.append(f"  [{i}] {v}{'  (Перем)' if v.lower() in mod else ''}")
        if not self.main_locals:
            out.append("  —")
        out.append(f"\n=== СЕКЦИЯ ОПЕРАЦИЙ (Cmd), тело модуля с адреса {self.main_entry} ===")
        out.append(f"{'Адрес':<6} | {'ОпКод':<10} | {'Арг':<4} | Описание")
        out.append("-" * 65)
        for addr, ins in enumerate(self.code):
            out.append(f"{addr:<6} | {ins.op:<10} | {ins.arg!s:<4} | ; {ins.comment}")
        return "\n".join(out)


class Scope:
    """Таблица переменных одного метода или тела модуля (без учёта регистра)."""

    def __init__(self, outer: tuple[str, ...] | list[str] = ()) -> None:
        # Номера общих ячеек совпадают с кадром вызова. Служебные слоты сохраняют
        # место в кадре, но недоступны по имени даже компилятору вложенного текста.
        self.names = list(outer)
        self.index = {name.lower(): i for i, name in enumerate(outer) if not name.startswith("0")}
        self.explicit = set(self.index)  # внешние имена, параметры и Перем перекрывают переменные модуля

    def get(self, name: str, explicit: bool = False) -> int:
        key = name.lower()
        if key not in self.index:
            self.index[key] = len(self.names)
            self.names.append(name)
        if explicit:
            self.explicit.add(key)
        return self.index[key]

    def has(self, name: str) -> bool:
        return name.lower() in self.index


@dataclass
class LoopCtx:
    kind: str  # while | cfor | range | foreach
    top: int
    break_jumps: list[int] = field(default_factory=list)
    continue_jumps: list[int] = field(default_factory=list)
    has_tmp: bool = False


class BytecodeCompiler:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Состояние одной компиляции: повторный compile() на том же объекте начинает с нуля."""
        self.current_line = 0
        self.decl: FuncDecl | None = None  # компилируемый метод (None — тело модуля)
        self.form = False  # модуль формы: Перем по директивам
        self.module_decls: list[tuple[VarDecl, dict[str, int]]] = []  # Перем модуля -> {имя: ячейка тела модуля}
        self.mod_slots: dict[str, int] = {}  # Перем модуля, которые видит текущий метод: имя -> ячейка
        self.constants: list[tuple[str, object, str]] = []
        self.const_index: dict[tuple[str, object], int] = {}
        self.module_scope = Scope()
        self.scope = Scope()
        self.code: list[Instr] = []
        self.methods: list[MethodInfo] = []
        self.meth_index: dict[str, int] = {}
        self.exports: dict[str, dict[str, int]] = {}  # доступные модули в Вычислить, включая пустые
        self.skipped_methods: dict[str, FuncDecl] = {}  # под #Если, ложным в эмуляторе (preproc.VM_SYMBOLS)
        self.control: list[object] = []  # LoopCtx | "try" | "catch" — для Прервать/Продолжить/Возврат
        self.tmp_depth = 0
        self.hidden_counter = 0
        self.return_jumps: list[int] = []
        self.stmt_head: int | None = None  # id начала цели присваивания или вызова-оператора (value_base)

    # ---------- таблицы ----------

    def const(self, kind: str, value: object, shown: str) -> int:
        key = (kind, value)
        if key not in self.const_index:
            self.const_index[key] = len(self.constants)
            self.constants.append((kind, value, shown))
        return self.const_index[key]

    def name_const(self, name: str) -> int:
        return self.const("Имя", name, f'"{name}"')

    def number_const(self, text: str) -> int:
        # normalize в точном контексте: по умолчанию 30-значный литерал округлялся до 28 цифр; -0 — это 0: Decimal("-0")
        # равен Decimal(0) и ключом таблицы, и «-0» досталось бы всем нулям модуля
        value = Decimal(text).normalize(EXACT)
        return self.const("Число", value, text) if value else self.const("Число", Decimal(0), "0")

    def string_const(self, value: str) -> int:
        return self.const("Строка", to_utf16(value), '"' + value.replace('"', '""').replace("\n", "\\n") + '"')

    def date_const(self, node: DateLit) -> int:
        return self.const("Дата", date_from_value(node.value), node.text)

    def emit(self, op: str, arg: object = 0, comment: str = "", *, at: Node | None = None) -> int:
        position = (at.line, at.col) if at and at.line and at.col and at.line != self.current_line else None
        self.code.append(Instr(op, arg, comment, position=position))
        return len(self.code) - 1

    def here(self) -> int:
        return len(self.code)

    def patch(self, addr: int, target: int | None = None) -> None:
        self.code[addr].arg = self.here() if target is None else target

    def hidden(self, base: str) -> int:
        self.hidden_counter += 1
        return self.scope.get(f"0{base}{self.hidden_counter}")

    # ---------- переменные ----------

    def module_slot(self, key: str) -> int | None:
        return None if key in self.scope.explicit else self.mod_slots.get(key)

    def load_var(self, name: str, comment: str) -> None:
        """В методе имя из Перем модуля — LdModVar, если его не перекрыл параметр
        или локальный Перем. Переменные тела модуля, заведённые присваиванием,
        в методах не видны, как и в 1С."""
        if (slot := self.module_slot(name.lower())) is not None:
            self.emit("LdModVar", slot, comment)
        elif self.is_global(name):
            # Символы, Метаданные… без своей Перем или параметра — свойство глобального контекста, а не переменная:
            # присваивание его не заводит (в 1С — «Поле объекта недоступно для записи»), Перем модуля с таким
            # именем — ошибка компиляции (semantic.check_declarations)
            self.emit("LdGlb", self.name_const(name), f"Свойство глобального контекста {name}")
        else:
            self.emit("LdVar", self.scope.get(name), comment)

    def is_global(self, name: str) -> bool:
        """Имя — свойство глобального контекста (LdGlb), а не переменная: без своей Перем или параметра, и не Перем
        модуля, видимая в методе."""
        key = name.lower()
        return key in GLOBAL_CONTEXT_1C and key not in self.scope.explicit and key not in self.mod_slots

    # ---------- выражения ----------

    def args(self, args: list[Node]) -> None:
        for a in args:
            self.compile_expr(a)
        self.emit("ArgNum", len(args), f"Кол-во аргументов = {len(args)}")

    def compile_expr(self, node: Node) -> None:
        if isinstance(node, NumberLit):
            self.emit("LdConst", self.number_const(node.value), f"Число {node.value}")
        elif isinstance(node, StringLit):
            idx = self.string_const(node.value)
            self.emit("LdConst", idx, f"Строка {self.constants[idx][2]}")
        elif isinstance(node, BoolLit):
            self.emit("LdTrue" if node.value else "LdFalse", 0, "Истина" if node.value else "Ложь")
        elif isinstance(node, UndefLit):
            self.emit("LdUndef", 0, "Неопределено")
        elif isinstance(node, SkippedArg):
            # не LdUndef: свой метод получит значение параметра по умолчанию, встроенная функция — своё умолчание
            self.emit("LdSkip", 0, "Пропущенный аргумент")
        elif isinstance(node, NullLit):
            self.emit("LdNull", 0, "NULL")
        elif isinstance(node, DateLit):
            self.emit("LdConst", self.date_const(node), f"Дата {node.text}")
        elif isinstance(node, AwaitExpr):
            self.compile_expr(node.operand)
            self.emit("Await", 0, "Ждать — продолжить после возврата управления")
        elif isinstance(node, NewDynamic):
            self.args(node.args)
            self.emit("NewDyn", 0, "Новый(Тип, Параметры)")
        elif isinstance(node, VarRef):
            self.load_var(node.name, f"Переменная {node.name}")
        elif isinstance(node, UnaryOp):
            self.compile_expr(node.operand)
            if node.op == "-":
                self.emit("Neg", 0, "Унарный минус")
            elif node.op == "!":
                self.emit("Not", 0, "Логическое НЕ")
            else:
                self.emit("Pos", 0, "Унарный плюс (приведение к числу)")
        elif isinstance(node, BinOp):
            if node.op in ("&&", "||"):
                self.compile_logic(node)
            else:
                self.compile_expr(node.left)
                self.compile_expr(node.right)
                self.emit(BIN_OPS[node.op], 0, f"Операция {node.op}")
        elif isinstance(node, Ternary):
            self.compile_expr(node.cond)
            j_else = self.emit("JmpFalse", 0, "?: ложь -> вторая ветка")
            self.compile_expr(node.then)
            j_end = self.emit("Jmp", 0, "?: выход")
            self.patch(j_else)
            self.compile_expr(node.other)
            self.patch(j_end)
        elif isinstance(node, ArrayLit):
            if self.needs_late_read(node.elements):
                self.args(node.elements)
                self.emit("MakeArray", 0, "Прочитать значения элементов и собрать массив")
            else:
                h = self.hidden("Массив")
                self.emit_new_array(lambda: self.emit("LdVar", h, "Скрытая переменная массива"), node.elements)
                self.emit("LdVar", h, "Массив — результат выражения")
        elif isinstance(node, StructLit):
            if node.items:
                keys = ", ".join(k for k, _ in node.items)
                idx = self.string_const(keys)
                self.emit("LdConst", idx, f"Ключи структуры {self.constants[idx][2]}")
                for _, v in node.items:
                    self.compile_expr(v)
            self.emit("ArgNum", len(node.items) + (1 if node.items else 0), "Аргументы конструктора")
            self.emit("New", self.name_const("Структура"), "Новый Структура")
        elif isinstance(node, NewObj):
            self.args(node.args)
            self.emit("New", self.name_const(node.type_name), f"Новый {node.type_name}")
        elif isinstance(node, FuncCall):
            self.compile_call(node, as_stmt=False)
        elif isinstance(node, MethodCall):
            if self.compile_export(node, as_stmt=False):
                return
            self.compile_base(node.obj, True)
            self.args(node.args)
            self.emit("CallFunc", self.name_const(node.method), f"Вызов функции .{node.method}()", at=node)
        elif isinstance(node, PropAccess):
            self.compile_base(node.obj, True)
            self.emit("LdProp", self.name_const(node.prop), f"Свойство .{node.prop}", at=node)
        elif isinstance(node, IndexAccess):
            self.compile_base(node.obj, False)
            self.compile_expr(node.index)
            self.emit("LdIdx", 0, "Элемент [индекс]")
        else:
            raise ValueError(f"Неизвестный узел выражения: {node!r}")

    def compile_base(self, base: Node, member: bool) -> None:
        """Объект перед .Имя, .Метод() и [Индекс]. ?: там, где транслятор оборачивает его в _1cppВыражение (Знач),
        — значением сразу, в скрытую переменную: Ф() в индексе или аргументе уже не подменит прочитанное
        (lowering.value_base)."""
        if value_base(base, member, id(base) == self.stmt_head):
            base = self.stash(base, "Объект", force=True)
        self.compile_expr(base)

    def compile_logic(self, node: BinOp) -> None:
        """&& и || с коротким замыканием, как И / Или в 1С."""
        short_op, short_val = ("JmpFalse", "LdFalse") if node.op == "&&" else ("JmpTrue", "LdTrue")
        long_val = "LdTrue" if node.op == "&&" else "LdFalse"
        self.compile_expr(node.left)
        j1 = self.emit(short_op, 0, f"{node.op}: левая часть решает")
        self.compile_expr(node.right)
        j2 = self.emit(short_op, 0, f"{node.op}: правая часть решает")
        self.emit(long_val, 0, f"{node.op}: результат")
        j_end = self.emit("Jmp", 0, f"{node.op}: выход")
        self.patch(j1)
        self.patch(j2)
        self.emit(short_val, 0, f"{node.op}: результат короткого замыкания")
        self.patch(j_end)

    def compile_export(self, node: MethodCall, *, as_stmt: bool) -> bool:
        if not isinstance(node.obj, VarRef) or node.obj.name.lower() not in self.exports:
            return False
        self.args(node.args)
        index = self.exports[node.obj.name.lower()].get(node.method.lower())
        self.emit("CallExportProc" if as_stmt else "CallExport", (index, node.method))
        return True

    def compile_call(self, node: FuncCall, as_stmt: bool) -> None:
        self.args(node.args)
        key = node.name.lower()
        if key in self.meth_index:
            op = "CallLoc" if as_stmt else "CallLocF"
            self.emit(op, self.meth_index[key], f"Вызов метода модуля {node.name}()")
        elif key in self.skipped_methods:
            # метод есть только под #Если, ложным во внешнем соединении: 1С там же не скомпилирует модуль
            m = self.skipped_methods[key]
            raise CompileError(
                f"Процедура или функция с указанным именем не определена ({node.name}): метод объявлен под "
                f"{guard_text(m.preproc)}, а эмулятор выполняет код внешнего соединения "
                f"({', '.join(sorted(VM_SYMBOLS))})", node.line, node.col,
            )
        else:
            op = "CallGlb" if as_stmt else "CallGlbF"
            self.emit(op, self.name_const(node.name), f"Вызов {node.name}() глобального контекста")

    @staticmethod
    def needs_late_read(elements: list[Node]) -> bool:
        """Вызов правее может изменить ячейку, в том числе выбранную через ?:.
        Как у аргументов _1cppМассивN, LdProp и LdIdx проверят доступ сразу, а ссылки
        останутся на стеке до MakeArray. Для независимых элементов достаточно Добавить."""
        for i, element in enumerate(elements):
            if any(isinstance(cell, LVALUES) for cell in byref_cells(element)):
                return any(isinstance(n, CALLS) for n in walk(elements[i + 1:]))
        return False

    def emit_new_array(self, load_target, elements: list[Node]) -> None:
        load_target()
        self.emit("ArgNum", 0, "0 аргументов конструктора")
        self.emit("New", self.name_const("Массив"), "Новый Массив")
        self.emit("Assign", 0, "Присвоить новый массив")
        m = self.name_const("Добавить")
        for el in elements:
            load_target()
            self.compile_expr(el)
            self.emit("ArgNum", 1, "1 аргумент в .Добавить()")
            self.emit("CallProc", m, ".Добавить(...)")

    def compile_lvalue(self, target: Node) -> None:
        if isinstance(target, VarRef):
            self.load_var(target.name, f"Приемник {target.name}")
        elif isinstance(target, PropAccess):
            self.compile_base(target.obj, True)
            self.emit("LdProp", self.name_const(target.prop), f"Приемник .{target.prop}", at=target)
        elif isinstance(target, IndexAccess):
            self.compile_base(target.obj, False)
            self.compile_expr(target.index)
            self.emit("LdIdx", 0, "Приемник [индекс]")
        else:
            raise ValueError(f"Недопустимый приемник присваивания: {target!r}")

    def may_alias(self, name: str) -> bool:
        """Параметр по ссылке или Перем модуля в методе — может быть той же ячейкой, что и другая
        переменная с другим именем (Ф(Х, Х)); локальная — не может. Как transpiler.may_alias."""
        if self.decl is None:
            return False
        key = name.lower()
        param = next((p for p in self.decl.params if p.name.lower() == key), None)
        if param is not None:
            return not param.by_val
        return self.module_slot(key) is not None

    def stash(self, node: Node, base: str, force: bool = False) -> Node:
        """Вычисляет node один раз в скрытую переменную (для += и Выбор); force — и переменную: её значение сейчас."""
        if isinstance(node, LITERALS) or isinstance(node, VarRef) and not force:
            return node
        h = self.hidden(base)
        name = self.scope.names[h]
        self.emit("LdVar", h, f"Скрытая переменная {name}")
        self.compile_expr(node)
        self.emit("Assign", 0, f"{name} = выражение (вычисляется один раз)")
        return VarRef(name)

    # ---------- операторы ----------

    def cleanup_to(self, depth: int) -> None:
        """EndTry, EndCatch и PopTmp для конструкций, из которых выходим переходом."""
        pending_tmp = 0
        for entry in reversed(self.control[depth:]):
            if entry == "try":
                self.emit("EndTry", 0, "Выход из Попытка переходом")
            elif entry == "catch":
                self.emit("EndCatch", 0, "Выход из Исключение переходом")
            elif isinstance(entry, LoopCtx) and entry.has_tmp:
                pending_tmp += 1
        if pending_tmp:
            self.emit("PopTmp", pending_tmp, "Снять временные значения циклов, из которых выходим")

    def prepare_loop_jump(self) -> LoopCtx:
        # Прервать и Продолжить попадают на код самого цикла. Он снимает своё временное значение.
        for depth in range(len(self.control), 0, -1):
            entry = self.control[depth - 1]
            if isinstance(entry, LoopCtx):
                self.cleanup_to(depth)
                return entry
        raise CompileError("Переход вне цикла")

    def compile_body(self, stmts: list[Node]) -> None:
        for s in stmts:
            self.compile_stmt(s)

    def line_num(self, node: Node) -> None:
        """LineNum перед оператором — строка исходника 1C++ для сообщений об ошибках."""
        if node.line:
            self.current_line = node.line
            self.code.append(Instr("LineNum", node.line, f"строка {node.line}", node.col))

    def compile_stmt(self, node: Node, last_in_method: bool = False) -> None:
        if not isinstance(node, LOOPS) and not isinstance(node, VarDecl):
            self.line_num(node)  # у циклов — в начале каждой итерации, см. ниже
        if isinstance(node, AssignStmt):
            target, expr = node.target, node.expr
            if (
                isinstance(target, VarRef)
                and isinstance(expr, ArrayLit)
                and all(
                    isinstance(e, LITERALS)
                    or (
                        isinstance(e, VarRef)
                        and e.name.lower() != target.name.lower()
                        and not self.is_global(e.name)
                        and not (self.may_alias(target.name) and self.may_alias(e.name))
                    )
                    for e in expr.elements
                )
            ):
                self.emit_new_array(lambda: self.load_var(target.name, f"Приемник {target.name}"), expr.elements)
                return
            self.stmt_head = id(chain_head(target))
            self.compile_lvalue(target)
            self.stmt_head = None
            self.compile_expr(expr)
            self.emit("Assign", 0, "Присвоить", at=target)
        elif isinstance(node, AugAssign):
            target = node.target
            if isinstance(target, PropAccess):
                target = PropAccess(self.stash(target.obj, "Объект"), target.prop)
            elif isinstance(target, IndexAccess):
                target = IndexAccess(self.stash(target.obj, "Объект"), self.stash(target.index, "Индекс"))
            self.compile_lvalue(target)
            self.compile_expr(BinOp(target, node.op, node.expr))
            self.emit("Assign", 0, f"Присвоить ({node.op}=)")
        elif isinstance(node, ExprStmt):
            if isinstance(node.expr, FuncCall):
                self.compile_call(node.expr, as_stmt=True)
            elif isinstance(node.expr, AwaitExpr):  # «Ждать П;» в async fn — оператор
                self.compile_expr(node.expr)
                self.emit("Pop", 0, "Результат Ждать не нужен")
            else:
                call = node.expr
                if self.compile_export(call, as_stmt=True):
                    return
                self.stmt_head = id(chain_head(call))
                self.compile_base(call.obj, True)
                self.stmt_head = None
                self.args(call.args)
                self.emit("CallProc", self.name_const(call.method), f"Вызов процедуры .{call.method}()", at=call)
        elif isinstance(node, ReturnStmt):
            if node.expr is not None:
                self.compile_expr(node.expr)
                self.emit("Ret", 0, "Запомнить возвращаемое значение")
            if not last_in_method:
                self.cleanup_to(0)
                self.return_jumps.append(self.emit("Jmp", 0, "Возврат: на выход из метода"))
        elif isinstance(node, BreakStmt):
            loop = self.prepare_loop_jump()
            loop.break_jumps.append(self.emit("Jmp", 0, "Прервать"))
        elif isinstance(node, ContinueStmt):
            loop = self.prepare_loop_jump()
            if loop.kind in ("cfor", "range"):
                loop.continue_jumps.append(self.emit("Jmp", 0, "Продолжить: на шаг цикла"))
            else:
                self.emit("Jmp", loop.top, "Продолжить: на следующую итерацию")
        elif isinstance(node, IfStmt):
            self.compile_if(node)
        elif isinstance(node, WhileStmt):
            ctx = LoopCtx("while", self.here())
            self.line_num(node)
            self.compile_expr(node.cond)
            j_exit = self.emit("JmpFalse", 0, "Условие Пока ложно -> выход")
            self.loop(ctx, node.body)
            self.emit("Jmp", ctx.top, "На начало цикла Пока")
            self.patch(j_exit)
            self.close_loop(ctx)
        elif isinstance(node, RangeForStmt):
            self.compile_range(node)
        elif isinstance(node, CForStmt):
            self.compile_cfor(node)
        elif isinstance(node, ForEachStmt):
            self.compile_foreach(node)
        elif isinstance(node, SwitchStmt):
            self.compile_switch(node)
        elif isinstance(node, TryStmt):
            j_try = self.emit("Try", 0, "Начало Попытка: адрес обработчика")
            self.control.append("try")
            self.compile_body(node.body)
            self.control.pop()
            self.emit("EndTry", 0, "Попытка завершена без ошибки")
            j_end = self.emit("Jmp", 0, "Обойти обработчик")
            self.patch(j_try)
            # Ошибка «текущая» только внутри Исключение: EndCatch возвращает внешнюю
            # (вложенная Попытка в обработчике её не затирает, вне обработчика её нет).
            self.control.append("catch")
            self.compile_body(node.handler)
            self.control.pop()
            self.emit("EndCatch", 0, "Обработчик Исключение завершён")
            self.patch(j_end)
        elif isinstance(node, ThrowStmt):
            if node.args is not None:
                # ВызватьИсключение(Текст, Категория, …): аргументы — слева направо, сообщение — первый; Raise N
                # проверяет категорию и причину (runtime.raise_args)
                for a in node.args:
                    self.compile_expr(a)
                self.emit("Raise", len(node.args), f"ВызватьИсключение(…), аргументов {len(node.args)}")
            elif node.expr is None:
                self.emit("ReRaise", 0, "ВызватьИсключение повторно")
            else:
                self.compile_expr(node.expr)
                self.emit("Raise", 0, "ВызватьИсключение")
        elif isinstance(node, VarDecl):
            for name, _ in node.names:
                self.scope.get(name, explicit=True)
        elif isinstance(node, PreprocIf):
            self.compile_body(node.active_body(VM_SYMBOLS))
        elif isinstance(node, RegionMark):
            pass  # #Область — только для чтения кода
        else:
            raise ValueError(f"Неизвестный оператор: {node!r}")

    def loop(self, ctx: LoopCtx, body: list[Node]) -> None:
        self.control.append(ctx)
        self.compile_body(body)
        self.control.pop()
        for j in ctx.continue_jumps:
            self.patch(j)

    def close_loop(self, ctx: LoopCtx, exit_addr: int | None = None) -> None:
        for j in ctx.break_jumps:
            self.patch(j, exit_addr)

    def compile_cfor(self, node: CForStmt) -> None:
        if node.init is not None:
            self.compile_stmt(node.init)
        ctx = LoopCtx("cfor", self.here())
        self.line_num(node)
        j_exit = None
        if node.cond is not None:
            self.compile_expr(node.cond)
            j_exit = self.emit("JmpFalse", 0, "Условие цикла Для ложно -> выход")
        self.loop(ctx, node.body)
        if node.step is not None:
            self.compile_stmt(node.step)
        self.emit("Jmp", ctx.top, "На проверку условия цикла Для")
        if j_exit is not None:
            self.patch(j_exit)
        self.close_loop(ctx)

    def compile_range(self, node: RangeForStmt) -> None:
        self.compile_stmt(node.init)
        var = node.init.target
        tmp = self.tmp_depth
        self.tmp_depth += 1
        self.line_num(node)
        self.emit("PutTmp", tmp, "Создать временную ячейку границы")
        self.emit("LdTmp", tmp, "Ячейка границы")
        self.compile_expr(node.stop)
        self.emit("Assign", 0, "Запомнить границу родного цикла")
        ctx = LoopCtx("range", self.here(), has_tmp=True)
        self.compile_expr(var)
        self.emit("LdTmp", tmp, "Граница родного цикла")
        self.emit("Lte", 0, "Счётчик не больше границы")
        j_exit = self.emit("JmpFalse", 0, "Условие цикла Для ложно -> выход")
        self.loop(ctx, node.body)
        self.compile_stmt(AssignStmt(var, BinOp(UnaryOp("+", var), "+", NumberLit("1")), line=node.line))
        self.line_num(node)
        self.emit("Jmp", ctx.top, "На проверку условия цикла Для")
        self.patch(j_exit)
        self.close_loop(ctx)
        self.emit("PopTmp", 1, "Удалить сохранённую границу")
        self.tmp_depth -= 1

    def compile_if(self, node: IfStmt) -> None:
        end_jumps = []
        has_else = bool(node.else_body)
        for i, (cond, body) in enumerate(node.branches):
            if i:
                # строка условия ИначеЕсли: иначе ошибка в нём — со строкой Если
                self.line_num(cond)
            self.compile_expr(cond)
            j_false = self.emit("JmpFalse", 0, "Если ложь -> следующая ветка")
            self.compile_body(body)
            if has_else or i < len(node.branches) - 1:
                end_jumps.append(self.emit("Jmp", 0, "Выход из блока Если"))
            self.patch(j_false)
        if has_else:
            self.compile_body(node.else_body)
        for j in end_jumps:
            self.patch(j)

    def compile_switch(self, node: SwitchStmt) -> None:
        subject = self.stash(node.expr, "Выбор", force=switch_needs_snapshot(node))
        end_jumps = []
        has_default = bool(node.default_body)
        for i, (vals, body) in enumerate(node.cases):
            body_jumps = []
            for v in vals:
                self.line_num(v)  # строка значения Кейс
                self.compile_expr(subject)
                self.compile_expr(v)
                self.emit("Cmp", 0, "Сравнение Выбор")
                body_jumps.append(self.emit("JmpTrue", 0, "Кейс совпал"))
            j_next = self.emit("Jmp", 0, "Кейс не совпал -> дальше")
            for bj in body_jumps:
                self.patch(bj)
            self.compile_body(body)
            if has_default or i < len(node.cases) - 1:
                end_jumps.append(self.emit("Jmp", 0, "Выход из Выбор"))
            self.patch(j_next)
        if has_default:
            self.compile_body(node.default_body)
        for j in end_jumps:
            self.patch(j)

    def compile_foreach(self, node: ForEachStmt) -> None:
        elem = node.var
        # Отдельное пространство имён от hidden("Массив") даже для переменной Массив1.
        hid = f"0Для:{node.var}"
        h_idx = self.scope.get(hid)
        tmp = self.tmp_depth
        self.tmp_depth += 1
        self.line_num(node)
        self.emit("PutTmp", tmp, f"Создать временную переменную Tmp[{tmp}]")
        self.emit("LdTmp", tmp, f"Загрузить Tmp[{tmp}]")
        self.compile_expr(node.iterable)
        self.emit("Iter", 0, "Получить итератор коллекции")
        self.emit("Assign", 0, "Сохранить итератор во временную переменную")
        ctx = LoopCtx("foreach", self.here(), has_tmp=True)
        self.line_num(node)
        self.emit("LdVar", h_idx, f"Служебная переменная {hid}")
        self.emit("LdTmp", tmp, f"Итератор из Tmp[{tmp}]")
        self.emit("Assign", 0, f"{hid} = итератор")
        self.emit("LdVar", h_idx, f"{hid} на стек")
        self.emit("Next", 0, f"Следующий элемент в {hid}, флаг успеха на стек")
        j_exit = self.emit("JmpFalse", 0, "Коллекция кончилась -> выход")
        self.load_var(elem, f"Переменная цикла {elem}")
        self.emit("LdVar", h_idx, hid)
        self.emit("Assign", 0, f"{elem} = {hid}")
        self.emit("LdVar", h_idx, hid)
        self.emit("LdUndef", 0, "Неопределено")
        self.emit("Assign", 0, f"Очистка {hid}")
        self.loop(ctx, node.body)
        self.emit("Jmp", ctx.top, "Следующая итерация")
        exit_addr = self.here()
        self.patch(j_exit)
        self.emit("PopTmp", 1, "Удалить итератор")
        self.tmp_depth -= 1
        self.emit("LdVar", h_idx, f"Финальная очистка {hid}")
        self.emit("LdUndef", 0, "Неопределено")
        self.emit("Assign", 0, f"{hid} = Неопределено")
        self.close_loop(ctx, exit_addr)

    # ---------- методы и модуль ----------

    def param_info(self, p) -> ParamInfo:
        d = p.default
        if d is None:
            return ParamInfo(p.name, p.by_val, None)
        if isinstance(d, NumberLit):
            return ParamInfo(p.name, p.by_val, self.number_const(d.value))
        if isinstance(d, UnaryOp):
            text = ("-" if d.op == "-" else "") + d.operand.value
            return ParamInfo(p.name, p.by_val, self.number_const(text))
        if isinstance(d, StringLit):
            return ParamInfo(p.name, p.by_val, self.string_const(d.value))
        if isinstance(d, DateLit):
            return ParamInfo(p.name, p.by_val, self.date_const(d))
        kind = {BoolLit: "Истина" if getattr(d, "value", False) else "Ложь", UndefLit: "Неопределено", NullLit: "NULL"}
        return ParamInfo(p.name, p.by_val, None, kind[type(d)])

    def visible_slots(self, m: FuncDecl) -> dict[str, int]:
        """Для метода с доступом к обеим сторонам при совпадении имён выбираем серверную ячейку."""
        out: dict[str, int] = {}
        if not self.module_decls:
            return out
        shadow = method_shadow(m, VM_SYMBOLS)
        for client in (False, True):
            for decl, slots in self.module_decls:
                if (form_side(decl) == "наклиенте") == client and visible_var(decl, m, VM_SYMBOLS, self.form):
                    for k, i in slots.items():
                        if k not in shadow:
                            out.setdefault(k, i)
        return out

    def compile_method(self, decl: FuncDecl, info: MethodInfo) -> None:
        self.decl = decl
        self.mod_slots = self.visible_slots(decl)
        info.mod_slots = tuple(self.mod_slots.values())
        self.scope = Scope()
        self.tmp_depth = 0
        self.return_jumps = []
        for p in decl.params:
            self.scope.get(p.name, explicit=True)
        info.entry = self.here()
        for i, s in enumerate(decl.body):
            self.compile_stmt(s, last_in_method=(i == len(decl.body) - 1 and isinstance(s, ReturnStmt)))
        info.exit = self.here()
        for j in self.return_jumps:
            self.patch(j)
        self.emit("BlckEnd", 0, "Выход из метода")
        self.emit("End", 0, f"Конец метода {decl.name}")
        info.locals = list(self.scope.names)

    def compile(self, ast) -> Program:
        self.current_line = 0
        try:
            return self._compile(ast)
        except RecursionError:
            raise too_deep(self.current_line) from None

    def _compile(self, ast) -> Program:
        prepared = prepare(ast)
        module = analyzed_module(prepared.module, prepared.context)
        self.reset()
        # вид модуля — по описателю подготовленного модуля (как у транслятора и анализатора), без него — по директивам
        self.form = directives_split(module, prepared.context)
        # методы под ложным в эмуляторе #Если в модуль не попадают — как у 1С при компиляции
        active = [m for m in module.methods if guard_active(m.preproc, VM_SYMBOLS)]
        if any(m.extension for m in active):
            raise CompileError("Для выполнения расширения нужна конфигурация 1С с подключённым расширением")
        names = {m.name.lower() for m in active}
        self.skipped_methods = {m.name.lower(): m for m in module.methods if m.name.lower() not in names}
        module = replace(module, methods=active)
        # У автономной ВМ один вид исполнения даже для методов с директивами формы.
        warnings = (list(prepared.warnings) if prepared.context is not None else
                    undeclared_reads(module, extern=prepared.extern, form=self.form, execution_view=("X", VM_SYMBOLS)))
        for decl in module.variables:
            if not guard_active(decl.preproc, VM_SYMBOLS):
                continue
            client = self.form and form_side(decl) == "наклиенте"
            self.module_decls.append((decl, {name.lower(): self.module_scope.get(f"0&{name}" if client else name,
                                                                                explicit=True)
                                             for name, _ in decl.names}))
        for decl in method_table(module).values():
            self.meth_index[decl.name.lower()] = len(self.methods)
            self.methods.append(
                MethodInfo(decl.name, decl.is_func, [self.param_info(p) for p in decl.params], decl.export,
                           origin=decl.origin, is_async=decl.is_async)
            )
        for decl, info in zip(module.methods, self.methods, strict=True):
            self.compile_method(decl, info)
        self.decl = None
        # Тело работает в серверном кадре. Его Перем уже в scope, клиентские 0&Имя скрыты.
        self.mod_slots = {}
        self.scope = self.module_scope
        self.tmp_depth = 0
        main_entry = self.here()
        self.compile_body(module.body)
        self.emit("End", 0, "Конец модуля")
        module_vars = [n for n in self.module_scope.names if n.lower() in self.module_scope.explicit]
        main_locals = list(self.module_scope.names)
        return Program(self.constants, module_vars, self.methods, main_locals, main_entry, self.code, warnings,
                       module.linked_modules)


def compile_program(code_or_module) -> Program:
    """Текст 1C++, дерево (Module, плоский список parse_program()) или подготовленный модуль (semantic.prepare)."""
    module = parse(code_or_module) if isinstance(code_or_module, str) else code_or_module
    return BytecodeCompiler().compile(module)


@dataclass
class ExpressionCode:
    code: list[Instr]
    constants: list[tuple[str, object, str]]
    names: tuple[str, ...]


class _FragmentCompiler(BytecodeCompiler):
    """Метки видны в своём блоке и вложенных блоках, имена уникальны во всём фрагменте."""

    def reset(self) -> None:
        super().reset()
        self.visible: dict[str, int] = {}  # имя -> глубина циклов и обработчиков у цели
        self.addresses: dict[str, int] = {}
        self.jumps: list[tuple[int, str]] = []

    def line_num(self, node: Node) -> None:
        """Во фрагменте сохраняем строку вызова из исходного модуля."""

    def compile_body(self, stmts: list[Node]) -> None:
        # Объявляем до прохода для переходов вперёд. Соседние ветви друг друга не видят.
        local = [s.name for s in stmts if isinstance(s, Label)]
        for name in local:
            if name in self.visible or name in self.addresses:
                raise CompileError("Повторная метка")
            self.visible[name] = len(self.control)
        super().compile_body(stmts)
        for name in local:
            del self.visible[name]

    def compile_stmt(self, node: Node, last_in_method: bool = False) -> None:
        if isinstance(node, Label):
            self.addresses[node.name] = self.here()
        elif isinstance(node, Goto):
            if node.name not in self.visible:
                raise CompileError("Недопустимый переход или неизвестная метка")
            self.cleanup_to(self.visible[node.name])
            self.jumps.append((self.emit("Jmp"), node.name))
        else:
            super().compile_stmt(node, last_in_method)

    def fragment(self, body: list[Node], execute: bool) -> ExpressionCode:
        if execute:
            self.compile_body(body)
            for addr, name in self.jumps:
                self.patch(addr, self.addresses[name])
        else:
            self.compile_stmt(body[0], last_in_method=True)
        self.emit("End")
        return ExpressionCode(self.code, self.constants, tuple(self.scope.names))


def compile_expression(text: str, program: Program, method: MethodInfo | None, *,
                       absent_functions: frozenset[str] = frozenset(), execute: bool = False,
                       outer: tuple[str, ...] | None = None) -> ExpressionCode:
    """Вычислить и Выполнить. Проверяем имена и компилируем весь фрагмент до первого присваивания."""
    operation = "Выполнить" if execute else "Вычислить"
    try:
        module = parse_fragment(text, execute=execute)
        compiler = _FragmentCompiler()
        names = outer if outer is not None else (method.locals if method else program.main_locals)
        compiler.scope = Scope(names)
        # У тела все открытые имена уже в Scope. Только метод получает доступ к другим ячейкам.
        if method is not None:
            for i in method.mod_slots:
                compiler.mod_slots[program.main_locals[i].removeprefix("0&").lower()] = i
        # Имя компоновщика не является именем BSL. Параметр или Перем перекрывает
        # квалификатор модуля, но собственные методы по-прежнему видны без точки.
        compiler.exports = {n.lower(): {} for n in program.linked_modules
                            if not compiler.scope.has(n) and n.lower() not in compiler.mod_slots}
        owner = method.origin[0] if method and method.origin else None
        for i, target in enumerate(program.methods):
            if target.origin is None:
                compiler.meth_index[target.name.lower()] = i
                continue
            module_name, name = target.origin
            if owner == module_name:
                compiler.meth_index[name.lower()] = i
            if target.export and module_name.lower() in compiler.exports:
                compiler.exports[module_name.lower()][name.lower()] = i
        # У обоих фрагментов общая проверка чтений. Присваивание или параметр
        # с именем перечисления может завести свою переменную раньше чтения.
        reserved = set(compiler.scope.index) | set(compiler.mod_slots) | set(compiler.exports) | GLOBAL_CONTEXT_1C
        unsupported = None
        for ref in first_reads(module.body, reserved, platform=False, self_reads=[]):
            key = ref.name.lower()
            if key not in platform_values() or key in dynamic_absent_values():
                raise CompileError("Неизвестная переменная")
            unsupported = unsupported or ref.name
        check_constructors(module)
        check_calls(module, {}, resolved=compiler.meth_index)
        statements = set()
        qualifiers = set()
        unknown = None
        for node in walk(module.body):
            # walk посещает оператор до вызова и вызов до его квалификатора.
            if isinstance(node, ExprStmt):
                statements.add(id(node.expr))
            elif (isinstance(node, MethodCall) and isinstance(node.obj, VarRef)
                  and node.obj.name.lower() in compiler.exports):
                qualifiers.add(id(node.obj))
            elif isinstance(node, VarRef) and id(node) not in qualifiers:
                if node.name.lower() in compiler.exports:
                    raise EmulatorLimit(f"{operation}: общий модуль {node.name} вне вызова метода")
            elif isinstance(node, ForEachStmt) and node.var.lower() in compiler.exports:
                raise EmulatorLimit(f"{operation}: общий модуль {node.var} вне вызова метода")
            elif isinstance(node, FuncCall):
                key = node.name.lower()
                if (index := compiler.meth_index.get(key)) is not None:
                    target = program.methods[index]
                    if ((not target.is_func and id(node) not in statements)
                            or not target.required <= len(node.args) <= len(target.params)):
                        raise CompileError("Неверный вызов метода модуля")
                elif key in absent_functions:
                    raise CompileError("Неизвестная функция")
                elif (key not in GLOBAL_FUNCTION_NAMES_1C and key not in EXECUTE_WORDS
                      and builtin_arity(key) is None and key not in platform_context().methods):
                    # Сначала проверить оставшуюся часть выражения. Другое имя
                    # может быть заведомо ошибочным даже в пропускаемой ветке.
                    unknown = unknown or node.name
        if unsupported:
            raise EmulatorLimit(f"{operation}: значение платформы {unsupported} не поддерживается")
        if unknown:
            raise EmulatorLimit(f"{operation}: неизвестная функция {unknown}")
        return compiler.fragment(module.body, execute)
    except RecursionError:
        raise EmulatorLimit(f"{operation}: слишком глубокая вложенность выражения") from None
    except CompileError as exc:
        if exc.message == too_deep().message:
            raise EmulatorLimit(f"{operation}: {exc.message}") from None
        raise OneCError("Ошибка компиляции при вычислении выражения или выполнении фрагмента кода") from None
