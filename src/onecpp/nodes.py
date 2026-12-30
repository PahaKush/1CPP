# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Узлы абстрактного синтаксического дерева 1C++."""

from __future__ import annotations

from dataclasses import dataclass, field

from .preproc import active_body, branches_only


@dataclass
class Node:
    line: int = field(default=0, kw_only=True, compare=False, repr=False)
    col: int = field(default=0, kw_only=True, compare=False, repr=False)
    # Строки, где кончаются вложенные блоки оператора (закрывающая «}», у #Если — следующая директива), по порядку
    # блоков: комментарий в конце блока транслятор ставит до КонецЕсли / КонецЦикла (BSLTranspiler(keep_comments))
    ends: tuple = field(default=(), kw_only=True, compare=False, repr=False)


# ---------- выражения ----------


@dataclass
class NumberLit(Node):
    value: str


@dataclass
class StringLit(Node):
    value: str  # уже без кавычек и без удвоения ""


@dataclass
class BoolLit(Node):
    value: bool


@dataclass
class UndefLit(Node):
    pass


@dataclass
class NullLit(Node):
    pass


@dataclass
class DateLit(Node):

    text: str
    value: str


@dataclass
class VarRef(Node):
    name: str


@dataclass
class UnaryOp(Node):
    op: str  # '-', '+', '!'
    operand: Node
    # Написание логического оператора в 1C++ нужно только проверке стиля.
    spelling: str = field(default="", kw_only=True, compare=False, repr=False)
    # в скобках в исходнике: (!А) == Б — сравнение !А намеренно, а !А == Б — ловушка для пишущего по BSL (W320)
    parens: bool = field(default=False, kw_only=True, compare=False, repr=False)


@dataclass
class BinOp(Node):
    left: Node
    op: str  # + - * / % == != < > <= >= && ||
    right: Node
    spelling: str = field(default="", kw_only=True, compare=False, repr=False)


@dataclass
class Ternary(Node):
    cond: Node
    then: Node
    other: Node


@dataclass
class ArrayLit(Node):
    elements: list[Node]


@dataclass
class StructLit(Node):
    items: list[tuple[str, Node]]


@dataclass
class NewObj(Node):
    type_name: str
    args: list[Node]
    name_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)


@dataclass
class NewDynamic(Node):

    args: list[Node]


@dataclass
class AwaitExpr(Node):
    """Ждать выражение — только в методе с async (Асинх); в BSL — «Ждать»."""

    operand: Node


@dataclass
class FuncCall(Node):
    name: str
    args: list[Node]
    # После компоновки Модуль.Ф() и Ф() могут иметь одно имя, но разную видимость вариантов.
    exported_only: bool = field(default=False, kw_only=True, compare=False, repr=False)
    # Имя платформы для тех видов, где склеенный вызов не связан со своим методом.
    platform_name: str | None = field(default=None, kw_only=True, compare=False, repr=False)


@dataclass
class SkippedArg(Node):
    """Пропущенный аргумент вызова или конструктора. Пример — СтрНайти(С, П,, Поз)."""


@dataclass
class MethodCall(Node):
    obj: Node
    method: str
    args: list[Node]


@dataclass
class PropAccess(Node):
    obj: Node
    prop: str


@dataclass
class IndexAccess(Node):
    obj: Node
    index: Node


@dataclass
class InterpString(Node):
    parts: list[str | Node]  # строки — текст, узлы — выражения


# ---------- операторы ----------


@dataclass
class AssignStmt(Node):
    target: Node  # VarRef | PropAccess | IndexAccess
    expr: Node


@dataclass
class AugAssign(Node):
    """Составное присваивание: += -= *= /= %=, а также ++ и -- (со значением 1)."""

    target: Node
    op: str  # '+', '-', '*', '/', '%'
    expr: Node


@dataclass
class ExprStmt(Node):
    expr: Node  # только вызов функции или метода


@dataclass
class ReturnStmt(Node):
    expr: Node | None


@dataclass
class BreakStmt(Node):
    pass


@dataclass
class ContinueStmt(Node):
    pass


@dataclass
class IfStmt(Node):
    branches: list[tuple[Node, list[Node]]]
    else_body: list[Node] | None
    else_line: int = field(default=0, kw_only=True, compare=False, repr=False)


@dataclass
class PreprocIf(Node):
    """#Если … / #ИначеЕсли … / #Иначе / #КонецЕсли между операторами. Условия — preproc.Sym/Not/BoolOp, а не
    выражения: какая ветка останется, решает 1С при компиляции для вида клиента (в BSL директивы уходят как
    есть), эмулятор — по preproc.VM_SYMBOLS. Для анализатора ветки — альтернативы, как у Если."""

    branches: list[tuple[object, list[Node]]]
    else_body: list[Node] | None

    def active_body(self, symbols) -> list[Node]:
        return active_body(self.branches, self.else_body, symbols)


@dataclass
class RegionMark(Node):
    """#Область Имя (name) или #КонецОбласти (name = None) между операторами: пустой оператор, в BSL — строкой как
    есть. Пара — в одном блоке (parser.check_regions); область вокруг методов — не оператор, а FuncDecl.nest."""

    name: str | None


@dataclass
class WhileStmt(Node):
    cond: Node
    body: list[Node]


@dataclass
class ForEachStmt(Node):
    var: str
    var_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)
    iterable: Node
    body: list[Node]


@dataclass
class RangeForStmt(Node):
    """Для (i = начало .. конец). Обе границы вычисляются один раз."""

    init: AssignStmt
    stop: Node
    body: list[Node]


@dataclass
class CForStmt(Node):
    init: Node | None
    cond: Node | None
    step: Node | None
    body: list[Node]


@dataclass
class SwitchStmt(Node):
    expr: Node
    cases: list[tuple[list[Node], list[Node]]]
    default_body: list[Node] | None
    else_line: int = field(default=0, kw_only=True, compare=False, repr=False)


@dataclass
class TryStmt(Node):
    body: list[Node]
    handler: list[Node]
    handler_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)
    explained: bool = field(default=False, kw_only=True, compare=False, repr=False)


@dataclass
class ThrowStmt(Node):
    expr: Node | None  # None — повторный выброс внутри Исключение (или форма с аргументами)
    args: list[Node] | None = None


@dataclass
class VarDecl(Node):
    names: list[tuple[str, bool]]  # (имя, экспорт)
    comment_end: int | None = field(default=None, kw_only=True, compare=False, repr=False)
    name_positions: tuple[tuple[int, int], ...] = field(default=(), kw_only=True, compare=False, repr=False)
    # Области #Область и ветки #Если вокруг Перем модуля: ((preproc.Region, 0) | (preproc.Block, ветка), …) снаружи
    # внутрь — как FuncDecl.nest
    nest: tuple = field(default=(), kw_only=True, compare=False, repr=False)
    directive: str | None = field(default=None, kw_only=True)  # &НаКлиенте Перем Х; — в модуле формы
    directive_line: int = field(default=0, kw_only=True, compare=False, repr=False)

    def position_of(self, index: int) -> tuple[int, int]:
        return self.name_positions[index] if index < len(self.name_positions) else (self.line, self.col)

    @property
    def preproc(self) -> tuple:
        """Только ветки #Если вокруг Перем, без областей — как FuncDecl.preproc."""
        return branches_only(self.nest)


@dataclass
class Param(Node):
    name: str
    by_val: bool = False
    default: Node | None = None
    name_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)


@dataclass(frozen=True)
class TestMark:

    kind: str
    line: int = field(compare=False, repr=False)
    col: int = field(compare=False, repr=False)
    label: str = ""
    value: Node | None = None


TEST_HOOKS = ("передкаждымтестом", "послекаждоготеста")


def is_test_name(name: str) -> bool:
    return name.lower().startswith("тест_")


@dataclass
class FuncDecl(Node):
    is_func: bool
    name: str
    comment_end: int | None = field(default=None, kw_only=True, compare=False, repr=False)
    params: list[Param]
    body: list[Node]
    export: bool = False
    # &Устарела("Следует использовать …"): None — не устарел, "" — без пояснения. В BSL — первая строка описания
    # «// Устарела. …», как в БСП (её понимают EDT и BSL Language Server); анализатор — W314 на вызов
    deprecated: str | None = None
    deprecated_word: str = "Устарела"  # как написано: &Deprecated — «Deprecated.»
    deprecated_line: int = field(default=0, kw_only=True, compare=False, repr=False)
    deprecated_col: int = field(default=0, kw_only=True, compare=False, repr=False)
    deprecated_text_line: int = field(default=0, kw_only=True, compare=False, repr=False)
    deprecated_end_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)
    # Ветки #Если и области #Область вокруг метода: ((preproc.Block, номер ветки) | (preproc.Region, 0), …) снаружи
    # внутрь; номер = len(conds) — #Иначе. Для BSL — всё (transpiler), для проверок — только ветки (preproc).
    nest: tuple = field(default=(), compare=False, repr=False)
    is_async: bool = False  # async fn / Асинх Функция — в BSL «Асинх»
    directive: str | None = None  # &НаКлиенте и т.п. — в BSL строкой перед методом, как есть
    # Описание метода — комментарии отдельными строками прямо над объявлением (и его аннотациями): в BSL — над методом,
    # как в БСП; по нему подсказки Конфигуратора и EDT и ссылки «см.»
    doc: list = field(default_factory=list, compare=False, repr=False)
    doc_lines: tuple[int, ...] = field(default=(), kw_only=True, compare=False, repr=False)
    # Строка первой аннотации или 0. Строки описания над аннотациями и заголовком хранятся в doc_lines.
    head_line: int = field(default=0, compare=False, repr=False)
    directive_line: int = field(default=0, compare=False, repr=False)
    directive_col: int = field(default=0, kw_only=True, compare=False, repr=False)
    name_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)
    # Исходные имена модуля и метода для разрешения вызовов в Вычислить после компоновки.
    origin: tuple[str, str] | None = field(default=None, kw_only=True, compare=False, repr=False)
    extension: tuple[str, str] | None = field(default=None, kw_only=True)
    extension_line: int = field(default=0, kw_only=True, compare=False, repr=False)
    extension_col: int = field(default=0, kw_only=True, compare=False, repr=False)
    test_marks: tuple[TestMark, ...] = field(default=(), kw_only=True)

    @property
    def is_test(self) -> bool:
        name = self.origin[1] if self.origin else self.name
        return is_test_name(name) or any(a.kind == "тест" for a in self.test_marks)

    @property
    def is_test_entry(self) -> bool:
        name = self.origin[1] if self.origin else self.name
        return self.is_test or name.lower() in TEST_HOOKS

    def doc_entries(self):
        for i, comment in enumerate(self.doc):
            label, sep, value = comment.removeprefix("//").partition(":")
            if sep:
                yield label.strip().lower(), value.strip(), self.doc_lines[i] if i < len(self.doc_lines) else self.line

    def test_comments(self):
        """Пустая строка «Параметры:» открывает раздел описания метода по стандарту БСП."""
        for key, value, line in self.doc_entries():
            if key in ("ожидается", "пропустить") or (key == "параметры" and value):
                yield key, value, line

    def display_name(self, spelling: str = "") -> str:
        """Имя для диагностики с учётом исходного модуля при компоновке."""
        return ".".join(self.origin) if self.origin else spelling or self.name

    @property
    def preproc(self) -> tuple:
        """Ветки #Если вокруг метода без областей (область ветку не выбирает). Один метод в разных ветках одного #Если
        — допустимо (preproc.exclusive), как в 1С. Свойство, а не поле: вычисляется из nest и разойтись с ним не может."""
        return branches_only(self.nest)


@dataclass
class Module(Node):
    """Модуль целиком: объявления переменных, методы и тело программы."""

    variables: list[VarDecl]
    methods: list[FuncDecl]
    body: list[Node]
    linked_modules: tuple[str, ...] = field(default=(), kw_only=True, compare=False, repr=False)
    # Пустые #Область и #Если без методов: (сколько методов до них, цепочка вложенности) — чтобы BSL их сохранил
    markers: list = field(default_factory=list, kw_only=True, compare=False, repr=False)
    # Комментарии до первого кода, включая условия лицензии, переносятся в начало BSL без изменений.
    header: list = field(default_factory=list, kw_only=True, compare=False, repr=False)
    # Остальные комментарии: (строка, текст, отдельной строкой ли) — без шапки, описаний методов и «1cpp-ignore»;
    # внутри методов транслятор выводит их, если просили (BSLTranspiler(keep_comments=True), onecpp bsl --comments)
    comments: list = field(default_factory=list, kw_only=True, compare=False, repr=False)
    # Отключённые правила анализатора: строка -> коды («*» — все); строка 0 — весь файл.
    # Заполняет parse() по комментариям «// 1cpp-ignore W301» (onecpp.lint).
    suppress: dict[int, set[str]] = field(default_factory=dict, kw_only=True, compare=False, repr=False)
    # Для W001 сохраняем (строка, колонка, коды, ошибочные слова, причина отсутствия адресата).
    ignore_notes: list = field(default_factory=list, kw_only=True, compare=False, repr=False)


ASSIGNMENTS = (AssignStmt, AugAssign)
ACCESSES = (PropAccess, IndexAccess)
LVALUES = (VarRef, *ACCESSES)
LITERALS = (NumberLit, StringLit, BoolLit, UndefLit, NullLit, DateLit)
