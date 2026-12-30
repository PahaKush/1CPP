# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Лексика и дерево BSL с исходными позициями, комментариями и директивами."""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from .bsl_lexer import (
    DATE,
    DIRECTIVE_WORD,
    LINE_BLANKS,
    NUMBER,
    WORD,
    annotation_blank_error,
    annotation_span,
    closed_date,
    number_touches_name,
    scan_label,
    scan_string,
    unclosed_annotation,
    word_blank_error,
)
from .bsl_lexer import Tok as SourceTok
from .bsl_views import DeclarationOrder, PreprocLine, TokenViews, mark_tokens, next_live
from .errors import DYNAMIC_NEW_ARGS, CompileError, raise_arity_error, too_deep
from .lexer import ASYNC_WORDS, AWAIT_WORDS, normalize_source

# ---------- лексика ----------

_KW = {
    "if": "если if", "then": "тогда then", "elsif": "иначеесли elsif", "else": "иначе else",
    "endif": "конецесли endif", "for": "для for", "each": "каждого each", "in": "из in", "to": "по to",
    "do": "цикл do", "enddo": "конеццикла enddo", "while": "пока while", "proc": "процедура procedure",
    "endproc": "конецпроцедуры endprocedure", "func": "функция function", "endfunc": "конецфункции endfunction",
    "var": "перем var", "val": "знач val", "export": "экспорт export", "return": "возврат return",
    "break": "прервать break", "continue": "продолжить continue", "try": "попытка try",
    "except": "исключение except", "endtry": "конецпопытки endtry", "raise": "вызватьисключение raise",
    "new": "новый new", "and": "и and", "or": "или or", "not": "не not", "true": "истина true",
    "false": "ложь false", "undef": "неопределено undefined", "null": "null", "goto": "перейти goto",
    "execute": "выполнить execute", "addhandler": "добавитьобработчик addhandler",
    "removehandler": "удалитьобработчик removehandler",
}
KEYWORDS = {w: kind for kind, words in _KW.items() for w in words.split()}
# Конец блока: где кончается список операторов
BLOCK_END = frozenset({"endif", "elsif", "else", "enddo", "endtry", "except", "endproc", "endfunc"})
CMP_OPS = ("=", "<>", "<", ">", "<=", ">=")

_OPS = ("<=", ">=", "<>")


@dataclass
class Tok:
    kind: str  # name, num, str, date, op, label, pre, dir, eof
    text: str  # как в исходнике; у строки — значение (без кавычек, "" -> ")
    line: int
    col: int
    end: int = 0  # последняя строка токена (многострочная строка)
    kw: str | None = None
    continuations: tuple[tuple[int, int], ...] = field(default=(), compare=False, repr=False)

    @property
    def low(self) -> str:
        return self.text.lower()


def _append_string(tokens, scan, line, col, end):
    """Соседние литералы 1С соединяет переводом строки. Сохраняем начало каждой части."""
    starts = tuple((line + delta, column) for delta, column in scan.continuations)
    if tokens and tokens[-1].kind == "str":
        previous = tokens[-1]
        previous.text += "\n" + scan.value
        previous.continuations += ((line, col + 1),) + starts
        previous.end = end
    else:
        tokens.append(Tok("str", scan.value, line, col, end, continuations=starts))


@dataclass
class Comment:
    line: int
    col: int
    text: str  # с «//»
    own_line: bool
    used: bool = False


class BslError(CompileError):
    pass


def _annotation_error(mark: str, line: int, col: int) -> BslError:
    what = {'"': "строка", "'": "дата", "(": "скобка"}[mark]
    return BslError(f"Незакрытая {what} в директиве", line, col)


def tokenize(
    text: str, *, directive: Callable[[Tok], bool] | None = None,
) -> tuple[list[Tok], list[Comment], int, list[int]]:
    """Токены, комментарии, число комментариев внутри строк и строки литералов с метками расширения внутри.

    Для динамического BSL директива определяет, читать ли код до следующей директивы.
    """
    text = normalize_source(text)
    starts = [0] + [m.end() for m in re.finditer("\n", text)]
    toks: list[Tok] = []
    comments: list[Comment] = []
    inner = 0
    marked: list[int] = []
    pos, n = 0, len(text)

    def where(p: int) -> tuple[int, int]:
        li = bisect.bisect_right(starts, p) - 1
        return li + 1, p - starts[li] + 1

    def line_start(p: int) -> bool:
        return text[text.rfind("\n", 0, p) + 1:p].strip(LINE_BLANKS) == ""

    active = True
    while pos < n:
        c = text[pos]
        if c == "\n" or c in LINE_BLANKS:
            pos += 1
            continue
        if not active and c != "#":
            # В пропущенной ветке даже кавычки и скобки могут быть непарными.
            end = text.find("\n", pos)
            pos = n if end < 0 else end
            continue
        line, col = where(pos)
        if text.startswith("//", pos):
            end = text.find("\n", pos)
            end = n if end < 0 else end
            comments.append(Comment(line, col, text[pos:end].rstrip(), line_start(pos)))
            pos = end
            continue
        if c == "#" and line_start(pos):
            end = text.find("\n", pos)
            end = n if end < 0 else end
            toks.append(Tok("pre", text[pos:end].rstrip(" \t"), line, col, where(end)[0]))
            if directive is not None:
                active = directive(toks[-1])
            pos = end
            continue
        if c == "&":
            m = WORD.match(text, pos + 1)
            if not m:
                raise BslError("После & ожидается имя директивы", line, col)
            if message := word_blank_error(text, m.end()):
                raise BslError(message, line, col)
            end, error = annotation_span(text, m.end())
            if error is not None:
                raise _annotation_error(text[error], *where(error))
            toks.append(Tok("dir", text[pos:end], line, col, where(end - 1)[0]))
            pos = end
            continue
        if c == '"':
            string = scan_string(text, pos, decode=True)
            if string.error:
                error_pos, message = string.error
                raise BslError(message, *where(error_pos))
            pos = string.end
            inner += string.comments
            if string.marked:
                marked.append(line)
            end_line = where(pos - 1)[0]
            _append_string(toks, string, line, col, end_line)
            continue
        if c == "'":
            literal = DATE.match(text, pos)
            if not closed_date(literal.group()):
                raise BslError("Незакрытый литерал даты", line, col)
            toks.append(Tok("date", literal.group(), line, col, line))
            pos = literal.end()
            continue
        if c == "~":
            end, valid = scan_label(text, pos)
            if not valid:
                raise BslError("Ожидается метка", line, col)
            toks.append(Tok("label", text[pos:end], line, col, line))
            pos = end
            continue
        number = NUMBER.match(text, pos)
        m = number or WORD.match(text, pos)
        if m:
            if number and WORD.match(text, m.end()):
                raise BslError("Неправильная константа типа Число", line, col)
            if message := word_blank_error(text, m.end()):
                raise BslError(message, line, col)
            word = m.group()
            toks.append(Tok("num" if number else "name", word, line, col, line,
                            None if number else KEYWORDS.get(word.lower())))
            pos = m.end()
            continue
        two = text[pos:pos + 2]
        if two in _OPS:
            toks.append(Tok("op", two, line, col, line))
            pos += 2
            continue
        if c in "=<>+-*/%()[].,;?:":
            toks.append(Tok("op", c, line, col, line))
            pos += 1
            continue
        raise BslError(f"Непонятный символ {c!r}", line, col)
    line, col = where(n)
    toks.append(Tok("eof", "", line, col, line))
    return toks, comments, inner, marked


# ---------- дерево ----------


@dataclass
class Node:
    col: int = field(default=0, kw_only=True, compare=False, repr=False)
    line: int = field(default=0, kw_only=True)
    end: int = field(default=0, kw_only=True)


@dataclass
class Name(Node):
    name: str


@dataclass
class Lit(Node):
    kind: str  # num, str, date, true, false, undef, null
    text: str
    continuations: tuple[tuple[int, int], ...] = field(default=(), compare=False, repr=False)


@dataclass
class Skip(Node):
    pass


@dataclass
class Un(Node):
    op: str  # -, +, Не
    operand: Node


@dataclass
class Bin(Node):
    op: str  # Или, И, = <> < > <= >=, + - * / %
    left: Node
    right: Node
    op_line: int = 0


@dataclass
class Tern(Node):
    cond: Node
    then: Node
    other: Node


@dataclass
class Await(Node):
    operand: Node


@dataclass
class New(Node):
    type_name: str | None  # None — Новый(Тип, Параметры)
    args: list | None  # None — без скобок: Новый Массив
    lp: int = 0
    name_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)


@dataclass
class Call(Node):
    name: str
    args: list
    lp: int = 0
    name_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)


@dataclass
class Method(Node):
    obj: Node
    name: str
    args: list
    lp: int = 0
    dot: int = 0
    name_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)


@dataclass
class Prop(Node):
    obj: Node
    name: str
    dot: int = 0
    name_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)


@dataclass
class Index(Node):
    obj: Node
    index: Node


@dataclass
class Assign(Node):
    target: Node
    value: Node


@dataclass
class CallStmt(Node):
    expr: Node


@dataclass
class If(Node):
    branches: list  # [(cond, body, line, then_line)]
    else_body: list | None
    else_line: int = 0


@dataclass
class While(Node):
    cond: Node
    body: list
    do_line: int = 0


@dataclass
class ForEach(Node):
    var: str
    var_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)
    coll: Node
    body: list
    do_line: int = 0


@dataclass
class ForTo(Node):
    var: str
    var_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)
    start: Node
    stop: Node
    body: list
    do_line: int = 0


@dataclass
class Try(Node):
    body: list
    handler: list
    except_line: int = 0


@dataclass
class Return(Node):
    expr: Node | None


@dataclass
class Break(Node):
    pass


@dataclass
class Continue(Node):
    pass


@dataclass
class Raise(Node):
    expr: Node | None
    args: list | None = None  # ВызватьИсключение(Текст, Категория, …) — форма с аргументами
    lp: int = 0

    def args_with_message(self) -> list[Node] | None:
        """Пропуск описания в BSL равен пустой строке. Остальные пропуски сохраняют свои позиции."""
        if self.args and isinstance(self.args[0], Skip):
            first = self.args[0]
            return [Lit("str", "", line=first.line, col=first.col, end=first.end), *self.args[1:]]
        return self.args


@dataclass
class Execute(Node):
    expr: Node


@dataclass
class Goto(Node):
    label: str


@dataclass
class Label(Node):
    label: str


@dataclass
class Handler(Node):
    add: bool
    event: Node
    handler: Node


@dataclass
class Pre(Node):
    text: str
    col: int = field(default=1, kw_only=True, compare=False, repr=False)


@dataclass
class Var(Node):
    names: list  # [(имя, экспорт)]
    name_positions: tuple[tuple[int, int], ...] = field(default=(), kw_only=True, compare=False, repr=False)
    directives: list = field(default_factory=list)  # [(текст, строка)]: &НаКлиенте Перем Х; — в модуле формы


@dataclass
class Param:
    name: str
    by_val: bool
    default: Node | None
    line: int
    name_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)


@dataclass
class MethodDecl(Node):
    name: str
    col: int = field(default=1, kw_only=True, compare=False, repr=False)
    is_func: bool
    params: list
    export: bool
    body: list
    is_async: bool = False
    directives: list = field(default_factory=list)  # [(текст, строка)]
    header_end: int = 0
    name_position: tuple[int, int] = field(default=(0, 0), kw_only=True, compare=False, repr=False)


@dataclass
class Module:
    items: list  # MethodDecl, Var, Pre и операторы тела
    comments: list
    lines: list  # строки исходника — пустые строки между операторами
    inner_comments: int = 0
    marked_strings: list = field(default_factory=list)  # строки литералов с метками расширения внутри


# ---------- разбор ----------


class Parser:
    directive_in_expression = "Директива препроцессора внутри выражения"
    check_declaration_order = False

    def __init__(self, toks: list[Tok]):
        self.toks = toks
        self.i = 0
        self.in_async = False
        self._views: TokenViews | None = None

    def cur(self) -> Tok:
        return self.toks[self.i]

    def peek(self, k: int = 1) -> Tok:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def error(self, message: str, tok: Tok | None = None) -> BslError:
        tok = tok or self.cur()
        return BslError(message, tok.line, tok.col)

    def eat(self) -> Tok:
        tok = self.cur()
        if tok.kind != "eof":
            self.i += 1
        return tok

    def prev(self) -> Tok:
        return self.toks[self.i - 1]

    def is_op(self, text: str, k: int = 0) -> bool:
        t = self.peek(k)
        return t.kind == "op" and t.text == text

    def is_kw(self, kw: str, k: int = 0) -> bool:
        t = self.peek(k)
        return t.kind == "name" and t.kw == kw

    def expect_op(self, text: str) -> Tok:
        if not self.is_op(text):
            raise self.error(f"Ожидается «{text}»")
        return self.eat()

    def expect_kw(self, kw: str, word: str) -> Tok:
        if not self.is_kw(kw):
            raise self.error(f"Ожидается {word}")
        return self.eat()

    def name(self, what: str, *, async_param: bool = False) -> Tok:
        t = self.cur()
        if t.kind != "name" or t.kw is not None:
            raise self.error(f"Ожидается {what}")
        if (self.in_async or async_param) and t.low in AWAIT_WORDS:
            raise self.error(f"Ожидается {what}. В асинхронном методе {t.text} — оператор")
        return self.own_name(self.eat())

    def type_name(self) -> Tok:
        # После Новый 1С читает даже ключевое слово как имя типа.
        if self.cur().kind != "name":
            raise self.error("После Новый ожидается имя типа")
        return self.eat()

    def own_name(self, t: Tok) -> Tok:
        return t

    def at_method_start(self) -> bool:
        t = self.cur()
        if t.kind != "name":
            return False
        if t.kw in ("proc", "func"):
            return True
        return t.low in ASYNC_WORDS and self.peek().kind == "name" and self.peek().kw in ("proc", "func")

    # ---------- модуль ----------

    def parse_items(self) -> list:
        try:
            return self.module()
        except RecursionError:
            tok = self.cur()
            raise self.error(too_deep().message, tok) from None

    def check_order(self, order: DeclarationOrder, *, local: bool) -> None:
        if self.cur().kind in ("pre", "dir"):
            return
        modes = self.token_views().certain[self.i]
        if self.is_kw("var"):
            if not order.variable_allowed(modes):
                raise self.error("Перем — только в начале метода" if local else
                                 "Перем модуля должна предшествовать методам и операторам")
        elif not local and self.at_method_start():
            if not order.start_method(modes):
                raise self.error("Объявления должны предшествовать телу модуля")
        else:
            order.statements.update(modes)

    def module(self) -> list:
        items: list = []
        dirs: list = []
        order = DeclarationOrder() if self.check_declaration_order else None
        while self.cur().kind != "eof":
            t = self.cur()
            if order is not None:
                self.check_order(order, local=False)
            if t.kind == "pre":
                items.append(Pre(t.text, line=t.line, end=t.end, col=t.col))
                self.eat()
            elif t.kind == "dir":
                dirs.append((t.text, t.line))
                self.eat()
            elif self.is_op(";"):
                if dirs:
                    raise self.error("После директивы ожидается объявление, а не ;", t)
                self.eat()
            elif self.is_kw("var"):
                items.append(self.var_decl())
                items[-1].directives, dirs = dirs, []
            elif self.at_method_start():
                items.append(self.method(dirs))
                dirs = []
            else:
                if dirs:
                    raise self.error("Директива компиляции не перед методом", t)
                items.append(self.statement())
        if dirs:
            raise self.error("Директива компиляции в конце модуля")
        return items

    def var_decl(self, *, conditional: bool = False) -> Var:
        start = self.eat()
        names = []
        positions = []
        while True:
            name = self.name("имя переменной")
            positions.append((name.line, name.col))
            export = False
            if self.is_kw("export"):
                self.eat()
                export = True
            names.append((name.text, export))
            if not self.is_op(","):
                break
            self.eat()
        self.end_stmt()
        return Var(names, line=start.line, col=start.col, end=self.prev().end, name_positions=tuple(positions))

    def method(self, dirs: list) -> MethodDecl:
        start = self.cur()
        is_async = False
        if start.low in ASYNC_WORDS:
            self.eat()
            is_async = True
        kind = self.eat()
        is_func = kind.kw == "func"
        name = self.name("имя метода")
        self.expect_op("(")
        params: list[Param] = []
        if not self.is_op(")"):
            while True:
                pt = self.cur()
                by_val = False
                if self.is_kw("val"):
                    self.eat()
                    by_val = True
                pname = self.name("имя параметра", async_param=is_async)
                default = None
                if self.is_op("="):
                    self.eat()
                    default = self.default_value()
                params.append(Param(pname.text, by_val, default, pt.line, name_position=(pname.line, pname.col)))
                if not self.is_op(","):
                    break
                self.eat()
        self.expect_op(")")
        export = False
        if self.is_kw("export"):
            self.eat()
            export = True
        header_end = self.prev().end
        saved = self.in_async
        self.in_async = is_async
        try:
            body = self.block({"endfunc" if is_func else "endproc"}, allow_var=True)
        finally:
            self.in_async = saved
        end = self.eat()
        if end.kw != ("endfunc" if is_func else "endproc"):
            raise self.error("Ожидается КонецФункции" if is_func else "Ожидается КонецПроцедуры", end)
        if self.is_op(";"):
            self.eat()
        # строка заголовка, а не первой директивы: директивы печатаются по своим строкам, а комментарии между ними и
        # заголовком и перенос перед первым параметром Printer.method считает от строки заголовка
        return MethodDecl(name.text, is_func, params, export, body, is_async, list(dirs), header_end,
                          line=start.line, col=start.col, end=end.line, name_position=(name.line, name.col))

    def default_value(self) -> Node:
        sign = self.eat() if self.is_op("-") or self.is_op("+") else None
        if sign:
            self.check_default_sign(self.cur())
        lit = self.literal()
        if lit is None:
            raise self.error("Значение по умолчанию — только константа")
        return Un(sign.text, lit, line=sign.line, col=sign.col, end=lit.end) if sign else lit

    def check_default_sign(self, t: Tok) -> None:
        if t.kind != "num" and t.kw not in {"true", "false", "undef", "null"}:
            raise self.error("После знака в значении по умолчанию ожидается число", t)

    def literal(self) -> Lit | None:
        t = self.cur()
        if t.kind in ("num", "str", "date"):
            self.eat()
            return Lit(t.kind, t.text, line=t.line, end=t.end, col=t.col, continuations=t.continuations)
        if t.kind == "name" and t.kw in ("true", "false", "undef", "null"):
            self.eat()
            return Lit(t.kw, t.text, line=t.line, end=t.end, col=t.col)
        return None

    # ---------- операторы ----------

    def block(self, ends: set, allow_var: bool = False) -> list:
        """В теле метода Перем предшествует операторам своего вида компиляции."""
        stmts: list = []
        order = DeclarationOrder() if allow_var and self.check_declaration_order else None
        branches = 0  # глубина #Если в этом блоке
        while True:
            t = self.cur()
            if t.kind == "eof":
                raise self.error("Неожиданный конец модуля: блок не закрыт")
            if t.kind == "name" and t.kw in BLOCK_END:
                if t.kw in ends:
                    return stmts
                raise self.error(f"Неожиданное {t.text}")
            if order is not None:
                self.check_order(order, local=True)
            if self.is_op(";"):
                self.eat()
                continue
            if t.kind == "pre":
                word = DIRECTIVE_WORD.match(t.text)[1].lower()
                branches += 1 if word in ("если", "if") else -1 if word in ("конецесли", "endif") and branches else 0
                stmts.append(Pre(t.text, line=t.line, end=t.end, col=t.col))
                self.eat()
                continue
            if self.is_kw("var"):
                # Для B018 предыдущие операторы могут относиться к альтернативной ветке.
                if not allow_var or (order is None and not branches and any(not isinstance(s, (Var, Pre)) for s in stmts)):
                    raise self.error("Перем — только в начале метода")
                stmts.append(self.var_decl(conditional=bool(branches)))
                continue
            if t.kind == "dir" or self.at_method_start():
                raise self.error("Метод внутри метода: не закрыт предыдущий")
            stmts.append(self.statement())

    @staticmethod
    def statement_boundary(t: Tok) -> bool:
        return (t.kind == "eof" or t.kind == "op" and t.text == ";"
                or t.kind == "name" and t.kw in BLOCK_END)

    def at_stmt_end(self) -> bool:
        return self.cur().kind == "pre" or self.statement_boundary(self.cur())

    def token_views(self) -> TokenViews:
        if self._views is None:
            # В дереве директивы сохраняются, при поиске продолжения пропускаются.
            pre = [(i, t.text if t.line == t.end else "", t.line, t.col)
                   for i, t in enumerate(self.toks) if t.kind == "pre"]
            self._views = mark_tokens(len(self.toks), pre)
            for j, *_ in pre:
                self._views.dead[j] = True
        return self._views

    def continuation(self) -> Tok | None:
        """Первый токен за директивами, который продолжает оператор хотя бы в одном виде."""
        marks = self.token_views()
        positions = {next_live(marks.dead, marks.possible, self.i, mode)
                     for mode in marks.possible[self.i - 1]}
        return next((self.toks[k] for k in sorted(positions)
                     if k < len(self.toks) and not self.statement_boundary(self.toks[k])), None)

    def end_stmt(self, bare: Tok | None = None) -> None:
        if self.is_op(";"):
            self.eat()
        elif self.cur().kind == "pre":
            following = self.continuation()
            if following is None:
                return
            directive = "#" + next(iter(self.cur().text[1:].split()), "")
            if bare is not None:
                raise self.error(f"{bare.text} без «;» перед директивой {directive}: 1С директиву вырежет и "
                                 f"возьмёт выражением следующий оператор (строка {following.line}) — поставьте «;»",
                                 bare)
            raise self.error(f"Ожидается ; перед директивой {directive} (следующий оператор, строка {following.line})")
        elif not self.statement_boundary(self.cur()):
            raise self.error("Ожидается ;")

    def check_assignment_target(self, start: Tok, target: Node) -> None:
        """Переводчик проверяет цель по первому токену. Для B018 оставляем дерево даже при B004."""

    def statement(self) -> Node:
        t = self.cur()
        kw = t.kw if t.kind == "name" else None
        if kw == "if":
            return self.if_stmt()
        if kw == "while":
            self.eat()
            cond = self.expr()
            do = self.expect_kw("do", "Цикл")
            body = self.block({"enddo"})
            end = self.eat()
            self.end_stmt()
            return While(cond, body, do_line=do.line, line=t.line, end=end.line)
        if kw == "for":
            return self.for_stmt()
        if kw == "try":
            self.eat()
            body = self.block({"except"})
            exc = self.eat()
            handler = self.block({"endtry"})
            end = self.eat()
            self.end_stmt()
            return Try(body, handler, except_line=exc.line, line=t.line, end=end.line)
        if kw == "return":
            self.eat()
            expr = None if self.at_stmt_end() else self.expr()
            self.end_stmt(t if expr is None else None)
            return Return(expr, line=t.line, end=self.last_end(t))
        if kw in ("break", "continue"):
            self.eat()
            self.end_stmt()
            return (Break if kw == "break" else Continue)(line=t.line, end=t.line)
        if kw == "raise":
            return self.raise_stmt()
        if kw == "execute":
            self.eat()
            expr = self.expr()
            self.end_stmt()
            return Execute(expr, line=t.line, end=self.last_end(t))
        if kw == "goto":
            self.eat()
            target = self.cur()
            if target.kind != "label":
                raise self.error("Ожидается метка")
            if t.line == target.line and t.col + len(t.text) == target.col:
                raise self.error("После Перейти нужен разделитель", t)
            self.eat()
            self.end_stmt()
            return Goto(target.text[1:], line=t.line, end=target.end)
        if t.kind == "label":
            self.eat()
            self.expect_op(":")
            return Label(t.text[1:], line=t.line, end=t.line)
        if kw in ("addhandler", "removehandler"):
            self.eat()
            event = self.expr()
            self.expect_op(",")
            handler = self.expr()
            self.end_stmt()
            return Handler(kw == "addhandler", event, handler, line=t.line, end=self.last_end(t))
        if self.in_async and t.kind == "name" and t.low in AWAIT_WORDS:
            target = self.unary()  # Ждать Ф(…); — оператор
        else:
            target = self.postfix(self.primary())  # слева — имя, свойство, элемент или вызов, не выражение
        if self.is_op("="):
            self.check_assignment_target(t, target)
            self.eat()
            value = self.expr()
            self.end_stmt()
            return Assign(target, value, line=t.line, end=self.last_end(t))
        if not isinstance(target, (Call, Method, Await)):
            raise self.error("Ожидается присваивание или вызов процедуры", t)
        self.end_stmt()
        return CallStmt(target, line=t.line, end=self.last_end(t))

    def last_end(self, start: Tok) -> int:
        """Последняя строка оператора: последний токен до «;»."""
        k = self.i - 1
        if self.toks[k].kind == "op" and self.toks[k].text == ";" and k > 0:
            k -= 1
        return max(self.toks[k].end, start.line)

    def if_stmt(self) -> If:
        start = self.eat()
        branches = []
        cond = self.expr()
        then = self.expect_kw("then", "Тогда")
        body = self.block({"elsif", "else", "endif"})
        branches.append((cond, body, start.line, then.line))
        while self.is_kw("elsif"):
            el = self.eat()
            cond = self.expr()
            then = self.expect_kw("then", "Тогда")
            body = self.block({"elsif", "else", "endif"})
            branches.append((cond, body, el.line, then.line))
        else_body = None
        else_line = 0
        if self.is_kw("else"):
            else_line = self.eat().line
            else_body = self.block({"endif"})
        end = self.eat()
        if end.kw != "endif":
            raise self.error("Ожидается КонецЕсли", end)
        self.end_stmt()
        return If(branches, else_body, else_line, line=start.line, end=end.line)

    def for_stmt(self) -> Node:
        start = self.eat()
        if self.is_kw("each"):
            self.eat()
            var = self.name("имя переменной цикла")
            self.expect_kw("in", "Из")
            coll = self.expr()
            do = self.expect_kw("do", "Цикл")
            body = self.block({"enddo"})
            end = self.eat()
            self.end_stmt()
            return ForEach(var.text, coll, body, do_line=do.line, line=start.line, end=end.line,
                           var_position=(var.line, var.col))
        var = self.name("имя переменной цикла")
        self.expect_op("=")
        first = self.expr()
        self.expect_kw("to", "По")
        stop = self.expr()
        do = self.expect_kw("do", "Цикл")
        body = self.block({"enddo"})
        end = self.eat()
        self.end_stmt()
        return ForTo(var.text, first, stop, body, do_line=do.line, line=start.line, end=end.line,
                     var_position=(var.line, var.col))

    def raise_stmt(self) -> Raise:
        start = self.eat()
        if self.at_stmt_end():
            self.end_stmt(start)
            return Raise(None, line=start.line, end=start.line)
        if self.is_op("("):
            lp = self.cur().line
            args = self.args()
            if message := raise_arity_error(len(args)):
                raise self.error(message, start)
            self.end_stmt()
            return Raise(None, args, lp, line=start.line, end=self.last_end(start))
        expr = self.expr()
        self.end_stmt()
        return Raise(expr, line=start.line, end=self.last_end(start))

    # ---------- выражения ----------

    def expr(self) -> Node:
        left = self.and_expr()
        while self.is_kw("or"):
            op = self.eat()
            right = self.and_expr()
            left = Bin("Или", left, right, op.line, line=left.line, end=right.end)
        return left

    def and_expr(self) -> Node:
        left = self.not_expr()
        while self.is_kw("and"):
            op = self.eat()
            right = self.not_expr()
            left = Bin("И", left, right, op.line, line=left.line, end=right.end)
        return left

    def not_expr(self) -> Node:
        if self.is_kw("not"):
            t = self.eat()
            operand = self.not_expr()
            return Un("Не", operand, line=t.line, col=t.col, end=operand.end)
        return self.cmp_expr()

    def cmp_expr(self) -> Node:
        left = self.add_expr()
        while self.cur().kind == "op" and self.cur().text in CMP_OPS:
            op = self.eat()
            right = self.add_expr()
            left = Bin(op.text, left, right, op.line, line=left.line, end=right.end)
        return left

    def add_expr(self) -> Node:
        left = self.mul_expr()
        while self.is_op("+") or self.is_op("-"):
            op = self.eat()
            right = self.mul_expr()
            left = Bin(op.text, left, right, op.line, line=left.line, end=right.end)
        return left

    def mul_expr(self) -> Node:
        left = self.unary()
        while self.is_op("*") or self.is_op("/") or self.is_op("%"):
            op = self.eat()
            right = self.unary()
            left = Bin(op.text, left, right, op.line, line=left.line, end=right.end)
        return left

    def unary(self) -> Node:
        t = self.cur()
        if self.is_op("-") or self.is_op("+"):
            self.eat()
            operand = self.unary()
            return Un(t.text, operand, line=t.line, col=t.col, end=operand.end)
        if self.in_async and t.kind == "name" and t.low in AWAIT_WORDS:
            self.eat()
            if self.cur().kind == "op" and self.cur().text in ("=", ".", "["):
                raise self.error(f"После оператора {t.text} в асинхронном методе ожидается выражение", t)
            operand = self.unary()
            return Await(operand, line=t.line, col=t.col, end=operand.end)
        return self.postfix(self.primary())

    def args(self, *, dynamic_new: bool = False) -> list:
        self.expect_op("(")
        args: list = []
        if dynamic_new or not self.is_op(")"):
            while True:
                if self.is_op(",") or self.is_op(")"):
                    if dynamic_new:
                        raise self.error(DYNAMIC_NEW_ARGS)
                    t = self.cur()
                    args.append(Skip(line=t.line, col=t.col, end=t.line))
                else:
                    args.append(self.expr())
                if not self.is_op(","):
                    break
                if dynamic_new and len(args) == 2:
                    raise self.error(DYNAMIC_NEW_ARGS)
                self.eat()
        self.expect_op(")")
        return args

    def postfix(self, node: Node) -> Node:
        while True:
            if self.is_op("."):
                dot = self.eat()
                t = self.cur()
                if t.kind != "name":
                    raise self.error("После точки ожидается имя")
                self.eat()
                if self.is_op("("):
                    lp = self.cur().line
                    args = self.args()
                    node = Method(node, t.text, args, lp, dot.line, line=node.line, end=self.prev().line,
                                  name_position=(t.line, t.col))
                else:
                    node = Prop(node, t.text, dot.line, line=node.line, end=t.line, name_position=(t.line, t.col))
            elif self.is_op("["):
                self.eat()
                index = self.expr()
                rb = self.expect_op("]")
                node = Index(node, index, line=node.line, end=rb.line)
            else:
                return node

    def named_call(self, t: Tok) -> Call:
        lp = self.cur().line
        args = self.args()
        return Call(t.text, args, lp, line=t.line, end=self.prev().line, name_position=(t.line, t.col))

    def primary(self) -> Node:
        t = self.cur()
        lit = self.literal()
        if lit is not None:
            return lit
        if t.kind == "name" and t.kw == "new":
            self.eat()
            if self.is_op("("):
                lp = self.cur().line
                args = self.args(dynamic_new=True)
                return New(None, args, lp, line=t.line, col=t.col, end=self.prev().line, name_position=(t.line, t.col))
            tname = self.type_name()
            pos = tname.line, tname.col
            if self.is_op("("):
                lp = self.cur().line
                args = self.args()
                return New(tname.text, args, lp, line=t.line, col=t.col, end=self.prev().line, name_position=pos)
            return New(tname.text, None, line=t.line, col=t.col, end=tname.line, name_position=pos)
        if self.is_op("?"):
            self.eat()
            self.expect_op("(")
            cond = self.expr()
            self.expect_op(",")
            then = self.expr()
            self.expect_op(",")
            other = self.expr()
            rp = self.expect_op(")")
            return Tern(cond, then, other, line=t.line, col=t.col, end=rp.line)
        if self.is_op("("):
            self.eat()
            inner = self.expr()
            self.expect_op(")")
            return inner
        if t.kind == "name" and t.kw is None:
            self.own_name(self.eat())
            if self.is_op("("):
                return self.named_call(t)
            return Name(t.text, line=t.line, end=t.line, col=t.col)
        if t.kind == "pre":
            raise self.error(self.directive_in_expression)
        raise self.error(f"Ожидается выражение, а не «{t.text}»" if t.kind != "eof" else "Неожиданный конец модуля")


def parse(text: str, *, parser: Callable[[list[Tok]], Parser] = Parser) -> Module:
    toks, comments, inner, marked = tokenize(text)
    items = parser(toks).parse_items()
    lines = normalize_source(text).split("\n")
    return Module(items, comments, lines, inner, marked)


def extension_target(text: str) -> str | None:
    """Единственный строковый аргумент с именем метода, в том числе после Value = и комментариев."""
    try:
        tokens, *_ = tokenize(text[1:])
    except BslError:
        return None
    parts = tokens[1:-1]
    if len(parts) == 5 and parts[1].kind == "name" and parts[1].low == "value" and parts[2].text == "=":
        parts = [parts[0], *parts[3:]]
    if (len(parts) == 3 and parts[0].text == "(" and parts[2].text == ")"
            and parts[1].kind == "str" and re.fullmatch(r"[^\W\d]\w*", parts[1].text)):
        return parts[1].text
    return None


def parse_projected(source: list[SourceTok], pre: tuple[PreprocLine, ...] = ()) -> list:
    """Разобрать живые токены без повторной лексики. В резервном потоке сохраняются границы веток."""
    kinds = {"ident": "name", "number": "num", "date": "date", "directive": "dir", "op": "op", "label": "label"}
    tokens: list[Tok] = []
    entries = iter(pre)
    entry = next(entries, None)
    for i in range(len(source) + 1):
        while entry is not None and entry[0] == i:
            _, text, line, col = entry
            tokens.append(Tok("pre", text, line, col, line))
            entry = next(entries, None)
        if i == len(source):
            break
        t = source[i]
        kind = kinds.get(t.kind)
        if kind == "dir" and (message := annotation_blank_error(t.text)):
            raise BslError(message, t.line, t.col)
        if t.kind == "string":
            scan = scan_string(t.text, 0, decode=True)
            if not scan.closed or scan.error:
                raise BslError("Некорректный строковый литерал", t.line, t.col)
            end = t.line + t.text.count("\n")
            _append_string(tokens, scan, t.line, t.col, end)
        elif kind == "dir" and not t.closed:
            raise _annotation_error(*unclosed_annotation(t))
        elif kind == "label" and not t.closed:
            raise BslError("Ожидается метка", t.line, t.col)
        elif kind == "date" and not closed_date(t.text):
            raise BslError("Незакрытый литерал даты", t.line, t.col)
        elif kind is None:
            raise BslError(f"Некорректный токен {t.text!r}", t.line, t.col)
        else:
            if kind == "num" and i + 1 < len(source) and number_touches_name(t, source[i + 1]):
                raise BslError("Неправильная константа типа Число", t.line, t.col)
            keyword = KEYWORDS.get(t.low) if kind == "name" else None
            tokens.append(Tok(kind, t.text, t.line, t.col, t.line + t.text.count("\n"), keyword))
    line = tokens[-1].end if tokens else 1
    tokens.append(Tok("eof", "", line, 1, line))
    return Parser(tokens).parse_items()


def nodes(v, *, stop_at=None):
    """Узлы поддерева по порядку (узел, потом его поля): списки и кортежи — насквозь; без рекурсии Python — глубина
    любая. Один обход на всех: имена, присваивания, вызовы, Вычислить и bslcheck."""
    stack = [v]
    while stack:
        x = stack.pop()
        if isinstance(x, Node):
            yield x
            if stop_at is not None and stop_at(x):
                continue
            stack.extend(reversed(list(vars(x).values())))
        elif isinstance(x, (list, tuple)):
            stack.extend(reversed(x))
