# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Перевод модуля BSL (встроенный язык 1С) в 1C++.

Разбор входного BSL выполняет bsl_parser, здесь проверяются ограничения переноса в 1C++.

Вывод — тот же код в синтаксисе 1C++: блоки в { }, ==, !=, &&, ||, !, c ? a : b, Для (Х : Коллекция),
Для (Инд = А .. Б), pub fn / fn / pub proc / proc. Границы диапазона вычисляются один раз.
Комментарии, пустые строки между операторами и переносы строк внутри выражений сохраняются.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass, field
from functools import partial
from itertools import pairwise

from . import bsl_lexer, bsl_parser
from .ast_utils import COMPILE_DIRECTIVES, VAR_DIRECTIVES, check_var_list, compile_side, directive_key, directive_name
from .bsl_parser import (
    BLOCK_END,
    CMP_OPS,
    KEYWORDS,
    Assign,
    Await,
    Bin,
    Break,
    BslError,
    Call,
    CallStmt,
    Comment,
    Continue,
    Execute,
    ForEach,
    ForTo,
    Goto,
    Handler,
    If,
    Index,
    Label,
    Lit,
    Method,
    MethodDecl,
    Module,
    Name,
    New,
    Node,
    Param,
    Pre,
    Prop,
    Raise,
    Return,
    Skip,
    Tern,
    Tok,
    Try,
    Un,
    Var,
    While,
    nodes,
    tokenize,
)
from .bsl_views import branch_word_col, project_views
from .errors import CompileError, too_deep
from .lexer import KEYWORDS as WORDS_1CPP
from .lexer import RESERVED_PREFIX, RESERVED_SOURCE_NAMES, RESERVED_TYPE_NAMES
from .platform_data import EXTENSION_ANNOTATIONS, function_annotation_error
from .preproc import BRANCH_KINDS, BSL_DIRECTIVE_SPACES, DIRECTIVES, parse_bsl_directive

__all__ = [
    "Assign", "Await", "BIN_1CPP", "BLOCK_END", "Bin", "Break", "BslError", "CMP_OPS", "Call", "CallStmt", "Comment",
    "Continue", "Execute", "ForEach", "ForTo", "Goto", "Handler", "If", "Index", "KEYWORDS", "Label", "Lit", "Method",
    "MethodDecl", "Module", "Name", "New", "Node", "Notes", "P_ADD", "P_AND", "P_ATOM", "P_CMP", "P_MUL", "P_OR",
    "P_TERN", "P_UN", "Param", "Parser", "Pre", "Printer", "Prop", "Raise", "Result", "Return", "Skip", "Tern", "Tok",
    "Try", "Un", "Var", "While", "body_own", "convert", "module_vars", "nodes", "parse", "seen_module_vars", "tokenize",
]


def _reserved_name_message(t: Tok) -> str:
    suffix = t.low.removeprefix(RESERVED_PREFIX)
    array = re.fullmatch(r"массив[1-9][0-9]*", suffix)
    message = f"{t.text}: имена с префиксом {RESERVED_PREFIX} в 1C++ зарезервированы транслятором."
    if array or suffix == "выражение":
        message += " Если это результат компиляции 1C++, откройте исходный .1cpp или передайте frombsl исходный BSL."
    message += " В BSL переименуйте все такие имена, включая локальные переменные, в объявлениях и обращениях."
    if array:
        message += " Можно убрать служебную функцию и заполнить массив явно через Добавить()."
    return message


class Parser(bsl_parser.Parser):
    """Синтаксический разбор BSL с проверками возможности перевода в 1C++."""

    directive_in_expression = "Директива препроцессора внутри выражения: 1C++ так не умеет"

    def __init__(self, toks: list[Tok], *, allow_reserved_prefix: bool = False, for_translation: bool = True,
                 split_locals: bool = False):
        super().__init__(toks)
        self.allow_reserved_prefix = allow_reserved_prefix
        self.for_translation = for_translation
        self.split_locals = split_locals

    def own_name(self, t: Tok) -> Tok:
        """Имя, которое в 1С можно, а в 1C++ нельзя: ключевое слово 1C++ (fn, proc, pub, elif, catch, throw…; Массив,
        Выбор, Кейс — нет, они там не ключевые) и служебный префикс транслятора _1cpp — перевод отказывается, а не
        выводит 1C++, который не скомпилируется."""
        if not self.for_translation:
            return t
        kind = WORDS_1CPP.get(t.text.lower())
        if kind is not None and kind not in ("SWITCH", "CASE"):
            raise self.error(f"{t.text} — в 1C++ ключевое слово, имя переменной или метода так не назвать: переименуйте "
                             f"в BSL", t)
        if not self.allow_reserved_prefix and t.low.startswith(RESERVED_PREFIX):
            raise self.error(_reserved_name_message(t), t)
        return t

    def type_name(self) -> Tok:
        t = super().type_name()
        if self.for_translation and t.low in RESERVED_TYPE_NAMES:
            raise self.error(f"Нельзя перевести имя типа «{t.text}» после Новый в 1C++", t)
        return t

    def var_decl(self, *, conditional: bool = False) -> Var:
        if conditional and self.for_translation and not self.split_locals:
            raise self.error("Перем под #Если требует отдельных вариантов метода")
        decl = super().var_decl(conditional=conditional)
        if self.for_translation:
            check_var_list(decl.names, decl.name_positions, BslError)
        return decl

    def check_default_sign(self, t: Tok) -> None:
        super().check_default_sign(t)
        if self.for_translation and t.kind != "num":
            raise self.error("В 1C++ после знака в значении по умолчанию ожидается число", t)

    def check_assignment_target(self, start: Tok, target: Node) -> None:
        # Даже у свойства или индекса цепочка должна начинаться с имени. Иначе при обратной
        # компиляции служебный вызов мог бы скрыть ошибку B002 или B004 исходного BSL.
        if self.for_translation and (start.kind != "name" or start.kw is not None
                                     or not isinstance(target, (Name, Prop, Index))):
            raise self.error("Слева от присваивания ожидается имя либо доступ к свойству или элементу от имени", start)


def parse(text: str, *, allow_reserved_prefix: bool = False, for_translation: bool = True) -> Module:
    parser = partial(Parser, allow_reserved_prefix=allow_reserved_prefix, for_translation=for_translation)
    return bsl_parser.parse(text, parser=parser)


# ---------- вывод 1C++ ----------

P_TERN, P_OR, P_AND, P_CMP, P_ADD, P_MUL, P_UN, P_ATOM = range(8)
BIN_1CPP = {"Или": ("||", P_OR), "И": ("&&", P_AND), "=": ("==", P_CMP), "<>": ("!=", P_CMP),
            "<": ("<", P_CMP), ">": (">", P_CMP), "<=": ("<=", P_CMP), ">=": (">=", P_CMP),
            "+": ("+", P_ADD), "-": ("-", P_ADD), "*": ("*", P_MUL), "/": ("/", P_MUL), "%": ("%", P_MUL)}


@dataclass
class Notes:
    """Что перевод не смог передать или передал не дословно — для отчёта."""

    hoisted: int = 0  # для совместимости со старыми отчётами, диапазон больше не требует временных имён
    inner_comments: int = 0  # комментарии внутри многострочных строк (потеряны)
    moved_comments: int = 0  # комментарии внутри выражения, выведенные после оператора
    unsupported: list = field(default_factory=list)  # (строка, что)


def module_vars(module: Module) -> set:
    """Перем модуля (нижний регистр)."""
    return {n.lower() for it in module.items if isinstance(it, Var) for n, _ in it.names}


def seen_module_vars(module: Module, m: MethodDecl) -> set:
    items = [it for it in module.items if isinstance(it, (Var, MethodDecl))]
    if not any(compile_side(it.directives) for it in items):
        return module_vars(module)
    side = compile_side(m.directives) or "насервере"
    if side.endswith("безконтекста"):
        return set()
    return {n.lower() for it in items if isinstance(it, Var)
            and (side == "наклиентенасервере" or (compile_side(it.directives) or "насервере") == side)
            for n, _ in it.names}


def body_own(items: list) -> set:
    """Свои имена тела модуля: которым присваивают операторы вне методов (Перем модуля — общие, их отделяет
    module_vars)."""
    own: set = set()
    _assigned([it for it in items if not isinstance(it, MethodDecl)], own)
    return own


def _assigned(v, acc: set) -> None:
    for n in nodes(v):
        if isinstance(n, Assign) and isinstance(n.target, Name):
            acc.add(n.target.name.lower())
        elif isinstance(n, (ForEach, ForTo)):
            acc.add(n.var.lower())


_ANNOTATION_COMMENT = re.compile(r"//[^\n]*")


class Printer:
    def __init__(self, module: Module, indent: str = "    ", taken: frozenset = frozenset(), *,
                 temporary_prefix: str = ""):
        if temporary_prefix and (not re.fullmatch(r"[^\W\d]\w*", temporary_prefix)
                                 or temporary_prefix.lower() in RESERVED_SOURCE_NAMES
                                 or temporary_prefix.lower().startswith(RESERVED_PREFIX)):
            raise CompileError(f"Недопустимый префикс временных переменных: {temporary_prefix!r}")
        self.m = module
        self.unit = indent
        self.out: list[str] = []
        self.order = sorted(module.comments, key=lambda c: (c.line, c.col))
        self.by_line: dict[int, list[Comment]] = {}
        for c in self.order:
            self.by_line.setdefault(c.line, []).append(c)
        self.ci = 0  # первый, возможно, не выведенный комментарий в self.order
        self.last = 0  # последняя выведенная строка исходника
        self.notes = Notes(inner_comments=module.inner_comments)

    # ---------- комментарии и пустые строки ----------

    def pad(self, level: int) -> str:
        return self.unit * level

    def gap(self, line: int, level: int, closing: bool = False) -> None:
        """Пустые строки и комментарии исходника между последним выведенным и строкой line. Несколько пустых
        строк — одна; после «{» и перед «}» пустых строк нет."""
        blank = False
        for li in range(self.last + 1, line):
            own = [c for c in self.by_line.get(li, ()) if c.own_line and not c.used]
            if own:
                if blank:
                    self.blank()
                blank = False
                for c in own:
                    c.used = True
                    self.out.append(self.pad(level) + c.text)
            elif li - 1 < len(self.m.lines) and self.m.lines[li - 1].strip() == "":
                blank = True
        if blank and not closing:
            self.blank()
        self.flush_moved(line, level)
        self.last = max(self.last, line - 1)

    def flush_moved(self, line: int, level: int) -> bool:
        """Вывести оставшиеся комментарии до строки line в исходном порядке."""
        before = len(self.out)
        while self.ci < len(self.order) and self.order[self.ci].line < line:
            c = self.order[self.ci]
            if not c.used:
                c.used = True
                self.notes.moved_comments += 1
                self.out.append(self.pad(level) + c.text)
            self.ci += 1
        return len(self.out) != before

    def blank(self) -> None:
        if self.out and self.out[-1] != "" and not self.out[-1].endswith("{"):
            self.out.append("")

    def tail(self, line: int) -> str:
        """Хвостовые комментарии строки line (после кода)."""
        text = ""
        for c in self.by_line.get(line, ()):
            if not c.own_line and not c.used:
                c.used = True
                text += " " + c.text
        return text

    def trailing(self, line: int, *, statement_level: int | None = None) -> None:
        moved = statement_level is not None and self.flush_moved(line, statement_level)
        text = self.tail(line)
        if text and moved:
            self.out.append(self.pad(statement_level) + text.lstrip())
        elif text:
            self.out[-1] += text
        self.last = max(self.last, line)

    def emit(self, text: str) -> None:
        self.out.extend(text.split("\n"))

    # ---------- выражения ----------

    def brk(self, after: int, before: int, cont: int) -> str:
        """Перенос строки между концом прошлого элемента (строка after) и следующим (строка before): хвостовые
        комментарии строки after и комментарии строк между ними — на своих местах."""
        text = self.tail(after)
        for li in range(after + 1, before):
            for c in self.by_line.get(li, ()):
                if not c.used:
                    c.used = True
                    text += "\n" + self.pad(cont) + c.text
        return text + "\n" + self.pad(cont)

    def space(self, after: int, before: int, cont: int) -> str:
        return self.brk(after, before, cont) if before > after else " "

    def ex(self, node: Node, minp: int, cont: int) -> str:
        text, p = self._ex(node, cont)
        return f"({text})" if p < minp else text

    def call_args(self, args: list, lp: int, cont: int) -> str:
        out = []
        prev = lp
        for k, a in enumerate(args):
            if isinstance(a, Skip):
                out.append("")
                continue
            body = self.ex(a, P_TERN, cont + 1)
            if a.line > prev:
                body = self.brk(prev, a.line, cont + 1) + body
            elif k:
                body = " " + body
            out.append(body)
            prev = a.end
        return ",".join(out)

    def _ex(self, node: Node, cont: int) -> tuple[str, int]:
        if isinstance(node, Lit):
            if node.kind == "str":
                return '"' + node.text.replace('"', '""') + '"', P_ATOM
            if node.kind == "num" and node.text.endswith("."):
                return node.text[:-1], P_ATOM  # 1000. — то же число; в 1C++ точка без цифр — обращение к члену
            return node.text, P_ATOM
        if isinstance(node, Name):
            return node.name, P_ATOM
        if isinstance(node, Un):
            if node.op == "Не":
                return "!" + self.ex(node.operand, P_UN, cont), P_UN
            inner = self.ex(node.operand, P_UN, cont)
            if isinstance(node.operand, Un) and node.operand.op in "-+":
                inner = f"({inner})"  # -(-1), а не --1: в 1C++ «--» — декремент
            return node.op + inner, P_UN
        if isinstance(node, Await):
            return "Ждать " + self.ex(node.operand, P_UN, cont), P_UN
        if isinstance(node, Bin):
            op, p = BIN_1CPP[node.op]
            # сравнения в 1С не цепляются по смыслу (А = Б = В — сравнение Булево с В): обе стороны — в скобках
            left = self.ex(node.left, p + 1 if p == P_CMP else p, cont)
            if p == P_CMP and isinstance(node.left, Un) and node.left.op == "Не":
                left = f"({left})"  # (Не А) = Б — сравнение Не А намеренно: (!А) == Б, а не ловушка W320 !А == Б
            right = self.ex(node.right, p + 1, cont)
            if node.op in "+-" and isinstance(node.right, Un) and node.right.op in "-+":
                right = f"({right})"  # А - (-Б): «- -» в 1C++ читалось бы как декремент
            before = self.space(node.left.end, node.op_line, cont + 1)
            after = self.space(node.op_line, node.right.line, cont + 1)
            return f"{left}{before}{op}{after}{right}", p
        if isinstance(node, Tern):
            cond = self.ex(node.cond, P_OR, cont)
            then = self.ex(node.then, P_TERN, cont)
            other = self.ex(node.other, P_TERN, cont)
            sep1 = (self.brk(node.cond.end, node.then.line, cont + 1) + "? ") if node.then.line > node.cond.end else " ? "
            sep2 = (self.brk(node.then.end, node.other.line, cont + 1) + ": ") if node.other.line > node.then.end else " : "
            return f"{cond}{sep1}{then}{sep2}{other}", P_TERN
        if isinstance(node, New):
            if node.type_name is None:
                return f"Новый({self.call_args(node.args, node.lp, cont)})", P_ATOM
            if node.args is None:
                return f"Новый {node.type_name}", P_ATOM
            return f"Новый {node.type_name}({self.call_args(node.args, node.lp, cont)})", P_ATOM
        if isinstance(node, Call):
            return f"{node.name}({self.call_args(node.args, node.lp, cont)})", P_ATOM
        if isinstance(node, (Method, Prop)):
            obj = self.ex(node.obj, P_ATOM, cont)
            dot = (self.brk(node.obj.end, node.dot, cont + 1) + ".") if node.dot > node.obj.end else "."
            if isinstance(node, Prop):
                return f"{obj}{dot}{node.name}", P_ATOM
            return f"{obj}{dot}{node.name}({self.call_args(node.args, node.lp, cont)})", P_ATOM
        if isinstance(node, Index):
            return f"{self.ex(node.obj, P_ATOM, cont)}[{self.ex(node.index, P_TERN, cont + 1)}]", P_ATOM
        raise ValueError(f"Неизвестный узел выражения: {node!r}")

    # ---------- операторы ----------

    def block(self, stmts: list, level: int, close_line: int) -> None:
        for s in stmts:
            self.stmt(s, level)
        self.gap(close_line, level, closing=True)

    def stmt(self, s: Node, level: int) -> None:
        self.gap(s.line, level)
        pad = self.pad(level)
        if isinstance(s, Pre):
            self.last = max(self.last, s.end)
            if s.end > s.line:
                self.out.extend(s.text.split("\n"))
                return
            directive, sep, comment = s.text.partition("//")
            self.out.append(directive.translate(BSL_DIRECTIVE_SPACES) + sep + comment)
            return
        if isinstance(s, If):
            self.if_stmt(s, level)
            return
        if isinstance(s, (While, ForEach, ForTo)):
            if isinstance(s, While):
                head = f"Пока ({self.ex(s.cond, P_TERN, level)})"
            elif isinstance(s, ForEach):
                head = f"Для ({s.var} : {self.ex(s.coll, P_TERN, level)})"
            else:
                head = f"Для ({s.var} = {self.ex(s.start, P_TERN, level)} .. {self.ex(s.stop, P_TERN, level)})"
            self.emit(pad + head + " {")
            self.trailing(s.do_line)
            self.block(s.body, level + 1, s.end)
            self.out.append(pad + "}")
        elif isinstance(s, Try):
            self.out.append(pad + "Попытка {")
            self.trailing(s.line)
            self.block(s.body, level + 1, s.except_line)
            self.out.append(pad + "} Исключение {")
            self.trailing(s.except_line)
            self.block(s.handler, level + 1, s.end)
            self.out.append(pad + "}")
        elif isinstance(s, Var):
            self.emit(pad + "Перем " + ", ".join(n + (" Экспорт" if e else "") for n, e in s.names) + ";")
        elif isinstance(s, Assign):
            target = self.ex(s.target, P_ATOM, level)
            value = self.ex(s.value, P_TERN, level)
            self.emit(f"{pad}{target} ={self.space(s.target.end, s.value.line, level + 1)}{value};")
        elif isinstance(s, CallStmt):
            self.emit(pad + self.ex(s.expr, P_TERN, level) + ";")
        elif isinstance(s, Return):
            value = ""
            if s.expr:
                value = self.space(s.line, s.expr.line, level + 1) + self.ex(s.expr, P_TERN, level)
            self.emit(pad + "Возврат" + value + ";")
        elif isinstance(s, Break):
            self.out.append(pad + "Прервать;")
        elif isinstance(s, Continue):
            self.out.append(pad + "Продолжить;")
        elif isinstance(s, Raise):
            if (args := s.args_with_message()) is not None:
                self.emit(pad + f"ВызватьИсключение({self.call_args(args, s.lp, level)});")
            elif s.expr is not None:
                self.emit(pad + "ВызватьИсключение " + self.ex(s.expr, P_TERN, level) + ";")
            else:
                self.out.append(pad + "ВызватьИсключение;")
        elif isinstance(s, Execute):
            self.emit(pad + f"Выполнить({self.ex(s.expr, P_TERN, level + 1)});")
        elif isinstance(s, (Goto, Label, Handler)):
            what = {Goto: "Перейти", Label: "метка ~", Handler: "ДобавитьОбработчик/УдалитьОбработчик"}[type(s)]
            self.notes.unsupported.append((s.line, what))
            self.out.append(pad + f"// 1C++ не умеет: {what} (строка {s.line} исходника)")
        else:
            raise ValueError(f"Неизвестный оператор: {s!r}")
        self.trailing(s.end, statement_level=level)

    def if_stmt(self, s: If, level: int) -> None:
        pad = self.pad(level)

        def branch(head, body, line, end):
            # У перенесённых областей исходные номера меньше номера заголовка.
            # Сначала печатаем заголовок, затем читаем промежутки перед областями.
            first = 0
            while first < len(body) and body[first].line < line:
                first += 1
            if not first:
                self.gap(line, level + 1, closing=True)
            self.emit(pad + head + self.tail(end))
            if first:
                self.block(body[:first], level + 1, line)
            self.last = max(self.last, end)
            for st in body[first:]:
                self.stmt(st, level + 1)

        for k, (cond, body, line, then_line) in enumerate(s.branches):
            text = self.ex(cond, P_TERN, level)
            head = "} ИначеЕсли" if k else "Если"
            branch(f"{head} ({text}) {{", body, line, then_line)
        if s.else_body is not None:
            branch("} Иначе {", s.else_body, s.else_line, s.else_line)
        self.gap(s.end, level + 1, closing=True)
        self.out.append(pad + "}")
        self.trailing(s.end)

    # ---------- модуль ----------

    def method(self, m: MethodDecl) -> None:
        self.gap(m.line, 0)
        kw = "fn" if m.is_func else "proc"
        head = ("pub " if m.export else "") + ("async " if m.is_async else "") + kw + " " + m.name + "("
        params = []
        prev = m.line
        for p in m.params:
            text = ("Знач " if p.by_val else "") + p.name
            if p.default is not None:
                text += " = " + self.ex(p.default, P_TERN, 1)
            if p.line > prev:
                text = self.brk(prev, p.line, 1) + text
            elif params:
                text = " " + text
            params.append(text)
            prev = p.default.end if p.default is not None and p.default.end else p.line  # и умолчание в строках
        closing = self.brk(prev, m.header_end, 0) if m.header_end > prev else ""
        self.emit(head + ",".join(params) + closing + ") {")
        self.trailing(m.header_end)
        self.block(m.body, 1, m.end)
        self.out.append("}")
        self.trailing(m.end)

    def annotations(self, decl: MethodDecl | Var) -> None:
        has_side = False
        for i, (raw, line) in enumerate(decl.directives):
            self.gap(line, 0)
            end = line + raw.count("\n")
            following = decl.directives[i + 1][1] if i + 1 < len(decl.directives) else decl.line
            text = normalized_directive(raw)
            side = text[1:].lower() in COMPILE_DIRECTIVES
            # После проверки допустим только аргумент-идентификатор. В нём нет //.
            comments = [c.rstrip() for c in _ANNOTATION_COMMENT.findall(raw)]
            if end < following and (tail := self.tail(end)):
                comments.append(tail.lstrip())
            if not side or not has_side:
                self.out.append(text + (" " + comments.pop(0) if comments else ""))
            self.out.extend(comments)
            has_side |= side
            self.last = max(self.last, end)

    def module(self) -> str:
        for it in self.m.items:
            if isinstance(it, (MethodDecl, Var)):
                self.annotations(it)
            if isinstance(it, MethodDecl):
                self.method(it)
            else:
                self.stmt(it, 0)
        self.gap(len(self.m.lines) + 1, 0, closing=True)
        while self.out and self.out[-1] == "":
            self.out.pop()
        return "\n".join(self.out) + "\n"


@dataclass
class Result:
    code: str
    notes: Notes


def _pre_kind(node: Node | None) -> str | None:
    if isinstance(node, Pre):
        return DIRECTIVES.get(bsl_lexer.DIRECTIVE_WORD.match(node.text)[1].lower())
    return None


def _active_tokens(text: str):
    """Точное написание и порядок всех активных токенов, включая аннотации и литералы."""
    views = project_views(*bsl_lexer.tokenize(text))
    if views is None:
        return None
    result = {}
    for view in views:
        tokens = [(t.kind, t.text) for t in view.toks]
        for mode in view.modes:
            result[mode] = tokens
    return result


def _rewritten(module: Module, lines: list[str], line: int, *, split_locals: bool = False) -> Module:
    text = "\n".join(lines)
    before = _active_tokens("\n".join(module.lines))
    if before is None or before != _active_tokens(text):
        raise BslError("Не удалось сохранить объявления и порядок операторов во всех видах компиляции", line, 1)
    return bsl_parser.parse(text, parser=partial(Parser, split_locals=split_locals))


def _alternatives(items: list, start: int):
    """По одному методу в каждой ветке до обязательного #Иначе. Области не выбирают ветку."""
    stream = (items[i] for i in range(start, len(items)) if _pre_kind(items[i]) not in ("region", "endregion"))
    methods = []
    last = False
    for method in stream:
        if not isinstance(method, MethodDecl) or (methods and method.directives):
            break
        methods.append(method)
        branch = _pre_kind(next(stream, None))
        if last and branch == "endif":
            return methods
        if last or branch not in ("elif", "else"):
            break
        last = branch == "else"
    return []


def _conditional_methods(module: Module) -> Module:
    """Замкнутые альтернативы без вложенных границ. После переноса каждая ветка
    содержит полное объявление, а повторный разбор проверяет и локальные имена.
    Меняем лишь целые строки, чтобы сохранить тексты условий, комментарии и параметры."""
    items, lines = module.items, module.lines
    edits: list[tuple[int, int, list[str]]] = []
    for i, method in enumerate(items):
        dirs = getattr(method, "directives", ())
        start = _declaration_start(method)
        j = i
        if dirs and i and start < items[i - 1].line:
            # Области не выбирают ветку. Оставляем аннотации вместе с комментариями перед объявлением.
            while j and start < items[j - 1].line and _pre_kind(items[j - 1]) in ("region", "endregion"):
                j -= 1
            if j < i and (not j or items[j - 1].line < start):
                headers = [lines[n.line - 1] for n in items[j:i]]
                edits.append((start - 1, start - 1, headers))
                edits.extend((n.line - 1, n.line, []) for n in items[j:i])
                continue
        if not isinstance(method, MethodDecl):
            continue
        if not dirs or any(directive_name(text) not in COMPILE_DIRECTIVES for text, _ in dirs):
            continue
        if i + 1 < len(items) and items[i + 1].line <= method.end:
            continue
        # Выбор одной из двух директив над общим заголовком.
        if (len(dirs) == 2 and i >= 3
                and [_pre_kind(n) for n in items[i - 3:i]] == ["if", "else", "endif"]):
            opening, middle, end = items[i - 3:i]
            if opening.line < start < middle.line < dirs[1][1] < end.line < method.line:
                body = lines[end.line:method.end]
                edits.append((middle.line - 1, method.end, [
                    *body, *lines[middle.line - 1:end.line - 1], *body, lines[end.line - 1]]))
                continue
        # Одна директива перед полным набором альтернативных методов.
        if (len(dirs) == 1 and j and _pre_kind(items[j - 1]) == "if" and start < items[j - 1].line
                and lines[start - 1].partition("//")[0].strip() == dirs[0][0]):
            if alternatives := _alternatives(items, i):
                edits.append((start - 1, start, []))
                edits.extend((m.line - 1, m.line - 1, [lines[start - 1]]) for m in alternatives)
    return _apply_edits(module, edits, split_locals=True)


def _local_variants(module: Module) -> Module:
    """После выбора заголовка раскрываем одну условную группу локальных объявлений."""
    items, lines = module.items, module.lines
    edits = []
    for i, method in enumerate(items):
        if not isinstance(method, MethodDecl):
            continue
        depth = 0
        for stmt in method.body:
            kind = _pre_kind(stmt)
            if kind == "if":
                depth += 1
            elif kind == "endif":
                if not depth:
                    break  # Непарную директиву укажет validate_directives.
                depth -= 1
            elif depth and isinstance(stmt, Var):
                # Один выбор в начале тела. В каждой версии остаются исходный заголовок и общий хвост.
                start = _declaration_start(method)
                bounds = [s for s in method.body if isinstance(s, Pre)]
                # Отдельные области общего хвоста копируются вместе с операторами.
                while _pre_kind(bounds[-1]) in ("region", "endregion"):
                    bounds.pop()
                if (method.body[0] is not bounds[0] or [_pre_kind(s) for s in bounds] not in
                        (["if", "endif"], ["if", "else", "endif"])
                        or i and items[i - 1].end >= start
                        or i + 1 < len(items) and items[i + 1].line <= method.end):
                    validate_directives(module)  # Сначала указать непарную директиву, если оборвано само условие.
                    raise BslError("Перем под #Если требует одного условия в начале тела метода", stmt.line, 1)
                opening, end = bounds[0], bounds[-1]
                head = lines[start - 1:opening.line - 1]
                tail = lines[end.line:method.end]
                middle = bounds[1]
                other = lines[middle.line - 1] if middle is not end else "#Иначе"
                edits.append((start - 1, method.end, [
                    lines[opening.line - 1], *head, *lines[opening.line:middle.line - 1], *tail,
                    other, *head, *lines[middle.line:end.line - 1], *tail, lines[end.line - 1]]))
                break
    return _apply_edits(module, edits)


def _apply_edits(module: Module, edits: list, *, split_locals: bool = False) -> Module:
    if not edits:
        return module
    lines = module.lines
    result = []
    cursor = 0
    for start, stop, replacement in edits:
        if start < cursor:
            raise BslError("Пересекающиеся границы объявлений при переносе условий", start + 1, 1)
        result.extend(lines[cursor:start])
        result.extend(replacement)
        cursor = stop
    return _rewritten(module, [*result, *lines[cursor:]], edits[0][0] + 1, split_locals=split_locals)


def _declaration_start(node: Node) -> int:
    return node.directives[0][1] if getattr(node, "directives", ()) else node.line


def _normalize_regions(items: list) -> None:
    """Область перед ИначеЕсли или Иначе, закрытая в теле ветки, начинается сразу после заголовка.
    Условия и операторы остаются на своих местах. Иные пересечения проверяет validate_directives."""
    for node in nodes(items):
        if not isinstance(node, If):
            continue
        bodies = [body for _, body, _, _ in node.branches]
        if node.else_body is not None:
            bodies.append(node.else_body)
        for left, right in pairwise(bodies):
            if not left or _pre_kind(left[-1]) != "region":
                continue
            depth = needed = 0
            for stmt in right:
                kind = _pre_kind(stmt)
                if kind == "region":
                    depth += 1
                elif kind == "endregion":
                    if depth:
                        depth -= 1
                    else:
                        needed += 1
            start = len(left)
            while needed and start and _pre_kind(left[start - 1]) == "region":
                start -= 1
                needed -= 1
            right[:0] = left[start:]
            del left[start:]


def _statement_blocks(items: list):
    """Границы, через которые 1C++ не переносит открытое #Если или #Область."""
    yield items
    for node in nodes(items):
        if isinstance(node, If):
            for _, body, _, _ in node.branches:
                yield body
            if node.else_body:
                yield node.else_body
        elif isinstance(node, (MethodDecl, ForEach, ForTo, While, Try)):
            yield node.body
            if isinstance(node, Try):
                yield node.handler


def normalized_directive(text: str) -> str:
    """Пустые скобки у директивы компиляции и именованный аргумент аннотации расширения."""
    if "(" not in text:
        return text
    name = directive_name(text)
    if name in COMPILE_DIRECTIVES:
        match = re.fullmatch(r"(&\w+)\s*\(\s*\)", _ANNOTATION_COMMENT.sub("", text))
        if match:
            return match[1]
    elif name in EXTENSION_ANNOTATIONS and (target := bsl_parser.extension_target(text)):
        return f'{text.partition("(")[0].rstrip()}("{target}")'
    return text


def validate_directives(module: Module) -> None:
    def error(text: str, line: int, message: str) -> BslError:
        col = module.lines[line - 1].find(text.partition("\n")[0]) + 1
        return BslError(message, line, col)

    branches = []
    for block in _statement_blocks(module.items):
        stack = []
        for node in block:
            if not isinstance(node, Pre):
                continue
            word = bsl_lexer.DIRECTIVE_WORD.match(node.text)[1]
            if word.lower() not in DIRECTIVES:
                raise error(node.text, node.line, f"Директива #{word} не поддерживается при переводе в 1C++")
            col = module.lines[node.line - 1].find(node.text) + 1
            try:
                kind = parse_bsl_directive(node.text, node.line, col, unknown_false=False).kind
            except CompileError as e:
                raise BslError(e.message, e.line, e.col) from None
            if block is module.items and (kind == "if" or kind in BRANCH_KINDS):
                branches.append(node.line)
            if kind in ("if", "region"):
                stack.append((kind, node, False))
                continue
            expected = "region" if kind == "endregion" else "if"
            if not stack or stack[-1][0] != expected:
                if kind in BRANCH_KINDS:
                    col = branch_word_col(node.text, col)
                raise BslError(f"Нет парной директивы для #{word} в этом блоке", node.line, col)
            _, opening, had_else = stack[-1]
            if kind in ("endif", "endregion"):
                stack.pop()
            elif had_else:
                raise BslError(f"#{word} после #Иначе", node.line, branch_word_col(node.text, col))
            elif kind == "else":
                stack[-1] = (expected, opening, True)
        if stack:
            _, opening, _ = stack[-1]
            raise error(opening.text, opening.line, "Директива не закрыта в этом блоке")
    for it in module.items:
        previous = None
        extension = False
        for text, line in getattr(it, "directives", ()):
            if isinstance(it, MethodDecl) and directive_name(text) in EXTENSION_ANNOTATIONS:
                target = bsl_parser.extension_target(text)
                if extension or not target:
                    raise error(text, line, "Ожидается одна аннотация расширения с именем метода")
                if it.is_func and (message := function_annotation_error(directive_name(text))):
                    raise error(text, line, message)
                extension = True
                i = bisect_right(branches, line)
                if i < len(branches) and branches[i] < it.line:
                    raise error(text, line, "Между аннотацией расширения и методом есть ветка #Если")
                continue
            text = normalized_directive(text)
            if text[1:].lower() not in COMPILE_DIRECTIVES:
                raise error(text, line, f"Аннотация {text} не поддерживается при переводе в 1C++")
            key = directive_key(text[1:])
            if isinstance(it, Var) and key not in VAR_DIRECTIVES:
                raise error(text, line, f"{text} у Перем: допустимы только &НаКлиенте и &НаСервере")
            if previous is not None and key != previous:
                raise error(text, line, "У объявления уже есть другая директива компиляции")
            previous = key
            i = bisect_right(branches, line)
            if i < len(branches) and branches[i] < it.line:
                raise error(text, line, f"Между {text} и объявлением есть ветка #Если. Директива может действовать лишь "
                            "в части видов компиляции. Разнесите объявления с их директивами по веткам")


def _separate_module(module: Module) -> Module:
    """У всех границ одного блока общий набор секций. Копируем только общие директивы,
    сохраняя пустые ветки, целые объявления и порядок операторов. Пары уже проверены."""
    items = module.items
    method_seen = False
    separate_vars = False
    for node in items:
        if isinstance(node, MethodDecl):
            method_seen = True
        elif method_seen and isinstance(node, Var):
            separate_vars = True
            break

    stack: list[set[int]] = [set()]
    sections: list[set[int]] = []
    # После первого прохода известны все секции родителя, в том числе идущие после пустого блока.
    parents: dict[int, set[int]] = {}
    last = 0
    split_at = None
    for node in items:
        if isinstance(node, Pre):
            kind = _pre_kind(node)
            if kind in ("if", "region"):
                group = set()
                parents[id(group)] = stack[-1]
                stack.append(group)
            sections.append(stack[-1])
            if kind in ("endif", "endregion"):
                group = stack.pop()
                if len(group) > 1:
                    split_at = split_at or node.line
                stack[-1].update(group)
            continue
        if isinstance(node, Var):
            section = 0 if separate_vars else 1
        else:
            section = 1 if isinstance(node, MethodDecl) else 2
        if section < last:
            split_at = split_at or node.line
        last = section
        stack[-1].add(section)
        sections.append({section})
    if split_at is None:
        return module

    parts = [[], [], []]
    cursor, previous = 0, None
    for node, targets in zip(items, sections, strict=True):
        # Пустую область оставляем один раз. Комментарии перед общей директивой тоже не удваиваем.
        if not targets:
            parent = parents[id(targets)]
            first = previous if previous in parent else min(parent, default=1)
            targets.add(first)
        # У общего закрытия комментарии остаются в секции последнего оператора.
        first = previous if previous in targets and _pre_kind(node) in ("endif", "endregion") else min(targets)
        start = _declaration_start(node)
        if start <= cursor and previous != first:
            raise BslError("При разделении секций нужны отдельные строки объявлений и операторов", start, 1)
        parts[first].extend(module.lines[cursor:node.end])
        for other in targets - {first}:
            parts[other].append(node.text.partition("//")[0].rstrip())
        cursor, previous = node.end, first
    lines = [*parts[0], *parts[1], *parts[2], *module.lines[cursor:]]
    result = _rewritten(module, lines, split_at)
    _normalize_regions(result.items)
    validate_directives(result)
    return result


def convert(text: str, taken=frozenset(), *, temporary_prefix: str = "") -> Result:
    """BSL -> 1C++. Параметры taken и temporary_prefix сохранены для совместимости."""
    if patch := bsl_lexer.extension_patch(text):
        line, col, name = patch
        raise BslError(f"{name} не поддерживается при переводе. Оставьте модуль в BSL и проверьте bslcheck", line, col)
    module = bsl_parser.parse(text, parser=partial(Parser, split_locals=True))
    module = _local_variants(_conditional_methods(module))
    _normalize_regions(module.items)
    validate_directives(module)
    module = _separate_module(module)
    printer = Printer(module, taken=frozenset(x.lower() for x in taken), temporary_prefix=temporary_prefix)
    try:
        code = printer.module()
    except RecursionError:
        raise too_deep(min(printer.last + 1, len(module.lines)), 1) from None
    return Result(code, printer.notes)
