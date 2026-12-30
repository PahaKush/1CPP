# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Директивы препроцессора 1С: #Если … Тогда / #ИначеЕсли … Тогда / #Иначе / #КонецЕсли."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .errors import CompileError
from .runtime_base import WHITESPACE_1C

_SYMBOLS = [
    ("Клиент", "Client"), ("НаКлиенте", "AtClient"), ("Сервер", "Server"), ("НаСервере", "AtServer"),
    ("ТонкийКлиент", "ThinClient"), ("ВебКлиент", "WebClient"), ("МобильныйКлиент", "MobileClient"),
    ("ТолстыйКлиентОбычноеПриложение", "ThickClientOrdinaryApplication"),
    ("ТолстыйКлиентУправляемоеПриложение", "ThickClientManagedApplication"),
    ("ВнешнееСоединение", "ExternalConnection"), ("МобильноеПриложениеКлиент", "MobileAppClient"),
    ("МобильноеПриложениеСервер", "MobileAppServer"), ("МобильныйАвтономныйСервер", "MobileStandaloneServer"),
]
# Символ условия (нижний регистр, русский или английский) -> как его пишет транслятор
SYMBOLS = {name.lower(): ru for ru, en in _SYMBOLS for name in (ru, en)}
VM_SYMBOLS = frozenset({"Сервер", "НаСервере", "ВнешнееСоединение"})
# OneScript (1.9 и 2.2): ложны все символы — компилируются ветки #Иначе
OSCRIPT_SYMBOLS: frozenset[str] = frozenset()
_CLIENT, _SERVER = {"Клиент", "НаКлиенте"}, {"Сервер", "НаСервере"}
CONTEXTS = {
    "ТонкийКлиент": frozenset(_CLIENT | {"ТонкийКлиент"}),
    "ВебКлиент": frozenset(_CLIENT | {"ВебКлиент"}),
    "МобильныйКлиент": frozenset(_CLIENT | {"МобильныйКлиент"}),
    "ТолстыйКлиентУправляемоеПриложение": frozenset(_CLIENT | _SERVER | {"ТолстыйКлиентУправляемоеПриложение"}),
    "ТолстыйКлиентОбычноеПриложение": frozenset(_CLIENT | _SERVER | {"ТолстыйКлиентОбычноеПриложение"}),
    "Сервер": frozenset(_SERVER),
    "ВнешнееСоединение": VM_SYMBOLS,
    "МобильноеПриложениеКлиент": frozenset(_CLIENT | {"МобильноеПриложениеКлиент"}),
    "МобильноеПриложениеСервер": frozenset(_SERVER | {"МобильноеПриложениеСервер"}),
    "МобильныйАвтономныйСервер": frozenset(_SERVER | {"МобильныйАвтономныйСервер"}),
}

# Виды компиляции для --context без выгрузки и для нового модуля с --config.
CONTEXT_MODES = {"server": "S", "client": "TW", "extconn": "X", "form": "TWKS", "object": "SXK", "command": "TWKS"}

DIRECTIVES = {
    "если": "if", "if": "if",
    "иначеесли": "elif", "elsif": "elif", "elseif": "elif", "elif": "elif",
    "иначе": "else", "else": "else",
    "конецесли": "endif", "endif": "endif",
    # Области допустимы и внутри методов. Границы переносим в BSL без изменения.
    "область": "region", "region": "region",
    "конецобласти": "endregion", "endregion": "endregion",
}
BSL_DIRECTIVES = {word: kind for word, kind in DIRECTIVES.items() if word not in ("elseif", "elif")}
BRANCH_KINDS = frozenset({"elif", "else", "endif"})  # продолжение и конец #Если
_AND, _OR, _NOT = {"и", "and", "&&"}, {"или", "or", "||"}, {"не", "not", "!"}
_THEN = {"тогда", "then"}
_TOKEN = re.compile(r"[ \t]*(?:([^\W\d]\w*)|(&&|\|\||!|\(|\)))")
_BSL_TOKEN = re.compile(r"[ \t]*(?:([^\W\d]\w*)|([()]))")
# Внутри строки BSL эти разделители допустимы только отдельно от предыдущего слова.
BSL_WORD_BLANKS = "".join(c for c in WHITESPACE_1C if c not in " \t\r\n")
_INVALID_BLANK = re.compile(rf"[{BSL_WORD_BLANKS}\r\n]")
_AFTER_WORD = re.compile(rf"(?<=\w)[{BSL_WORD_BLANKS}]")
BSL_DIRECTIVE_SPACES = str.maketrans(dict.fromkeys(BSL_WORD_BLANKS, " "))
_DIRECTIVE_NAME = re.compile(r"[ \t]*([^\W\d]\w*)")
_MAX_CONDITION_DEPTH = 128


class ConditionDepthError(CompileError):
    """Условие больше допустимой глубины разбора или обхода."""

    def __init__(self, line: int, col: int):
        super().__init__("слишком глубокая вложенность условия препроцессора — разбейте его на части", line, col)


@dataclass(frozen=True)
class Sym:
    name: str  # как в BSL: ТонкийКлиент


@dataclass(frozen=True)
class Not:
    operand: object


@dataclass(frozen=True)
class BoolOp:
    op: str  # «И» или «Или»
    left: object
    right: object


@dataclass(frozen=True)
class Directive:
    """Разобранная строка директивы — значение токена PREPROC."""

    kind: str  # if, elif, else, endif, region, endregion
    cond: object | None
    word: str  # как написано: «#Иначе», «#EndIf» — для сообщений
    name: str = ""  # имя области у #Область


@dataclass(eq=False)
class Block:
    """Один #Если … #КонецЕсли вокруг методов модуля: условия #Если и каждого #ИначеЕсли, есть ли #Иначе.
    Сравнивается и копируется по тождеству: два одинаковых по тексту блока — разные блоки, а копия метода
    (компоновщик) остаётся в своём блоке — иначе пара методов из веток #Если/#Иначе стала бы повтором."""

    conds: list = field(default_factory=list)
    has_else: bool = False
    line: int = 0
    branch_lines: list[int] = field(default_factory=list)  # #ИначеЕсли и #Иначе
    end_line: int = 0

    def __copy__(self) -> Block:
        return self

    def __deepcopy__(self, memo) -> Block:
        return self


@dataclass(eq=False)
class Region:
    """#Область Имя … #КонецОбласти вокруг методов модуля. Стоит в FuncDecl.nest рядом с ветками #Если — (Region, 0),
    чтобы транслятор восстановил вложенность (#Область внутри #Если или #Если внутри #Область); в FuncDecl.preproc
    её нет: ветку она не выбирает. Сравнивается и копируется по тождеству, как Block."""

    name: str
    line: int = 0
    end_line: int = 0

    def __copy__(self) -> Region:
        return self

    def __deepcopy__(self, memo) -> Region:
        return self


def branches_only(nest: tuple) -> tuple:
    """Ветки #Если из цепочки вложенности (без областей) — FuncDecl.preproc."""
    return tuple(e for e in nest if isinstance(e[0], Block))


def symbols_hint() -> str:
    return ", ".join(ru for ru, _ in _SYMBOLS)


def parse_directive(text: str, line: int, col: int, unknown_false: bool = False) -> Directive:
    """Директива 1C++ с необязательным Тогда и операторами &&/||/!."""
    return _parse_directive(text, line, col, unknown_false, bsl=False)


def parse_bsl_directive(text: str, line: int, col: int, *, unknown_false: bool = True) -> Directive:
    return _parse_directive(text, line, col, unknown_false, bsl=True)


def _parse_directive(text: str, line: int, col: int, unknown_false: bool, *, bsl: bool) -> Directive:
    body = text[1:]
    cut = body.find("//")
    if cut >= 0:
        body = body[:cut]
    if bsl:
        # 1С принимает эти разделители в отступе и после скобок, но не вплотную к слову.
        if bad := _AFTER_WORD.search(body):
            label = "Неразрывный пробел" if bad[0] == "\xa0" else f"Символ U+{ord(bad[0]):04X}"
            raise CompileError(f"{label} сразу после слова в директиве", line, col + 1 + bad.start())
        body = body.translate(BSL_DIRECTIVE_SPACES)
    elif bad := _INVALID_BLANK.search(body):
        raise CompileError(f"Недопустимый пробельный символ U+{ord(bad[0]):04X} в директиве 1C++",
                           line, col + 1 + bad.start())
    m = _DIRECTIVE_NAME.match(body)
    if not m:
        raise CompileError("После # ожидается директива: #Если, #ИначеЕсли, #Иначе или #КонецЕсли",
                           line, col + int(bsl))
    word = m.group(1)
    kind = (BSL_DIRECTIVES if bsl else DIRECTIVES).get(word.lower())
    if bsl and kind is None:
        raise CompileError(f"Неизвестная директива BSL #{word}", line, col + 1 + m.start(1))
    if kind is None:
        raise CompileError(
            f"Директиву #{word} 1C++ не знает: есть только #Если, #ИначеЕсли, #Иначе, #КонецЕсли, #Область и "
            f"#КонецОбласти", line, col
        )
    rest_col = col + 1 + m.end()
    rest = body[m.end():]
    blanks = " \t"
    if kind == "region":
        name = re.fullmatch(r"[ \t]+([^\W\d]\w*)[ \t]*", rest)
        if not name:
            raise CompileError(f"После #{word} нужно имя области — одно слово: #{word} ПрограммныйИнтерфейс",
                               line, rest_col)
        return Directive(kind, None, f"#{word}", name.group(1))
    if kind in ("else", "endif", "endregion"):
        if tail := rest.lstrip(blanks):
            raise CompileError(f"После #{word} ничего не пишут, кроме комментария",
                               line, rest_col + len(rest) - len(tail))
        return Directive(kind, None, f"#{word}")
    toks: list[tuple[str, int]] = []
    pos = 0
    token = _BSL_TOKEN if bsl else _TOKEN
    end = len(rest.rstrip(blanks))
    while pos < end:
        t = token.match(rest, pos)
        if not t or t.end() == pos:
            bad = pos + len(rest[pos:]) - len(rest[pos:].lstrip(blanks))
            raise CompileError(f"Недопустимый символ '{rest[bad]}' в условии #{word}", line, rest_col + bad)
        value = t.group(1) or t.group(2)
        toks.append((value, rest_col + t.start(1 if t.group(1) else 2)))
        pos = t.end()
    if toks and toks[-1][0].lower() in _THEN:
        toks.pop()
    elif bsl:
        raise CompileError(f"В конце условия #{word} ожидается Тогда (Then)", line, rest_col + end)
    if not toks:
        raise CompileError(f"В #{word} нужно условие: символ вида клиента или сервера — {symbols_hint()}", line, rest_col)
    try:
        cond = _CondParser(toks, line, word, unknown_false).parse()
    except RecursionError:
        raise ConditionDepthError(line, toks[0][1]) from None
    return Directive(kind, cond, f"#{word}")


class _CondParser:
    """или := и (Или и)*;  и := не (И не)*;  не := Не не | ( или ) | символ — Не связывает сильнее И, И — сильнее Или."""

    def __init__(self, toks: list[tuple[str, int]], line: int, word: str, unknown_false: bool = False):
        self.toks, self.pos, self.line, self.word = toks, 0, line, word
        self.unknown_false = unknown_false

    def error(self, message: str) -> CompileError:
        col = self.toks[min(self.pos, len(self.toks) - 1)][1]
        return CompileError(message, self.line, col)

    def peek(self) -> str | None:
        return self.toks[self.pos][0].lower() if self.pos < len(self.toks) else None

    def parse(self):
        cond, _ = self.parse_or(0)
        if self.pos < len(self.toks):
            raise self.error(f"Лишнее в условии #{self.word}: «{self.toks[self.pos][0]}»")
        return cond

    def depth_error(self):
        return ConditionDepthError(self.line, self.toks[0][1])

    def parent_height(self, height: int) -> int:
        # Глубина скобок ограничивает рекурсию, высота дерева — ещё и плоские цепочки И/Или.
        if height >= _MAX_CONDITION_DEPTH:
            raise self.depth_error()
        return height + 1

    def parse_or(self, depth: int):
        left, height = self.parse_and(depth)
        while self.peek() in _OR:
            self.pos += 1
            right, other = self.parse_and(depth)
            height = self.parent_height(max(height, other))
            left = BoolOp("Или", left, right)
        return left, height

    def parse_and(self, depth: int):
        left, height = self.parse_not(depth)
        while self.peek() in _AND:
            self.pos += 1
            right, other = self.parse_not(depth)
            height = self.parent_height(max(height, other))
            left = BoolOp("И", left, right)
        return left, height

    def parse_not(self, depth: int):
        if depth > _MAX_CONDITION_DEPTH:
            raise self.depth_error()
        t = self.peek()
        if t is None:
            raise self.error(f"Условие #{self.word} оборвано: ожидался символ")
        if t in _NOT:
            self.pos += 1
            operand, height = self.parse_not(depth + 1)
            return Not(operand), self.parent_height(height)
        if t == "(":
            self.pos += 1
            inner = self.parse_or(depth + 1)
            if self.peek() != ")":
                raise self.error(f"В условии #{self.word} не закрыта скобка")
            self.pos += 1
            return inner
        name = self.toks[self.pos][0]
        if t in _THEN:
            raise self.error(f"{name} — только в конце условия #{self.word}")
        if t in _AND | _OR or t == ")":
            raise self.error(f"В условии #{self.word} ожидался символ или «(», а не «{name}»")
        if t not in SYMBOLS and self.unknown_false:
            self.pos += 1
            return Sym(name), 0  # как написано: такого символа нет ни в одном виде (CONTEXTS) — ложен везде
        if t not in SYMBOLS:
            raise self.error(
                f"Неизвестный символ препроцессора {name}: в 1С такое условие молча ложно, и ветка выпадет при любом "
                f"клиенте; символы — {symbols_hint()}"
            )
        self.pos += 1
        return Sym(SYMBOLS[t]), 0


def evaluate(cond, symbols) -> bool:
    if isinstance(cond, Sym):
        return cond.name in symbols
    if isinstance(cond, Not):
        return not evaluate(cond.operand, symbols)
    if cond.op == "И":
        return evaluate(cond.left, symbols) and evaluate(cond.right, symbols)
    return evaluate(cond.left, symbols) or evaluate(cond.right, symbols)


def exhaustive(conds) -> bool:
    """Условия веток #Если без #Иначе покрывают каждый вид компиляции (CONTEXTS): #Если Клиент … #ИначеЕсли Сервер —
    пустой ветки нет ни в одном, и имя, присвоенное во всех ветках, после #КонецЕсли объявлено."""
    return all(any(evaluate(c, symbols) for c in conds) for symbols in CONTEXTS.values())


def render(cond, parent: int = 0) -> str:
    """Условие -> текст BSL: русские слова, скобки только где нужны."""
    if isinstance(cond, Sym):
        return cond.name
    if isinstance(cond, Not):
        text, prec = "Не " + render(cond.operand, 3), 3
    else:
        prec = 1 if cond.op == "Или" else 2
        text = f"{render(cond.left, prec)} {cond.op} {render(cond.right, prec + 1)}"
    return f"({text})" if prec < parent else text


def active_body(branches, else_body, symbols) -> list:
    """Операторы ветки, которую 1С оставит при этих символах ([] — ни одной)."""
    for cond, body in branches:
        if evaluate(cond, symbols):
            return body
    return else_body or []


def branch_active(block: Block, index: int, symbols) -> bool:
    if any(evaluate(c, symbols) for c in block.conds[:index]):
        return False
    return index == len(block.conds) or evaluate(block.conds[index], symbols)


def guard_active(guard, symbols) -> bool:
    """Попадёт ли метод с такими ветками #Если в модуль при этих символах."""
    return all(branch_active(b, i, symbols) for b, i in guard)


def stmt_branch_active(branches, index: int, symbols) -> bool:
    """Ветка index оператора PreprocIf (index = len(branches) — #Иначе) при этих символах."""
    if any(evaluate(c, symbols) for c, _ in branches[:index]):
        return False
    return index == len(branches) or evaluate(branches[index][0], symbols)


def exclusive(a, b, views=None) -> bool:
    """Два объявления не встречаются в одном виде, в том числе в раздельных #Если."""
    if views is None:
        views = CONTEXTS.values()
    return not any(guard_active(a, symbols) and guard_active(b, symbols) for symbols in views)


def guard_text(guard) -> str:
    """«#Если ВебКлиент» / «#Иначе (к #Если Клиент)» — где метод, для сообщений."""
    parts = []
    for block, i in guard:
        if i < len(block.conds):
            parts.append(("#Если " if i == 0 else "#ИначеЕсли ") + render(block.conds[i]))
        else:
            parts.append(f"#Иначе (к #Если {render(block.conds[0])})")
    return ", ".join(parts)


def _switch(block: Block, frm: int, to: int) -> list[tuple[str, int]]:
    return [(f"#ИначеЕсли {render(block.conds[k])} Тогда" if k < len(block.conds) else "#Иначе",
             block.branch_lines[k - 1] if k <= len(block.branch_lines) else 0)
            for k in range(frm + 1, to + 1)]


def transitions(cur, target) -> list[str]:
    """Строки директив между методами без позиций в исходнике."""
    return [text for text, _ in transition_lines(cur, target)]


def transition_lines(cur, target) -> list[tuple[str, int]]:
    """Директивы и строки исходника при переходе между цепочками ветвей и областей."""
    k = 0
    while k < len(cur) and k < len(target) and cur[k][0] is target[k][0] and cur[k][1] == target[k][1]:
        k += 1
    same_block = k < len(cur) and k < len(target) and cur[k][0] is target[k][0] and cur[k][1] < target[k][1]
    out = []
    for block, branch in reversed(cur[k + (1 if same_block else 0):]):
        if isinstance(block, Region):
            out.append(("#КонецОбласти", block.end_line))
        else:
            out += _switch(block, branch, len(block.conds) - 1 + block.has_else)
            out.append(("#КонецЕсли", block.end_line))
    start = k
    if same_block:
        out += _switch(cur[k][0], cur[k][1], target[k][1])
        start = k + 1
    for block, j in target[start:]:
        if isinstance(block, Region):
            out.append((f"#Область {block.name}", block.line))
            continue
        out.append((f"#Если {render(block.conds[0])} Тогда", block.line))
        out += _switch(block, 0, j)
    return out
