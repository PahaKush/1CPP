# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Токены кода 1С (BSL) для bslcheck и разбора выгрузки (configuration): без разбора языка, с позициями и строками
препроцессора. Разбор BSL целиком — свой у frombsl."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from .lexer import normalize_source
from .preproc import BSL_WORD_BLANKS as WORD_BLANKS

METHOD_WORDS = {"процедура", "функция", "procedure", "function"}
ASYNC_WORDS = {"асинх", "async"}  # перед Процедура / Функция; в остальных местах — обычное имя
END_METHOD = {"конецпроцедуры", "конецфункции", "endprocedure", "endfunction"}

_BLANK_NAMES = {"\xa0": "неразрывный пробел", "\v": "вертикальная табуляция", "\f": "перевод страницы"}
_BLANKS = " \t" + WORD_BLANKS
LINE_BLANKS = _BLANKS + "\r"
DIRECTIVE_WORD = re.compile(rf"#[{_BLANKS}]*(\w*)")
WORD = re.compile(r"[^\W\d]\w*")
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]*)?")  # 1000. — тоже число, цифры только ASCII
DATE = re.compile(r"'[^'\n]*'?")
TOKEN_RE = re.compile(rf"""
    (?P<ws>[{LINE_BLANKS}\n]+)
  | (?P<comment>//[^\n]*)
  | (?P<date>{DATE.pattern})
  | (?P<directive>&{WORD.pattern})
  | (?P<number>{NUMBER.pattern})
  | (?P<ident>{WORD.pattern})
  | (?P<op><=|>=|<>|[-+*/%=<>()\[\].,;?:])
  | (?P<other>.)
""", re.X | re.S)

_LABEL = re.compile(r"~\w*")


def word_blank_error(text: str, end: int) -> str | None:
    """Сразу после слова или числа 1С считает специальный пробел частью токена."""
    if end < len(text) and text[end] in WORD_BLANKS:
        name = _BLANK_NAMES.get(text[end], "пробельный символ")
        return f"{name} (U+{ord(text[end]):04X}) сразу после слова или числа. Нужен обычный пробел"
    return None


def closed_date(literal: str) -> bool:
    return len(literal) > 1 and literal.endswith("'")


def scan_label(text: str, pos: int) -> tuple[int, bool]:
    """Метка BSL целиком, включая тильду. Допустимы ~, ~2А и ~Если, цифры только ASCII."""
    end = _LABEL.match(text, pos).end()
    valid = all(c.isalpha() or c in "_0123456789" for c in text[pos + 1:end])
    return end, valid and (end == len(text) or text[end] not in WORD_BLANKS)


_STRING_CONTENT = re.compile(r'(?:[^"\n]+|"")*')
_INDENT = re.compile(f"[{LINE_BLANKS}]*")
EXTENSION_MARKS = frozenset({"удаление", "delete", "конецудаления", "enddelete",
                             "вставка", "insert", "конецвставки", "endinsert"})
_EXT_MARK = re.compile(rf"#[{_BLANKS}]*(" + "|".join(sorted(EXTENSION_MARKS)) + r")\b", re.I)
_PATCH_LINE = re.compile(f"^[{LINE_BLANKS}]*(" + _EXT_MARK.pattern + ")", re.I | re.M)
_CONTROL = re.compile(r"&(?:ИзменениеИКонтроль|ChangeAndValidate)\b", re.I)


def extension_patch(text: str) -> tuple[int, int, str] | None:
    """Первая правка. Метки действуют даже внутри многострочного литерала, аннотации только в коде."""
    text = normalize_source(text)
    mark = _PATCH_LINE.search(text)
    stop = mark.start() if mark else len(text)
    if _CONTROL.search(text, 0, stop):
        for t in tokenize_normalized(text[:stop])[0]:
            if t.kind == "directive" and _CONTROL.match(t.text):
                return t.line, t.col, t.text.partition("(")[0].strip()
    if mark:
        return text.count("\n", 0, stop) + 1, mark.start(1) - stop + 1, mark[1]
    return None


@dataclass(slots=True)
class StringScan:
    end: int
    closed: bool
    value: str = ""
    comments: int = 0
    marked: bool = False
    error: tuple[int, str] | None = None
    continuations: tuple[tuple[int, int], ...] = ()


def scan_string(text: str, pos: int, *, decode: bool = False) -> StringScan:
    """Литерал в тексте с нормализованными переносами. Для B009 сохраняет границу восстановления,
    а для перевода также собирает значение и первое нарушение в метках расширения."""
    i, n = pos + 1, len(text)
    parts: list[str] = []
    continuations = []
    line = 0
    comments = deleting = 0
    marked = False
    error = None
    while True:
        end = _STRING_CONTENT.match(text, i).end()
        if decode:
            parts.append(text[i:end].replace('""', '"'))
        if end == n:
            break
        if text[end] == '"':
            return StringScan(end + 1, True, "".join(parts), comments, marked, error, tuple(continuations))

        # Между живыми строками с «|» допустимы пустые строки, комментарии и метки расширения.
        # Удалённое тело пропускается целыми строками. При сбое конец токена остаётся на последней живой строке.
        i = _INDENT.match(text, end + 1).end()
        while i < n:
            mark = _EXT_MARK.match(text, i)
            if mark:
                marked = True
                if mark[1].lower() in ("удаление", "delete"):
                    if deleting and error is None:
                        error = i, "Ожидается оператор препроцессора КонецУдаления (EndDelete)"
                    deleting += 1
                elif mark[1].lower() in ("конецудаления", "enddelete"):
                    if not deleting and error is None:
                        error = i, "Пропущен оператор препроцессора Удаление (Delete)"
                    deleting = max(0, deleting - 1)
            elif not deleting:
                if text[i] == "|":
                    break
                if text.startswith("//", i):
                    comments += 1
                elif text[i] != "\n":
                    return StringScan(end, False, error=error or (i, "В многострочной строке ожидается | в начале строки"))
            newline = text.find("\n", i)
            i = n if newline < 0 else _INDENT.match(text, newline + 1).end()
        if i == n:
            break
        if decode:
            parts.append("\n")
            line += text.count("\n", end, i)
            continuations.append((line, i - text.rfind("\n", end, i) + 1))
        i += 1
    return StringScan(end, False, error=error or (pos, "Незакрытая строка"))


def annotation_span(text: str, end: int) -> tuple[int, int | None]:
    """Между именем аннотации и скобкой допустим отступ."""
    start = _INDENT.match(text, end).end()
    if text.startswith("(", start):
        return annotation_end(text, start)
    # Даже без скобок оставляем ошибочный символ в токене для разбора проекций.
    if end < len(text) and text[end] in WORD_BLANKS:
        end += 1
    return end, None


def annotation_blank_error(text: str) -> str | None:
    return word_blank_error(text, WORD.match(text, 1).end())


_ANNOTATION_LINE = re.compile(
    rf"""[)",\n='0-9+-]|//|{WORD.pattern}(?=[{LINE_BLANKS}]*(?:=|//|\n|,|\)))"""
)


def annotation_end(text: str, start: int) -> tuple[int, int | None]:
    """Аргументы аннотации с открывающей скобки, включая переносы и комментарии.

    Возвращает конец токена и позицию незакрытой скобки или кавычки при ошибке.
    Внутри строки скобки и // входят в текст, удвоенная кавычка строку не закрывает.
    """
    i, depth = start + 1, 1
    while i < len(text):
        if text.startswith("//", i):
            newline = text.find("\n", i)
            if newline < 0:
                return i, start
            i = newline
        if text[i] == "\n":
            # Не поглощаем следующее объявление при пропущенной закрывающей скобке.
            following = _INDENT.match(text, i + 1).end()
            if not _ANNOTATION_LINE.match(text, following):
                return i, start
            i = following
            continue
        if text[i] == '"':
            string = scan_string(text, i)
            if not string.closed:
                return string.end, i
            i = string.end
            continue
        if text[i] == "'":
            # Скобки, кавычки и // внутри литерала даты не меняют границ аннотации.
            literal = DATE.match(text, i)
            end = literal.end()
            if not closed_date(literal.group()):
                return end, i
            i = end
            continue
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if not depth:
                return i + 1, None
        i += 1
    return i, start


class Tok:
    __slots__ = ("kind", "text", "low", "line", "col", "closed")

    def __init__(self, kind, text, line, col, *, closed=True):
        self.kind, self.text, self.low, self.line, self.col = kind, text, text.lower(), line, col
        self.closed = closed


def unclosed_annotation(t: Tok) -> tuple[str, int, int]:
    """Незакрытая кавычка или скобка в многострочной аннотации и её координаты."""
    _, at = annotation_end(t.text, t.text.index("("))
    offset = t.text.count("\n", 0, at)
    col = at - t.text.rfind("\n", 0, at) if offset else t.col + at
    return t.text[at], t.line + offset, col


def number_touches_name(t: Tok, following: Tok | None) -> bool:
    return (t.kind == "number" and following is not None and following.kind == "ident"
            and t.line == following.line and t.col + len(t.text) == following.col)


def tokenize(text: str, *, comments: list | None = None) -> tuple[list[Tok], list[tuple[int, str, int, int]]]:
    """Токены кода и строки препроцессора: (индекс токена, перед которым строка стоит, текст, строка, колонка)."""
    return tokenize_normalized(normalize_source(text), comments=comments)


def tokenize_normalized(text: str, *, comments: list | None = None) -> tuple[list[Tok], list[tuple[int, str, int, int]]]:
    """Позиции токенов, комментариев и директив в тексте после normalize_source."""
    toks: list[Tok] = []
    pre: list[tuple[int, str, int, int]] = []
    line_starts = [0] + [m.end() for m in re.finditer(r"\n", text)]
    pos, n = 0, len(text)
    while pos < n:
        if text[pos] == "#" and text[text.rfind("\n", 0, pos) + 1:pos].strip(LINE_BLANKS) == "":
            end = text.find("\n", pos)
            end = n if end < 0 else end
            li = bisect.bisect_right(line_starts, pos) - 1
            pre.append((len(toks), text[pos:end], li + 1, pos - line_starts[li] + 1))
            pos = end
            continue
        if text[pos] == '"':
            string = scan_string(text, pos)
            li = bisect.bisect_right(line_starts, pos) - 1
            toks.append(Tok("string", text[pos:string.end], li + 1, pos - line_starts[li] + 1, closed=string.closed))
            pos = string.end
            continue
        if text[pos] == "~":
            end, valid = scan_label(text, pos)
            li = bisect.bisect_right(line_starts, pos) - 1
            toks.append(Tok("label", text[pos:end], li + 1, pos - line_starts[li] + 1, closed=valid))
            pos = end
            continue
        m = TOKEN_RE.match(text, pos)
        kind = m.lastgroup
        end = m.end()
        if kind == "comment" and comments is not None:
            li = bisect.bisect_right(line_starts, pos) - 1
            comments.append((li + 1, pos - line_starts[li] + 1, text[pos:end]))
        if kind not in ("ws", "comment"):
            li = bisect.bisect_right(line_starts, pos) - 1
            error = None
            if kind == "directive":
                end, error = annotation_span(text, end)
            toks.append(Tok(kind, text[pos:end], li + 1, pos - line_starts[li] + 1, closed=error is None))
        pos = end
    return toks, pre
