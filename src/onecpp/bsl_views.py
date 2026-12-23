# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Проекция токенов BSL по видам компиляции и меткам расширения."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from .bsl_lexer import ASYNC_WORDS, END_METHOD, EXTENSION_MARKS, METHOD_WORDS, Tok
from .context import ALL_VIEWS, BSL_CONTEXTS, VIEW_SYMBOLS, ModuleKind
from .errors import CompileError
from .preproc import BSL_DIRECTIVES, evaluate, parse_bsl_directive

PreprocLine = tuple[int, str, int, int]  # индекс следующего токена, текст, строка и колонка
_WORD = re.compile(r"#\s*([^\W\d]\w*)")


def _directive_word(text: str) -> str:
    match = _WORD.match(text)
    return match.group(1).lower() if match else ""


def condition_views(text: str) -> str | None:
    """Маска всех видов для строки #Если или #ИначеЕсли. None сохраняет текст при сверке неизвестных условий."""
    return _condition_views(text, VIEW_SYMBOLS)


def _condition_views(text: str, views: dict[str, frozenset[str]]) -> str | None:
    try:
        directive = parse_bsl_directive(text, 1, 1, unknown_false=False)
    except CompileError:
        return None
    if directive.kind not in ("if", "elif"):
        return None
    return "".join(mode for mode, symbols in views.items() if evaluate(directive.cond, symbols))


def preproc_condition(text: str) -> str | None:
    """Совместимость с API bslcheck: четыре старых вида, включая общий K для обоих толстых клиентов."""
    text = text.lstrip(" \t")
    if not text.startswith("#"):
        with_hash = "#" + text
        text = with_hash if BSL_DIRECTIVES.get(_directive_word(with_hash)) in ("if", "elif") else "#Если " + text
    return _condition_views(text, _LEGACY_SYMBOLS)


_LEGACY_SYMBOLS = {mode: VIEW_SYMBOLS[mode] for mode in BSL_CONTEXTS}
_LEGACY_SYMBOLS["K"] |= VIEW_SYMBOLS["U"]


@dataclass(slots=True)
class TokenViews:
    dead: list[bool]
    possible: list[str]
    certain: list[str]
    branches: dict[int, list[str]]
    conditions: list[PreprocLine]
    condition_errors: list[CompileError]
    branch_lines: list[PreprocLine]


@dataclass(slots=True)
class TokenSlice:
    modes: str
    toks: list[Tok]
    orig_indices: Sequence[int]


@dataclass(slots=True)
class _Interval:
    start: int
    end: int
    deleted: bool
    possible: str
    certain: str


@dataclass(slots=True)
class _Branch:
    outer_possible: str
    outer_certain: str
    remaining_possible: str
    remaining_certain: str
    line: int
    col: int
    had_else: bool = False


def mark_tokens(n: int, pre: list[PreprocLine], modes: str = ALL_VIEWS, *, symbols=VIEW_SYMBOLS) -> TokenViews:
    """Метки удаления и виды, возможные и достоверно активные на каждом токене.

    Неизвестный символ ложен по правилам 1С. Если само условие не разобрано, обе ветки возможны только там,
    где могла компилироваться внешняя ветка. Строки внутри удаления не участвуют в выборе веток.
    """
    dead, possible, certain = [False] * n, [modes] * n, [modes] * n
    if not pre:
        return TokenViews(dead, possible, certain, {}, [], [], [])
    intervals, branch_lines, conditions, errors = _token_intervals(n, pre, modes, symbols)
    branches: dict[int, list[str]] = {}
    for i, body, _, _ in branch_lines:
        branches.setdefault(i, []).append(BSL_DIRECTIVES[_directive_word(body)])
    for interval in intervals:
        length = interval.end - interval.start
        span = slice(interval.start, interval.end)
        dead[span] = [interval.deleted] * length
        possible[span] = [interval.possible] * length
        certain[span] = [interval.certain] * length
    return TokenViews(dead, possible, certain, branches, conditions, errors, branch_lines)


def mark_module(toks: list[Tok], pre: list[PreprocLine], modes: str, kind: ModuleKind) -> TokenViews:
    """У формы условия вокруг и внутри бесконтекстного метода проверяются с его символами."""
    default = kind.view_symbols()
    marks = mark_tokens(len(toks), pre, modes, symbols=default)
    if not pre or not kind.directives or kind.command:
        return marks

    shared = None
    start = body_symbols = None
    annotations = []
    previous = None
    for i, t in enumerate(toks):
        if marks.dead[i]:
            continue
        # Директива, выбранная отдельной веткой перед общим заголовком, неоднозначна.
        if start is not None and body_symbols is None and i in marks.branches:
            start = None
            annotations.clear()
        if body_symbols is not None:
            if t.low in END_METHOD and previous != ".":
                if shared is None:
                    shared = mark_tokens(len(toks), pre, modes, symbols=body_symbols)
                span = slice(start, i + 1)
                marks.possible[span] = shared.possible[span]
                marks.certain[span] = shared.certain[span]
                start = body_symbols = None
        elif t.kind == "directive":
            if start is None:
                start = i
            annotations.append((t.text, t.line))
        elif start is not None and t.low not in ASYNC_WORDS:
            symbols = kind.view_symbols(annotations)
            if t.low in METHOD_WORDS and symbols != default:
                body_symbols = symbols
            else:
                start = None
            annotations.clear()
        previous = t.text
    return marks


def module_projections(toks: list[Tok], pre: list[PreprocLine], modes: str, kind: ModuleKind):
    """Те же виды для основы и для расширения. Неизвестные условия не дают надёжной сигнатуры."""
    modes = kind.projection_modes(modes)
    if not kind.directives or not pre:
        return project_views(toks, pre, modes)
    marks = mark_module(toks, pre, modes, kind)
    return list(possible_views(toks, marks, modes)) if marks.possible == marks.certain else None


def project_views(toks: list[Tok], pre: list[PreprocLine], modes: str = ALL_VIEWS, *,
                  symbols=VIEW_SYMBOLS) -> list[TokenSlice] | None:
    """Группирует виды с одинаковыми живыми токенами. None — возможны разные потоки в одном виде."""
    if not modes:
        return []
    if not pre:
        return [TokenSlice(modes, toks, range(len(toks)))]

    intervals, _, _, _ = _token_intervals(len(toks), pre, modes, symbols)
    live = [interval for interval in intervals if not interval.deleted]
    if any(interval.possible != interval.certain for interval in live):
        return None

    groups: dict[tuple[int, ...], str] = {}
    for mode in modes:
        key = tuple(i for i, interval in enumerate(live) if mode in interval.certain)
        groups[key] = groups.get(key, "") + mode

    out = []
    for key, group in groups.items():
        indices = [i for k in key for i in range(live[k].start, live[k].end)]
        out.append(TokenSlice(group, [toks[i] for i in indices], indices))
    return out


def _token_intervals(n: int, pre: list[PreprocLine], modes: str, symbols=VIEW_SYMBOLS
                     ) -> tuple[list[_Interval], list[PreprocLine], list[PreprocLine], list[CompileError]]:
    intervals: list[_Interval] = []
    branch_lines: list[PreprocLine] = []
    conditions: list[PreprocLine] = []
    errors: list[CompileError] = []

    stack: list[_Branch] = []
    start = deleting = 0
    unknown_opening = False
    may = must = modes
    for entry in pre:
        i, text, line, col = entry
        if i > start:
            intervals.append(_Interval(start, i, deleting > 0, may, must))
            start = i

        word = _directive_word(text)
        if word in ("удаление", "delete"):
            deleting += 1
            continue
        elif word in ("конецудаления", "enddelete"):
            deleting = max(0, deleting - 1)
            continue
        elif deleting:
            continue

        kind = BSL_DIRECTIVES.get(word)
        if word in EXTENSION_MARKS:
            continue
        try:
            directive = parse_bsl_directive(text, line, col)
        except CompileError as e:
            errors.append(e)
            directive = None
        if kind is None:
            # Не дублируем ошибку неизвестного открывающего слова на ближайшем #КонецЕсли.
            if not stack and re.search(r"\b(?:тогда|then)\s*$", text.partition("//")[0], re.I):
                unknown_opening = True
            continue
        if kind in ("region", "endregion"):
            continue
        if kind == "if":
            stack.append(_Branch(may, must, may, must, line, col))
        elif not stack or kind != "endif" and stack[-1].had_else:
            if not stack and kind == "endif" and unknown_opening:
                unknown_opening = False
            elif directive is not None:
                message = f"{directive.word} после #Иначе" if stack else f"{directive.word} без #Если"
                errors.append(CompileError(message, line, col + _WORD.match(text).start(1)))
            # Ошибочная развилка не меняет видимость последующего кода.
            continue
        branch_lines.append(entry)
        if directive is not None and kind in ("if", "elif"):
            conditions.append(entry)
        if kind == "else":
            stack[-1].had_else = True
        elif kind == "endif":
            branch = stack.pop()
            may, must = branch.outer_possible, branch.outer_certain
            continue

        branch = stack[-1]
        if directive is None:
            yes, maybe = "", modes
        elif kind == "else":
            yes = maybe = modes
        else:
            yes = maybe = "".join(k for k in branch.remaining_possible if evaluate(directive.cond, symbols[k]))

        may = "".join(k for k in branch.remaining_possible if k in maybe)
        must = "".join(k for k in branch.remaining_certain if k in yes)
        branch.remaining_possible = "".join(k for k in branch.remaining_possible if k not in yes)
        branch.remaining_certain = "".join(k for k in branch.remaining_certain if k not in maybe)

    for branch in stack:
        errors.append(CompileError("Блок #Если не закрыт, ожидается #КонецЕсли", branch.line, branch.col))
    if start < n:
        intervals.append(_Interval(start, n, deleting > 0, may, must))
    return intervals, branch_lines, conditions, errors


def possible_views(toks: list[Tok], marks: TokenViews, modes: str) -> Iterator[TokenSlice]:
    """Резервные потоки: все возможные ветки в каждом виде и ни одного удалённого токена."""
    groups: dict[tuple[int, ...], str] = {}
    for mode in modes:
        indices = tuple(i for i, mask in enumerate(marks.possible) if not marks.dead[i] and mode in mask)
        groups[indices] = groups.get(indices, "") + mode
    for indices, views in groups.items():
        yield TokenSlice(views, [toks[i] for i in indices], indices)


def next_live(dead: list[bool], views: list[str], i: int, mode: str = "") -> int:
    """Индекс следующего живого токена. Без вида пропускает только удаление."""
    while i < len(dead) and (dead[i] or mode and mode not in views[i]):
        i += 1
    return i


def branch_next(k: int, n: int, branches: dict[int, list[str]], dead: list[bool] | None = None) -> int | None:
    """Продолжение той же ветки. Пропускает альтернативы до #КонецЕсли и удалённые токены.
    None означает, что продолжение начинается с нового #Если."""
    skip, depth = False, 0
    while k < n:
        for branch in branches.get(k, ()):
            if branch == "if":
                if not skip:
                    return None
                depth += 1
            elif branch in ("elif", "else") and not skip:
                skip, depth = True, 0
            elif branch == "endif" and skip:
                skip, depth = (False, 0) if depth == 0 else (True, depth - 1)
        if not skip and (dead is None or not dead[k]):
            return k
        k += 1
    return n


def live_tokens(toks: list[Tok], marks: TokenViews, start: int, mode: str) -> Iterator[Tok]:
    """Токены одного вида с неизменными координатами исходного текста."""
    dead, views = marks.dead, marks.possible
    for i in range(start, len(toks)):
        if not dead[i] and mode in views[i]:
            yield toks[i]


def uniform_views(views: list[str], start: int, end: int, mask: str) -> bool:
    """Маска каждого токена на участке [start, end) совпадает с mask."""
    return all(views[j] == mask for j in range(start, min(end, len(views))))
