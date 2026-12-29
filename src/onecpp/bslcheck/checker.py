# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Проверка синтаксиса BSL и доступности имён с учётом вида модуля и условий компиляции."""

from __future__ import annotations

import bisect
import re
from collections.abc import Container
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from ..ast_utils import COMPILE_DIRECTIVES, directive_key, directive_name
from ..bsl_lexer import (
    ASYNC_WORDS,
    END_METHOD,
    METHOD_WORDS,
    WORD,
    WORD_BLANKS,
    Tok,
    closed_date,
    number_touches_name,
    tokenize_normalized,
    unclosed_annotation,
    word_blank_error,
)
from ..bsl_views import PreprocLine, branch_next, mark_module, possible_views, project_views
from ..configuration import dump_module_kind, family_functions
from ..context import (
    ALL_MODES,
    ALL_VIEWS,
    BSL_CONTEXTS,
    DEFAULT_METHOD_DIRECTIVES,
    NO_CONTEXT_DIRECTIVES,
    SHARED_HEADER,
    SHARED_HEADER_SYMBOLS,
    U_SIDES,
    ModuleContext,
    ModuleKind,
    form_directive,
    header_conflicts,
    header_scopes,
    method_views,
    module_var_views,
    remote_clients,
    remote_symbols,
    server_header_visible,
)
from ..lexer import EXPRESSION_ONLY_CALLS, CompileError, date_value, normalize_source, read_source
from ..platform_data import (
    ABSENT_VALUES,
    CATALOG_MANAGER_SIGNATURES,
    EXTENSION_ANNOTATIONS,
    FORM_CONTEXT_VALUES,
    MANY_ARGS,
    THIS_OBJECT,
    available_in,
    common_value_modes,
    declaration_conflict,
    extra_declaration_conflict,
    function_annotation_error,
    listed_in,
    module_var_conflict,
    platform_context,
    platform_signatures,
)
from ..preproc import DIRECTIVES as PREPROC_DIRECTIVES
from ..preproc import SYMBOLS, symbols_hint
from ..query_check import bsl_queries
from ..runtime import BUILTIN_EXPRESSION_ONLY, DATE_ARITIES, builtin_rejects_skip
from .declarations import (
    BLOCK_END,
    CATCH_WORDS,
    END_TRY,
    NEW_WORDS,
    ONLY_METHODS,
    RAISE_WORDS,
    TRY_WORDS,
    VAR_PLACE,
    VAR_WORDS,
    _declaration_modes,
    _declaration_rules,
    _Header,
    _masks_meet,
    _method_header,
    _next_in_view,
    _placement,
    _var_names,
)
from .diagnostics import Diagnostic
from .extensions import control_diagnostics
from .members import _member_rules

END_BLOCK_STMT = {"конецесли", "endif", "конеццикла", "enddo", "конецпопытки", "endtry"}
LOOP_WORDS = {"цикл", "do"}
END_LOOP = {"конеццикла", "enddo"}
JUMP_WORDS = {"прервать": "Прервать (Break)", "break": "Прервать (Break)",
              "продолжить": "Продолжить (Continue)", "continue": "Продолжить (Continue)"}
RETURN_WORDS = {"возврат", "return"}
RETHROW_MESSAGE = ("ВызватьИсключение без выражения не в обработчике Исключение — 1С: «Оператор "
                   "ВызватьИсключение (Raise) без аргументов может употребляться только при обработке "
                   "исключения»; в теле Попытка нельзя и внутри обработчика")
KEYWORDS = frozenset("""
если тогда иначеесли иначе конецесли для каждого из по пока цикл конеццикла процедура функция конецпроцедуры
конецфункции перем экспорт знач возврат прервать продолжить попытка исключение вызватьисключение конецпопытки
новый и или не истина ложь неопределено null перейти выполнить добавитьобработчик удалитьобработчик
if then elsif else endif for each in to while do enddo procedure function endprocedure endfunction var export
val return break continue try except raise endtry new and or not true false undefined goto execute
addhandler removehandler
""".split())
# после КонецЕсли, КонецЦикла, КонецПопытки — тоже начало оператора: без «;» это B010, а не «=» сравнения ниже
STATEMENT_AFTER = {";", "тогда", "then", "иначе", "else", "цикл", "do", "попытка", "try", "исключение", "except",
                   "конецпроцедуры", "конецфункции", "endprocedure", "endfunction",
                   "конецесли", "endif", "конеццикла", "enddo", "конецпопытки", "endtry"}
LITERAL_WORDS = {"истина", "ложь", "неопределено", "null", "true", "false", "undefined"}
NOT_WORDS = {"не", "not"}
ARITH_CMP = {"+", "-", "*", "/", "%", "<", ">", "<=", ">=", "<>", "="}
CALL_KEYWORDS = {"выполнить", "execute", "вызватьисключение", "raise"}

CONTEXTS = BSL_CONTEXTS
CONTEXT_NAMES = {
    "T": "тонкий клиент", "W": "веб-клиент", "S": "сервер", "X": "внешнее соединение", "K": "толстый клиент",
    "U": "толстый клиент (управляемое приложение)", "M": "мобильный клиент", "A": "мобильное приложение-клиент",
    "B": "мобильное приложение-сервер", "J": "мобильный автономный сервер",
}

PREPROC_WORDS = frozenset(k for k, kind in PREPROC_DIRECTIVES.items() if kind in ("if", "elif")) | {
    "тогда", "then", "не", "not", "и", "and", "или", "or",
}


def _unknown_symbols(ptext: str) -> list[tuple[int, str]]:
    cut = ptext.find("//")
    return [(m.start(), m.group()) for m in re.finditer(r"[^\W\d]\w*", ptext[1:] if cut < 0 else ptext[1:cut])
            if m.group().lower() not in PREPROC_WORDS and m.group().lower() not in SYMBOLS]


# ---------- контекст модуля: описатель и --context — onecpp.context, по пути выгрузки — onecpp.configuration ----------


def module_kind(path: str | Path | None, *, config: ModuleContext | None = None) -> ModuleKind:
    """Контекст модуля по пути в выгрузке конфигурации или внешней обработки (Конфигуратор, «Выгрузить в файлы») — из
    описателя, как у onecpp check --config (configuration.dump_module_kind); не модуль выгрузки — неизвестен."""
    if config is not None and (config.kind or config.confirmed_form
                               or not config.inferred_form and config.modes != ALL_MODES):
        return config.module_kind()
    return dump_module_kind(path)


# ---------- проверка ----------

def _distance(a: str, b: str, limit: int) -> int:
    """Расстояние Дамерау — Левенштейна (перестановка соседних — одна правка); больше limit — limit + 1."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


LATIN_LOOKALIKES = str.maketrans("abcehkmoptxy", "авсенкмортху")
CYRILLIC_LOOKALIKES = str.maketrans("авсенкмортху", "abcehkmoptxy")


@lru_cache(maxsize=4096)
def _nearest(name: str, pool: str) -> str | None:
    ctx = platform_context()
    names = ctx.method_names if pool == "m" else ctx.type_names
    table = ctx.methods if pool == "m" else ctx.types
    for twin in (name.translate(LATIN_LOOKALIKES).lower(), name.translate(CYRILLIC_LOOKALIKES).lower()):
        if twin != name.lower() and twin in table:
            return table[twin][0]
    limit = 1 if len(name) <= 7 else 2
    best, best_d = None, limit + 1
    for cand in names:
        if cand[0] != name[0] and len(name) > 3:
            continue
        d = _distance(name, cand, limit)
        if 0 < d < best_d:
            best, best_d = cand, d
    if best is None:
        return None
    return table[best][0]


def _ctx_text(letters: str, *, syntax: bool = False) -> str:
    return ", ".join(CONTEXT_NAMES[c] for c in (ALL_VIEWS if syntax else CONTEXTS) if c in letters)


def _needs_semicolon(toks: list[Tok], i: int, following: int | None) -> bool:
    t = toks[i]
    return (t.low in END_BLOCK_STMT and (not i or toks[i - 1].text != ".")
            and following is not None and following < len(toks)
            and toks[following].text != ";" and toks[following].low not in BLOCK_END)


def _preproc_diagnostics(conditions: list[PreprocLine]) -> list[Diagnostic]:
    return [
        Diagnostic(line, col + 1 + offset, "B023",
                   f"символа препроцессора {word} нет — 1С компилирует, но считает его ложным: ветка выпадет во "
                   f"всех видах (опечатка?); символы — {symbols_hint()}")
        for _, text, line, col in conditions for offset, word in _unknown_symbols(text)
    ]


@dataclass
class _MethodReports:
    views: dict[tuple[Tok, bool], tuple[str, str]] = field(default_factory=dict)
    sides: list[tuple[str, str, str | None, Tok]] = field(default_factory=list)
    unknown_calls: dict[Tok, Diagnostic] = field(default_factory=dict)
    hidden_form_methods: dict[str, set[str]] = field(default_factory=dict)
    form_calls: list[tuple[Tok, str]] = field(default_factory=list)

    def declare(self, name: Tok, is_function: bool, body: str | None, header: str | None) -> None:
        key = (name, is_function and name.low in EXPRESSION_ONLY_CALLS)
        b, h = self.views.get(key, ("", ""))
        self.views[key] = (b + (body or ""), h + (header or ""))

    def diagnostics(self, out: list[Diagnostic], command: bool, shared) -> list[Diagnostic]:
        ctx_data, signatures = platform_context(), platform_signatures()
        issues = []
        for (t, is_function), (body, header) in self.views.items():
            message = _method_name_rule(t, is_function, body, header, ctx_data, signatures)
            if message:
                issues.append(Diagnostic(t.line, t.col, "B019", message))
        # Имя из другой проекции может быть своим методом, в том числе удалённым методом формы.
        if self.unknown_calls:
            names = {t.low for t, _ in self.views}
            issues.extend(d for t, d in self.unknown_calls.items() if t.low not in names)

        duplicates = {(d.line, d.col) for d in out if d.code == "B020"}
        for t, _, other in header_conflicts(self.sides, command=command, shared=shared):
            # Только уже выданный B020 доказывает, что пару нашли в одной проекции.
            # Например, пересечение в дополнительном виде U не доказывает повтор.
            if (t.line, t.col) in duplicates or (other.line, other.col) in duplicates:
                continue
            duplicates.add((t.line, t.col))
            issues.append(Diagnostic(t.line, t.col, "B020",
                                     f"метод {t.text} уже доступен через сервер — 1С: «Процедура или функция "
                                     f"с указанным именем уже определена ({t.text})»"))
        for token, modes in self.form_calls:
            if any(k in self.hidden_form_methods.get(token.low, ()) for k in modes):
                issues.append(Diagnostic(token.line, token.col, "B027",
                                         f"метод формы с &НаКлиентеНаСервере недоступен для прямого вызова — "
                                         f"1С: «Процедура или функция с указанным именем не определена ({token.text})»"))
        return issues


_REPORT_PHASES = {
    code: phase for phase, codes in enumerate(
        (("B023",), ("B007",), ("B008",), ("B011",), ("B015",), ("B012",),
         ("B020", "B021", "B022"), ("B019",)))
    for code in codes
}
_TOKEN_REPORT_ORDER = "B010 B013 B016 B014 B009 B001 B002 B003 B004 B005 B006 B017".split()


def _aggregate(out: list[Diagnostic], module: ModuleKind) -> list[Diagnostic]:
    """Объединить результаты потоков, сохранив очерёдность групп правил и исходные позиции."""
    unique = {}
    context: dict[tuple[int, int, str, str], set[str]] = {}
    for d in out:
        if d.code == "B005":
            context.setdefault((d.line, d.col, d.name, d.kind), set()).update(d.missing)
        else:
            unique[d.line, d.col, d.code, d.message] = d
    for (line, col, name, kind), views in context.items():
        missing = "".join(c for c in ALL_MODES if c in views)
        message = _context_message(name, kind, missing, module=module)
        unique[line, col, "B005", message] = Diagnostic(line, col, "B005", message, name, kind, missing)

    def order(d: Diagnostic) -> tuple[int, int, int, int]:
        if d.code in _REPORT_PHASES:
            return _REPORT_PHASES[d.code], d.line, d.col, 0
        if d.code == "B018":
            return 9, d.line, d.col, 0
        return 8, d.line, d.col, _TOKEN_REPORT_ORDER.index(d.code) if d.code in _TOKEN_REPORT_ORDER else 0

    result = []
    seen_unclosed = seen_body = False
    for d in sorted(unique.values(), key=order):
        if d.code == "B009":
            if seen_unclosed:
                continue
            seen_unclosed = True
        elif d.code == "B015" and d.message.startswith("оператор вне метода"):
            if seen_body:
                continue
            seen_body = True
        result.append(d)
    return result


def check(text: str, path: str | Path | None = None, kind: ModuleKind | None = None,
          extern=frozenset(), *, config: ModuleContext | None = None,
          queries: bool = False, query_style: bool = False, env=None) -> list[Diagnostic]:
    """extern — имена глобального контекста конфигурации (нижний регистр): для B005 и B006 — как свои."""
    if kind is None:
        kind = module_kind(path, config=config)
    comments = [] if config is not None else None
    norm = normalize_source(text)
    raw_toks, pre = tokenize_normalized(norm, comments=comments)
    control = list(control_diagnostics(norm, raw_toks, pre, comments, config)) if config else []
    if config is not None:
        extern = frozenset(extern) | config.config_names
    module_views = kind.projection_modes(kind.modes if kind.modes is not None else kind.contexts or ALL_VIEWS)
    marks = mark_module(raw_toks, pre, module_views, kind)
    toks = raw_toks
    dead = marks.dead
    views, certain, pre_at = marks.possible, marks.certain, marks.branches
    if any(dead):
        # Удаление расширения одинаково во всех видах. Соседство проверяем по живому коду.
        live = [i for i, removed in enumerate(dead) if not removed]
        toks = [raw_toks[i] for i in live]
        views = [views[i] for i in live]
        certain = [certain[i] for i in live]
        pre_at = {}
        for i, branches in marks.branches.items():
            pre_at.setdefault(bisect.bisect_left(live, i), []).extend(branches)
        pre = [(bisect.bisect_left(live, i), ptext, line, col) for i, ptext, line, col in pre]
    # Второй проход использует смещения только для B016.
    line_starts = ([0] + [m.end() for m in re.finditer(r"\n", norm)]
                   if any(c in norm for c in WORD_BLANKS) else None)

    reports = _MethodReports()
    shared = _shared_headers(toks, pre, kind)
    services = env.service_types if env else {}
    unknown = _preproc_diagnostics(marks.conditions) + control
    unknown.extend(Diagnostic(e.line, e.col, "B024", e.message) for e in marks.condition_errors)

    def view_diagnostics(stream, modes, syntax, branches=()):
        members = _member_rules(stream, kind, modes, config=config, pre=branches, services=services)
        if members:
            # B004 указывает на точку, B018 — на имя за ней. Соседние обращения независимы.
            invalid = {(d.line, d.col) for d in syntax if d.code == "B004"}
            if invalid:
                skip = {(t.line, t.col) for dot, t in pairwise(stream)
                        if dot.text == "." and (dot.line, dot.col) in invalid}
                members = [d for d in members if (d.line, d.col) not in skip]
        if queries or query_style:
            members.extend(Diagnostic(*row) for row in bsl_queries(stream, branches, context=config, style=query_style))
        return members

    if pre_at and marks.determined:
        slices = list(possible_views(raw_toks, marks, module_views))
        out = list(unknown)
        remote, server_sides = _remote_headers(toks, pre, kind, module_views, slices)
        for sl in slices:
            size = len(sl.toks)
            masks = [sl.modes] * size
            syntax, remote = _check_tokens(sl.toks, kind, extern, norm, line_starts, sl.modes, masks, masks, {},
                                           reports, remote=remote, services=services)
            out.extend(syntax)
            out.extend(view_diagnostics(sl.toks, sl.modes, syntax))
        if server_sides is not None:
            reports.sides = [h for h in reports.sides if h[1] != "S"] + server_sides
        out.extend(reports.diagnostics(out, kind.command, shared))
        return _aggregate(out, kind)

    out, _ = _check_tokens(toks, kind, extern, norm, line_starts, module_views, views, certain, pre_at, reports,
                           services=services)
    if pre_at:
        for sl in possible_views(raw_toks, marks, module_views):
            branch_lines = tuple((bisect.bisect_left(sl.orig_indices, i), text, line, col)
                                 for i, text, line, col in marks.branch_lines)
            out.extend(view_diagnostics(sl.toks, sl.modes, out, branch_lines))
    else:
        out.extend(view_diagnostics(toks, module_views, out))
    out.extend(reports.diagnostics(out, kind.command, shared))
    return _aggregate(unknown + out, kind)


def _shared_headers(toks, pre, kind):
    """Заголовки без контекста в общем клиентском виде, без символов конкретного клиента."""
    if not kind.directives or kind.command or not any(
            t.kind == "directive" and directive_key(directive_name(t.text)) == SHARED_HEADER for t in toks):
        return []
    reports = _MethodReports()
    for sl in project_views(toks, pre, "T", symbols={"T": SHARED_HEADER_SYMBOLS}) or ():
        masks = [sl.modes] * len(sl.toks)
        _collect_facts(sl.toks, kind, sl.modes, masks, masks, {}, reports)
    return [(name, node) for name, _, side, node in reports.sides if side == SHARED_HEADER]


def _remote_headers(toks, pre, kind, modes, slices):
    """Заголовки, видимые клиенту после препроцессора. Тела в этих проекциях не проверяем."""
    if not kind.directives:
        return None, None
    servers = remote_clients(kind.command)
    symbols = {k: remote_symbols(kind.command, k) for k, (clients, shared) in servers.items()
               if k in modes and _masks_meet(modes, clients + shared)}
    if not symbols:
        return None, None
    streams = project_views(toks, pre, "".join(symbols), symbols=symbols)
    if streams is None:
        return {}, []
    # Если все нужные серверные виды входят в первую проекцию и видят те же токены,
    # её проверка сразу даст сигнатуры для остальных проекций и стороны для B020.
    if len(streams) == 1 and symbols.keys() <= set(slices[0].modes) and streams[0].toks == slices[0].toks:
        return None, None
    remote = {}
    server = _MethodReports()
    for sl in streams:
        masks = [sl.modes] * len(sl.toks)
        facts = _collect_facts(sl.toks, kind, sl.modes, masks, masks, {}, server)
        remote.update(facts.remote)
    return remote, server.sides if "S" in symbols else None


@dataclass(slots=True)
class _Group:
    end: int | None = None
    commas: int = 0
    skip: bool = False
    branches: bool = False


def _brackets(toks: list[Tok], pre_at: dict[int, list[str]]) -> tuple[dict[int, _Group], dict[int, int]]:
    """Границы групп и запятые только своего уровня. Ошибка в одном операторе не захватывает следующий."""
    groups, opening = {}, {}
    stack: list[int] = []
    branches = []
    last_branch = -1
    for i, t in enumerate(toks):
        for kind in pre_at.get(i, ()):
            last_branch = i
            if kind == "if":
                branches.append((stack.copy(), len(stack)))
            elif branches:
                # Для неоднозначного #Если берём только открытия, оставшиеся во всех ветках.
                before, common = branches.pop()
                common = min(common, len(stack))
                while common and before[common - 1] != stack[common - 1]:
                    common -= 1
                if kind == "endif":
                    stack = before[:common]
                else:
                    branches.append((before, common))
                    stack = before.copy()
        x = t.text
        if x == ";" or ((t.low in METHOD_WORDS or t.low in END_METHOD)
                        and not (i and toks[i - 1].text == ".")):
            stack.clear()
        elif x in ("(", "["):
            groups[i] = _Group()
            stack.append(i)
        elif stack and x in (")", "]"):
            start = stack.pop()
            if toks[start].text != ("(" if x == ")" else "["):
                stack.clear()
                continue
            if branches and branches[-1][0] and start <= branches[-1][0][-1]:
                continue  # группа открыта снаружи, закрытие зависит от ветки
            group = groups[start]
            group.end = i
            group.branches = last_branch > start
            opening[i] = start
        elif stack and x == ",":
            group = groups[stack[-1]]
            group.commas += 1
            if i + 1 == len(toks) or toks[i - 1].text in ("(", ",") or toks[i + 1].text in (",", ")"):
                group.skip = True
    return groups, opening


@dataclass(frozen=True, slots=True)
class _LocalMethod:
    modes: str
    shared: str
    signature: tuple[str, int, int, bool]

    def uncovered(self, current: str, without_context: Container[str]) -> str:
        """Виды вызова, где остаётся поиск в глобальном контексте."""
        return "".join(k for k in current if k not in (self.shared if k in without_context else self.modes)
                       or k in U_SIDES and k in self.shared and k not in without_context)


@dataclass(slots=True)
class _TokenFacts:
    """Объявления, видимость и границы выражений одной проекции BSL."""
    stmt_start: list[bool]
    name_pos: list[bool]
    eff: list[str | None]
    declaration_modes: list[str | None]
    method_of: list[int]
    groups: dict[int, _Group]
    openings: dict[int, int]
    headers: dict[int, _Header] = field(default_factory=dict)
    variables: dict[int, list[tuple[int, int | None, str | None]]] = field(default_factory=dict)
    group_close: set[int] = field(default_factory=set)
    ternary_close: set[int] = field(default_factory=set)
    assign_eq: set[int] = field(default_factory=set)
    new_close: set[int] = field(default_factory=set)
    parenthesized_targets: set[int] = field(default_factory=set)
    invalid_targets: set[int] = field(default_factory=set)
    # None — своё имя, но однозначной сигнатуры нет.
    methods: dict[str, _LocalMethod | None] = field(default_factory=dict)
    remote: dict[tuple[str, str], _LocalMethod | None] = field(default_factory=dict)
    module_vars: dict[str, tuple[set[str], set[str]]] = field(default_factory=dict)
    conflicts: set[int] = field(default_factory=set)
    without_module_vars: dict[int, set[str]] = field(default_factory=dict)
    with_both_sides: dict[int, set[str]] = field(default_factory=dict)
    locals_: dict[int, dict[str, list[tuple[int, str]]]] = field(default_factory=dict)
    async_bad: list[int] = field(default_factory=list)
    method_word: list[str] = field(default_factory=list)
    misplaced_var: list[int] = field(default_factory=list)
    late_methods: list[int] = field(default_factory=list)
    only_methods: list[tuple[int, str]] = field(default_factory=list)

    def declare_method(self, name, signature, kind, body_views, sides):
        shared = "".join(k for k in body_views if sides[k] in NO_CONTEXT_DIRECTIVES)
        local = _LocalMethod(body_views, shared, signature) if signature else None
        self.methods[name] = None if name in self.methods else local
        if kind.directives:
            for server in remote_clients(kind.command):
                if server in body_views and server_header_visible(sides[server], command=kind.command):
                    key = (server, name)
                    self.remote[key] = None if key in self.remote else local

    def visible_signatures(self, name, i, current, command):
        """Для каждого вида сначала ищем свой метод, затем серверный. Остаток проверит платформа."""
        method = self.method_of[i]
        shared = self.without_module_vars.get(method, ())
        signatures = []
        local = self.methods.get(name)
        if local is not None:
            uncovered = local.uncovered(current, shared)
            if uncovered != current:
                signatures.append(local.signature)
                current = uncovered
        if current and self.remote and method not in self.with_both_sides:
            for server, (clients, no_context) in remote_clients(command).items():
                remote = self.remote.get((server, name))
                if remote is None:
                    continue
                allowed = no_context if server in remote.shared else ""
                uncovered = "".join(k for k in current if k not in (allowed if k in shared else clients))
                if uncovered != current:
                    if remote.signature not in signatures:
                        signatures.append(remote.signature)
                    current = uncovered
        return signatures, current


def _collect_facts(toks, kind, module_views, views, certain, pre_at, reports) -> _TokenFacts:
    n = len(toks)
    facts = _TokenFacts([False] * n, [False] * n, [None] * n, [None] * n, [-1] * n, *_brackets(toks, pre_at))

    # У переменной учитываем вид и место объявления. Выше первого присваивания имя ещё глобальное.
    def declare(method: int, name: str, at: int, pm: str | None = None) -> None:
        if pm is None:
            pm = views[at]
        facts.locals_.setdefault(method, {}).setdefault(name, []).append((at, CONTEXTS if pm is None else pm))

    pending_directives: dict[str, str] = {}  # директива перед объявлением в каждом виде #Если
    method_ctx: str | None = None
    body_views = module_views
    in_method = -1
    methods = 0
    expect_start = True
    branch_start: list[bool] = []  # expect_start на #Если — с ним начинается и каждая следующая ветка
    parens: dict[int, str] = {}
    # B011, B015: где компилируются операторы метода и методы модуля (маска препроцессора — ветки #Если
    # альтернативы: Перем под #Иначе после оператора под #Если не стоит в 1С после него)
    body_pm: dict[int, set[str]] = {}
    methods_pm: set[str] = set()

    def nx_text(k: int) -> str:
        return toks[k + 1].text if k + 1 < n else ""

    def statement_boundary(k: int) -> None:
        nonlocal expect_start
        for branch in pre_at.get(k, ()):
            if branch == "if":
                branch_start.append(expect_start)
            elif branch in ("elif", "else") and branch_start:
                # Альтернатива начинается там же, где первая ветка, даже если в ней не было «;».
                expect_start = branch_start[-1]
            elif branch == "endif" and branch_start:
                branch_start.pop()

    i = 0
    while i < n:
        statement_boundary(i)
        t = toks[i]
        facts.method_of[i] = in_method
        # Ошибку после аннотации выдаёт B026. Не начинать здесь тело модуля для B011.
        if t.text == ";" and i and toks[i - 1].kind == "directive" and not pre_at:
            i += 1
            continue
        if expect_start:
            facts.stmt_start[i] = True
            expect_start = False
            if (pending_directives and t.kind != "directive" and t.low not in METHOD_WORDS
                    and t.low not in ("перем", "var")
                    and not (t.low in ASYNC_WORDS and i + 1 < n and toks[i + 1].low in METHOD_WORDS)):
                for mode in views[i]:
                    pending_directives.pop(mode, None)
            if t.kind in ("number", "string", "date") and nx_text(i) == "=":
                facts.invalid_targets.add(i)
                facts.assign_eq.add(i + 1)
            elif t.low in NEW_WORDS and i + 1 < n and (toks[i + 1].kind == "ident" or nx_text(i) == "("):
                j = i + 1 if nx_text(i) == "(" else i + 2
                if j < n and toks[j].text == "(" and facts.groups[j].end is not None:
                    j = facts.groups[j].end + 1
                if j < n and toks[j].text == "=":
                    facts.invalid_targets.add(i)
                    facts.assign_eq.add(j)
            elif t.kind == "ident" and (t.low not in KEYWORDS or nx_text(i) == "="):
                j = i + 1
                while j < n:
                    u = toks[j]
                    if u.text in ("(", "["):
                        end = facts.groups[j].end
                        if end is None:
                            break
                        j = end
                    elif u.text == "=":
                        if toks[j - 1].kind == "ident" or toks[j - 1].text == "]":
                            facts.assign_eq.add(j)
                        elif toks[j - 1].text == ")":
                            facts.invalid_targets.add(j)
                            facts.assign_eq.add(j)
                        if j == i + 1:
                            declare(in_method, t.low, i)
                        break
                    elif not (u.text == "." or u.kind == "ident" and toks[j - 1].text == "."):
                        break
                    j += 1
        base = method_ctx if in_method >= 0 else kind.contexts
        if kind.directives and in_method < 0 and base is not None:
            base = "".join(k for k in base if module_var_views(pending_directives.get(k), k))
        pm = views[i] if views[i] == certain[i] else None
        facts.eff[i] = None if base is None or pm is None else _declaration_modes(base, pm)
        header_views = _declaration_modes(module_views, pm)
        scope_views = body_views if in_method >= 0 else module_views
        is_module_var = in_method < 0 and facts.stmt_start[i] and t.low in VAR_WORDS
        if is_module_var:
            scope_views = "".join(k for k in module_views if kind.variable_views(
                pending_directives.get(k, kind.default_method), k))
        facts.declaration_modes[i] = _declaration_modes(scope_views, pm)
        facts.method_of[i] = in_method
        if facts.stmt_start[i] and t.kind != "directive":
            # Порядок операторов проверяет синтаксический разбор модуля до выбора стороны тела метода.
            placement_views = facts.declaration_modes[i] if is_module_var and not kind.methods_only else header_views
            no_context_var = is_module_var and any(pending_directives.get(k) in NO_CONTEXT_DIRECTIVES
                                                   for k in placement_views or ())
            _placement(t, i, in_method, placement_views, kind, no_context_var, nx_text(i).lower(),
                       body_pm, methods_pm, facts.misplaced_var, facts.only_methods, facts.late_methods)

        if t.kind == "directive":
            word = directive_name(t.text)
            if word in COMPILE_DIRECTIVES:
                side = directive_key(word)
                for mode in views[i]:
                    pending_directives[mode] = (form_directive(pending_directives.get(mode), side, mode)
                                                if kind.directives and not kind.command else side)
            expect_start = True
        elif t.low in METHOD_WORDS and facts.stmt_start[i]:
            in_method = methods
            methods += 1
            facts.method_word.append(t.low)
            active = _declaration_modes(module_views, views[i])
            known_module = kind.modes is not None or kind.contexts is not None
            default = DEFAULT_METHOD_DIRECTIVES.get(kind.default_method) if kind.directives else None
            sides = {k: pending_directives.pop(k, default) for k in views[i]}
            if known_module or kind.directives:
                body_views = "".join(k for k in active if sides[k] is None
                                     or method_views(sides[k], k, kind.directives, command=kind.command))
                if kind.directives:
                    for k in body_views:
                        side = sides[k]
                        if side and side.endswith("безконтекста"):
                            facts.without_module_vars.setdefault(in_method, set()).add(k)
                        elif not kind.command and side == "наклиентенасервере":
                            facts.with_both_sides.setdefault(in_method, set()).add(k)
            else:
                body_views = active
            method_ctx = _declaration_modes(kind.contexts, body_views) if kind.contexts is not None else None
            if kind.command and header_views:
                # У скрытого метода параметры остаются частью проверки заголовка, имя не участвует в коллизиях.
                facts.declaration_modes[i] = "".join(k for k in header_views if sides[k] not in NO_CONTEXT_DIRECTIVES)
            facts.locals_[in_method] = {}
            name = i + 1
            if name < n and toks[name].kind == "ident":
                # У формы &НаКлиентеНаСервере оставляет заголовок, но не имя для вызова.
                hidden = (kind.directives and not kind.command and active
                          and all(sides[k] == "наклиентенасервере" for k in active))
                where = body_views if known_module and pm is not None and not hidden else None
                token = toks[name]
                local_views = body_views
                if where and "K" in where:
                    if kind.common and token.low in platform_signatures() and token.low not in EXPRESSION_ONLY_CALLS:
                        local_views = body_views.replace("K", "")
                    else:
                        where = where.replace("K", "")
                reports.declare(token, t.low in ("function", "функция"), where, header_views)
                if kind.directives and header_views:
                    for k in header_views:
                        if k in "TWS":
                            reports.sides.append((token.low, k, sides[k], token))
                facts.name_pos[name] = True
                # Заголовок проверяется до выбора стороны тела метода.
                header = _method_header(toks, views, name, views[i], module_views, bool(pre_at))
                scopes = {k: sides[k] for k in header_views or ""}
                header.scopes = header_scopes(scopes, kind)
                facts.headers[i] = header
                # Полная проекция уже отобрала ветви заголовка и вызова. При неопределённом
                # условии или конфликте одноимённых методов не выбираем сигнатуру наугад.
                if hidden and not pre_at:
                    reports.hidden_form_methods.setdefault(token.low, set()).update(active)
                elif pre_at:
                    facts.methods[token.low] = None
                else:
                    sig = header.signature(toks, t.low in ("function", "функция"))
                    facts.declare_method(token.low, sig, kind, local_views, sides)
                for j in range(i + 1, header.end):
                    statement_boundary(j)
                    facts.eff[j] = (None if method_ctx is None or views[j] != certain[j]
                              else _declaration_modes(method_ctx, views[j]))
                    facts.method_of[j] = in_method
                for j, modes in header.params.items():
                    facts.name_pos[j] = True
                    declare(in_method, toks[j].low, j)
                    facts.declaration_modes[j] = modes
                i = header.end
                expect_start = True
                continue
        elif t.low in END_METHOD and not (i and toks[i - 1].text == "."):
            in_method = -1
            method_ctx = None
        elif t.low in ("перем", "var") and facts.stmt_start[i]:
            facts.variables[i] = _var_names(toks, views, i, bool(pre_at))
            for j, _, mask in facts.variables[i]:
                facts.name_pos[j] = True
                if in_method >= 0:
                    declare(in_method, toks[j].low, j, mask)
                else:
                    by_side, by_branch = facts.module_vars.setdefault(toks[j].low, (set(), set()))
                    active = "".join(c for c in scope_views if c in mask)
                    by_side.update(active)
                    by_branch.update(c for c in module_views if c in mask)
                    known = kind.modes is not None or kind.contexts is not None
                    modes = active if known else None
                    if active and module_var_conflict(toks[j].low, modes, kind.attrs, kind.directives,
                                                      kind.object_properties_known, object_module=kind.object_module):
                        facts.conflicts.add(j)
            if in_method < 0:
                for k in views[i]:
                    pending_directives.pop(k, None)
        elif t.low in ("для", "for") and facts.stmt_start[i]:
            j = i + 1
            if j < n and toks[j].low in ("каждого", "each") and nx_text(j) != "=":
                j += 1  # Для Каждого = 1 По … — Каждого на месте имени счётчика: B001
            if j < n:
                facts.name_pos[j] = True
                declare(in_method, toks[j].low, j)
                if nx_text(j) == "=":
                    facts.assign_eq.add(j + 1)
        elif t.low in ASYNC_WORDS and facts.stmt_start[i] and i + 1 < n and toks[i + 1].low in METHOD_WORDS:
            # Асинх Процедура — заголовок метода начинается с Процедура: иначе метод не узнать, его имя и параметры
            # не стали бы своими (ложные B005 и B006 на них), а переменные — переменными модуля
            expect_start = True
            async_views = header_views if kind.directives or kind.common else facts.eff[i]
            if any(kind.forbids_async(k, pending_directives.get(k)) for k in async_views or ()):
                facts.async_bad.append(i)
        elif t.text == "(":
            prev = toks[i - 1] if i else None
            if prev is not None and prev.text == "?":
                parens[i] = "ternary"
            else:
                is_call = prev is not None and prev.kind == "ident" and (
                    prev.low not in KEYWORDS or prev.low in CALL_KEYWORDS or i >= 2 and toks[i - 2].text == ".")
                paren_kind = "call" if is_call else "new" if prev is not None and prev.low in NEW_WORDS else "group"
                parens[i] = paren_kind
        elif t.text == ")" and facts.openings.get(i) in parens:
            opening = facts.openings[i]
            kind_ = parens.pop(opening)
            if kind_ in ("group", "new"):
                facts.group_close.add(i)
                if kind_ == "new":
                    facts.new_close.add(i)
                elif facts.stmt_start[opening] and nx_text(i) == "=":
                    # (А) = … — ошибка в цели. В «Если (А) = …» и «Возврат (А) = …» скобка внутри выражения.
                    facts.parenthesized_targets.add(opening)
                    facts.assign_eq.add(i + 1)
            elif kind_ == "ternary":
                facts.ternary_close.add(i)
        elif t.text == ":" and i and toks[i - 1].kind == "label":
            expect_start = True
        if t.text == ";" or t.low in STATEMENT_AFTER and not (i and toks[i - 1].text == "."):
            expect_start = True
        i += 1
    return facts


def _module_rules(add, toks, kind, views, certain, pre_at, facts: _TokenFacts):
    for i in facts.async_bad:
        add(toks[i], "B007", "Недопустимое объявление асинхронной процедуры или функции "
                             "в серверном коде или внешнем соединении")
    for i in _rethrow_outside_handler(toks, facts.stmt_start, views, certain, pre_at):
        add(toks[i], "B008", RETHROW_MESSAGE)
    for i in facts.misplaced_var:
        add(toks[i], "B011", f"Перем после оператора или метода — 1С: «{VAR_PLACE}»")
    for i in facts.late_methods:
        add(toks[i], "B011", "Определения процедур и функций должны размещаться перед операторами тела модуля")
    body_reported = False
    for i, onec in facts.only_methods:
        if onec == ONLY_METHODS:
            add(toks[i], "B015", f"Перем здесь нельзя — 1С: «{onec}»" + (
                "" if kind.methods_only else "; у Перем модуля формы — только &НаКлиенте или &НаСервере"))
        elif not body_reported:  # только первый: дальше 1С модуль не разбирает
            body_reported = True
            module_name = kind.methods_location
            add(toks[i], "B015", f"оператор вне метода в {module_name} — 1С: «{onec}»; в {module_name} только методы "
                                 "(и «;» после КонецПроцедуры — тоже оператор)")
    for i, message in _jump_rules(toks, facts.stmt_start, pre_at, facts.method_of, facts.method_word):
        add(toks[i], "B012", message)
    for t, code, message in _declaration_rules(toks, facts.stmt_start, views, facts.declaration_modes,
                                               facts.method_of, facts.headers, facts.variables, kind, bool(pre_at),
                                               facts.conflicts):
        add(t, code, message)


def _annotation_issues(t: Tok) -> list[Diagnostic]:
    """Аргументы аннотации как токены BSL. Закрывающая скобка даёт позицию пропуска."""
    name, _, tail = t.text[1:].partition("(")
    offset = len(name) + 2
    name = name.rstrip()
    key = name.lower()
    extension = key in EXTENSION_ANNOTATIONS
    if not extension and key not in COMPILE_DIRECTIVES:
        return [Diagnostic(t.line, t.col + 1, "B026", f"Неизвестная аннотация ({name})")]
    if not tail and not extension:
        return []
    tokens, pre = tokenize_normalized(tail)
    if pre:
        return []  # значения в отдельных проекциях не установлены
    errors = []

    def report(token: Tok, message: str):
        col = token.col + (t.col - 1 + offset if token.line == 1 else 0)
        errors.append(Diagnostic(t.line + token.line - 1, col, "B026", message))

    seen = False
    i = 0
    while i < len(tokens) - 1:
        attr = tokens[i]
        named = attr.kind == "ident" and attr.low not in ("истина", "ложь", "true", "false", "неопределено",
                                                          "undefined", "null")
        if named:
            i += 1
            if tokens[i].text != "=":
                report(tokens[i], "Ожидается символ '='")
                return errors
            i += 1
        elif i:
            report(attr, "Ожидается идентификатор")
            return errors
        label = attr.text if named else "value"
        if i >= len(tokens) - 1 or tokens[i].text == ",":
            report(tokens[min(i, len(tokens) - 1)], "Ожидается константа типа Число, Строка, Дата или Булево")
            return errors
        if not extension or label.lower() != "value":
            report(attr, f"Неизвестный атрибут аннотации ({label})")
        elif seen:
            report(attr, f"Атрибут аннотации уже определен ({label})")
        else:
            seen = True
            if tokens[i].kind != "string":
                report(attr, f"Неверное значение атрибута аннотации ({label}): "
                       "Значением атрибута аннотации может быть Строка")
        if tokens[i].kind == "string":
            while i < len(tokens) and tokens[i].kind == "string":
                i += 1
        else:
            i += 2 if tokens[i].text in ("+", "-") else 1
        if i >= len(tokens) - 1:
            break
        if not named or tokens[i].text != ",":
            report(tokens[i], "Ожидается символ ')'")
            return errors
        i += 1
        if i == len(tokens) - 1:
            report(tokens[i], "Ожидается идентификатор")
            return errors
    if extension and not seen:
        errors.append(Diagnostic(t.line, t.col + 1, "B026", "Отсутствует атрибут аннотации (value)"))
    return errors


def _check_tokens(toks, kind, extern, norm, line_starts, module_views, views, certain, pre_at, reports, *,
                  services, remote=None) -> tuple[list[Diagnostic], dict[tuple[str, str], _LocalMethod | None]]:
    n = len(toks)
    facts = _collect_facts(toks, kind, module_views, views, certain, pre_at, reports)
    if remote is not None:
        facts.remote = remote
    # --- проход 2: правила ---
    out: list[Diagnostic] = []

    def add(t, code, msg, kind_="", missing=""):
        out.append(Diagnostic(t.line, t.col, code, msg, t.text if kind_ else "", kind_, missing))

    _module_rules(add, toks, kind, views, certain, pre_at, facts)

    for i, t in enumerate(toks):
        prev = toks[i - 1] if i else None
        nx = toks[i + 1] if i + 1 < n else None
        after_dot = prev is not None and prev.text == "."
        if t.low in END_BLOCK_STMT and not facts.name_pos[i] and _needs_semicolon(
                toks, i, branch_next(i + 1, n, pre_at)):
            add(t, "B010", f"нет «;» после «{t.text}» перед оператором — 1С: «Ожидается символ ';'»; без «;» — "
                           "только перед концом блока")
        if t.kind == "ident" and nx is not None and nx.text == "(" and not after_dot and t.low not in facts.methods:
            first = i + 2 < n and toks[i + 2].text == ","
            group = facts.groups[i + 1]
            if group.skip and not group.branches and builtin_rejects_skip(t.low, first=first, count=group.commas + 1):
                add(t, "B013", f"пропущен аргумент {t.text}(…) — 1С: «Ожидается выражение»; "
                               "эта функция не принимает пропуск в этой позиции")
        if number_touches_name(t, nx):
            add(t, "B025", "Неправильная константа типа Число — отделите имя от числа")
        if t.kind == "directive" and not t.closed:
            mark, line, col = unclosed_annotation(t)
            code, problem = {
                '"': ("B009", "строка"), "'": ("B014", "дата"), "(": ("B026", "скобка"),
            }[mark]
            out.append(Diagnostic(line, col, code, f"незакрытая {problem} в аннотации"))
        elif t.kind == "directive" and facts.declaration_modes[i]:
            out.extend(_annotation_issues(t))
            if nx is not None and nx.text == ";" and not pre_at:
                add(nx, "B026", "после директивы ожидается объявление без промежуточной точки с запятой")
        if i in facts.headers and t.low in ("function", "функция") and not pre_at:
            j = i - 2 if prev and prev.low in ASYNC_WORDS else i - 1
            while j >= 0 and toks[j].kind == "directive":
                annotation = toks[j]
                if annotation.closed and (message := function_annotation_error(directive_name(annotation.text))):
                    out.append(Diagnostic(annotation.line, annotation.col + 1, "B026", message))
                j -= 1
        if t.kind == "other" and t.text in ("\u200b", "\ufeff"):
            add(t, "B016", f"Символ U+{ord(t.text):04X} в коде BSL не является пробелом")
        if line_starts is not None and t.kind in ("ident", "number", "label", "directive"):
            size = WORD.match(t.text, 1).end() if t.kind == "directive" else len(t.text)
            if message := word_blank_error(norm, line_starts[t.line - 1] + t.col - 1 + size):
                add(t, "B016", message)
        if t.kind == "date" and not closed_date(t.text):
            add(t, "B014", f"литерал даты {t.text} не закрыт — 1С: «Пропущен символ ''' (одинарная кавычка)»; "
                           "закрывающая кавычка — на той же строке")
        elif t.kind == "date":
            try:
                date_value(t.text, t.line, t.col)
            except CompileError:
                add(t, "B014", f"литерал {t.text} — 1С: «Неправильная константа типа Дата»; нужно 8, 12 или 14 цифр "
                               "существующих даты и времени")
        if t.kind == "string" and not t.closed and not any(d.code == "B009" for d in out):
            # только первая: кавычка, которой строка должна была кончиться, начинает следующую незакрытую
            add(t, "B009", "строка не закрыта — 1С: «Пропущен символ '\"' (двойная кавычка)»; продолжение строки на "
                           "следующей строке текста начинается с «|»")
        if t.kind == "ident" and t.low in KEYWORDS:
            if facts.name_pos[i] or facts.stmt_start[i] and nx is not None and nx.text == "=":
                add(t, "B001", f"ключевое слово «{t.text}» на месте имени — 1С не компилирует (имя переменной, "
                               "параметра или метода не может быть ключевым словом)")
        if t.text == "?" and facts.stmt_start[i] and nx is not None and nx.text == "(":
            add(t, "B002", "?(…) в начале оператора — 1С: «Встроенная функция может быть использована только в "
                           "выражении»; нужен Если … Тогда")
        if t.kind == "ident" and t.low in EXPRESSION_ONLY_CALLS and facts.stmt_start[i] and nx is not None \
                and nx.text == "(" and (prev is None or prev.text != "."):
            add(t, "B002", f"{t.text}(…) отдельным оператором — 1С: «Встроенная функция может быть использована только "
                           f"в выражении. ({t.text})»; результат нужно присвоить")
        if t.kind == "ident" and t.low in NOT_WORDS and prev is not None and prev.text in ARITH_CMP \
                and (i - 1) not in facts.assign_eq:
            if _operand_end(toks[i - 2] if i >= 2 else None, toks[i - 3] if i >= 3 else None):
                add(t, "B003", f"«{t.text}» сразу после «{prev.text}» — 1С: «Ошибка в выражении»; нужны скобки: "
                               f"{prev.text} ({t.text} …)")
            elif prev.text in ("-", "+"):
                after_op = i >= 2 and toks[i - 2].text in ARITH_CMP and (i - 2) not in facts.assign_eq
                onec = "Ошибка в выражении" if after_op else "Ожидается выражение"
                add(t, "B003", f"«{t.text}» сразу после унарного «{prev.text}» — 1С: «{onec}»; нужны скобки: "
                               f"{prev.text}({t.text} …)")
        if i in facts.invalid_targets:
            add(t, "B004", "Неопознанный оператор — слева от присваивания ожидается переменная, свойство или элемент")
        elif i in facts.parenthesized_targets:
            add(t, "B004", "скобки вокруг цели присваивания — 1С: «Неопознанный оператор»; "
                           "уберите внешние скобки")
        if t.text in (".", "[") and prev is not None:
            if (i - 1) in facts.group_close:
                what = "Новый(…)" if (i - 1) in facts.new_close else "выражения в скобках"
                add(t, "B004", f"«{t.text}» после {what} — 1С: «Неопознанный оператор»; сначала присвоить значение "
                               "переменной")
            elif t.text == "[" and (i - 1) in facts.ternary_close:
                add(t, "B004", "«[» сразу после ?(…) — 1С: «Неопознанный оператор»; сначала присвоить значение "
                               "переменной")
            else:
                j = i - 1
                if prev.text == ")":
                    j = facts.openings.get(j, 0) - 1
                if prev.text == ")" or prev.kind == "ident":
                    if j >= 1 and toks[j].kind == "ident" and toks[j - 1].low in NEW_WORDS:
                        add(t, "B004", f"«{t.text}» сразу после «Новый {toks[j].text}» — 1С не компилирует; сначала "
                                       "присвоить значение переменной")
        if t.kind == "ident" and t.low not in KEYWORDS and not facts.name_pos[i] and not after_dot:
            _platform_rule(add, toks, i, kind, extern, facts, reports, services)
    return out, facts.remote


def _platform_rule(add, toks, i, kind, extern, facts: _TokenFacts, reports, services):
    """B005, B006 и B017 для имени глобального контекста."""
    t = toks[i]
    ctx_data = platform_context()
    where = facts.eff[i]
    if i and toks[i - 1].low in NEW_WORDS:
        info = ctx_data.types.get(t.low)
        if info is not None:
            _context_rule(add, t, where, info[1], "t")
        elif facts.declaration_modes[i] != "" and t.low not in services:
            near = _nearest(t.low, "t")
            if near:
                add(t, "B006", f"типа «{t.text}» в платформе нет (1С: «Тип не определен ({t.text})»); может быть, "
                               f"«{near}»?")
        return
    call = i + 1 < len(toks) and toks[i + 1].text == "("
    shared = facts.without_module_vars.get(facts.method_of[i], ())
    # Реквизит из XML входит и в extern. Без контекста остаётся только имя платформы.
    if t.low in extern and (call or not shared or t.low not in kind.attrs):
        return
    if call:
        sig = CATALOG_MANAGER_SIGNATURES.get(t.low) if kind.catalog_manager or kind.contexts is None else None
        current = facts.declaration_modes[i]
        own = t.low in facts.methods
        if own and (facts.methods[t.low] is None or not current or facts.method_of[i] in facts.with_both_sides):
            return
        if current and (own or facts.remote):
            signatures, current = facts.visible_signatures(t.low, i, current, kind.command)
            for signature in signatures:
                _signature_rule(add, t, i, signature, facts.stmt_start[i], toks, facts.groups[i + 1])
            if not current:
                return
            if where:
                where = _declaration_modes(where, current)
        if own and t.low not in ctx_data.methods and sig is None and (not kind.directives or kind.command):
            return
        if sig is None and t.low in family_functions(kind.own):
            return
        info = ctx_data.methods.get(t.low) if sig is None else None
        if info is not None:
            _context_rule(add, t, where, info[1], "m")
            if own and not any(available_in(info[1], k) for k in current):
                return
        sig = sig or platform_signatures().get(t.low)
        if t.low in ("дата", "date"):
            sig = ("Дата", DATE_ARITIES[0], DATE_ARITIES[-1], True)
        compiled = current != ""
        if sig is not None and (compiled or t.low in BUILTIN_EXPRESSION_ONLY):
            _signature_rule(add, t, i, sig, facts.stmt_start[i], toks, facts.groups[i + 1])
        elif sig is None and info is None and compiled and (near := _nearest(t.low, "m")):
            message = (f"функции «{t.text}» в глобальном контексте нет (1С: «Процедура или функция с указанным "
                       f"именем не определена ({t.text})»); может быть, «{near}»?")
            reports.unknown_calls[t] = Diagnostic(t.line, t.col, "B006", message)
        if (kind.directives and not kind.command and sig is None and info is None
                and facts.method_of[i] not in facts.with_both_sides and _masks_meet("TWKS", current)):
            modes = "".join(k for k in current if k in "TWKS")
            reports.form_calls.append((t, modes))
        return
    form_property = kind.directives and t.low in FORM_CONTEXT_VALUES
    if form_property and not kind.command and (
            t.low in THIS_OBJECT or t.low in kind.attrs or not kind.object_properties_known):
        if not shared:
            return
        measured = set(ALL_MODES).difference(shared)
    elif t.low in kind.attrs:
        if not shared or (modes := common_value_modes().get(t.low)) is None:
            return
        measured = set(ALL_MODES).difference(shared).union(modes)
    elif t.low in THIS_OBJECT:
        measured = kind.this_object_modes
    elif form_property or kind.checks_absent_values and t.low in ABSENT_VALUES:
        measured = ""
    else:
        measured = common_value_modes().get(t.low) if kind.measured_values else None
    if measured is not None:
        where = "".join(k for k in facts.declaration_modes[i] or "" if k in ALL_MODES)
    # своя переменная — в контекстах, где объявление выше уже скомпилировано; в остальных — глобальный контекст
    if where:
        owner = facts.method_of[i]
        declared = {c for at, mask in facts.locals_.get(owner, {}).get(t.low, ()) if at <= i for c in mask}
        if t.low in facts.module_vars:
            by_side, by_branch = facts.module_vars[t.low]
            declared.update(by_side.difference(facts.without_module_vars.get(owner, ())))
            declared.update(by_branch.intersection(facts.with_both_sides.get(owner, ())))
        if declared:
            where = "".join(c for c in where if c not in declared)
    info = ctx_data.values.get(t.low)
    if measured is not None:
        missing = "".join(k for k in where if k not in measured)
        if missing:
            what = "p" if form_property or t.low in THIS_OBJECT else info[1]
            add(t, "B005", _context_message(t.text, what, missing, module=kind), what, missing)
    elif info is not None and t.low not in ABSENT_VALUES:
        _context_rule(add, t, where, info[2], info[1])


def _context_rule(add, t, where, available, kind):
    if not where or available in ("*", ""):
        return
    missing = "".join(c for c in where if c != "K" and not listed_in(available, c))
    if missing:
        add(t, "B005", _context_message(t.text, kind, missing), kind, missing)


def _context_message(name: str, kind: str, missing: str, *, module: ModuleKind | None = None) -> str:
    if kind == "p" and name.lower() in FORM_CONTEXT_VALUES:
        return (f"свойства «{name}» нет в контексте «{_ctx_text(missing, syntax=True)}» — "
                f"1С: «Переменная не определена ({name})»")
    data = platform_context()
    if (module and module.measured_values or name.lower() in ABSENT_VALUES) and kind in ("p", "e") and (
            measured := common_value_modes().get(name.lower())) is not None:
        what = "перечисления" if kind == "e" else "свойства"
        return (f"{what} «{name}» нет в контексте «{_ctx_text(missing, syntax=True)}» — "
                f"1С: «Переменная не определена ({name})»"
                + (f". Доступно в общем модуле: {_ctx_text(measured, syntax=True)}"
                   if measured and module and module.common else ""))
    if kind == "t":
        what, available, onec_text = "типа", data.types[name.lower()][1], f"Тип не определен ({name})"
    elif kind == "m":
        what, available = "метода", data.methods[name.lower()][1]
        onec_text = f"Процедура или функция с указанным именем не определена ({name})"
    else:
        what = "перечисления" if kind == "e" else "свойства"
        available, onec_text = data.values[name.lower()][2], f"Переменная не определена ({name})"
    return (f"{what} «{name}» нет в контексте «{_ctx_text(missing)}» — 1С: «{onec_text}»; "
            f"доступен: {_ctx_text(available) or 'только веб-клиент и мобильные'}")


def _method_name_rule(t: Tok, func: bool, where: str | None, header_views: str | None, ctx_data, signatures) -> str | None:
    if not header_views:
        return None
    if t.low in EXPRESSION_ONLY_CALLS:
        return (f"«{t.text}» — встроенная функция языка, своим методом так назвать нельзя — 1С: «Ожидается имя "
                f"{'функции' if func else 'процедуры'}»")
    info = ctx_data.methods.get(t.low)
    if info is None or not where or t.low not in signatures:
        return None
    where = "".join("U" if k in U_SIDES else k for k in where)
    clash = "".join(c for c in where if declaration_conflict(info[1], c) or extra_declaration_conflict(info[0], c))
    if not clash:
        return None
    return (f"«{t.text}» — метод глобального контекста в «{_ctx_text(clash, syntax=True)}», своим методом там так назвать нельзя — "
            f"1С: «Процедура или функция с указанным именем уже определена ({t.text})»")


def _operand_end(t: Tok | None, before: Tok | None = None) -> bool:
    if t is None:
        return False
    if t.kind in ("number", "string", "date"):
        return True
    if t.kind == "ident":
        return t.low not in KEYWORDS or t.low in LITERAL_WORDS or before is not None and before.text == "."
    return t.text in (")", "]")


def _rethrow_outside_handler(toks: list[Tok], stmt_start: list[bool], views: list[str], certain: list[str],
                             pre_at: dict[int, list[str]]) -> list[int]:
    bad: list[int] = []
    stack: list[str] = []
    broken = False
    branches: list[tuple[list[str], list[list[str]], bool]] = []  # (стек на #Если, стеки в конце веток, есть #Иначе)
    for i, t in enumerate(toks):
        for branch in pre_at.get(i, ()):
            if branch == "if":
                branches.append((list(stack), [], False))
            elif branch in ("elif", "else") and branches:
                start, ends, has_else = branches[-1]
                ends.append(stack)
                branches[-1] = (start, ends, has_else or branch == "else")
                stack = list(start)
            elif branch == "endif" and branches:
                start, ends, has_else = branches.pop()
                ends = [*ends, stack] + ([] if has_else else [start])
                if any(e != ends[0] for e in ends):
                    broken = True
                stack = list(ends[0])
        if t.kind != "ident" or (i and toks[i - 1].text == "."):
            continue
        if t.low in METHOD_WORDS and stmt_start[i] or t.low in END_METHOD:
            stack, broken = [], False
        elif t.low in TRY_WORDS:
            stack.append("try")
        elif t.low in CATCH_WORDS:
            if stack and stack[-1] == "try":
                stack[-1] = "catch"
            else:
                broken = True
        elif t.low in END_TRY:
            if stack:
                stack.pop()
            else:
                broken = True
        elif t.low in RAISE_WORDS and stmt_start[i] and not broken and (not stack or stack[-1] != "catch"):
            # В резервном потоке и сам оператор, и его продолжение должны быть достоверны в одном виде.
            for mode in certain[i] if pre_at else ("",):
                k = _next_in_view(views, i + 1, mode) if mode else i + 1
                if mode and k < len(toks) and mode not in certain[k]:
                    continue
                if k == len(toks) or toks[k].text == ";" or toks[k].low in BLOCK_END:
                    bad.append(i)
                    break
    return bad


def _jump_rules(toks: list[Tok], stmt_start: list[bool], pre_at: dict[int, list[str]],
                method_of: list[int], method_word: list[str]) -> list[tuple[int, str]]:
    bad: list[tuple[int, str]] = []
    n = len(toks)
    depth, broken, method = 0, False, -1
    branches: list[tuple[int, list[int], bool]] = []  # (глубина на #Если, глубины в конце веток, есть #Иначе)
    for i, t in enumerate(toks):
        for branch in pre_at.get(i, ()):
            if branch == "if":
                branches.append((depth, [], False))
            elif branch in ("elif", "else") and branches:
                start, ends, has_else = branches[-1]
                ends.append(depth)
                branches[-1] = (start, ends, has_else or branch == "else")
                depth = start
            elif branch == "endif" and branches:
                start, ends, has_else = branches.pop()
                ends.append(depth)
                if not has_else:
                    ends.append(start)  # без #Иначе существует путь мимо цикла в ветке
                if any(e != ends[0] for e in ends):
                    broken = True
                depth = ends[0]
        if method_of[i] != method:
            method, depth, broken = method_of[i], 0, False
        if t.kind != "ident" or (i and toks[i - 1].text == "."):
            continue
        if t.low in LOOP_WORDS:
            depth += 1
        elif t.low in END_LOOP:
            depth -= 1
            if depth < 0:
                depth, broken = 0, True
        elif not stmt_start[i]:
            continue
        elif t.low in JUMP_WORDS and depth == 0 and not broken:
            bad.append((i, (f"«{t.text}» вне цикла — 1С: «Оператор {JUMP_WORDS[t.low]} может употребляться только "
                           "внутри цикла»")))
        elif t.low in RETURN_WORDS:
            if method < 0:
                bad.append((i, (f"«{t.text}» в теле модуля — 1С: «Оператор Возврат (Return) не может употребляться вне "
                               "процедуры или функции»")))
                continue
            k = branch_next(i + 1, n, pre_at)
            if k is None:
                continue
            value = k < n and toks[k].text != ";" and toks[k].low not in BLOCK_END
            func = method_word[method] in ("функция", "function")
            if func and not value:
                bad.append((i, f"«{t.text}» без значения в функции — 1С: «Ожидается выражение»"))
            elif value and not func:
                bad.append((i, f"«{t.text}» со значением в процедуре — 1С: «Процедура не может возвращать значение»"))
    return bad


def _signature_rule(add, t: Tok, i: int, sig: tuple[str, int, int, bool], statement: bool, toks: list[Tok],
                    group: _Group) -> None:
    name, lo, hi, func = sig
    if group.end is None:
        return
    branches = group.branches
    count = 0 if group.end == i + 2 else group.commas + 1
    if lo == hi == 1 and count > 1 and toks[i + 2].text == "," and builtin_rejects_skip(t.low, first=True, count=count):
        return
    _check_signature(add, t, sig, statement, count, branches)


def _check_signature(add, t, sig, statement, count, branches):
    name, lo, hi, func = sig
    if name == "Дата" and count not in DATE_ARITIES and not branches:
        add(t, "B017", f"Дата: аргументов {count}, нужно 1, 3 или 6 — 1С: «Ожидается символ ','»")
        return
    expect = f"{lo}" if lo == hi else f"от {lo}" if hi == MANY_ARGS else f"{lo}–{hi}"
    builtin = t.low in BUILTIN_EXPRESSION_ONLY  # у встроенных функций языка 1С говорит «Ожидается выражение» и т. п.
    if (count < lo or count > hi) and not branches:
        onec = "Недостаточно фактических параметров" if count < lo else "Слишком много фактических параметров"
        add(t, "B017", f"{name}: аргументов {count}, нужно {expect} — 1С: «{onec} ({t.text})»" + (
            " (у встроенной функции — ошибка разбора вызова)" if builtin else ""))
    if not func and not statement:
        add(t, "B017", f"{name} — процедура, значения не возвращает — 1С: «Обращение к процедуре как к функции "
                       f"({t.text})»; вызывать отдельным оператором")


def check_file(path: str | Path, kind: ModuleKind | None = None, *, config: ModuleContext | None = None,
               queries: bool = False, query_style: bool = False, env=None) -> list[Diagnostic]:
    return check(read_source(path), path, kind, config=config, queries=queries, query_style=query_style, env=env)
