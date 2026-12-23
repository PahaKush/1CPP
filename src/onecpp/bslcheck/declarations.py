# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Объявления BSL по проекциям токенов, позиции Перем и арность особых форм."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..bsl_lexer import ASYNC_WORDS, END_METHOD, METHOD_WORDS, Tok
from ..bsl_views import uniform_views
from ..context import ModuleKind
from ..errors import raise_arity_error
from ..signatures import COLLECTION_CONSTRUCTORS

VAR_WORDS = {"перем", "var"}
NEW_WORDS = {"новый", "new"}
TRY_WORDS = {"попытка", "try"}
CATCH_WORDS = {"исключение", "except"}
END_TRY = {"конецпопытки", "endtry"}
RAISE_WORDS = {"вызватьисключение", "raise"}
# после повторного ВызватьИсключение — «;» или конец блока
BLOCK_END = END_TRY | CATCH_WORDS | END_METHOD | {"конецесли", "endif", "иначе", "else", "иначеесли", "elsif",
                                                   "конеццикла", "enddo"}
ONLY_METHODS = "Данный модуль может содержать только определения процедур и функций"
VAR_PLACE = "Объявления переменных должны быть расположены в начале модуля, процедуры или функции"


def _identity_index(i: int) -> int:
    return i


def _var_view(toks: list[Tok], j: int, live: Callable[[int], int] = _identity_index):
    """Имена и Экспорт в одном виде компиляции, затем позиция за списком."""
    names = []
    j = live(j)
    while j < len(toks) and toks[j].kind == "ident":
        name = j
        j = live(j + 1)
        export = j if j < len(toks) and toks[j].low in ("экспорт", "export") else None
        names.append((name, export))
        if export is not None:
            j = live(j + 1)
        if j >= len(toks) or toks[j].text != ",":
            break
        j = live(j + 1)
    return names, j


def _next_in_view(views: list[str], i: int, mode: str) -> int:
    while i < len(views) and mode not in views[i]:
        i += 1
    return i


def _var_names(toks: list[Tok], views: list[str], start: int, conditional: bool):
    """Объявления Перем с масками веток, включая списки с альтернативными именами и Экспорт."""
    outer = views[start]
    names, end = _var_view(toks, start + 1)
    if not conditional or uniform_views(views, start + 1, end + 1, outer):
        return [(name, export, outer) for name, export in names]
    variants: dict[tuple[int, int | None], str] = {}
    for mode in outer:
        names, _ = _var_view(toks, start + 1, lambda i, mode=mode: _next_in_view(views, i, mode))
        for pair in names:
            variants[pair] = variants.get(pair, "") + mode
    return [(name, export, mask) for (name, export), mask in sorted(variants.items(), key=lambda item: item[0][0])]


def _placement(t: Tok, i: int, in_method: int, pm: str | None, kind: ModuleKind, no_context_var: bool, nx: str,
               body_pm: dict[int, set[str]], methods_pm: set[str], misplaced_var: list[int],
               only_methods: list[tuple[int, str]], late_methods: list[int]) -> None:
    if pm == "":
        return
    if in_method >= 0:
        if t.low in VAR_WORDS:
            if pm is not None and set(pm) & body_pm.get(in_method, set()):
                misplaced_var.append(i)
        elif t.low not in BLOCK_END and pm is not None:
            body_pm.setdefault(in_method, set()).update(pm)
    elif t.low in METHOD_WORDS or t.low in ASYNC_WORDS and nx in METHOD_WORDS:
        if pm is not None:
            if t.low in METHOD_WORDS and set(pm) & body_pm.get(-1, set()):
                late_methods.append(i)
            methods_pm.update(pm)
    elif t.low in VAR_WORDS:
        if kind.command and no_context_var:
            return
        if kind.methods_only or kind.directives and no_context_var:
            only_methods.append((i, ONLY_METHODS))
        elif pm is not None and set(pm) & (methods_pm | body_pm.get(-1, set())):
            misplaced_var.append(i)
    elif t.low not in BLOCK_END:
        if kind.methods_only:
            only_methods.append((i, "Обнаружено логическое завершение исходного текста модуля"))
        elif pm is not None:
            body_pm.setdefault(-1, set()).update(pm)


def _declaration_modes(base: str | None, pm: str | None) -> str | None:
    if base is None or pm is None:
        return pm
    return "".join(c for c in base if c in pm)


def _masks_meet(a: str | None, b: str | None) -> bool:
    """Компилируются ли два места в одном виде: маски видов пересекаются (неизвестная — не знаем: нет)."""
    return a is not None and b is not None and bool(set(a) & set(b))


CONSTANT_WORDS = frozenset(("неопределено", "undefined", "null", "истина", "true", "ложь", "false"))
NOT_CONSTANT_1C = "«Ожидается константа типа Число, Строка, Дата или Булево»"


def _default_value_rule(toks: list[Tok], j: int, n: int) -> tuple[Tok, str] | None:
    if j >= n:
        return None
    t = toks[j]
    if t.text in ("-", "+"):
        last = j + 1
        if last >= n:
            return None
        e = toks[last]
        if e.kind in ("string", "date"):
            return e, (f"знак перед {'строкой' if e.kind == 'string' else 'датой'} в значении по умолчанию — 1С: "
                       "«Ожидается числовая константа»")
        if not (e.kind == "number" or e.kind == "ident" and e.low in CONSTANT_WORDS):
            return e, f"значение по умолчанию {t.text}{e.text} — не константа — 1С: {NOT_CONSTANT_1C}"
    elif t.kind in ("number", "date", "string") or (t.kind == "ident" and t.low in CONSTANT_WORDS):
        last = j
        while t.kind == "string" and (k := last + 1) < n and toks[k].kind == "string":
            last = k
    else:
        return t, (f"значение по умолчанию {t.text} — не константа — 1С: {NOT_CONSTANT_1C}; можно число, строку, "
                   "дату, Истина, Ложь, Неопределено, NULL")
    if (k := last + 1) < n and toks[k].text not in (",", ")"):
        end = toks[last]
        lines = end.text.split("\n")
        at = Tok("op", toks[k].text, end.line + len(lines) - 1,
                 (end.col if len(lines) == 1 else 1) + len(lines[-1]))
        return at, "выражение в значении по умолчанию — 1С: «Ожидается символ ')'»; нужна одна константа"
    return None


@dataclass
class _Header:
    end: int
    name: int
    params: dict[int, str]
    defaults: list[tuple[Tok, str]]
    missing_params: list[int]
    scopes: set[tuple[str, bool]] = field(default_factory=set)

    def signature(self, toks: list[Tok], is_function: bool) -> tuple[str, int, int, bool] | None:
        """Для однозначной проекции заголовка. Обязательны все позиции до последней без умолчания."""
        if self.defaults or self.missing_params or self.end <= self.name + 2:
            return None
        last = self.end - 1
        if toks[last].low in ("экспорт", "export"):
            last -= 1
        if toks[last].text != ")":
            return None
        required = max((i for i, j in enumerate(self.params, 1) if toks[j + 1].text != "="), default=0)
        return toks[self.name].text, required, len(self.params), is_function


def _header_view(toks: list[Tok], name: int, live: Callable[[int], int] = _identity_index):
    """Список параметров как его видит один вид компиляции, с исходными позициями токенов."""
    n = len(toks)
    j = live(name + 1)
    if j >= n or toks[j].text != "(":
        return name + 1, j, [], None, []
    params, defaults, indexes, missing = [], [], [], []
    depth, need_param, by_val = 0, True, False
    end = j + 1
    j = live(end)
    while j < n:
        u = toks[j]
        if u.text == ";":
            break
        if u.low in END_METHOD and indexes and toks[indexes[-1]].line < u.line:
            following = live(j + 1)
            if not (depth == 0 and need_param and following < n and toks[following].text in ("=", ",", ")")):
                break  # незакрытый заголовок не должен захватить конец метода
        indexes.append(j)
        end = j + 1
        if u.text == ")" and depth == 0:
            if need_param and by_val:
                missing.append(j)
            break
        if u.text in ("(", "["):
            depth += 1
        elif u.text in (")", "]"):
            depth = max(0, depth - 1)
        elif depth == 0:
            if u.text == ",":
                if need_param and by_val:
                    missing.append(j)
                need_param, by_val = True, False
            elif u.text == "=":
                if not need_param:
                    defaults.append(len(indexes))
                elif by_val:
                    missing.append(j)
                    need_param = False
            elif u.kind == "ident" and need_param:
                if u.low in ("знач", "val") and not by_val:
                    by_val = True
                else:
                    params.append(j)
                    need_param = False
        j = live(end)
    after = live(end)
    if after < n and toks[after].low in ("экспорт", "export"):
        end = after + 1
    error = None
    if defaults:
        projected = [toks[i] for i in indexes]
        error = next((e for k in defaults if (e := _default_value_rule(projected, k, len(projected)))), None)
    return end, after, params, error, missing


def _method_header(toks: list[Tok], views: list[str], name: int, outer: str, allowed: str, conditional: bool) -> _Header:
    end, lookahead, params, error, missing = _header_view(toks, name)
    active = "".join(k for k in allowed if k in outer)
    # Обычный заголовок читаем один раз. У альтернатив свои скобки и запятые, включая скобки всего заголовка.
    if not conditional or uniform_views(views, name + 1, lookahead + 1, outer):
        return _Header(end, name, dict.fromkeys(params, active), [error] if error and active else [],
                       missing if active else [])
    if outer:
        end = name + 1
    declared: dict[int, str] = {}
    errors: dict[tuple[int, int, str], Tok] = {}
    missing_params: set[int] = set()
    for mode in outer:
        stop, _, params, error, missing = _header_view(toks, name, lambda i, mode=mode: _next_in_view(views, i, mode))
        end = max(end, stop)
        if mode not in active:
            continue
        for j in params:
            declared[j] = declared.get(j, "") + mode
        missing_params.update(missing)
        if error:
            tok, message = error
            errors[(tok.line, tok.col, message)] = tok
    return _Header(end, name, dict(sorted(declared.items())), [(errors[key], key[2]) for key in sorted(errors)],
                   sorted(missing_params))


def _declaration_rules(toks: list[Tok], stmt_start: list[bool], views: list[str],
                       modes: list[str | None], method_of: list[int], headers: dict[int, _Header],
                       variables: dict[int, list[tuple[int, int | None, str | None]]],
                       kind: ModuleKind, conditional: bool, conflicts: set[int]) -> list[tuple[Tok, str, str]]:
    out: list[tuple[Tok, str, str]] = []
    n = len(toks)
    methods: dict[str, set[tuple[str, bool]]] = {}
    declared: dict[int, dict[str, list[str | None]]] = {}  # метод -> имя -> маски объявлений

    def args_count(j: int, mode: str) -> tuple[int | None, int, int | None]:
        """Число аргументов с пропусками, конец списка и первый недопустимый для Новый(…) разделитель."""
        if j == n or toks[j].text != "(":
            return 0, j, None
        depth, commas, empty = 0, 0, True
        bad = None
        while j < n:
            u = toks[j]
            if u.text in ("(", "["):
                depth += 1
                if depth > 1:
                    empty = False
            elif u.text in (")", "]"):
                depth -= 1
                if depth == 0:
                    count = commas + 1 if commas or not empty else 0
                    return count, j, j if empty and bad is None else bad
            elif u.text == ";":
                break
            elif depth == 1 and u.text == ",":
                if bad is None and (empty or commas):
                    bad = j
                commas += 1
                empty = True
            elif depth >= 1:
                empty = False
            j = _next_in_view(views, j + 1, mode) if mode else j + 1
        return None, j, None

    def arity_issue(i: int, constructor: bool, mode: str) -> tuple[tuple[int, str] | None, int]:
        j = _next_in_view(views, i + 1, mode) if mode else i + 1
        if constructor:
            if j < n and toks[j].text == "(":
                _, end, bad = args_count(j, mode)
                return (None if bad is None else (bad, "Новый(…) ожидает одно или два выражения без пропусков")), end
            if j == n or (rule := COLLECTION_CONSTRUCTORS.get(toks[j].low)) is None:
                return None, j
            at = j
            j = _next_in_view(views, j + 1, mode) if mode else j + 1
            count, end, _ = args_count(j, mode)
            return ((at, rule.message) if count is not None and count not in rule.counts else None), end
        if j == n or toks[j].text != "(":
            return None, j
        count, end, _ = args_count(j, mode)
        message = raise_arity_error(count) if count is not None else None
        return ((i, message) if message else None), end

    i = 0
    while i < n:
        t = toks[i]
        if (header := headers.get(i)) is not None:
            u = toks[header.name]
            occupied = methods.setdefault(u.low, set())
            if not occupied.isdisjoint(header.scopes):
                out.append((u, "B020", (f"метод {u.text} уже объявлен — 1С: «Процедура или функция с "
                                        f"указанным именем уже определена ({u.text})»")))
            occupied.update(header.scopes)
            names = declared.setdefault(method_of[header.name], {})
            for j, mask in header.params.items():
                u = toks[j]
                masks = names.setdefault(u.low, [])
                if any(_masks_meet(mask, m) for m in masks):
                    out.append((u, "B020", (f"параметр {u.text} уже объявлен — 1С: «Формальный параметр с "
                                            f"указанным именем уже определен ({u.text})»")))
                masks.append(mask)
            out.extend((at, "B022", message) for at, message in header.defaults)
            out.extend((toks[j], "B001", "после Знач — 1С: «Ожидается имя формального параметра»")
                       for j in header.missing_params)
            i = header.end
            continue
        if i in variables and (method_of[i] >= 0 or not kind.methods_only):
            method = method_of[i]
            names = declared.setdefault(method, {})
            for j, export, available in variables[i]:
                u = toks[j]
                mask = None if modes[i] is None or available is None else _declaration_modes(modes[i], available)
                masks = names.setdefault(u.low, [])
                if j in conflicts or any(_masks_meet(mask, m) for m in masks):
                    out.append((u, "B020", (f"переменная {u.text} уже объявлена — 1С: «Переменная с указанным "
                                            f"именем уже определена ({u.text})»")))
                masks.append(mask)
                if export is not None and method >= 0 and _masks_meet(mask, views[export]):
                    out.append((toks[export], "B020", (f"Экспорт у Перем метода — 1С: «Локальная переменная не может "
                                                       f"быть экспортирована ({u.text})»")))
        constructor = t.low in NEW_WORDS and not (i and toks[i - 1].text == ".")
        mask = modes[i]
        if mask and (constructor or t.low in RAISE_WORDS and stmt_start[i]):
            at, end = arity_issue(i, constructor, "")
            if not conditional or uniform_views(views, i + 1, end + 1, views[i]):
                invalid = [] if at is None else [at]
            else:
                invalid = sorted({pos for mode in mask if (pos := arity_issue(i, constructor, mode)[0]) is not None})
            for j, message in invalid:
                out.append((toks[j], "B021", message))
        i += 1
    return out
