# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Постоянный текст запроса 1С. Ограниченные проверки без выполнения запроса."""

import re
from collections import Counter
from dataclasses import dataclass, field

from .errors import line_locator
from .metadata_types import QUERY_FOLDERS, QUERY_STANDARD
from .spelling import unique_spelling

_TOKEN = re.compile(r'//[^\r\n]*|"(?:[^"]|"")*"|&\w+|\d+\.\d+|\w+|[^\s]', re.UNICODE)
_ALIAS = {"select": "выбрать", "from": "из", "as": "как", "into": "поместить", "drop": "уничтожить",
          "where": "где", "group": "сгруппировать", "by": "по", "having": "имеющие", "order": "упорядочить",
          "distinct": "различные", "allowed": "разрешенные", "top": "первые", "union": "объединить",
          "totals": "итоги", "index": "индексировать", "for": "для",
          "left": "левое", "right": "правое", "join": "соединение", "on": "по", "inner": "внутреннее"}
_END = {"из", "поместить", "где", "сгруппировать", "имеющие", "упорядочить", "итоги", "объединить", "индексировать", "для"}
_JOIN = {"соединение", "левое", "правое", "внутреннее", "полное", "full", "outer", "внешнее"}
_LOGICAL = {"и", "and", "или", "or"}
_GROUP_START = {"где", "по", "("} | _LOGICAL
_OPERAND_START = _GROUP_START | {"не", "not", "когда", "when", "тогда", "then", "иначе", "else"}
_LITERALS = {"истина", "ложь", "null", "true", "false", "неопределено", "undefined"}
_TABLE_KEYWORDS = (set(_ALIAS.values()) | _JOIN | _LOGICAL | _LITERALS
                   | {"выбор", "case", "когда", "when", "тогда", "then", "иначе", "else", "конец", "end",
                      "в", "in", "не", "not", "все", "all"})


_PERIODS = {
    "секунда": "second", "минута": "minute", "час": "hour", "день": "day", "неделя": "week",
    "декада": "tendays", "месяц": "month", "квартал": "quarter", "полугодие": "halfyear", "год": "year",
}
_AUTO_FIELDS = {"период" + ru for ru in _PERIODS} | {en + "period" for en in _PERIODS.values()}
_PERIOD = {"период", "period"}
_RECORDER = {"регистратор", "recorder"}
_LINE = {"номерстроки", "linenumber"}


class _Word(str):
    """Нормализованное слово со смещением до перевода английских ключевых слов."""

    __slots__ = ("offset",)

    def __new__(cls, value, offset=0):
        word = super().__new__(cls, value)
        word.offset = offset
        return word


@dataclass(frozen=True)
class Projection:
    russian: frozenset[str]
    english: frozenset[str]

    def names(self, variant=None):
        if variant == "Russian":
            return self.russian
        if variant == "English":
            return self.english
        return self.russian | self.english


@dataclass
class Statement:
    tokens: list[str]  # Пусто, если разбор оператора прерван.
    columns: Projection | None = None
    create: str = ""
    drop: str = ""
    sources: set[str] = field(default_factory=set)


def _name_position(tokens, i):
    # Имя может быть с обеих сторон точки, в том числе в Итоги.Код и Т.Как.
    return (i > 0 and tokens[i - 1] == "." or i + 1 < len(tokens) and tokens[i + 1] == "."
            or i > 0 and tokens[i - 1] == "как" and (i < 2 or tokens[i - 2] != "."))


def _normalize(tokens):
    # Переводим только ключевые слова. Для T.From и AS Totals сохраняем имя.
    for i, t in enumerate(tokens):
        if t in _ALIAS and not _name_position(tokens, i):
            tokens[i] = _ALIAS[t]


def _keyword(tokens, i):
    return "" if _name_position(tokens, i) else tokens[i]


def _position(tokens, key):
    return next((i for i, t in enumerate(tokens) if t == key and not _name_position(tokens, i)), len(tokens))


def _path(tokens):
    return bool(tokens) and all(t.isidentifier() if i % 2 == 0 else t == "." for i, t in enumerate(tokens))


def _projection_sources(tokens):
    """Префиксы источников первого ВЫБРАТЬ без вложенных списков полей."""
    tokens = tokens[:_position(tokens, "объединить")]
    prefixes = {}
    starts = list(_source_starts(tokens))
    for start in starts:
        if start >= len(tokens):
            continue
        path, prefix, _ = _source(tokens, start, {})
        names = {prefix} if prefix else set()
        if len(starts) == 1:
            names.add(())
        folder = QUERY_FOLDERS.get(path[0]) if len(path) >= 2 else None
        # В табличной части первая Ссылка ведёт к владельцу и не входит в имя поля.
        if len(path) == 3 and folder in ("Catalogs", "Documents") and path[2] not in ("изменения", "changes"):
            for prefix in names:
                for ref in ("ссылка", "ref"):
                    prefixes[prefix + (ref,)] = folder
            folder = "TabularSection"
        prefixes.update(dict.fromkeys(names, folder))
    return prefixes


def _field_prefix(path, prefixes):
    """Имя источника занимает начало пути. Хотя бы один сегмент остаётся полем."""
    return max((p for p in prefixes if len(p) < len(path) and path[:len(p)] == p), key=len, default=())


def _field_names(path, prefixes):
    prefix = _field_prefix(path, prefixes)
    fields = QUERY_STANDARD.get(prefixes.get(prefix), {})
    pairs = [fields.get(t, (t, t)) for t in path[len(prefix):]]
    return "".join(p[0] for p in pairs), "".join(p[1] for p in pairs)


def _column_names(aliases, automatic, language):
    # Явные псевдонимы зарезервированы даже справа от поля без псевдонима.
    columns = aliases.copy()
    suffixes = {}
    for pair in automatic:
        base = pair[language]
        index = suffixes.get(base, 0)
        name = base if not index else f"{base}{index}"
        while name in columns:
            index += 1
            name = f"{base}{index}"
        suffixes[base] = index + 1
        columns.add(name)
    return frozenset(columns)


def _literal(token):
    return token in _LITERALS or token.startswith('"') or token[0].isdigit()


def _fold_cases(part):
    """В списке полей парный ВЫБОР занимает место выражения. Отдельное КОНЕЦ может быть именем."""
    if "выбор" not in part and "case" not in part:
        return part
    result = []
    depth = 0
    for i, token in enumerate(part):
        word = _keyword(part, i)
        if word in ("выбор", "case") and i + 1 < len(part) and part[i + 1] in ("когда", "when"):
            depth += 1
        elif depth and word in ("конец", "end"):
            depth -= 1
            if not depth:
                result.append("(case)")
        elif not depth:
            result.append(token)
    return [] if depth else result


def _column(part):
    """Отделяем псевдоним до проверки поля. В НЕ Поле второй токен не псевдоним."""
    part = _fold_cases(part)
    negated = len(part) > 1 and part[0] in ("не", "not") and part[1] != "."
    if negated:
        part = part[1:]
    alias = None
    if len(part) >= 2 and part[-1].isidentifier():
        prev = part[-2]
        if prev == "как":
            part, alias = part[:-2], part[-1]
        elif (prev in ("()", "(case)") or _literal(prev) or prev.startswith("&") or
              prev.isidentifier() and (_path(part[:-1]) or len(part) >= 3 and part[-3] in (".", "+", "-", "*", "/"))):
            part, alias = part[:-1], part[-1]
    return part, alias, negated


def _projection(tokens):
    """Функции могут наследовать имя аргумента. Не угадываем неизвестные имена."""
    aliases = set()
    automatic = []
    prefixes = None
    number = 0
    for item in _projections(tokens):
        part, alias, negated = _column(item)
        if not part or part[-1] == "*":
            return None
        if alias:
            aliases.add(alias)
        elif not negated and _path(part) and part[0] not in _LITERALS:
            if prefixes is None:
                prefixes = _projection_sources(tokens)
            automatic.append(_field_names(tuple(part[::2]), prefixes))
        elif len(part) == 1 and part[0].startswith("&") and not negated:
            automatic.append((part[0][1:], part[0][1:]))
        elif (negated or len(part) == 1 and (_literal(part[0]) or part[0] == "(case)")
              or any(t in {"+", "-", "*", "/", "=", "<", ">"} for t in part)):
            number += 1
            automatic.append((f"поле{number}", f"field{number}"))
        else:
            return None
    return Projection(_column_names(aliases, automatic, 0), _column_names(aliases, automatic, 1))


def top_level(tokens, groups=None):
    """Каждая внешняя пара скобок занимает одну позицию. Параметры источника нужны отдельно."""
    depth = 0
    position = 0
    for i, t in enumerate(tokens):
        if t == "(":
            if depth == 0:
                start = i + 1
            depth += 1
        elif t == ")":
            depth -= 1
            if depth == 0:
                if groups is not None:
                    groups[position] = tokens[start:i]
                yield "()"
                position += 1
        elif not depth:
            yield t
            position += 1


def _source_starts(tokens):
    """Позиции источников. Вложенный список ИЗ не меняет состояние окружающего."""
    in_from = [False]
    for i, t in enumerate(tokens):
        if t == "(":
            in_from.append(False)
        elif t == ")":
            in_from.pop()
        elif _name_position(tokens, i):
            continue
        else:
            if t in _END:
                in_from[-1] = t == "из"
            if t in ("из", "соединение") or (in_from[-1] and t == "," and i + 1 < len(tokens) and tokens[i + 1] not in _JOIN):
                yield i + 1


def _drop_error(tokens):
    if len(tokens) == 1 or not tokens[1].isidentifier() or (
            tokens[1] in _TABLE_KEYWORDS and tokens[2:3] != ["."]):
        return 1, "после УНИЧТОЖИТЬ ожидается имя временной таблицы"
    # 1С ищет А.Б как одно имя, а «А . Б» отвергает на точке.
    for i in range(2, len(tokens)):
        prev, part = tokens[i - 1], tokens[i]
        valid = part.isidentifier() if i % 2 else part == "."
        if not valid or part.offset != prev.offset + len(prev):
            return i, "после имени временной таблицы ожидается конец команды"
    return None


def _missing_name(tokens):
    if tokens[0] == "уничтожить":
        return _drop_error(tokens)
    for i, t in enumerate(tokens):
        if t.startswith("&") and not t[1:].isidentifier():
            return i, "после «&» ожидается имя параметра"
        if t == "поместить" and not _name_position(tokens, i):
            name = tokens[i + 1] if i + 1 < len(tokens) else ""
            if not name.isidentifier() or name in _TABLE_KEYWORDS:
                return i + 1 if name else i, "после ПОМЕСТИТЬ ожидается имя временной таблицы"
    return None


def parse_text(text, report):
    params = set()
    groups = []
    current = []
    openings = []
    for match in _TOKEN.finditer(text):
        t = match[0]
        if t.startswith("//"):
            continue
        if t == '"':
            report("W804", "незакрытая строка в тексте запроса", offset=match.start())
            return None
        if t == "(":
            openings.append(match.start())
        elif t == ")":
            if not openings:
                report("W804", "несогласованные скобки в запросе", offset=match.start())
                return None
            openings.pop()
        if not openings and t == ";":
            groups.append((current, match.start()))
            current = []
        else:
            current.append(match)
    if openings:
        report("W804", "несогласованные скобки в запросе", offset=openings[-1])
        return None
    statements = []
    locate = None
    groups.append((current, len(text)))
    for matches, end in groups:
        if not matches:
            continue
        group = [m[0].lower() for m in matches]
        _normalize(group)
        group = [_Word(t, m.start()) for t, m in zip(group, matches, strict=True)]
        if missing := _missing_name(group):
            i, message = missing
            offset = group[i].offset if i < len(group) else end
            if locate is None:
                locate = line_locator(text)
            line, col = locate(offset)
            report("W804", f"{message} (в запросе строка {line}, колонка {col})", offset=offset)
            # Сохраняем место в пакете, чтобы результатом не стал предыдущий оператор.
            statements.append(Statement([]))
            continue
        params.update(t[1:] for t in group if t.startswith("&"))
        stmt = Statement(group)
        tokens = list(top_level(group))
        if tokens[0] == "уничтожить":
            stmt.drop = "".join(tokens[1:])
        elif tokens[0] == "выбрать":
            stmt.columns = _projection(tokens)
            # Временные таблицы видны и подзапросам. Поля и псевдонимы проверяются на своём уровне.
            for start in _source_starts(group):
                if (start < len(group) and group[start].isidentifier() and group[start + 1:start + 2] != ["."]
                        and group[start] not in {"константы", "constants"}):
                    stmt.sources.add(group[start])
            for i, t in enumerate(tokens):
                following = tokens[i + 1] if i + 1 < len(tokens) else ""
                if _name_position(tokens, i):
                    # После точки допустимы даже слова, запрещённые в явном псевдониме.
                    invalid = i > 0 and tokens[i - 1] == "как" and _ALIAS.get(t, t) in {"из", "поместить", "где", "для", "по"}
                elif t == "поместить":
                    stmt.create = following
                    continue
                else:
                    invalid = (t in {",", "выбрать", "из"} and (following in _END or following in ("", ","))
                               or t == "индексировать" and following == "по" and not stmt.create
                               or t in ("сгрупировать", "сгруппироват", "упорядочит"))
                if invalid:
                    report("W804", f"проверьте синтаксис запроса около «{t}»", offset=t.offset)
                    stmt.columns = None
        else:
            report("W804", f"неизвестное начало запроса «{tokens[0]}»", offset=group[0].offset)
            return None
        statements.append(stmt)
    return (params, statements) if statements else None


def _read_path(tokens, start):
    path = [tokens[start]]
    i = start + 1
    while i + 1 < len(tokens) and tokens[i] == "." and tokens[i + 1].isidentifier():
        path.append(tokens[i + 1])
        i += 2
    return tuple(path), i


def _source(tokens, start, groups):
    """Путь к схеме, видимое имя источника и аргументы виртуальной таблицы."""
    if start >= len(tokens):
        return (), (), None
    if tokens[start] == "()" or tokens[start].startswith("&"):
        path, i, args = (), start + 1, None
    elif tokens[start].isidentifier():
        path, i = _read_path(tokens, start)
        args = groups.get(i)
        i += int(tokens[i:i + 1] == ["()"])
    else:
        return (), (), None
    alias = _source_alias(tokens, i)
    return path, (alias,) if alias else path, args


def _source_alias(tokens, i):
    if tokens[i:i + 1] == ["как"]:
        return tokens[i + 1] if i + 1 < len(tokens) else ""
    stops = _END | _JOIN | {"по"}
    return tokens[i] if i < len(tokens) and tokens[i].isidentifier() and tokens[i] not in stops else ""


def exact_source(text, name):
    """СтрЗаменить чувствительна к регистру и пробелам, а имена источников запроса — нет."""
    matches = [m for m in _TOKEN.finditer(text) if not m[0].startswith("//")]
    tokens = [m[0].lower() for m in matches]
    _normalize(tokens)
    path = tuple(name.lower().split("."))
    found = False
    for start in _source_starts(tokens):
        table, _, _ = _source(tokens, start, {})
        if table == path:
            end = start + 2 * len(table) - 2
            if text[matches[start].start():matches[end].end()] != name:
                return False
            found = True
    return found


def _clause(tokens, key):
    start = _position(tokens, key) + 1
    stop = next((i for i in range(start, len(tokens)) if _keyword(tokens, i) in _END | {"соединение"}), len(tokens))
    return tokens[start:stop]


def _projections(tokens):
    fields = _clause(tokens, "выбрать")
    i = 0
    while i < len(fields) and fields[i] in ("разрешенные", "различные", "первые"):
        i += 2 if fields[i] == "первые" else 1
    for end in range(i, len(fields)):
        if fields[end] == ",":
            yield fields[i:end]
            i = end + 1
    yield fields[i:]


def _projection_names(tokens):
    for item in _projections(tokens):
        part, _, _ = _column(item)
        if len(part) == 1 and part[0].isidentifier() and part[0] not in _LITERALS:
            yield part[0]


def _balance_check(stmt, where, dims, balances, report):
    if not any(t in balances and where[i + 1:i + 3] == ["<", "0"] for i, t in enumerate(where)):
        return
    skip = {"сумма", "sum", "сгруппировать", "итоги", "или", "or", "объединить"}
    if not stmt.columns or any(_keyword(stmt.tokens, i) in skip for i in range(len(stmt.tokens))):
        return
    used = set(stmt.tokens)
    missing = dims - used
    if missing and dims & used:
        report("W808", "проверка дефицита пропускает измерения остатков: " + ", ".join(sorted(missing)))


def _turnover_fields(args):
    """Третий параметр Обороты и ОстаткиИОбороты. Запятые внутри функций не разделяют параметры."""
    argument = 0
    period = []
    for token in top_level(args or ()):
        if token == ",":
            argument += 1
            if argument > 2:
                break
        elif argument == 2:
            period.append(token)
    value = period[0] if len(period) == 1 else None
    if not period or value in _PERIOD:
        return set()
    if value in ("авто", "auto"):
        return _AUTO_FIELDS | _RECORDER | _LINE
    if value in ("запись", "record"):
        return _PERIOD | _RECORDER | _LINE
    if value in ("регистратор", "recorder"):
        return _PERIOD | _RECORDER
    if value in _PERIODS or value in _PERIODS.values():
        return _PERIOD
    # Неизвестный шаг не доказывает отсутствие поля какого-либо из режимов.
    return _AUTO_FIELDS | _PERIOD | _RECORDER | _LINE


def _field_path(tokens, i, prefixes):
    """Источник, полный путь и позиция за полем. После ССЫЛКА идёт имя типа."""
    if i + 2 >= len(tokens) or tokens[i + 1] != "." or not tokens[i].isidentifier():
        return None
    if i and _keyword(tokens, i - 1) in (".", "ссылка", "refs"):
        return None
    path, end = _read_path(tokens, i)
    return _field_prefix(path, prefixes), path, end


def _qualified_fields(tokens, prefixes, starts=()):
    for i in range(len(tokens) - 2):
        if i not in starts and (field := _field_path(tokens, i, prefixes)):
            prefix, path, _ = field
            if prefix:
                yield prefix, path[len(prefix)]


def _compared(tokens, start, end):
    """Поле непосредственно слева или справа от знака сравнения."""
    before = _keyword(tokens, start - 1)
    after = _keyword(tokens, end) if end < len(tokens) else ""
    if before in ("=", "<", ">"):
        return end == len(tokens) or after == ")" or after in _LOGICAL or after in _END or after in _JOIN
    return after in ("=", "<", ">", "в", "in") and before in _OPERAND_START


def _join_usage(tokens, prefixes):
    """Разыменования в ПО и отборы в ГДЕ. Открываем только скобки в начале условия."""
    dereference = False
    filters = []
    levels = []
    clause = ""
    skip = 0
    for i, t in enumerate(tokens):
        if skip:
            skip += (t == "(") - (t == ")")
            continue
        if t == "(":
            if (clause in ("по", "где") and _keyword(tokens, i - 1) in _GROUP_START
                    and tokens[i + 1] != "выбрать"):
                levels.append(len(filters))
            else:
                skip = 1
            continue
        if t == ")":
            levels.pop()
            continue
        word = _keyword(tokens, i)
        if not levels:
            if word in _END or word in _JOIN or t == ",":
                clause = word if word in ("соединение", "где") else ""
            elif clause == "соединение" and word == "по":
                clause = "по"
        if clause == "где" and word in ("или", "or"):
            # Отбор внутри ИЛИ не обязателен. Сохраняем соседние условия через И.
            if not levels:
                filters.clear()
                break
            del filters[levels.pop():]
            skip = 1
            continue
        if clause not in ("по", "где") or not (field := _field_path(tokens, i, prefixes)):
            continue
        prefix, path, end = field
        if prefixes[prefix] > 1:
            continue
        if (levels or clause == "где") and (not prefix or not _compared(tokens, i, end)):
            continue
        if clause == "где":
            filters.append(prefix)
        # В плоском ПО виден путь и в шаблоне с подстановкой вместо имени источника.
        elif len(path) > 2 and path[:-1] != prefix:
            dereference = True
    return dereference, set(filters)


def _filter_names(tokens):
    for i, t in enumerate(tokens[:-1]):
        if (i and tokens[i - 1] in {"где", "имеющие", "и", "или", "and", "or", ","}
                and t.isidentifier() and t not in _LITERALS and tokens[i + 1] in {"=", "<", ">"}):
            yield t


def _unbound_paths(tokens, alias, fields):
    """На верхнем уровне имя перед точкой может быть и полем, например Ссылка.Код."""
    for item in _projections(tokens):
        part, _, _ = _column(item)
        if len(part) >= 3 and _path(part) and len(part) % 2:
            if part[0] != alias and part[0] not in fields:
                yield tuple(part[::2])
    for key in ("где", "имеющие"):
        clause = _clause(tokens, key)
        for i, t in enumerate(clause):
            if t == alias or t in fields or (i and _keyword(clause, i - 1) not in _OPERAND_START | {"=", "<", ">"}):
                continue
            if field := _field_path(clause, i, ()):
                yield field[1]


def _hint(name, candidates):
    match = unique_spelling(name, candidates)
    return f". Возможно, «{match}»?" if match else ""


def _unknown_fields(tokens, single, prefix, references, fields, args, report):
    used = set(references.get(prefix, ()))
    if single:
        used.update(_projection_names(tokens))
        used.update(_filter_names(tokens))
        if len(prefix) == 1 and prefix[0].isidentifier() and "{" not in tokens and "%" not in tokens:
            for path in dict.fromkeys(_unbound_paths(tokens, prefix[0], fields)):
                report("W807", f"в пути {'.'.join(path)} имя {path[0]} не обозначает источник "
                       f"или поле таблицы {prefix[0]}" + _hint(path[0], fields | {prefix[0]}),
                       incomplete=True, offset=path[0].offset)
    if args:
        used.update(_filter_names(list(top_level(args))))
    for name in sorted(used - fields):
        report("W807", f"поля {name} нет в XML источника {'.'.join(prefix)}" + _hint(name, fields),
               offset=name.offset)


def inspect_statement(stmt, lookup, style, report, source_names=None):
    groups = {}
    ts = list(top_level(stmt.tokens, groups))
    if not ts or ts[0] != "выбрать" or _position(ts, "объединить") < len(ts):
        return
    sources = {i: _source(ts, i, groups) for i in _source_starts(ts)}
    prefixes = Counter(prefix for _, prefix, _ in sources.values() if prefix)
    references = {}
    if lookup:
        for prefix, name in _qualified_fields(ts, prefixes, sources):
            references.setdefault(prefix, set()).add(name)
    where = _clause(ts, "где")
    if style:
        where_fields = list(_qualified_fields(where, prefixes)) if lookup else []
        if any(item == ["*"] or item[-2:] == [".", "*"] for item in _projections(ts)):
            report("W905", "перечислите нужные поля вместо выбора всех колонок")
        dereference, filtered_sources = _join_usage(stmt.tokens, prefixes) if "соединение" in ts else (False, set())
        if dereference:
            report("W904", "в условии соединения ПО есть разыменование ссылки")
    single = len(sources) == 1
    for start, (table, prefix, args) in sources.items():
        if style and ts[start - 1] == "соединение":
            if args is not None or ts[start:start + 1] == ["()"]:
                report("W903", "соединение с подзапросом или виртуальной таблицей")
            side = start - 2
            if _keyword(ts, side) in ("внешнее", "outer"):
                side -= 1
            if _keyword(ts, side) == "левое" and prefix in filtered_sources:
                report("W901", f"отбор по {'.'.join(prefix)} в ГДЕ может исключить строки без пары после левого соединения")
        if not lookup or len(table) < 2:
            continue
        schema = lookup(table)
        if schema is False:
            index = 2 if len(table) == 3 and lookup(table[:2]) is not False else 1
            name = table[index]
            names = source_names(table[:index]) if source_names else None
            report("W806", f"проверьте имя таблицы {'.'.join(table)} в конфигурации" + _hint(name, names or ()),
                   source=table, offset=name.offset)
        elif schema:
            fields, dims, balances = schema
            if (len(table) == 3 and table[0] in ("регистрнакопления", "accumulationregister")
                    and table[2] in ("обороты", "turnovers", "остаткииобороты", "balanceandturnovers")):
                fields = fields | _turnover_fields(args)
            _unknown_fields(ts, single, prefix, references, fields, args, report)
            if single and table[-1] in ("остатки", "balance"):
                _balance_check(stmt, where, dims, balances, report)
            if style and args is not None and (
                any(source == prefix and name in dims for source, name in where_fields)
                or single and any(t in dims and not _name_position(where, i) for i, t in enumerate(where))
            ):
                report("W902", "проверьте перенос отбора по измерению в параметры виртуальной таблицы")
