# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Постоянный текст запроса 1С. Ограниченные проверки без выполнения запроса."""

import re
from dataclasses import dataclass, field

from .metadata_types import QUERY_FOLDERS, QUERY_STANDARD

_TOKEN = re.compile(r'//[^\r\n]*|"(?:[^"]|"")*"|&\w+|\d+\.\d+|\w+|[^\s]', re.UNICODE)
_ALIAS = {"select": "выбрать", "from": "из", "as": "как", "into": "поместить", "drop": "уничтожить",
          "where": "где", "group": "сгруппировать", "by": "по", "having": "имеющие", "order": "упорядочить",
          "distinct": "различные", "allowed": "разрешенные", "top": "первые", "union": "объединить",
          "totals": "итоги", "index": "индексировать", "for": "для",
          "left": "левое", "right": "правое", "join": "соединение", "on": "по", "inner": "внутреннее"}
_END = {"из", "поместить", "где", "сгруппировать", "имеющие", "упорядочить", "итоги", "объединить", "индексировать", "для"}
_JOIN = {"соединение", "левое", "правое", "внутреннее", "полное", "full", "outer", "внешнее"}
_LITERALS = {"истина", "ложь", "null", "true", "false", "неопределено", "undefined"}


_PERIODS = {
    "секунда": "second", "минута": "minute", "час": "hour", "день": "day", "неделя": "week",
    "декада": "tendays", "месяц": "month", "квартал": "quarter", "полугодие": "halfyear", "год": "year",
}
_AUTO_FIELDS = {"период" + ru for ru in _PERIODS} | {en + "period" for en in _PERIODS.values()}
_PERIOD = {"период", "period"}
_RECORDER = {"регистратор", "recorder"}
_LINE = {"номерстроки", "linenumber"}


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
    tokens: list[str]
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


def _column(part):
    """Отделяем псевдоним до проверки поля. В НЕ Поле второй токен не псевдоним."""
    negated = len(part) > 1 and part[0] in ("не", "not") and part[1] != "."
    if negated:
        part = part[1:]
    alias = None
    if len(part) >= 2 and part[-1].isidentifier():
        prev = part[-2]
        if prev == "как":
            part, alias = part[:-2], part[-1]
        elif prev != "." and (prev == "()" or _literal(prev) or prev.startswith("&") or _path(part[:-1])):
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
        elif (negated or len(part) == 1 and _literal(part[0])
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


def parse_text(text, report):
    params = set()
    groups = [[]]
    depth = 0
    for match in _TOKEN.finditer(text):
        t = match[0].lower()
        if t.startswith("//"):
            continue
        if t == '"':
            report("W804", "незакрытая строка в тексте запроса")
            return None
        if t.startswith("&"):
            params.add(t[1:])
        if t == "(":
            depth += 1
        elif t == ")":
            depth -= 1
            if depth < 0:
                break
        if not depth and t == ";":
            groups.append([])
        else:
            groups[-1].append(t)
    if depth:
        report("W804", "несогласованные скобки в запросе")
        return None
    statements = []
    for group in groups:
        if not group:
            continue
        _normalize(group)
        stmt = Statement(group)
        tokens = list(top_level(group))
        if tokens[0] == "уничтожить" and len(tokens) == 2:
            stmt.drop = tokens[1]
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
                    invalid = not following
                else:
                    invalid = (t in {",", "выбрать", "из"} and (following in _END or following in ("", ","))
                               or t == "индексировать" and following == "по" and not stmt.create
                               or t in ("сгрупировать", "сгруппироват", "упорядочит"))
                if invalid:
                    report("W804", f"проверьте синтаксис запроса около «{t}»")
                    stmt.columns = None
        else:
            report("W804", f"неизвестное начало запроса «{tokens[0]}»")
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


def _qualified_fields(tokens, prefixes, starts=()):
    """Источник, первое поле и следующий токен. Пропускаем объявления и имена типов."""
    for i in range(len(tokens) - 2):
        if tokens[i + 1] != "." or i in starts or not tokens[i].isidentifier():
            continue
        if i and _keyword(tokens, i - 1) in (".", "ссылка", "refs"):
            continue
        path, _ = _read_path(tokens, i)
        prefix = _field_prefix(path, prefixes)
        if prefix:
            j = i + 2 * len(prefix)
            yield prefix, tokens[j], tokens[j + 1] if j + 1 < len(tokens) else ""


def _filter_names(tokens):
    for i, t in enumerate(tokens[:-1]):
        if (i and tokens[i - 1] in {"где", "имеющие", "и", "или", "and", "or", ","}
                and t.isidentifier() and t not in _LITERALS and tokens[i + 1] in {"=", "<", ">"}):
            yield t


def _unknown_fields(tokens, single, prefix, references, fields, args, report):
    used = set(references.get(prefix, ()))
    if single:
        used.update(_projection_names(tokens))
        used.update(_filter_names(tokens))
    if args:
        used.update(_filter_names(list(top_level(args))))
    for name in sorted(used - fields):
        report("W807", f"поля {name} нет в XML источника {'.'.join(prefix)}")


def inspect_statement(stmt, lookup, style, report):
    groups = {}
    ts = list(top_level(stmt.tokens, groups))
    if ts[0] != "выбрать" or _position(ts, "объединить") < len(ts):
        return
    sources = {i: _source(ts, i, groups) for i in _source_starts(ts)}
    prefixes = {prefix for _, prefix, _ in sources.values() if prefix}
    references = {}
    if lookup:
        for prefix, name, _ in _qualified_fields(ts, prefixes, sources):
            references.setdefault(prefix, set()).add(name)
    where = _clause(ts, "где")
    if style:
        filters = list(_qualified_fields(where, prefixes))
        projection = _clause(ts, "выбрать")
        if any(t == "*" and (not i or projection[i - 1] in (",", ".", "различные", "разрешенные"))
               for i, t in enumerate(projection)):
            report("W905", "перечислите нужные поля вместо выбора всех колонок")
        joined = on = False
        for i, token in enumerate(ts):
            if _name_position(ts, i):
                continue
            if token in _END or token in ("соединение", ","):
                joined = token == "соединение"
                on = False
            elif joined and token == "по":
                on = True
            if on and token == "." and i and (i < 2 or ts[i - 2] != "."):
                # Идём от первой точки. У источника без псевдонима имя само может содержать точки.
                path, _ = _read_path(ts, i - 1)
                if len(path) > 2 and path[:-1] not in prefixes:
                    report("W904", "в условии соединения ПО есть разыменование ссылки")
                    break
    single = len(sources) == 1
    for start, (table, prefix, args) in sources.items():
        if style and ts[start - 1] == "соединение":
            if args is not None or ts[start:start + 1] == ["()"]:
                report("W903", "соединение с подзапросом или виртуальной таблицей")
            left = "левое" in ts[max(0, start - 3):start - 1]
            if left and not set(where) & {"или", "or"} and any(
                source == prefix and op in ("=", ">", "<", "в", "in") for source, _, op in filters
            ):
                report("W901", f"отбор по {'.'.join(prefix)} в ГДЕ может исключить строки без пары после левого соединения")
        if not lookup or len(table) < 2:
            continue
        schema = lookup(table)
        if schema is False:
            report("W806", f"проверьте имя таблицы {'.'.join(table)} в конфигурации", source=table)
        elif schema:
            fields, dims, balances = schema
            if (len(table) == 3 and table[0] in ("регистрнакопления", "accumulationregister")
                    and table[2] in ("обороты", "turnovers", "остаткииобороты", "balanceandturnovers")):
                fields = fields | _turnover_fields(args)
            _unknown_fields(ts, single, prefix, references, fields, args, report)
            if single and table[-1] in ("остатки", "balance"):
                _balance_check(stmt, where, dims, balances, report)
            if style and args is not None and (
                any(source == prefix and name in dims for source, name, _ in filters)
                or single and any(t in dims and not _name_position(where, i) for i, t in enumerate(where))
            ):
                report("W902", "проверьте перенос отбора по измерению в параметры виртуальной таблицы")
