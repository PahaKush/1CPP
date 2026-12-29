# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Разбор записей Формат и НСтр без зависимостей от значений эмулятора."""

from __future__ import annotations

from typing import NamedTuple

_NSTR_WS = " \t\r\n\x0b\x0c\xa0"


class KeyValuesStop(NamedTuple):
    """Где key_values перестал разбирать строку: start — начало записи, которую 1С не разбирает; code — её ключ («» —
    пустая запись); unclosed — значение с незакрытой кавычкой до конца строки (кавычка дважды — кавычка), иначе None."""

    start: int
    code: str
    unclosed: str | None = None


def key_values(text: str, stop: list | None = None) -> list[tuple[str, str]]:
    """«ключ = 'значение'; ключ = значение; …» -> пары по порядку. Значение — в одинарных или двойных кавычках (та же
    кавычка дважды — кавычка, другая — как есть, перевод строки — можно), одно слово без пробелов (ru = а'б — «а'б»)
    или пусто (ЧГ=); после значения — только пробелы до «;»; «;» в конце — сколько угодно. На первой записи, которую
    1С не разбирает (без «=», лишнее после значения, незакрытая кавычка, пустая запись в начале или между «;»), разбор
    кончается. В stop сохраняется KeyValuesStop с причиной остановки. Формат(Ч, "ЧГ=0;;ЧДЦ=2") учитывает только
    ЧГ=0. У НСтр ошибка в непустом ключе может отменить и предыдущие записи (см. localized_entries)."""
    out: list[tuple[str, str]] = []
    i, n = 0, len(text)

    def halt(start: int, code: str, unclosed: str | None = None) -> list[tuple[str, str]]:
        if stop is not None:
            stop.append(KeyValuesStop(start, code, unclosed))
        return out

    while True:
        while i < n and text[i] in _NSTR_WS:
            i += 1
        if i == n:
            return out
        if out and text[i] == ";":
            # Пустая запись допустима только в хвосте. После неё разбор в любом случае кончается.
            j = i + 1
            while j < n and (text[j] == ";" or text[j] in _NSTR_WS):
                j += 1
            return out if j == n else halt(i, "")
        j = i
        while j < n and text[j] not in _NSTR_WS and text[j] not in "=;'\"":
            j += 1
        code = text[i:j]
        while j < n and text[j] in _NSTR_WS:
            j += 1
        if not code or j == n or text[j] != "=":
            return halt(i, code)
        j += 1
        while j < n and text[j] in _NSTR_WS:
            j += 1
        if j < n and text[j] in "'\"":
            quote, parts, j = text[j], [], j + 1
            while True:
                k = text.find(quote, j)
                if k < 0:
                    return halt(i, code, "".join(parts) + text[j:])
                parts.append(text[j:k])
                if k + 1 < n and text[k + 1] == quote:
                    parts.append(quote)
                    j = k + 2
                    continue
                j = k + 1
                break
            value = "".join(parts)
        else:
            k = j
            while k < n and text[k] not in _NSTR_WS and text[k] != ";":
                k += 1
            value, j = text[j:k], k
        while j < n and text[j] in _NSTR_WS:
            j += 1
        if j < n and text[j] != ";":
            return halt(i, code)  # лишнее после значения: эта запись не действует
        out.append((code, value))
        if j == n:
            return out
        i = j + 1


def parse_localized(text: str) -> tuple[dict[str, str], KeyValuesStop | None]:
    """НСтр сохраняет префикс до пустого ключа. Ошибка в записи с ключом отменяет весь результат."""
    stop: list[KeyValuesStop] = []
    pairs = key_values(text, stop)
    if stop and stop[0].code:
        return {}, stop[0]
    entries = {}
    for key, value in pairs:
        entries.setdefault(key.lower(), value)
    return entries, stop[0] if stop else None


def localized_entries(text: str) -> dict[str, str]:
    return parse_localized(text)[0]


def localized_text(text: str, language: str) -> str:
    """Первое значение для выбранного языка, как у НСтр."""
    return localized_entries(text).get(language.lower(), "")
