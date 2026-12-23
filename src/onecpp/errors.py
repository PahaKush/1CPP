# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Ошибки компиляции с позицией в исходном тексте."""

from __future__ import annotations

import bisect
from collections.abc import Callable
from functools import lru_cache

DYNAMIC_NEW_ARGS = "Новый(…) требует имя или тип и допускает массив параметров. Пропуски недопустимы"


def raise_arity_error(count: int) -> str | None:
    """В BSL скобки у ВызватьИсключение открывают список аргументов с учётом пропусков."""
    if count == 0:
        return ("Недостаточно фактических параметров. Для повторного вызова исключения "
                "в обработчике уберите пустые скобки")
    if count > 5:
        return ("Слишком много фактических параметров. ВызватьИсключение(…) принимает до пяти "
                "аргументов (текст, категория, код, подробности, причина)")
    return None


class CompileError(Exception):
    """Ошибка разбора или проверки программы на 1C++.

    Хранит строку и колонку (обе с единицы), чтобы ошибку можно было найти
    в большом файле, а не по сквозному смещению символа.
    """

    def __init__(self, message: str, line: int = 0, col: int = 0):
        self.message = message
        self.line = line
        self.col = col
        column = f", колонка {col}" if col else ""
        where = f"строка {line}{column}: " if line else ""
        super().__init__(where + message)


def too_deep(line: int = 0, col: int = 0) -> CompileError:
    """Ошибка вместо RecursionError: разбор, понижение, трансляция и анализатор рекурсивны и на ~110 вложенных
    скобках или ~500 слагаемых в одной сцепке упираются в предел рекурсии Python."""
    return CompileError("слишком глубокая вложенность выражения или блоков — вынесите части в переменные или методы", line, col)


def line_locator(code: str) -> Callable[[int], tuple[int, int]]:
    """Лексер держит таблицу до конца прохода, даже если другие потоки вытеснили её из кэша.

    Первым в ключе идёт id, чтобы на каждом запросе не сравнивать равные копии
    большого файла целиком. Сам текст в ключе не даёт Python переиспользовать его id.
    """
    return _line_locator(id(code), code)


@lru_cache(maxsize=8)
def _line_locator(_identity: int, code: str) -> Callable[[int], tuple[int, int]]:
    found = [0]
    pos = code.find("\n")
    while pos >= 0:
        found.append(pos + 1)
        pos = code.find("\n", pos + 1)
    starts = tuple(found)

    def locate(pos: int) -> tuple[int, int]:
        pos = max(0, pos)
        line = bisect.bisect_right(starts, pos)
        return line, pos - starts[line - 1] + 1

    return locate


def line_col(code: str, pos: int) -> tuple[int, int]:
    """Строка и колонка с единицы для отдельного смещения в тексте."""
    return line_locator(code)(pos)
