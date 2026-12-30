# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Ошибки компиляции с позицией в исходном тексте."""

from __future__ import annotations

import bisect
from collections.abc import Callable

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
    """Таблица смещений на время одного разбора. Ссылку на исходный текст не хранит."""
    starts = [0]
    pos = code.find("\n")
    while pos >= 0:
        starts.append(pos + 1)
        pos = code.find("\n", pos + 1)

    def locate(pos: int) -> tuple[int, int]:
        pos = max(0, pos)
        line = bisect.bisect_right(starts, pos)
        return line, pos - starts[line - 1] + 1

    return locate


def line_col(code: str, pos: int) -> tuple[int, int]:
    """Строка и колонка с единицы для отдельного смещения в тексте."""
    return line_locator(code)(pos)
