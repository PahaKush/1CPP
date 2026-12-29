# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Общие ошибки и символы для преобразований значений 1С."""

from __future__ import annotations

import re
from dataclasses import dataclass

NBSP = chr(0xA0)  # неразрывный пробел: разделитель групп разрядов в 1С
_SURROGATE = re.compile("[\ud800-\udfff]")


def from_utf16(s: str) -> str:
    """Пары суррогатов -> символ; одиночный суррогат остаётся как есть."""
    if not _SURROGATE.search(s):
        return s
    return s.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")


WHITESPACE_1C = "".join(chr(c) for c in range(0x10000) if chr(c).isspace()) + "᠎"


_UNKNOWN_CAUSE = object()


class VMError(Exception):
    """Нарушение модели байт-кода (ошибка компилятора)."""


class CallError(Exception):
    """Штатный выход из вызова с ошибкой. Открытые ресурсы доступны коду очистки."""


class OneCError(CallError):
    """Ошибка времени выполнения 1С — её перехватывает Попытка."""

    def __init__(self, message: str, line: int = 0, *, col: int = 0, code="", details="", cause=_UNKNOWN_CAUSE):
        self.col = col
        self.message = message
        self.line = line  # строка исходника 1C++ (LineNum), 0 — неизвестна
        self.code, self.details, self.cause = code, details, cause
        super().__init__(message)

    def info(self) -> ErrorInfo:
        return ErrorInfo(self.message, self.line, self.code, self.details, self.cause, self.col)


class EmulatorLimit(Exception):
    """Предел эмулятора, а не ошибка программы: функции или типа нет в эмуляторе, превышен лимит шагов.
    Попытка его не перехватывает: как OneCError «Процедура или функция с именем Формат не определена» увела
    бы программу в Исключение, хотя в 1С Формат есть."""

    def __init__(self, message: str, line: int = 0, *, col: int = 0):
        self.col = col
        self.message = message
        self.line = line
        super().__init__(message)


@dataclass(eq=False)
class ErrorInfo:
    description: str
    line: int = 0
    code: str = ""
    details: str = ""
    cause: object = None
    col: int = 0

    def error(self) -> OneCError:
        return OneCError(self.description, self.line, col=self.col, code=self.code, details=self.details, cause=self.cause)
