# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""1C++ (BSL-Next): C-подобный диалект встроенного языка 1С.

Фазы: лексер -> парсер -> общий проход (semantic) -> бэкенды:
транспилятор в BSL и генератор байт-кода стековой машины; для байт-кода
есть эмулятор (vm), на котором проверяется семантика.
"""

from .errors import CompileError
from .lexer import tokenize
from .parser import Parser, parse
from .transpiler import BSLTranspiler, transpile

__all__ = ["BSLTranspiler", "CompileError", "Parser", "parse", "tokenize", "transpile"]
__version__ = "0.1.3"
