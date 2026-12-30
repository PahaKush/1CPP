# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""1C++ (BSL-Next): C-подобный диалект встроенного языка 1С.

Фазы: лексер -> парсер -> общий проход (semantic) -> бэкенды:
транспилятор в BSL и генератор байт-кода стековой машины; для байт-кода
есть эмулятор (vm), на котором проверяется семантика.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .errors import CompileError

if TYPE_CHECKING:
    from .lexer import tokenize
    from .parser import Parser, parse
    from .transpiler import BSLTranspiler, transpile

__all__ = ["BSLTranspiler", "CompileError", "Parser", "parse", "tokenize", "transpile"]
__version__ = "0.2.0"

_EXPORTS = {"tokenize": "lexer", "Parser": "parser", "parse": "parser",
            "BSLTranspiler": "transpiler", "transpile": "transpiler"}


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("." + module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(globals().keys() | _EXPORTS.keys())
