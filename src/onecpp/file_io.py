# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Файлы, каталоги и текст в хранилище ВМ."""

from __future__ import annotations

import codecs
import ntpath
from decimal import Decimal
from functools import partial, wraps

from . import runtime as rt
from .numbers import unsigned_integer
from .storage import TEMP, active_vm, current_files, path_name
from .streams import PlatformMethods
from .values import BinaryData


def string(value):
    if not isinstance(value, str):
        raise rt.OneCError("Ожидается строка")
    return rt.from_utf16(value)


def codec(value, *, method=None):
    if value is None:
        return "utf-8"
    if isinstance(value, rt.EnumValue) and value.enum == "КодировкаТекста":
        value = value.name
    if method and not isinstance(value, str):
        raise rt._context_error(method, reason=rt.parameter_reason(2))
    name = string(value).lower().replace("-", "")
    if name in ("utf8", "utf16", "utf16le"):
        return "utf-8" if name == "utf8" else "utf-16-le"
    if name in ("windows1251", "cp1251", "ansi"):
        return "cp1251"
    if name in ("oem", "ibm866", "cp866"):
        return "cp866"
    raise rt.EmulatorLimit(f"Кодировка {value} не поддерживается ВМ")


_BOM = {"utf-8": codecs.BOM_UTF8, "utf-16-le": codecs.BOM_UTF16_LE}


def encode(text, encoding, *, bom=False):
    if not isinstance(text, str):
        raise rt.OneCError("Ожидается строка")
    if rt.utf16_length(text) > current_files().limits.file_bytes:
        raise rt.EmulatorLimit("Превышен размер файла ВМ")
    try:
        data = (_BOM.get(encoding, b"") if bom else b"") + string(text).encode(encoding)
    except UnicodeError:
        raise rt.OneCError("Ошибка преобразования текста в двоичные данные") from None
    if len(data) > current_files().limits.file_bytes:
        raise rt.EmulatorLimit("Превышен размер файла ВМ")
    return data


def decode(data, encoding=None, *, errors="strict"):
    for name, prefix in _BOM.items():
        if data.startswith(prefix) and encoding in (None, name):
            encoding, data = name, data[len(prefix):]
            break
    try:
        return rt.to_utf16(data.decode(encoding or "utf-8", errors))
    except UnicodeError:
        raise rt.OneCError("Ошибка декодирования текста") from None


def deferred(fn, name=None):
    @wraps(fn)
    def submit(*args):
        return active_vm.get()._queue.defer(name or fn.__name__, partial(fn, *args))
    return submit


def _find(path, mask=None, recursive=False):
    path = string(path)
    if mask is None:
        names = current_files().find(path, None)
        root = ntpath.dirname(path_name(path))
    else:
        names = current_files().find(path, string(mask), rt.to_bool(recursive))
        root = path_name(path)
    # 1С сохраняет написание указанного каталога. Регистр найденной части берётся с диска.
    if root:
        depth = root.count("\\") + 1
        names = [ntpath.join(root, name.split("\\", depth)[-1]) for name in names]
    return rt.Array([File(name) for name in names])


def file_builtins():
    functions = {
        "создатькаталог": lambda path: current_files().mkdir(string(path)),
        "удалитьфайлы": lambda path, mask=None: current_files().remove(string(path), None if mask is None else string(mask)),
        "копироватьфайл": lambda source, target: current_files().copy(string(source), string(target)),
        "переместитьфайл": lambda source, target: current_files().copy(string(source), string(target), move=True),
        "найтифайлы": _find,
        "каталогвременныхфайлов": lambda: TEMP + "\\",
        "получитьимявременногофайла": lambda ext="": rt.to_utf16(current_files().temporary(string(ext))),
    }
    return functions | {name + "асинх": deferred(functions[name], name + "асинх") for name in rt.ASYNC_FILE_NAMES}


class File(PlatformMethods):
    TYPE = "Файл"
    READ_ONLY = ("Имя", "ИмяБезРасширения", "Расширение", "ПолноеИмя", "Путь")

    def __init__(self, path=None):
        self.name = (path_name(path) or ".") if path is not None else ""

    def property_value(self, key):
        folder, name = ntpath.split(self.name)
        stem, ext = ntpath.splitext(name)
        return rt.to_utf16({"ПолноеИмя": self.name, "Имя": name, "Путь": folder + "\\" if folder else "",
                            "ИмяБезРасширения": stem, "Расширение": ext}[key])

    def invoke(self, key, args):
        if key == "ИнициализироватьАсинх":
            return deferred(self.initialize)(args[0])
        method = key.removesuffix("Асинх")
        if method not in ("Существует", "Размер", "ЭтоКаталог", "ЭтоФайл"):
            return super().invoke(key, args)
        if method != key:
            return deferred(self.invoke, key)(method, args)
        fs = current_files()
        kind = fs.kind(self.name) if self.name else None
        if key == "Существует":
            return bool(kind)
        if not kind:
            raise rt._context_error(key, reason=f"Ошибка доступа к файлу: {self.name}")
        if key == "Размер":
            return Decimal(len(fs.read(self.name)))
        return kind == ("dir" if key == "ЭтоКаталог" else "file")

    def initialize(self, path):
        self.name = path_name(string(path)) or "."


class TextFile(PlatformMethods):
    lease = None

    def __init__(self, *args):
        if args:
            try:
                self.open(*args)
            except rt.OneCError as error:
                if isinstance(error.cause, rt.ErrorInfo):
                    raise rt.OneCError(f"Ошибка при вызове конструктора ({self.TYPE})", cause=error.cause) from None
                raise

    def invoke(self, key, args):
        if key == "Открыть":
            return self.open(*args)
        if key == "Закрыть":
            return self.close()
        return self.process(key, *args)

    def check_open(self, key):
        if not self.lease or self.lease.closed:
            raise rt._context_error(key, reason="Файл не открыт.")

    def close(self):
        if self.lease and not self.lease.closed:
            self.lease.close()
            self.finish()

    def finish(self):
        pass


class Reader(TextFile):
    TYPE = "ЧтениеТекста"

    def open(self, path, encoding=None, delimiter=None, line_end=None, exclusive=None):
        self.close()
        path = string(path)
        fs = current_files()
        self.delimiter = rt.present(delimiter) if delimiter is not None else "\n"
        if exclusive is not None:
            _file_flag(exclusive, 5)  # Резервирование пути в снимке ВМ одинаково для обоих режимов.
        separator = "\r\n" if line_end is None else rt.present(line_end)
        text = decode(fs.read(path), codec(encoding, method="Открыть") if encoding is not None else None)
        self.text = text.replace(separator, "\n") if separator else text
        self.pos = 0
        self.lease = fs.acquire(path)

    def process(self, key, *args):
        if key == "Прочитать":
            try:
                count = unsigned_integer(args[0], 64) if args else None
            except (rt.OneCError, ArithmeticError):
                raise rt._context_error(key, reason=rt.parameter_reason(1)) from None
        self.check_open(key)
        if self.pos >= len(self.text):
            return None
        start = self.pos
        if key == "Прочитать":
            self.pos = len(self.text) if count is None else min(start + count, len(self.text))
            return self.text[start:self.pos]
        separator = (rt.present(args[0]) if args else "") or self.delimiter
        end = self.text.find(separator, start) if separator else -1
        if end == -1:
            self.pos = len(self.text)
            return self.text[start:]
        self.pos = end + len(separator)
        return self.text[start:end]


def _file_flag(value, index):
    try:
        return rt.to_bool(value)
    except rt.OneCError:
        raise rt._context_error("Открыть", reason=rt.parameter_reason(index)) from None


class Writer(TextFile):
    TYPE = "ЗаписьТекста"

    def open(self, path, encoding=None, delimiter=None, append=False, line_end=None):
        self.close()
        self.path = string(path)
        self.encoding = codec(encoding, method="Открыть")
        self.delimiter = "\n" if delimiter is None else rt.present(delimiter)
        self.line_end = "\r\n" if line_end is None else rt.present(line_end)
        append = append is not None and _file_flag(append, 4)
        fs = current_files()
        old = fs.read(self.path) if append and fs.kind(self.path) == "file" else b""
        self.data = bytearray(old or _BOM.get(self.encoding, b""))
        self.lease = fs.acquire(self.path, writing=True)

    def process(self, key, text, separator=None):
        self.check_open(key)
        if not isinstance(text, str):
            raise rt._context_error(key)
        if key == "ЗаписатьСтроку":
            if separator is not None and not isinstance(separator, str):
                raise rt._context_error(key)
            text += self.delimiter if separator is None else separator
        limit = self.lease.store.limits.file_bytes
        if len(text) + text.count("\n") * (len(self.line_end) - 1) > limit:
            raise rt.EmulatorLimit("Превышен размер файла ВМ")
        data = encode(text.replace("\n", self.line_end), self.encoding)
        if len(self.data) + len(data) > limit:
            raise rt.EmulatorLimit("Превышен размер файла ВМ")
        self.data.extend(data)

    def finish(self):
        try:
            self.lease.store.write(self.path, bytes(self.data))
        finally:
            self.data.clear()


def write_binary(data, target=None):
    from .binary_streams import MemoryStream

    if isinstance(target, MemoryStream):
        return target.write(data)
    if target is None:
        raise rt.EmulatorLimit("Для записи двоичных данных требуется путь или поток")
    current_files().write(string(target), data)


def construct(name, args):
    if name == "Файл" and len(args) <= 1:
        return File(string(args[0]) if args else None)
    if name == "ДвоичныеДанные" and len(args) == 1:
        return BinaryData(current_files().read(string(args[0])))
    if name in ("ЗаписьТекста", "ЧтениеТекста") and len(args) <= 5:
        return (Writer if name == "ЗаписьТекста" else Reader)(*args)
    raise rt.OneCError(f"Конструктор не обнаружен ({name})")
