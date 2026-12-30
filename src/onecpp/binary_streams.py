# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Потоки с позицией в байтах и буферы фиксированной длины."""

from __future__ import annotations

from decimal import Decimal

from . import runtime as rt
from .file_io import codec, decode, encode
from .storage import current_files
from .streams import PlatformMethods
from .values import BinaryData


def _check_size(value):
    if value > current_files().limits.file_bytes:
        raise rt.EmulatorLimit("Превышен размер буфера или потока ВМ")


def _size(value):
    if not isinstance(value, Decimal) or value < 0:
        raise rt.OneCError("Недопустимый размер")
    _check_size(value)
    return int(value)


def _require(value, cls):
    if not isinstance(value, cls):
        raise rt.OneCError("Несоответствие типов")
    return value


class Buffer(PlatformMethods):
    TYPE = "БуферДвоичныхДанных"
    READ_ONLY = ("Размер", "ТолькоЧтение")
    WRITABLE = ("ПорядокБайтов",)

    def __init__(self, data, order=None):
        if order is not None and rt.type_name(order) != "ПорядокБайтов":
            raise rt.OneCError("Ошибка при вызове конструктора (БуферДвоичныхДанных)",
                               cause=rt.ErrorInfo(rt.parameter_reason(2)))
        if type(data) is not int:
            _check_size(len(data))
        self.data = bytearray(data)
        self.readonly = not self.data
        self.order = order or rt.ENUM_VALUES["ПорядокБайтов"]["LittleEndian"]

    def property_value(self, key):
        if key == "Размер":
            return Decimal(len(self.data))
        if key == "ТолькоЧтение":
            return self.readonly
        if key == "ПорядокБайтов":
            return self.order
        return super().property_value(key)

    def write_property(self, key, value):
        if rt.type_name(value) != "ПорядокБайтов":
            return super().write_property(key, value)
        self.order = value

    def writable(self):
        if self.readonly:
            raise rt.OneCError("Буфер доступен только для чтения")

    def get_element(self, key):
        return Decimal(self.data[rt._index(key, len(self.data))])

    def set_element(self, key, value):
        self.writable()
        pos = rt._index(key, len(self.data))
        if not isinstance(value, Decimal) or not 0 <= value <= 255:
            raise rt.OneCError("Значение байта должно быть в диапазоне от 0 до 255")
        self.data[pos] = int(value)

    def invoke(self, key, args):
        if key == "УстановитьТолькоЧтение":
            self.readonly = True
        elif key == "Скопировать":
            return Buffer(self.data, self.order)
        elif key in ("Получить", "Установить"):
            pos = rt._method_index(args[0], len(self.data), key)
            if key == "Получить":
                return Decimal(self.data[pos])
            self.set_index(Decimal(pos), args[1])
        else:
            return super().invoke(key, args)


class MemoryStream(PlatformMethods):
    TYPE = "ПотокВПамяти"
    READ_ONLY = ("ДоступноЧтение", "ДоступноИзменениеПозиции", "ДоступнаЗапись")

    def __init__(self, source=None):
        store = current_files()
        if source is not None:
            _check_size(len(source))
        self.lease = store.acquire()
        self.pos = 0
        self.readonly = source is not None
        if self.readonly:
            self.TYPE = "Поток"
        self.data = bytearray() if source is None else source

    def check(self, writing=False, *, method=None):
        if self.lease.closed:
            if method:
                raise rt._context_error(method, reason="Ошибка обращения к закрытому потоку")
            raise rt.OneCError("Поток закрыт")
        if writing and self.readonly:
            if method:
                raise rt._context_error(method, reason="Попытка записи в поток не поддерживающий запись")
            raise rt.OneCError("Поток доступен только для чтения")

    def property_value(self, key):
        if key in ("ДоступноЧтение", "ДоступноИзменениеПозиции"):
            return True
        if key == "ДоступнаЗапись":
            return not self.readonly
        return super().property_value(key)

    def _offset(self):
        return self.pos

    def _advance(self, count):
        self.pos += count

    def read(self, count=None):
        self.check()
        start = self._offset()
        end = len(self.data) if count is None else start + count
        data = bytes(self.data[start:end])
        self._advance(len(data))
        return data

    def write(self, data):
        self.check(writing=True)
        if not data:
            return
        start = self._offset()
        end = start + len(data)
        if end > self.lease.store.limits.file_bytes:
            raise rt.EmulatorLimit("Превышен размер потока ВМ")
        if start > len(self.data):
            self.data.extend(bytes(start - len(self.data)))
        self.data[start:end] = data
        self._advance(len(data))

    def _transfer(self, key, args):
        buf, offset, size = args
        if not isinstance(buf, Buffer):
            raise rt._context_error(key, reason=rt.parameter_reason(1))
        if not isinstance(offset, Decimal):
            raise rt._context_error(key, reason=rt.parameter_reason(2))
        start = rt._method_int32(offset, key)
        if start < 0:
            raise rt._context_error(key, reason="Значение индекса выходит за границы диапазона")
        if not isinstance(size, Decimal):
            raise rt._context_error(key, reason=rt.parameter_reason(3))
        if not 0 <= size <= 0xFFFFFFFF or size != int(size):
            raise rt._context_error(key, reason="Недопустимое значение числа")
        count = int(size)
        writing = key == "Записать"
        self.check(writing=writing, method=key)
        if writing:
            if count == 0:
                return None
        else:
            if buf.readonly:
                raise rt._context_error(key, reason="Попытка записи в буфер, открытый только для чтения")
            if count == 0:
                count = len(buf.data) - start
        if start >= len(buf.data) or start + count > len(buf.data):
            raise rt._context_error(key, reason="Переполнение буфера")
        if writing:
            self.write(buf.data[start:start + count])
            return None
        part = self.read(count)
        buf.data[start:start + len(part)] = part
        return Decimal(len(part))

    def invoke(self, key, args):
        if key == "Закрыть":
            self.lease.close()
            self.data = b""
            return None
        if key in ("Прочитать", "Записать"):
            return self._transfer(key, args)
        self.check()
        if key == "ЗакрытьИПолучитьДвоичныеДанные":
            data = BinaryData(bytes(self.data))
            self.invoke("Закрыть", [])
            return data
        if key == "СброситьБуферы":
            return None
        if key == "Размер":
            return Decimal(len(self.data))
        if key == "ТекущаяПозиция":
            return Decimal(self.pos)
        if key == "ПолучитьПотокТолькоДляЧтения":
            return MemoryStream(bytes(self.data))
        if key == "Перейти":
            offset, origin = args
            if not isinstance(origin, rt.EnumValue) or origin.enum != "ПозицияВПотоке":
                raise rt._context_error(key, reason=rt.parameter_reason(2))
            base = {"Начало": 0, "Текущая": self._offset(), "Конец": len(self.data)}[origin.name]
            self.pos = max(0, base + rt._method_int32(offset, key))
            if self.readonly:
                self.pos = min(self.pos, len(self.data))
            return Decimal(self.pos)
        if key == "УстановитьРазмер":
            self.check(writing=True)
            size = _size(args[0])
            del self.data[size:]
            if size > len(self.data):
                self.data.extend(bytes(size - len(self.data)))
            self.pos = min(self.pos, size)
            return None
        return super().invoke(key, args)


def construct(name, args):
    if name == "ПотокВПамяти" and len(args) <= 1:
        if args:
            _size(args[0])  # ёмкость, начальная длина остаётся нулевой
        return MemoryStream()
    if name == "БуферДвоичныхДанных" and 1 <= len(args) <= 2:
        return Buffer(_size(args[0]), *args[1:])
    raise rt.OneCError(f"Конструктор не обнаружен ({name})")


def _to_bytes(text, encoding=None, bom=False):
    return encode(text, codec(encoding), bom=rt.to_bool(bom) if bom is not None else False)


def _from_bytes(data, cls, method, encoding):
    if not isinstance(data, cls):
        raise rt._context_error(method, reason=rt.parameter_reason(1))
    return decode(data.data, codec(encoding, method=method) if encoding is not None else None)


BINARY_FUNCTIONS = {
    "получитьдвоичныеданныеизстроки": lambda text, enc=None, bom=False: BinaryData(_to_bytes(text, enc, bom)),
    "получитьбуфердвоичныхданныхизстроки": lambda text, enc=None, bom=False: Buffer(_to_bytes(text, enc, bom)),
    "получитьстрокуиздвоичныхданных": lambda data, enc=None: _from_bytes(
        data, BinaryData, "ПолучитьСтрокуИзДвоичныхДанных", enc),
    "получитьстрокуизбуферадвоичныхданных": lambda buf, enc=None: _from_bytes(
        buf, Buffer, "ПолучитьСтрокуИзБуфераДвоичныхДанных", enc),
    "получитьдвоичныеданныеизбуферадвоичныхданных": lambda buf: BinaryData(bytes(_require(buf, Buffer).data)),
    "получитьбуфердвоичныхданныхиздвоичныхданных": lambda data: Buffer(_require(data, BinaryData).data),
}
