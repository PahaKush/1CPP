# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Общий интерфейс чтения и записи данных в строке, файле и потоке ВМ."""

from functools import cache

from . import runtime as rt
from .platform_data import platform_members
from .storage import current_files


@cache
def stream_types():
    from .json_values import JSONReader, JSONWriter
    from .xml_streams import XMLReader, XMLWriter

    return {cls.TYPE: cls for cls in (JSONReader, JSONWriter, XMLReader, XMLWriter)}


class PlatformMethods(rt.PlatformObject):
    WRITABLE = ()
    READ_ONLY = ()

    @property
    def FILL_ALIASES(self):
        return platform_members()[self.TYPE].properties

    def props(self):
        return list(self.WRITABLE)

    def source_props(self):
        return [*self.WRITABLE, *self.READ_ONLY]

    def call(self, name, args, as_func):
        method = platform_members()[self.TYPE].methods.get(name.lower())
        if method is None:
            return super().call(name, args, as_func)
        key, low, high, function = method
        rt.check_method_args(name, args, as_func, low, high, function)
        return self.invoke(key, args)

    def invoke(self, key, args):
        raise rt.EmulatorLimit(f"{self.TYPE}.{key} с такими параметрами эмулятор не поддерживает")

    def get_prop(self, name):
        key = self.FILL_ALIASES.get(name.lower())
        if key is None:
            return super().get_prop(name)
        return self.property_value(key)

    def property_value(self, key):
        raise rt.EmulatorLimit(f"свойство {self.TYPE}.{key} эмулятор не поддерживает")

    # Строка всегда называет свойство. У буфера есть ещё числовой индекс байта.
    get_element = rt.PlatformObject.get_index
    set_element = rt.PlatformObject.set_index

    def get_index(self, key):
        if isinstance(key, str):
            return self.get_prop(key)
        return self.get_element(key)

    def set_index(self, key, value):
        if isinstance(key, str):
            return self.set_prop(key, value)
        return self.set_element(key, value)

    def set_prop(self, name, value):
        key = self.FILL_ALIASES.get(name.lower())
        if key is None:
            return super().set_prop(name, value)
        if key in self.READ_ONLY:
            raise rt.OneCError(f"Поле объекта недоступно для записи ({key})", cause=None)
        if key in self.WRITABLE:
            return self.write_property(key, value)
        raise rt.EmulatorLimit(f"запись {self.TYPE}.{key} эмулятор не поддерживает")

    def write_property(self, key, value):
        raise rt.OneCError(f"Ошибка при установке значения атрибута контекста ({key})",
                           cause=rt.ErrorInfo("Несоответствие типов"))

    def fill_prop(self, name, value):
        try:
            self.set_prop(name, value)
        except rt.OneCError:
            reason = f"Ошибка установки значения свойства '{name}'"
            raise rt._context_error("ЗаполнитьЗначенияСвойств", reason=reason) from None


class TextStream(PlatformMethods):
    KEEPS_SKIPPED = True
    lease = None
    target = None
    encoding = None

    def _discard_closed(self):
        if self.lease is not None and self.lease.closed:
            self.release()
            self.discard()

    def discard(self):
        self.process("Закрыть", [])

    def get_prop(self, name):
        self._discard_closed()
        return super().get_prop(name)

    def invoke(self, key, args):
        self._discard_closed()
        if key == "ОткрытьФайл":
            # В этих позициях пустой слот допустим, явное Неопределено — ошибка типа.
            if self.TYPE in ("ЗаписьJSON", "ЧтениеJSON") and len(args) > 1 and args[1] is None:
                raise rt._context_error(key, reason=rt.parameter_reason(2))
            if isinstance(self, TextWriter) and len(args) > 2 and args[2] is None:
                raise rt._context_error(key, reason=rt.parameter_reason(3))
        if any(arg is rt.SKIPPED for arg in args):
            args = [None if arg is rt.SKIPPED else arg for arg in args]
        if key in ("ОткрытьПоток", "ОткрытьФайл"):
            return self.open(key, args)
        if key == "Закрыть":
            return self.close()
        if key == "УстановитьСтроку":
            if isinstance(self, TextWriter):
                self.before_open(key, *args)
                self.start(*args)
            else:
                # Сначала проверить и принять новый источник. При ошибке читатель не теряет прежнюю позицию.
                self.set_text(key, *args)
                if self.lease is not None:
                    self.release()
            return None
        return self.process(key, args)

    def close(self):
        if self.lease is None:
            return self.process("Закрыть", [])
        self.lease.close()  # Освободить путь перед записью в хранилище.
        try:
            result = self.process("Закрыть", [])
            if self.lease.writing:
                self.save(result)
                return ""
            return result
        finally:
            self.release()

    def before_open(self, key, option=None):
        if self.lease is not None:
            self.close()

    def release(self):
        if not self.lease.closed:
            self.lease.close()
        self.lease = self.target = self.encoding = None

    def open_options(self, key, args):
        from .file_io import codec

        value = args[1] if len(args) > 1 else None
        if key == "ОткрытьФайл" and self.TYPE in ("ЗаписьXML", "ЧтениеJSON"):
            if value is not None and not isinstance(value, str):
                raise rt._context_error(key, reason=rt.parameter_reason(2))
        encoding = codec(value, method=key) if value is not None else None
        bom = self.TYPE == "ЗаписьXML"
        if len(args) > 2 and args[2] is not None:
            if not isinstance(args[2], bool):
                raise rt._context_error(key, reason=rt.parameter_reason(3))
            bom = args[2]
        if len(args) > 3 and args[3] is not None:
            raise rt._context_error(key, reason=rt.parameter_reason(4))
        return encoding, bom

    def open(self, key, args):
        from .binary_streams import MemoryStream

        writing = isinstance(self, TextWriter)
        encoding, bom = self.open_options(key, args)
        fs = current_files()
        target = args[0]
        if not isinstance(target, MemoryStream if key == "ОткрытьПоток" else str):
            raise rt._context_error(key, reason=rt.parameter_reason(1))
        if key == "ОткрытьПоток":
            target.check(writing=writing)
            path = None
        else:
            path = target = rt.from_utf16(target)
        self.before_open(key)
        lease = fs.acquire(path, writing=writing)
        try:
            if writing:
                self.start()
            else:
                data = fs.read(path) if path is not None else target.read()
                self.load_source(key, data, encoding)
        except BaseException:
            lease.close()
            raise
        self.lease, self.target, self.encoding = lease, target, encoding or "utf-8"
        self.bom = bom

    def load_source(self, key, data, encoding):
        from .file_io import decode

        self.set_text(key, decode(data, encoding))

    def save(self, text):
        from .file_io import encode

        data = encode(text, self.encoding, bom=self.bom)
        if isinstance(self.target, str):
            self.lease.store.write(self.target, data)
        else:
            self.target.write(data)

    def process(self, key, args):
        return super().invoke(key, args)

    @staticmethod
    def source(key, value):
        if not isinstance(value, str):
            raise rt._context_error(key, reason=rt.parameter_reason(1))
        rt.check_length(rt.utf16_length(value), key)
        return value


class TextWriter(TextStream):
    unopened: str

    def __init__(self):
        self.parts = None
        self.stack = []

    def before_open(self, key, option=None):
        if option is not None:
            raise rt._context_error(key, reason=rt.parameter_reason(1))
        super().before_open(key)

    def start(self, option=None):
        self.parts = []
        self.stack.clear()
        self.length = 0

    def discard(self):
        self.parts = None
        self.stack.clear()

    def process(self, key, args):
        if key == "Закрыть":
            if self.parts is not None:
                try:
                    self.finish()
                    return "".join(self.parts)
                finally:
                    self.discard()
        elif key.startswith("Записать"):
            if self.parts is None:
                raise rt._context_error(key, reason=self.unopened)
            return self.write(key, args)
        else:
            return super().process(key, args)

    def append(self, text):
        length = self.length + rt.utf16_length(text)
        rt.check_length(length, self.TYPE)
        rt.check_collection_work(len(self.parts) + 1, self.TYPE)
        self.parts.append(text)
        self.length = length

    def finish(self):
        pass

    def write(self, key, args):
        return super().process(key, args)
