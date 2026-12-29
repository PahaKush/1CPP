# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Общий интерфейс чтения и записи данных в строке."""

from functools import cache

from . import runtime as rt
from .platform_data import platform_members


@cache
def stream_types():
    from .json_values import JSONReader, JSONWriter
    from .xml_streams import XMLReader, XMLWriter

    return {cls.TYPE: cls for cls in (JSONReader, JSONWriter, XMLReader, XMLWriter)}


class TextStream(rt.PlatformObject):
    def call(self, name, args, as_func):
        method = platform_members()[self.TYPE].methods.get(name.lower())
        if method is None:
            return super().call(name, args, as_func)
        key, low, high, function = method
        if not low <= len(args) <= high:
            raise rt.OneCError("Недостаточно фактических параметров" if len(args) < low else "Слишком много фактических параметров")
        if as_func and not function:
            raise rt.OneCError(f"Обращение к процедуре объекта как к функции ({name})")
        return self.invoke(key, args)

    def invoke(self, key, args):
        raise rt.EmulatorLimit(f"{self.TYPE}.{key} с такими параметрами эмулятор не поддерживает")

    def get_prop(self, name):
        key = platform_members()[self.TYPE].properties.get(name.lower())
        if key is None:
            return super().get_prop(name)
        return self.property_value(key)

    def property_value(self, key):
        raise rt.EmulatorLimit(f"свойство {self.TYPE}.{key} эмулятор не поддерживает")

    def set_prop(self, name, value):
        key = platform_members()[self.TYPE].properties.get(name.lower())
        if key is None:
            return super().set_prop(name, value)
        raise rt.EmulatorLimit(f"запись {self.TYPE}.{key} эмулятор не поддерживает")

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

    def start(self, option=None):
        if option is not None:
            raise rt._context_error("УстановитьСтроку", reason=rt.parameter_reason(1))
        self.parts = []
        self.stack.clear()
        self.length = 0

    def discard(self):
        self.parts = None
        self.stack.clear()

    def invoke(self, key, args):
        if key == "УстановитьСтроку":
            self.start(*args)
        elif key == "Закрыть":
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
            return super().invoke(key, args)

    def append(self, text):
        length = self.length + rt.utf16_length(text)
        rt.check_length(length, self.TYPE)
        rt.check_collection_work(len(self.parts) + 1, self.TYPE)
        self.parts.append(text)
        self.length = length

    def finish(self):
        pass

    def write(self, key, args):
        return super().invoke(key, args)
