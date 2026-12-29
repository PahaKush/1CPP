# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Чтение и запись JSON в памяти по значениям и отдельным событиям."""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from json.decoder import scanstring

from . import runtime as rt
from .streams import TextStream, TextWriter
from .values import FixedArray, FixedStructure

_READ = "ПрочитатьЗначениеJSON"
_WRITE = "ЗаписатьЗначениеJSON"
_SPACE = re.compile(r"[ \r\n\t]*")
_SCALAR = re.compile(r"(true|false|null|-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)(?=$|[ \r\n\t,}\]])")
_LITERALS = {"true": True, "false": False, "null": None}
_ESCAPE = re.compile(r'["\\\x00-\x1f\u2028\u2029]')
_ESCAPED = {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\r": "\\r"}


def _check_depth(depth):
    if depth > 128:
        raise rt.EmulatorLimit("JSON: глубина больше 128 — предел эмулятора")


class _Reader:
    def __init__(self, source):
        self.source = source
        self.pos = self.count = 0

    def peek(self):
        self.pos = _SPACE.match(self.source, self.pos).end()
        return self.source[self.pos:self.pos + 1]

    def string(self):
        # 1С принимает оба ограничителя и переводы строк. Набор escape-последовательностей
        # один и тот же, включая запрет на \'. Сохраняем пары суррогатов в формате ВМ.
        if self.source[self.pos] == '"':
            value, self.pos = scanstring(self.source, self.pos + 1, False)
        else:
            end = self.source.index("'", self.pos + 1)
            body = self.source[self.pos + 1:end]
            body = re.sub(r'\\.|"', lambda m: '\\"' if m[0] == '"' else m[0], body)
            value, consumed = scanstring(body + '"', 0, False)
            if consumed != len(body) + 1:
                raise ValueError
            self.pos = end + 1
        return rt.to_utf16(value)

    def value(self, depth=0):
        _check_depth(depth)
        self.count += 1
        rt.check_collection_work(self.count, _READ)
        ch = self.peek()
        if ch in ('"', "'"):
            return self.string()
        if ch in ("[", "{"):
            is_array = ch == "["
            out = rt.Array() if is_array else rt.Structure()
            self.pos += 1
            while self.peek() != ("]" if is_array else "}"):
                if is_array:
                    out.items.append(self.value(depth + 1))
                else:
                    if self.peek() not in ('"', "'"):
                        raise ValueError
                    key = self.string()
                    if self.peek() != ":":
                        raise ValueError
                    if key != key.strip() or not rt.valid_key(key):
                        raise rt._context_error(_READ, reason=f"Недопустимое имя свойства: '{key}' "
                                                "для чтения JSON в объект Структура")
                    self.pos += 1
                    out.insert(key, self.value(depth + 1))
                # В том числе завершающая запятая и соседние значения без запятой.
                if self.peek() == ",":
                    self.pos += 1
            self.pos += 1
            return out
        return self.scalar()

    def scalar(self):
        match = _SCALAR.match(self.source, self.pos)
        if not match:
            raise ValueError
        self.pos = match.end()
        token = match[1]
        if token in _LITERALS:
            return _LITERALS[token]
        mantissa = re.split("[Ee]", token, maxsplit=1)[0].lstrip("-")
        rt.check_decimal_digits(len(mantissa) - mantissa.count("."), _READ)
        try:
            number = Decimal(token)
        except InvalidOperation:
            # Грамматику уже проверил _SCALAR. Здесь превышен предел показателя Decimal.
            raise rt.EmulatorLimit(f"{_READ}: слишком большой порядок числа") from None
        return rt.bounded_decimal(number, _READ).normalize(rt.EXACT)


_MARKERS = {"[": "НачалоМассива", "]": "КонецМассива", "{": "НачалоОбъекта", "}": "КонецОбъекта"}


class JSONReader(TextStream):
    TYPE = "ЧтениеJSON"
    READ_ONLY = ("ТекущаяСтрока", "ТекущаяПозиция", "ТекущееЗначение", "ТипТекущегоЗначения")

    def __init__(self):
        self.reader = None

    def property_value(self, key):
        if self.reader is None:
            return None
        if key == "ТипТекущегоЗначения":
            return rt.ENUM_VALUES["ТипЗначенияJSON"][self.kind]
        if key == "ТекущаяСтрока":
            return Decimal(self.line)
        if key == "ТекущаяПозиция":
            return Decimal(self.reader.pos - self.line_start)
        if key == "ТекущееЗначение":
            if self.kind in _MARKERS.values() or self.kind == "Ничего":
                raise rt.OneCError("Ошибка при получении значения атрибута контекста (ТекущееЗначение)",
                                   cause=rt.ErrorInfo("Текущее значение JSON не может быть получено"))
            return self.value
        return super().property_value(key)

    def process(self, key, args):
        if key == "УстановитьСтроку":
            self.reader = _Reader(self.source(key, args[0]))
            self.kind, self.value = "Ничего", None
            self.line = self.line_start = self.depth = 0
        elif key == "Закрыть":
            self.reader = None
        elif key in ("Прочитать", "Пропустить"):
            if self.reader is None:
                raise rt._context_error(key, reason="Источник данных JSON не открыт")
            if key == "Пропустить":
                if self.kind == "ИмяСвойства" and not self._read(key):
                    return False
                if self.kind in ("НачалоМассива", "НачалоОбъекта"):
                    depth = self.depth
                    while self.depth >= depth and self._read(key):
                        pass
            return self._read(key)
        else:
            return super().process(key, args)

    def _read(self, key):
        reader = self.reader
        start = reader.pos
        try:
            ch = reader.peek()
            if not ch:
                self.kind, self.value = "Ничего", None
                return False
            reader.count += 1
            rt.check_collection_work(reader.count, self.TYPE)
            value = None
            if ch in _MARKERS:
                reader.pos += 1
                kind = _MARKERS[ch]
                self.depth = self.depth + 1 if ch in "[{" else max(0, self.depth - 1)
                _check_depth(self.depth)
            elif ch in ('"', "'"):
                value = reader.string()
                kind = "Строка"
                if reader.peek() == ":":
                    reader.pos += 1
                    kind = "ИмяСвойства"
            else:
                value = reader.scalar()
                kind = "Null" if value is None else "Булево" if isinstance(value, bool) else "Число"
            if kind not in ("НачалоОбъекта", "НачалоМассива", "ИмяСвойства") and reader.peek() == ",":
                reader.pos += 1
        except ValueError:
            reader.pos = start
            raise rt._context_error(key, reason="Непредвиденный символ при чтении JSON") from None
        self.kind, self.value = kind, value
        self.line = max(self.line, 1)
        breaks = reader.source.count("\n", start, reader.pos)
        if breaks:
            self.line += breaks
            self.line_start = reader.source.rindex("\n", start, reader.pos) + 1
        return True


def read_json_value(source):
    if not isinstance(source, str):
        raise rt._context_error(_READ, reason=rt.parameter_reason(1))
    rt.check_length(len(source), _READ)
    try:
        # Читается первое значение, последующие токены не требуются.
        return _Reader(source).value()
    except ValueError:
        raise rt._context_error(_READ, reason="Строка не является допустимой строкой JSON.") from None


def _quoted(text):
    yield '"'
    pos = 0
    for m in _ESCAPE.finditer(text):
        yield text[pos:m.start()]
        yield _ESCAPED.get(m[0]) or f"\\u{ord(m[0]):04X}"
        pos = m.end()
    yield text[pos:]
    yield '"'


def write_json_value(value):
    active = set()
    count = 0

    def parts(v, depth):
        nonlocal count
        _check_depth(depth)
        count += 1
        rt.check_collection_work(count, _WRITE)
        if v is None:
            yield "null"
        elif isinstance(v, bool):
            yield "true" if v else "false"
        elif isinstance(v, Decimal):
            text = rt.fixed_decimal_text(v, _WRITE)
            yield text.rstrip("0").rstrip(".") if "." in text else text
        elif isinstance(v, str):
            yield from _quoted(v)
        elif isinstance(v, (rt.Array, FixedArray, rt.Structure, FixedStructure)):
            if id(v) in active:
                raise rt.EmulatorLimit("JSON: циклическая ссылка — предел эмулятора")
            active.add(id(v))
            array = isinstance(v, (rt.Array, FixedArray))
            items = v.items if array else v.data.values()
            yield "[" if array else "{"
            for i, item in enumerate(items):
                yield ",\r\n" if i else "\r\n"
                if not array:
                    key, item = item
                    yield from _quoted(key)
                    yield ": "
                yield from parts(item, depth + 1)
            if items:
                yield "\r\n"
            yield "]" if array else "}"
            active.remove(id(v))
        else:
            raise rt._context_error(_WRITE, reason="Значение содержит данные недопустимых типов.")

    return rt.join_limited(parts(value, 0), "", _WRITE)


@dataclass
class _Container:
    opening: str
    empty: bool = True
    needs_value: bool = False


class JSONWriter(TextWriter):
    TYPE = "ЗаписьJSON"
    unopened = "Приемник данных JSON не открыт"

    def write(self, key, args):
        top = self.stack[-1] if self.stack else None
        if key in ("ЗаписатьКонецМассива", "ЗаписатьКонецОбъекта"):
            array = key == "ЗаписатьКонецМассива"
            if not top or top.needs_value or (top.opening == "[") != array:
                raise rt._context_error(key, reason="Неверный порядок записи JSON")
            self.append(("" if top.empty else "\r\n") + ("]" if array else "}"))
            self.stack.pop()
            return

        prop = key == "ЗаписатьИмяСвойства"
        opening = {"ЗаписатьНачалоОбъекта": "{", "ЗаписатьНачалоМассива": "["}.get(key)
        if opening:
            _check_depth(len(self.stack) + 1)
            text = opening
        elif prop or (key == "ЗаписатьЗначение" and len(args) == 1):
            value = args[0]
            allowed = (str,) if prop else (str, bool, Decimal, type(None))
            if not isinstance(value, allowed):
                raise rt._context_error(key, reason=rt.parameter_reason(1))
            text = write_json_value(value) + (": " if prop else "")
        else:
            return super().write(key, args)

        needs_name = top is not None and top.opening == "{" and not top.needs_value
        if prop != needs_name or (not top and self.parts):
            raise rt._context_error(key, reason="Неверный порядок записи JSON")
        if top and not top.needs_value:
            text = ("\r\n" if top.empty else ",\r\n") + text
        self.append(text)
        if top:
            top.empty = False
            top.needs_value = prop
        if opening:
            self.stack.append(_Container(opening))
