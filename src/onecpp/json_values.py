# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush


import re
from decimal import Decimal, InvalidOperation
from json.decoder import scanstring

from . import runtime as rt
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


def read_json_value(source):
    if not isinstance(source, str):
        raise rt._context_error(_READ, reason="Несоответствие типов (параметр номер '1')")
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
