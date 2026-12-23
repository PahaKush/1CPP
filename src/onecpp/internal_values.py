# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Чтение и запись внутреннего представления значений 1С."""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal

from . import numbers
from . import runtime as rt
from .values import UUID_TEXT, BinaryData, FixedArray, FixedMap, FixedStructure, UUIDValue, base64_string, base64_value

_TYPE_IDS = {
    "Неопределено": "ee8d3e7c-f930-4a76-8aad-4ff9083a6ea6",
    "Null": "af40a278-63bc-478e-91a8-19e0d16b10b5",
    "Число": "b0be78f2-0ee6-4d31-a3bb-77dd32ba5bec",
    "Дата": "aae38c48-a877-411c-a6d3-fbaa1f83c4bd",
    "Строка": "9b6abf8b-0173-48e5-b0a0-83b21fcf63c5",
    "Булево": "5d4125ad-f6e7-4313-be32-f71d0ab60915",
    "Тип": "d47d59f8-73f0-481c-8b5e-f6384c0a4804",
    "СтатусСообщения": "66c64a63-c5f8-477f-beba-0a061835d517",
    "ДвоичныеДанные": "87126200-3e98-44e0-b931-ccb1d7edc497",
    "УникальныйИдентификатор": "fc01b5df-97fe-449b-83d4-218a090e681e",
    "Массив": "51e7a0d2-530b-11d4-b98a-008048da3034",
    "Соответствие": "3d48feae-a9c6-4c5a-a099-9eb6477630c6",
    "Структура": "4238019d-7e49-4fc9-91db-b6b951d5cf8e",
    "ФиксированныйМассив": "4500381b-db30-4a10-9db4-990038032acf",
    "ФиксированноеСоответствие": "220455ea-6c85-4513-996f-bbe79ed07774",
    "ФиксированнаяСтруктура": "3ee983d7-ace7-40f9-bb7e-2e916fcddd56",
}
_BY_ID = {uid: name for name, uid in _TYPE_IDS.items()}
_PRIMITIVE_TAGS = {"Число": "N", "Дата": "D", "Строка": "S", "Булево": "B", "Тип": "T"}
_MESSAGE_STATUSES = tuple(rt.ENUM_VALUES["СтатусСообщения"].values())  # номера значений в порядке сериализации 1С
_ARRAYS = (rt.Array, FixedArray)
_STRUCTURES = (rt.Structure, FixedStructure)
_MAPS = (rt.Map, FixedMap)
_COLLECTIONS = (*_ARRAYS, *_STRUCTURES, *_MAPS)
_WRITE_DEPTH = 64
_READ_DEPTH = 256


def _unsupported(name: str) -> rt.EmulatorLimit:
    return rt.EmulatorLimit(f"Внутренняя сериализация типа {name} эмулятором не поддерживается — запустите программу в 1С")


def to_internal(value) -> str:
    parts: list[str] = []
    length = 0
    work = 0
    ancestors: set[int] = set()

    def write(text: str) -> None:
        nonlocal length
        length += len(text)
        rt.check_length(length, "результат ЗначениеВСтрокуВнутр")
        parts.append(text)

    def emit(value, depth: int) -> None:
        nonlocal work
        work += 1
        rt.check_collection_work(work, "ЗначениеВСтрокуВнутр")
        if value is None:
            write('{"U"}')
        elif value is rt.NULL:
            write('{"L"}')
        elif isinstance(value, bool):
            write(f'{{"B",{int(value)}}}')
        elif isinstance(value, Decimal):
            if not value.is_finite():
                raise ValueError("ЗначениеВСтрокуВнутр: число должно быть конечным")
            value = rt.bounded_decimal(value, "ЗначениеВСтрокуВнутр")
            rt.check_length(sum(rt.decimal_fixed_digits(value)), "число в ЗначениеВСтрокуВнутр")
            write(f'{{"N",{rt.fixed_decimal_text(value.normalize(rt.EXACT), "ЗначениеВСтрокуВнутр")}}}')
        elif isinstance(value, str):
            rt.check_length(len(value) + value.count('"'), "строка в ЗначениеВСтрокуВнутр")
            write('{"S","' + value.replace('"', '""') + '"}')
        elif isinstance(value, dt.datetime):
            date = f"{value.year:04}{value.month:02}{value.day:02}{value.hour:02}{value.minute:02}{value.second:02}"
            write(f'{{"D",{date}}}')
        elif isinstance(value, rt.TypeValue):
            uid = _TYPE_IDS.get(value.name)
            if uid is None:
                raise _unsupported(value.name)
            write(f'{{"T",{uid}}}')
        else:
            boxed(value, depth)

    def boxed(value, depth: int) -> None:
        name = rt.type_name(value)
        uid = _TYPE_IDS.get(name)
        if uid is None:
            raise _unsupported(name)
        write(f'{{"#",{uid},')
        if isinstance(value, UUIDValue):
            write(value.uuid)
        elif isinstance(value, BinaryData):
            write("\n{1,\n{#base64:" + base64_string(value) + "}\n}\n")
        elif isinstance(value, rt.EnumValue) and value.enum == "СтатусСообщения":
            write(str(_MESSAGE_STATUSES.index(value)))
        elif isinstance(value, _COLLECTIONS):
            if depth >= _WRITE_DEPTH or id(value) in ancestors:
                raise rt.EmulatorLimit("Слишком глубокая или циклическая коллекция в ЗначениеВСтрокуВнутр")
            ancestors.add(id(value))
            if isinstance(value, _ARRAYS):
                write(f"\n{{{len(value.items)}")
                for item in value.items:
                    write(",\n")
                    emit(item, depth + 1)
                write("\n" if value.items else "")
            else:
                write(f"\n{{{len(value.data)}")
                for key, item in value.data.values():
                    write(",\n{\n")
                    emit(key, depth + 1)
                    write(",\n")
                    emit(item, depth + 1)
                    write("\n}")
                write("\n" if value.data else "")
            write("}\n")
            ancestors.remove(id(value))
        else:
            raise _unsupported(name)
        write("}")

    emit(value, 0)
    return "".join(parts)


_TOKEN = re.compile(r'\s*(\{|\}|,|"[^"]*(?:""[^"]*)*"|#base64:[^{}]*|[^{}\s,"]+)')
_NUMBER = re.compile(r"([+-]?)([0-9]+)(?:\.([0-9]+))?(?:[Ee]([+-]?[0-9]+))?")
_DIGITS = re.compile(r"[0-9]+")
_END = re.compile(r"\s*")
_READ = "ЗначениеИзСтрокиВнутр"


def _valid_field_name(name: str) -> bool:
    """В потоке имя проверяется целиком по кодам UTF-16. Цифры допускаются только десятичные."""
    if not name or name[0].isdecimal():
        return False
    return all(ord(c) <= 0xFFFF and (c == "_" or c.isalpha() or c.isdecimal()) for c in name)


def _read_number(atom: str) -> Decimal:
    match = _NUMBER.fullmatch(atom)
    if match is None:
        raise ValueError
    sign, whole, fraction, raw_exp = match.groups("")
    digits = (whole + fraction).lstrip("0")
    if not digits:
        return Decimal(0)
    coefficient = digits.rstrip("0")
    if len(coefficient) > numbers.MAX_DECIMAL_DIGITS:
        raise rt.EmulatorLimit(f"{_READ}: больше {numbers.MAX_DECIMAL_DIGITS} цифр в мантиссе")
    exp_digits = raw_exp.lstrip("+-0")
    # Нули мантиссы могут сдвинуть порядок максимум на длину записи числа.
    if len(exp_digits) > len(str(numbers.MAX_DECIMAL_ORDER + len(atom))):
        raise rt.EmulatorLimit(f"{_READ}: десятичный порядок числа вне диапазона эмулятора")
    exp = int(exp_digits or "0")
    if raw_exp.startswith("-"):
        exp = -exp
    exp += len(digits) - len(coefficient) - len(fraction)
    rt.check_decimal_order(exp + len(coefficient) - 1, exp, _READ)
    return Decimal(f"{sign}{coefficient}e{exp}")


class _Reader:
    """Читает сразу в значения ВМ. Размер коллекции известен до первого элемента."""

    def __init__(self, text: str):
        self.text = text
        self.offset = 0
        self.depth = 0
        self.work = 1  # корень, как в to_internal

    def read(self):
        rt.check_collection_work(self.work, _READ)
        result = self.value()
        if not _END.fullmatch(self.text, self.offset):
            raise ValueError
        return result

    def token(self) -> str:
        match = _TOKEN.match(self.text, self.offset)
        if not match:
            raise ValueError
        self.offset = match.end()
        return match[1]

    def expect(self, token: str) -> None:
        if self.token() != token:
            raise ValueError
        if token == "{":
            self.depth += 1
            if self.depth > _READ_DEPTH:
                raise rt.EmulatorLimit(f"Слишком глубокая вложенность в {_READ}")
        elif token == "}":
            self.depth -= 1

    def bare(self, pattern: re.Pattern) -> str:
        atom = self.token()
        if not pattern.fullmatch(atom):
            raise ValueError
        return atom

    def string(self) -> str:
        token = self.token()
        if not token.startswith('"'):
            raise ValueError
        return token[1:-1].replace('""', '"')

    def type_name(self) -> str:
        key = self.bare(UUID_TEXT).lower()
        if key not in _BY_ID:
            raise _unsupported(key)
        return _BY_ID[key]

    def value(self):
        self.expect("{")
        tag = self.string()
        if tag in {"U", "L"}:
            result = None if tag == "U" else rt.NULL
        else:
            self.expect(",")
            if tag == "#":
                kind = self.type_name()
                self.expect(",")
                result = self.boxed(kind)
            else:
                result = self.primitive(tag)
        self.expect("}")
        return result

    def primitive(self, tag: str):
        if tag == "B":
            n = self.token()
            if n in {"0", "1"}:
                return n == "1"
        elif tag == "N":
            return _read_number(self.token())
        elif tag == "D":
            digits = self.bare(_DIGITS)
            if len(digits) == 14:
                return rt.date_from_value(digits)
        elif tag == "S":
            return self.string()
        elif tag == "T":
            return rt.TYPES[self.type_name()]
        raise ValueError

    def boxed(self, kind: str):
        # 1С принимает UUID примитива на входе и пишет для него короткую запись.
        if kind in _PRIMITIVE_TAGS:
            return self.primitive(_PRIMITIVE_TAGS[kind])
        if kind in {"Неопределено", "Null"}:
            self.bare(_DIGITS)
            return None if kind == "Неопределено" else rt.NULL
        if kind == "УникальныйИдентификатор":
            return UUIDValue(self.bare(UUID_TEXT).lower())
        if kind == "СтатусСообщения":
            number = self.bare(_DIGITS)
            if len(number) != 1 or int(number) >= len(_MESSAGE_STATUSES):
                raise ValueError
            return _MESSAGE_STATUSES[int(number)]
        if kind == "ДвоичныеДанные":
            self.expect("{")
            self.expect("1")
            self.expect(",")
            self.expect("{")
            blob = self.token()
            self.expect("}")
            self.expect("}")
            if blob.startswith("#base64:"):
                result = base64_value(blob[8:], xml=True)
                if result is not None:
                    return result
            raise ValueError
        return self.collection(kind)

    def collection(self, kind: str):
        array = kind in {"Массив", "ФиксированныйМассив"}
        structure = kind in {"Структура", "ФиксированнаяСтруктура"}
        if not (array or structure or kind in {"Соответствие", "ФиксированноеСоответствие"}):
            raise ValueError
        self.expect("{")
        digits = self.bare(_DIGITS).lstrip("0") or "0"
        # Не переводим в int произвольно длинное поле. В паре считаются и ключ, и значение.
        # На одну цифру больше лимита уже достаточно для гарантированного отказа.
        count = int(digits[:len(str(rt.MAX_COLLECTION_WORK)) + 1])
        self.work += count if array else 2 * count
        rt.check_collection_work(self.work, _READ)
        if array:
            result = rt.Array() if kind == "Массив" else FixedArray([])
            for _ in range(count):
                self.expect(",")
                result.items.append(self.value())
        else:
            result = rt.Structure() if structure else rt.Map()
            for _ in range(count):
                self.expect(",")
                self.expect("{")
                key = self.value()
                self.expect(",")
                value = self.value()
                self.expect("}")
                if structure:
                    name = rt.present(key)
                    if _valid_field_name(name):
                        result.insert(name, value)
                else:
                    result.data[rt.map_key(key)] = [key, value]
        self.expect("}")
        if kind == "ФиксированнаяСтруктура":
            return FixedStructure(result.data)
        if kind == "ФиксированноеСоответствие":
            return FixedMap(result.data)
        return result


def from_internal(value):
    try:
        if isinstance(value, str):
            rt.check_length(len(value), "строка ЗначениеИзСтрокиВнутр")
            return _Reader(value).read()
    except (ValueError, ArithmeticError, rt.OneCError):
        pass
    raise rt.OneCError("Ошибка при вызове метода контекста (ЗначениеИзСтрокиВнутр): Ошибка преобразования: "
                       "Ошибка формата потока")
