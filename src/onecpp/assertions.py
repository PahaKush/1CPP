# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush


from decimal import Decimal
from itertools import zip_longest

from . import runtime as rt
from .clock import VirtualClock
from .external import ExternalObject, ExternalType, Method
from .runtime_base import CallError
from .tables import ValueTable
from .values import FixedArray, FixedMap, FixedStructure, TypeDescription

_ARRAYS = (rt.Array, FixedArray)
_STRUCTURES = (rt.Structure, FixedStructure)
_MAPS = (rt.Map, FixedMap)
_MISSING = object()


def _cells(a, b):
    left, right = a.columns.cols, b.columns.cols
    yield ".Колонки.Количество", Decimal(len(left)), Decimal(len(right))
    for i, (x, y) in enumerate(zip(left, right, strict=True)):
        yield f".Колонки[{i}].Имя", x.name, y.name
        yield f".Колонки[{i}].ТипЗначения", x.vtype, y.vtype
    yield ".Строки.Количество", Decimal(len(a.rows)), Decimal(len(b.rows))
    for i, (row, other) in enumerate(zip(a.rows, b.rows, strict=True)):
        for j, (x, y) in enumerate(zip(left, right, strict=True)):
            field = "." + x.name if x.name else f"[{j}]"
            yield f".Строки[{i}]{field}", row.values[x], other.values[y]


def _children(a, b):
    if isinstance(a, ValueTable):
        yield from _cells(a, b)
    elif isinstance(a, _ARRAYS):
        for i, (x, y) in enumerate(zip_longest(a.items, b.items, fillvalue=_MISSING)):
            yield f"[{i}]", x, y
    else:
        def key_part(key):
            return "." + key if isinstance(a, _STRUCTURES) else (key,)

        for k, (key, value) in a.data.items():
            yield key_part(key), value, b.data[k][1] if k in b.data else _MISSING
        for k, (key, value) in b.data.items():
            if k not in a.data:
                yield key_part(key), _MISSING, value


def _difference(left, right, *, tables=False):
    """Первое различие в порядке обхода. Итераторы хранят только текущую ветку."""
    containers = _ARRAYS + _STRUCTURES + _MAPS + ((ValueTable,) if tables else ())
    stack = [iter([("$", left, right)])]
    path, seen = [], set()
    work = 0
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
            if path:
                path.pop()
            continue
        work += 1
        rt.check_collection_work(work, "сравнение значений")
        part, a, b = item
        if a is b:
            continue
        if type(a) is type(b):
            if isinstance(a, containers):
                key = id(a), id(b)
                if key not in seen:
                    seen.add(key)
                    path.append(part)
                    stack.append(_children(a, b))
                continue
            if rt.equal(a, b):
                continue
        path.append(part)
        where = rt.join_limited((p if isinstance(p, str) else f"[{rt.serialize(p[0])}]" for p in path),
                                "", "путь различия")
        return where, a, b
    return None


def same_value(left, right) -> bool:
    return _difference(left, right) is None


def _display(value):
    if value is _MISSING:
        return "<нет>"
    if isinstance(value, rt.TypeValue):
        return value.name
    if isinstance(value, TypeDescription):
        return value.text() or "<без типа>"
    return rt.serialize(value)


class Verdict(CallError):
    def __init__(self, status, message, at=None, expected=None, actual=None):
        self.status, self.message = status, message
        self.line, self.col = (at.line, at.col) if at else (0, 0)
        self.expected, self.actual = expected, actual


class _CheckObject(ExternalObject):
    def call(self, name, args, as_func):
        # Аргументы уже вычислены. Ошибка самого вызова не может выполнить ожидание.
        try:
            return super().call(name, args, as_func)
        except rt.OneCError as error:
            raise Verdict("ERROR", error.message, self.instance.vm.frames[-1]) from None


class Checks:
    def __init__(self, vm):
        self.vm = vm
        self.exception = None
        self.count = 0

    def wrap(self):
        return _CheckObject(CHECKS, self)

    def _fail(self, want, got, detail=""):
        msg = f"ожидалось {want}, получено {got}"
        raise Verdict("FAIL", f"{detail}: {msg}" if detail else msg, self.vm.frames[-1], want, got)

    def _error(self, text):
        raise Verdict("ERROR", text, self.vm.frames[-1])

    def equal(self, actual, expected):
        self.count += 1
        if diff := _difference(actual, expected):
            where, a, b = diff
            want, got = _display(expected), _display(actual)
            if want == got:
                want, got = _display(b), _display(a)
            self._fail(want, got, where)

    def not_equal(self, actual, expected):
        self.count += 1
        if same_value(actual, expected):
            self._fail("значение, отличное от " + _display(expected), _display(actual))

    def truth(self, value):
        self.equal(value, True)

    def false(self, value):
        self.equal(value, False)

    def filled(self, value):
        self.count += 1
        if not rt.filled(value):
            self._fail("заполненное значение", _display(value))

    def check_type(self, value, expected):
        if isinstance(expected, str):
            expected = rt.type_by_name(expected)
        if not isinstance(expected, rt.TypeValue):
            self._error("Тип: передайте тип или его имя")
        self.equal(rt.type_of(value), expected)

    def contains(self, data, item):
        self.count += 1
        if isinstance(data, str) and isinstance(item, str):
            found = item in data
        elif isinstance(data, _ARRAYS):
            needle = rt.to_vm(item)
            found = any(same_value(v, needle) for v in data.items)
        elif isinstance(data, _STRUCTURES) and isinstance(item, str):
            found = rt.call_method(data, "Свойство", [rt.to_vm(item)])
        elif isinstance(data, _MAPS):
            found = rt.map_key(rt.to_vm(item)) in data.data
        else:
            self._error("Содержит: укажите строку и подстроку, массив и элемент или коллекцию и ключ")
        if not found:
            self._fail("наличие " + _display(item), _display(data))

    def close(self, actual, expected, tolerance):
        self.count += 1
        if not all(isinstance(v, Decimal) for v in (actual, expected, tolerance)) or tolerance < 0:
            self._error("Близко: нужны два числа и неотрицательный числовой допуск")
        if rt.arith("-", actual, expected).copy_abs() > tolerance:
            self._fail(_display(expected), _display(actual), "допуск " + _display(tolerance))

    def table_equal(self, actual, expected):
        self.count += 1
        if not isinstance(actual, ValueTable) or not isinstance(expected, ValueTable):
            self._error("ТаблицаРавна: нужны две таблицы значений")
        if diff := _difference(actual, expected, tables=True):
            where, a, b = diff
            self._fail(_display(b), _display(a), where)

    def raises(self, text):
        if not isinstance(text, str) or self.exception is not None:
            raise Verdict("ERROR", "Укажите текст одного ожидаемого исключения", self.vm.frames[-1])
        self.exception = rt.from_utf16(text)

    def skip(self, reason):
        raise Verdict("SKIP", rt.from_utf16(rt.present(reason)), self.vm.frames[-1])

    def advance(self, milliseconds):
        clock = self.vm.clock
        frame = self.vm.frames[-1]
        if not isinstance(clock, VirtualClock):
            raise Verdict("ERROR", "Для продвижения времени задайте виртуальные часы (--now)", frame)
        try:
            clock.advance(milliseconds)
        except ValueError as exc:
            raise Verdict("ERROR", str(exc), frame) from None
        except OverflowError:
            raise Verdict("ERROR", "Время выходит за границы дат 1С", frame) from None


CHECKS = ExternalType("Проверка", {
    "Равно": Method(Checks.equal, procedure=True),
    "НеРавно": Method(Checks.not_equal, procedure=True),
    "Ложно": Method(Checks.false, procedure=True),
    "Заполнено": Method(Checks.filled, procedure=True),
    "Тип": Method(Checks.check_type, procedure=True),
    "Содержит": Method(Checks.contains, procedure=True),
    "Близко": Method(Checks.close, procedure=True),
    "ТаблицаРавна": Method(Checks.table_equal, procedure=True),
    "Верно": Method(Checks.truth, procedure=True),
    "ОжидаетсяИсключение": Method(Checks.raises, procedure=True),
    "Пропустить": Method(Checks.skip, procedure=True),
    "ПродвинутьВремя": Method(Checks.advance, procedure=True),
})
