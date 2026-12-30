# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush


from decimal import Decimal
from functools import wraps
from itertools import count, zip_longest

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
_PREVIEW = 512
_CUT = "…[сокращено]…"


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


def _difference(left, right, *, tables=False, work=None):
    """Первое различие в порядке обхода. Итераторы хранят только текущую ветку."""
    containers = _ARRAYS + _STRUCTURES + _MAPS + ((ValueTable,) if tables else ())
    stack = [iter([("$", left, right)])]
    path, seen = [], set()
    if work is None:
        work = count(1)
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
            if path:
                path.pop()
            continue
        rt.check_collection_work(next(work), "сравнение значений")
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
        return path, a, b
    return None


def _format_path(path):
    return rt.join_limited((p if isinstance(p, str) else f"[{rt.serialize(p[0])}]" for p in path),
                           "", "путь различия")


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


def _brief(text, focus=None):
    if len(text) <= _PREVIEW:
        return text
    half = _PREVIEW // 2
    if focus is None:
        return text[:half] + _CUT + text[-half:]
    start = max(0, min(focus - half, len(text) - _PREVIEW))
    end = start + _PREVIEW
    return (_CUT if start else "") + text[start:end] + (_CUT if end < len(text) else "")


class Verdict(CallError):
    def __init__(self, status, message, at=None, expected=None, actual=None):
        self.status, self.message = status, message
        self.line, self.col = (at.line, at.col) if at else (0, 0)
        self.expected, self.actual = expected, actual

    @classmethod
    def mismatch(cls, want, got, at=None, detail="", *, leaves=None):
        # Сокращаем только пояснение. Полные значения остаются доступны из Python и JSON.
        short = max(len(want), len(got)) > _PREVIEW
        prefix = _brief(detail) + ": " if detail else ""
        left, right = want, got
        if short and leaves is not None:
            left, right = map(_display, leaves)
            prefix += _CUT + " "
        focus = None
        if max(len(left), len(right)) > _PREVIEW and left != right:
            focus = next((i for i, (x, y) in enumerate(zip_longest(left, right)) if x != y), None)
        msg = f"ожидалось {_brief(left, focus)}, получено {_brief(right, focus)}"
        return cls("FAIL", prefix + msg, at, want, got)


def _check_operation(operation):
    # Аргументы уже вычислены. Ошибка самой проверки не может выполнить ожидание.
    @wraps(operation)
    def invoke(self, *args, **kwargs):
        try:
            return operation(self, *args, **kwargs)
        except rt.OneCError as error:
            raise Verdict("ERROR", error.message, self.instance.vm.frames[-1]) from None

    return invoke


class _CheckObject(ExternalObject):
    call = _check_operation(ExternalObject.call)
    get_prop = _check_operation(ExternalObject.get_prop)
    set_prop = _check_operation(ExternalObject.set_prop)
    get_index = _check_operation(ExternalObject.get_index)
    set_index = _check_operation(ExternalObject.set_index)


class Checks:
    def __init__(self, vm):
        self.vm = vm
        self.exception = None
        self.count = 0

    def wrap(self):
        return _CheckObject(CHECKS, self)

    def _fail(self, want, got, detail="", *, leaves=None):
        raise Verdict.mismatch(want, got, self.vm.frames[-1], detail, leaves=leaves)

    def _error(self, text):
        raise Verdict("ERROR", text, self.vm.frames[-1])

    def equal(self, actual, expected):
        self.count += 1
        if diff := _difference(actual, expected):
            path, a, b = diff
            where = _format_path(path)
            want, got = _display(expected), _display(actual)
            if want == got:
                want, got = _display(b), _display(a)
            self._fail(want, got, where, leaves=(b, a) if where != "$" else None)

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
            work = count(1)
            found = any(_difference(v, needle, work=work) is None for v in data.items)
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
            path, a, b = diff
            self._fail(_display(b), _display(a), _format_path(path))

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
