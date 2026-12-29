# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush


from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from time import perf_counter

from . import runtime as rt
from .bytecode import compile_program
from .clock import Clock, VirtualClock
from .errors import CompileError
from .external import ExternalType, Method
from .linker import Linked, LinkError, link_error
from .nodes import FuncDecl, Module
from .parser import parse
from .preproc import VM_SYMBOLS, guard_active
from .runtime_base import CallError
from .storage import MemoryFiles
from .values import FixedArray, FixedMap, FixedStructure
from .vm import DEFAULT_MAX_STEPS, VM, StepLimit


@dataclass(frozen=True)
class Case:
    name: str
    module: str
    line: int
    col: int
    expected: str | None = None
    parameters: str | None = None
    number: int = 0
    skip: str | None = None

    @property
    def title(self):
        prefix = self.module + "." if self.module else ""
        return prefix + self.name + (f"[{self.number}]" if self.number else "")


@dataclass(frozen=True)
class Result:
    case: Case
    status: str
    module: str
    line: int
    col: int
    duration: float
    message: str
    messages: tuple[str, ...]
    actual: str | None = None


def doc_values(method: FuncDecl, key: str) -> list[str]:
    values = []
    for comment in method.doc:
        label, sep, value = comment.removeprefix("//").partition(":")
        if sep and label.strip().lower() == key:
            values.append(value.strip())
    return values


def test_methods(module: Module) -> Iterator[FuncDecl]:
    for m in module.methods:
        if m.name.lower().startswith("тест_") and guard_active(m.preproc, VM_SYMBOLS):
            yield m


def discover(module: Module, name: str = "") -> Iterator[Case]:
    active = {m.name.lower(): m for m in test_methods(module)}
    skipped = set()
    for m in module.methods:
        key = m.name.lower()
        if not key.startswith("тест_") or key in skipped:
            continue
        line, col = m.name_position
        if key not in active:
            skipped.add(key)
            yield Case(m.name, name, line, col, skip="метод вне активных веток ВМ")
            continue
        if m is not active[key]:
            continue
        expected = doc_values(m, "ожидается")
        skip = doc_values(m, "пропустить")
        rows = doc_values(m, "параметры")
        if len(expected) > 1 or len(skip) > 1:
            raise CompileError(f"{m.name}: повторное ожидание или причина пропуска", line, col)
        if expected and not m.is_func:
            raise CompileError(f"{m.name}: эталон результата допустим только для функции", line, col)
        for i, row in enumerate(rows or [None], 1):
            yield Case(m.name, name, line, col, expected[0] if expected else None, row, i if rows else 0,
                       skip[0] if skip else None)


def same_value(left, right) -> bool:
    """Строгое сравнение по типу и содержимому. Вложенность и циклы обходим без рекурсии."""
    pairs = [(left, right)]
    seen = set()
    while pairs:
        a, b = pairs.pop()
        if a is b:
            continue
        if type(a) is not type(b):
            return False
        key = id(a), id(b)
        if key in seen:
            continue
        seen.add(key)
        if isinstance(a, (rt.Array, FixedArray)):
            if len(a.items) != len(b.items):
                return False
            pairs.extend(zip(a.items, b.items, strict=True))
        elif isinstance(a, (rt.Structure, FixedStructure, rt.Map, FixedMap)):
            if a.data.keys() != b.data.keys():
                return False
            pairs.extend((item[1], b.data[k][1]) for k, item in a.data.items())
        elif not rt.equal(a, b):
            return False
    return True


class _Verdict(CallError):
    def __init__(self, status, message, line=0):
        self.status, self.message, self.line = status, message, line


class _Checks:
    def __init__(self, vm):
        self.vm = vm
        self.exception = None
        self.count = 0

    def equal(self, actual, expected):
        self.count += 1
        if not same_value(actual, expected):
            raise _Verdict("FAIL", f"ожидалось {rt.serialize(expected)}, получено {rt.serialize(actual)}",
                           self.vm.frames[-1].line)

    def truth(self, value):
        self.equal(value, True)

    def raises(self, text):
        if not isinstance(text, str) or self.exception is not None:
            raise _Verdict("ERROR", "Укажите текст одного ожидаемого исключения", self.vm.frames[-1].line)
        self.exception = text

    def skip(self, reason):
        raise _Verdict("SKIP", rt.from_utf16(rt.present(reason)), self.vm.frames[-1].line)

    def advance(self, milliseconds):
        clock = self.vm.clock
        line = self.vm.frames[-1].line
        if not isinstance(clock, VirtualClock):
            raise _Verdict("ERROR", "Для продвижения времени задайте виртуальные часы (--now)", line)
        try:
            clock.advance(milliseconds)
        except ValueError as exc:
            raise _Verdict("ERROR", str(exc), line) from None
        except OverflowError:
            raise _Verdict("ERROR", "Время выходит за границы дат 1С", line) from None


_CHECKS = ExternalType("Проверка", {
    "Равно": Method(_Checks.equal, procedure=True),
    "Верно": Method(_Checks.truth, procedure=True),
    "ОжидаетсяИсключение": Method(_Checks.raises, procedure=True),
    "Пропустить": Method(_Checks.skip, procedure=True),
    "ПродвинутьВремя": Method(_Checks.advance, procedure=True),
})


def _arguments(case, checks, inject):
    args = []
    if case.parameters is not None:
        try:
            args = json.loads(case.parameters, parse_float=Decimal, parse_int=Decimal)
            if not isinstance(args, list):
                raise ValueError
            stack = args.copy()
            while stack:
                value = stack.pop()
                if isinstance(value, list):
                    stack.extend(value)
                elif isinstance(value, (dict, float)):
                    raise ValueError
        except (ValueError, RecursionError, ArithmeticError):
            raise _Verdict("ERROR", "Параметры теста должны быть JSON-массивом простых значений или массивов") from None
    if inject:
        args.insert(0, _CHECKS.wrap(checks))
    return args


def _invoke(vm, method, case):
    checks = _Checks(vm)
    inject = bool(method.params and method.params[0].name.lower() == "проверка")
    args = _arguments(case, checks, inject)
    try:
        value = vm.deref(vm.call(method.name, *args))
    except rt.OneCError as error:
        if checks.exception is None:
            raise
        message = rt.from_utf16(error.message)
        if checks.exception != message:
            raise _Verdict("FAIL", f"ожидалось исключение «{checks.exception}», получено «{message}»", error.line) from None
        return None
    if checks.exception is not None:
        raise _Verdict("FAIL", f"не возникло исключение «{checks.exception}»")
    if case.expected is not None:
        return rt.serialize(value)
    if method.is_func:
        if not isinstance(value, bool):
            raise _Verdict("ERROR", "Функция теста должна вернуть Булево или иметь эталон «// ожидается: …»")
        if not value:
            raise _Verdict("FAIL", "Функция теста вернула Ложь")
    elif inject and not checks.count:
        raise _Verdict("ERROR", "Тест не выполнил ни одной проверки")
    return None


def _failure(error):
    if isinstance(error, StepLimit):
        return "TIMEOUT"
    return "UNSUPPORTED" if isinstance(error, rt.EmulatorLimit) else "ERROR"


def _run(program, case, method, before, after, make_vm, linked):
    start = perf_counter()
    if case.skip is not None:
        return Result(case, "SKIP", case.module, case.line, case.col, 0.0, case.skip, ())
    vm = make_vm()
    status, message, actual, line = "PASS", "", None, 0
    try:
        vm.run_main()
        if before:
            vm.call(before.name)
        actual = _invoke(vm, method, case)
        if case.expected is not None and actual != case.expected:
            status, message = "FAIL", f"ожидалось {case.expected}, получено {actual}"
    except _Verdict as v:
        status, message, line = v.status, v.message, v.line
    except (rt.OneCError, rt.EmulatorLimit) as error:
        status = _failure(error)
        message, line = rt.from_utf16(error.message), error.line
    if after and status != "TIMEOUT":
        try:
            vm.call(after.name)
        except (rt.OneCError, rt.EmulatorLimit) as error:
            status = _failure(error)
            message = (message + ". " if message else "") + "Ошибка очистки: " + rt.from_utf16(error.message)
            line = error.line
    try:
        vm.files.check_closed()
    except rt.OneCError as error:
        message = (message + ". " if message else "") + error.message
        if status in ("PASS", "SKIP"):
            status = "ERROR"
    finally:
        vm.files.abort()
    module, col = case.module, 0
    if line and linked:
        module, line = linked.origin(line)
        message = linked.display(message)
    elif not line:
        line, col = case.line, case.col
    return Result(case, status, module, line, col, perf_counter() - start, message, tuple(vm.messages), actual)


def run_tests(source: str | Module | Linked, *, select: Callable[[Case], bool] | None = None,
              env_factory: Callable[[], rt.RuntimeEnv] = rt.RuntimeEnv,
              clock_factory: Callable[[], Clock] = Clock,
              files_factory: Callable[[], MemoryFiles] = MemoryFiles,
              max_steps: int | None = DEFAULT_MAX_STEPS) -> Iterator[Result]:
    """Один байт-код на набор, отдельные окружение и ВМ для каждого запуска."""
    linked = source if isinstance(source, Linked) else None
    module = linked.module if linked else parse(source) if isinstance(source, str) else source
    try:
        program = compile_program(module)
    except CompileError as e:
        if linked:
            raise link_error(linked, e) from None
        raise
    entries = {}
    for method in program.methods:
        owner, original = method.origin or ("", method.name)
        entries[owner, original.lower()] = method
    def make_vm():
        return VM(program, env=env_factory(), clock=clock_factory(), files=files_factory(), max_steps=max_steps)

    for name, tree in (linked.sources if linked else {"": module}).items():
        before = entries.get((name, "передкаждымтестом"))
        after = entries.get((name, "послекаждоготеста"))
        try:
            for case in discover(tree, name):
                if select is None or select(case):
                    method = entries[name, case.name.lower()] if case.skip is None else None
                    yield _run(program, case, method, before, after, make_vm, linked)
        except CompileError as e:
            if linked:
                raise LinkError(name, e.message, e.line, e.col) from None
            raise
