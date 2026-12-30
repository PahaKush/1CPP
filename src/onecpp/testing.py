# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush


from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from time import perf_counter

from . import runtime as rt
from .assertions import Checks, Verdict
from .assertions import same_value as same_value
from .bytecode import Program, compile_program
from .clock import Clock
from .errors import CompileError
from .http_transport import HTTPMismatch, HTTPScenario
from .linker import Linked, LinkError, link_error
from .nodes import TEST_HOOKS, ArrayLit, DateLit, FuncDecl, Module, NullLit, NumberLit, UndefLit
from .parser import parse
from .preproc import VM_SYMBOLS, guard_active
from .semantic import required_args
from .storage import MemoryFiles
from .vm import DEFAULT_MAX_STEPS, VM, StepLimit


@dataclass(frozen=True)
class Case:
    name: str
    module: str
    line: int
    col: int
    expected: str | None = None
    arguments: tuple = ()
    number: int = 0
    skip: str | None = None
    file: str = ""
    entry: str = ""
    before: str = ""
    after: str = ""
    inject: bool = False
    is_func: bool = False
    label: str = ""
    tags: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        prefix = self.suite + "." if self.suite else ""
        return prefix + self.local_id

    @property
    def suite(self) -> str:
        return self.module or Path(self.file).stem

    @property
    def local_id(self) -> str:
        return self.name + (f"[{self.number}]" if self.number else "")

    @property
    def title(self):
        prefix = self.module + "." if self.module else ""
        return prefix + self.local_id + (" — " + self.label if self.label else "")


@dataclass(frozen=True)
class TestPlan:
    cases: tuple[Case, ...]
    selected: tuple[Case, ...]
    _program: Program = field(repr=False)
    _linked: Linked | None = field(repr=False)
    _files: tuple[tuple[str, str], ...] = field(repr=False)


@dataclass(frozen=True)
class Problem:
    phase: str
    status: str
    message: str
    file: str
    module: str
    line: int
    col: int
    expected: str | None = None
    actual: str | None = None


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
    problems: tuple[Problem, ...] = ()

    @property
    def file(self) -> str:
        return next((p.file for p in self.problems if p.module == self.module), self.case.file)

    @property
    def output(self) -> str:
        return "\n".join(self.messages)


def doc_values(method: FuncDecl, key: str) -> list[str]:
    return [value for label, value, _ in method.doc_entries() if label == key]


def test_methods(module: Module) -> Iterator[FuncDecl]:
    for m in module.methods:
        if m.is_test and guard_active(m.preproc, VM_SYMBOLS):
            yield m


def _test_number(value: Decimal, line: int, col: int) -> Decimal:
    try:
        return rt.bounded_decimal(value, "Число в данных теста")
    except rt.EmulatorLimit as error:
        raise CompileError(error.message, line, col) from None


def _arguments(text: str, method: str, line: int, col: int) -> tuple:
    def freeze(value):
        if isinstance(value, list):
            return tuple(map(freeze, value))
        if isinstance(value, (dict, float)):
            raise ValueError
        if isinstance(value, Decimal):
            return _test_number(value, line, col)
        return value

    try:
        values = json.loads(text, parse_float=Decimal, parse_int=Decimal)
        if not isinstance(values, list):
            raise ValueError
        return freeze(values)
    except (ValueError, RecursionError, ArithmeticError):
        raise CompileError(f"{method}: параметры должны быть JSON-массивом простых значений или массивов",
                           line, col) from None


def _literal(node):
    if isinstance(node, ArrayLit):
        return tuple(map(_literal, node.elements))
    if isinstance(node, NumberLit):
        return _test_number(Decimal(node.value), node.line, node.col)
    if isinstance(node, DateLit):
        return rt.date_from_value(node.value)
    if isinstance(node, NullLit):
        return rt.NULL
    if isinstance(node, UndefLit):
        return None
    return node.value


def _settings(m):
    for mark in m.test_marks:
        value = mark.label
        if mark.kind == "параметры":
            value = _literal(mark.value)
        elif mark.kind == "ожидается":
            value = rt.serialize(rt.to_vm(_literal(mark.value)))
        yield mark.kind, value, mark.label, mark.line, mark.col
    for kind, value, line in m.test_comments():
        if kind == "параметры":
            value = _arguments(value, m.name, line, 1)
        yield kind, value, "", line, 1


def discover(module: Module, name: str = "") -> Iterator[Case]:
    active = {m.name.lower(): m for m in test_methods(module)}
    skipped = set()
    for m in module.methods:
        key = m.name.lower()
        if not m.is_test or key in skipped:
            continue
        line, col = m.name_position
        inactive = key not in active
        if inactive:
            skipped.add(key)
        elif m is not active[key]:
            continue
        rows, tags, settings = [], [], {}
        for kind, value, label, y, x in _settings(m):
            if kind == "тег":
                tags.append(label)
            elif kind == "параметры":
                rows.append((value, label, y, x))
            elif kind in settings:
                raise CompileError(f"{m.name}: повторное ожидание или причина пропуска", y, x)
            elif kind == "ожидается" and (not m.is_func or not value):
                raise CompileError(f"{m.name}: непустой эталон результата допустим только для функции", y, x)
            elif kind == "пропустить" and not value:
                raise CompileError(f"{m.name}: нужна причина пропуска", y, x)
            else:
                settings[kind] = value
        inject = bool(m.params and m.params[0].name.lower() == "проверка")
        skip = "метод вне активных веток ВМ" if inactive else settings.get("пропустить")
        for i, (args, label, y, x) in enumerate(rows or [((), "", line, col)], 1):
            if not inactive and not required_args(m) <= len(args) + inject <= len(m.params):
                raise CompileError(f"{m.name}: неверное число аргументов в наборе {i}", y, x)
            yield Case(m.name, name, line, col, settings.get("ожидается"), args, i if rows else 0,
                       skip, inject=inject, is_func=m.is_func, label=label, tags=tuple(tags))


def _invoke(vm, case, call):
    checks = Checks(vm)
    args = case.arguments
    if case.inject:
        args = (checks.wrap(), *args)
    try:
        value = vm.deref(call(vm.call, case.entry, *args))
    except rt.OneCError as error:
        if checks.exception is None:
            raise
        message = rt.from_utf16(error.message)
        if checks.exception != message:
            raise Verdict("FAIL", f"ожидалось исключение «{checks.exception}», получено «{message}»",
                           error, checks.exception, message) from None
        return None
    if checks.exception is not None:
        raise Verdict("FAIL", f"не возникло исключение «{checks.exception}»", expected=checks.exception)
    if case.expected is not None:
        actual = rt.serialize(value)
        if actual != case.expected:
            raise Verdict.mismatch(case.expected, actual)
        return actual
    if case.is_func:
        if not isinstance(value, bool):
            raise Verdict("ERROR", "Функция теста должна вернуть Булево или иметь эталон «// ожидается: …»")
        if not value:
            raise Verdict("FAIL", "Функция теста вернула Ложь", expected="Истина", actual="Ложь")
    elif case.inject and not checks.count:
        raise Verdict("ERROR", "Тест не выполнил ни одной проверки")
    return None


def _failure(error):
    if isinstance(error, HTTPMismatch):
        return "FAIL"
    if isinstance(error, StepLimit):
        return "TIMEOUT"
    return "UNSUPPORTED" if isinstance(error, rt.EmulatorLimit) else "ERROR"


def _run(case, make_vm, plan):
    start = perf_counter()
    if case.skip is not None:
        return Result(case, "SKIP", case.module, case.line, case.col, 0.0, case.skip, ())
    vm = make_vm()
    problems = []
    actual = None
    notifications = []
    vm.on_async_error = notifications.append

    def call(fn, *args):
        result = fn(*args)
        if notifications:
            raise notifications.pop(0).error()
        return result

    def record(phase, error):
        line, col = error.line, error.col
        module = case.module
        message = rt.from_utf16(error.message)
        if line and plan._linked:
            module, line = plan._linked.origin(line)
            message = plan._linked.display(message)
        elif not line:
            line, col = case.line, case.col
        status = error.status if isinstance(error, Verdict) else _failure(error)
        problems.append(Problem(phase, status, message, dict(plan._files).get(module, case.file),
                                module, line, col, getattr(error, "expected", None), getattr(error, "actual", None)))

    phase = "module"
    try:
        call(vm.run_main)
        if case.before:
            phase = "setup"
            call(vm.call, case.before)
        phase = "test"
        actual = _invoke(vm, case, call)
    except (Verdict, rt.OneCError, rt.EmulatorLimit) as error:
        record(phase, error)
    for notification in notifications:
        record(phase, notification.error())
    notifications.clear()
    if case.after and phase != "module" and not any(p.status == "TIMEOUT" for p in problems):
        try:
            vm.call(case.after)
        except (Verdict, rt.OneCError, rt.EmulatorLimit) as error:
            record("teardown", error)
        for notification in notifications:
            record("teardown", notification.error())
    if vm.http is not None and not problems:
        try:
            vm.http.verify()
        except HTTPMismatch as error:
            record("http", error)
    try:
        vm.files.check_closed()
    except (rt.OneCError, rt.EmulatorLimit) as error:
        record("files", error)
    finally:
        vm.files.abort()
    primary = next((p for p in problems if p.status != "SKIP"), problems[0] if problems else None)
    if primary is None:
        module, line, col = case.module, case.line, case.col
    else:
        module, line, col = primary.module, primary.line, primary.col
        if actual is None:
            actual = primary.actual
    message = ". ".join(("Ошибка очистки: " if p.phase == "teardown" else "") + p.message for p in problems)
    return Result(case, primary.status if primary else "PASS", module, line, col, perf_counter() - start,
                  message, tuple(vm.messages), actual, tuple(problems))


def plan_tests(source: str | Module | Linked, *, select: Callable[[Case], bool] | None = None,
               files: dict[str, str] | None = None) -> TestPlan:
    """Компиляция и проверка всех случаев до создания первой ВМ."""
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
        entries[owner, original.lower()] = method.name
    cases = []
    for name, tree in (linked.sources if linked else {"": module}).items():
        try:
            hooks = {}
            for method in tree.methods:
                key = method.name.lower()
                if key not in TEST_HOOKS or not guard_active(method.preproc, VM_SYMBOLS):
                    continue
                if method.is_func or method.params:
                    raise CompileError(f"{method.name}: нужна процедура без параметров", *method.name_position)
                hooks[key] = entries[name, key]
            for case in discover(tree, name):
                cases.append(replace(case, file=(files or {}).get(name, ""),
                                     entry=entries.get((name, case.name.lower()), ""),
                                     before=hooks.get("передкаждымтестом", ""),
                                     after=hooks.get("послекаждоготеста", "")))
        except CompileError as e:
            if linked:
                raise LinkError(name, e.message, e.line, e.col) from None
            raise
    return TestPlan(tuple(cases), tuple(c for c in cases if select is None or select(c)), program, linked, tuple((files or {}).items()))


def run_tests(source: str | Module | Linked | TestPlan, *, select: Callable[[Case], bool] | None = None,
              env_factory: Callable[[], rt.RuntimeEnv] = rt.RuntimeEnv,
              clock_factory: Callable[[], Clock] = Clock,
              files_factory: Callable[[], MemoryFiles] = MemoryFiles,
              http: HTTPScenario | None = None,
              max_steps: int | None = DEFAULT_MAX_STEPS) -> Iterator[Result]:
    """Один байт-код на набор, отдельные окружение и ВМ для каждого запуска."""
    if isinstance(source, TestPlan) and select is not None:
        raise ValueError("Задайте отбор при построении плана")
    plan = source if isinstance(source, TestPlan) else plan_tests(source, select=select)

    def make_vm():
        return VM(plan._program, env=env_factory(), clock=clock_factory(), files=files_factory(),
                  http=http, max_steps=max_steps)

    for case in plan.selected:
        yield _run(case, make_vm, plan)


@dataclass(frozen=True)
class Finding:
    file: str
    module: str
    line: int
    col: int
    code: str
    message: str
    blocking: bool


@dataclass(frozen=True)
class Report:
    plan: TestPlan | None
    results: tuple[Result, ...]
    exit_code: int
    stop: str = ""
    listing: bool = False
    problems: tuple[Problem, ...] = ()
    diagnostics: tuple[Finding, ...] | None = None
    analysis_incomplete: bool = False

    def items(self) -> Iterator[tuple[Case, Result | None]]:
        if self.plan:
            for i, case in enumerate(self.plan.selected):
                yield case, self.results[i] if i < len(self.results) else None

    @property
    def counts(self) -> dict[str, int]:
        found = len(self.plan.cases) if self.plan else 0
        selected = len(self.plan.selected) if self.plan else 0
        return dict(found=found, filtered=found - selected, selected=selected,
                    started=sum(r.case.skip is None for r in self.results),
                    skipped=sum(r.status == "SKIP" for r in self.results),
                    not_run=0 if self.listing else selected - len(self.results))

    @property
    def statuses(self):
        return Counter(r.status for r in self.results)


def report_tests(plan: TestPlan, *, listing=False, strict=False, fail_fast=False, on_result=None, **options) -> Report:
    return collect_results(plan, run_tests(plan, **options), listing=listing, strict=strict,
                           fail_fast=fail_fast, on_result=on_result)


def collect_results(plan: TestPlan, results: Iterator[Result], *, listing=False, strict=False,
                    fail_fast=False, on_result=None) -> Report:
    if not plan.selected:
        return Report(plan, (), 2, "empty", listing)
    if listing:
        return Report(plan, (), 0, listing=True)
    completed = []
    code = 0
    for r in results:
        completed.append(r)
        if on_result:
            on_result(r)
        if any(p.status in ("UNSUPPORTED", "TIMEOUT") for p in r.problems):
            code = 4
        elif r.status in ("FAIL", "ERROR") or strict and r.status == "SKIP":
            code = code or 1
        if fail_fast and code:
            return Report(plan, tuple(completed), code, "fail_fast")
    return Report(plan, tuple(completed), code)
