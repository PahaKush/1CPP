# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Повторный запуск в одном процессе с неизменными параметрами отбора и ВМ."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from .bytecode import Program
from .lexer import EVALUATE_WORDS, EXECUTE_WORDS
from .testing import Report, TestPlan, collect_results, run_tests


def _affected(old: Program, new: Program, changed: set[str]) -> set[str]:
    """При снятии экспорта вызов исчезает из нового байт-кода. Нужны обе версии."""
    callers = defaultdict(set)
    affected = changed.copy()
    for program in (old, new):
        for method in program.methods:
            owner = method.origin[0]
            for i in range(method.entry, method.exit):
                instruction = program.code[i]
                if instruction.op in ("CallLoc", "CallLocF"):
                    target = program.methods[instruction.arg].origin[0]
                    if target != owner:
                        callers[target].add(owner)
                elif instruction.op in ("CallGlb", "CallGlbF"):
                    name = program.constants[instruction.arg][1].lower()
                    if name in EXECUTE_WORDS or name in EVALUATE_WORDS:
                        affected.add(owner)
    pending = list(affected)
    while pending:
        for caller in callers[pending.pop()] - affected:
            affected.add(caller)
            pending.append(caller)
    return affected


class Watch:
    """Храним один снимок исходников и результатов. ВМ и её состояние не переиспользуем."""

    def __init__(self):
        self.paths = {}
        self.sources = {}
        self.trees = {}
        self._pending: set[str] = set()
        self.plan: TestPlan | None = None
        self.report: Report | None = None
        self.source_error: Report | None = None
        self.environment = None
        self.reused = 0

    def update(self, files, sources):
        paths = {name: str(path) for name, path in files.items()}
        if self.paths != paths:
            # Новый модуль может перехватить имя даже без вызова через точку.
            self.trees.clear()
            self.report = None
        changed = {name for name in sources if self.sources.get(name) != sources[name]}
        if changed or self.paths != paths:
            self.source_error = None
            self.plan = None
            self._pending.update(changed)
            for name in changed:
                self.trees.pop(name, None)
        self.paths, self.sources = paths, dict(sources)

    def failed(self, report: Report, *, source_error: bool):
        self.report = None
        self.reused = 0
        self.plan = report.plan
        self.source_error = report if source_error else None

    def parse(self, name, parser):
        if name not in self.trees:
            self.trees[name] = parser()
        return self.trees[name]

    def run(self, plan, *, environment, on_result=None, on_cached_stop=None, strict=False, fail_fast=False, **options):
        cached = {}
        if self.report and self.environment == environment:
            if self.plan is plan:
                return None
            if plan._linked:
                affected = _affected(self.report.plan._program, plan._program, self._pending)
                cached = {r.case.id: r for r in self.report.results if r.case.module not in affected}

        def results():
            todo = replace(plan, selected=tuple(c for c in plan.selected if c.id not in cached))
            fresh = run_tests(todo, **options)
            for case in plan.selected:
                if case.id in cached:
                    yield cached[case.id]
                else:
                    result = next(fresh)
                    if on_result:
                        on_result(result)
                    yield result

        self.report = None
        self.reused = 0
        report = collect_results(plan, results(), strict=strict, fail_fast=fail_fast)
        if on_cached_stop and report.stop == "fail_fast" and report.results[-1].case.id in cached:
            on_cached_stop(report.results[-1])
        self.reused = sum(r.case.id in cached for r in report.results)
        self._pending.clear()
        self.report, self.plan, self.environment = report, plan, environment
        return report
