# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Статический анализатор 1C++ — проверки до компиляции и запуска."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict, deque

from ..ast_utils import walk
from ..bslcheck import check
from ..configuration import context_kind, standalone_context
from ..context import UNKNOWN, ModuleContext, ModuleKind
from ..errors import too_deep
from ..lexer import normalize_newlines
from ..nodes import CForStmt, FuncCall, IfStmt, Module, NewObj, SwitchStmt, VarRef
from ..platform_data import ABSENT_VALUES, FORM_CONTEXT_VALUES, THIS_OBJECT, common_value_modes
from ..query_check import query_issues
from ..semantic import (
    Prepared,
    is_suppressed,
    prepare,
    undefined_call_text,
    undefined_calls,
    undefined_reads,
    undefined_text,
)
from ..transpiler import BSLTranspiler
from .analyzer import Analyzer
from .common import navigates_from, statement_lists, sub_bodies
from .diagnostics import PLATFORM_CODES, RULES, Diagnostic
from .style import style_warnings

__all__ = ["RULES", "Diagnostic", "config_errors", "lint", "navigates_from", "platform_rules", "sub_bodies"]

_WORD = re.compile(r"\w*")


def lint(module, info: bool = False, extern=frozenset(), context: ModuleContext | None = None,
         form: bool | None = None, *, audit: bool = False, performance: bool = False,
         queries: bool = False, query_style: bool = False, linked_contexts=None, style: bool = False,
         env=None) -> list[Diagnostic]:
    """Предупреждения анализатора. info включает I4xx, style — W5xx, audit — W6xx и уточнение типов,
    performance — W7xx, queries — W8xx, query_style — W8xx и W9xx. module — дерево (Module, плоский список
    parse_program()) или подготовленный модуль (semantic.prepare). Ошибки компиляции — исключением CompileError, как у
    компилятора. extern — имена глобального контекста конфигурации (общие модули, Перем … Экспорт модуля приложения),
    которых нет среди проверяемых: на них нет W100. context — модуль в известной конфигурации (onecpp.configuration;
    без него — описатель подготовленного модуля): чтение до присваивания — E100, неизвестный вызов — E101, ошибки (все
    сразу, а не первая, как у компилятора); отключить их нельзя — 1С их тоже не пропустит. form — делят ли директивы
    клиент и сервер, когда описателя нет, а вызывающий знает вид модуля (склейка общих модулей — нет); без него — по
    описателю или директивам текста."""
    prepared = prepare(module, context, extern=extern, form=form)
    try:
        a = Analyzer(prepared.module, prepared.extern, prepared.context, prepared.form,
                     audit=audit, performance=performance, linked_contexts=linked_contexts, env=env)
        a.run()
        if queries or query_style:
            a.diags.extend(query_warnings(prepared, query_style))
    except RecursionError:
        raise too_deep() from None
    diags = [d for d in a.diags if (info or d.code[0] != "I")
             and (d.code[0] == "E" or not is_suppressed(prepared.module, d.code, d.line))]
    if style:
        diags.extend(style_warnings(prepared))
    return sorted(diags, key=lambda d: (d.line, d.col, d.code))


def query_warnings(prepared, query_style):
    return [Diagnostic(code, message, line, col)
            for line, col, code, message in query_issues(prepared.module, prepared.context, query_style)
            if not is_suppressed(prepared.module, code, line)]


def _source_positions(module: Module, source_map: list[int]):
    """Группируем имена по строке оператора в карте BSL. Само имя может стоять на следующей строке."""
    mapped = set(source_map)
    starts = [(0, 0)]
    for owner in (module, *module.methods):
        for body in statement_lists(owner.body):
            for stmt in body:
                starts.append((stmt.line, stmt.col))
                if isinstance(stmt, CForStmt):
                    starts.extend((s.line, s.col) for s in (stmt.init, stmt.step) if s and s.line in mapped)
                elif isinstance(stmt, IfStmt):
                    starts.extend((cond.line, cond.col) for cond, _ in stmt.branches[1:])
                elif isinstance(stmt, SwitchStmt):
                    starts.extend((values[0].line, values[0].col) for values, _ in stmt.cases if values)
    starts.sort()
    positions = defaultdict(set)
    for node in walk(module):
        if isinstance(node, (FuncCall, VarRef)) and node.col:
            word, pos = node.name.lower(), (node.line, node.col)
        elif isinstance(node, NewObj) and node.name_position[0]:
            word, pos = node.type_name.lower(), node.name_position
        else:
            continue
        start = starts[bisect_right(starts, (node.line, node.col)) - 1][0]
        positions[start or node.line, word, type(node)].add(pos)
    return {key: deque(sorted(values)) for key, values in positions.items()}


def platform_rules(module, source: str | None = None, context=None, transpiled=None,
                   extern=frozenset(), *, env=None) -> list[Diagnostic]:
    """B005 (метода, свойства, перечисления, типа нет в контексте: ПоказатьВопрос в &НаСервере fn) и B006 (опечатка в
    функции или типе платформы: СтрДлинна, Новый Масив) — bslcheck по BSL транслятора, в строках 1C++ (карта строк
    транслятора; строки служебных функций пропускаются). Контекст — только явный context (server, client, extconn,
    form, object, command). По директивам в тексте 1C++ нельзя надёжно отличить общий модуль, команду и форму.
    Без явно заданного контекста B005 пропускается.
    module — дерево или подготовленный модуль (semantic.prepare); transpiled — готовые (транслятор, BSL); source — текст
    1C++ для колонки. extern — имена глобального контекста конфигурации (--extern): не опечатка и не чужой контекст, как
    и в lint. context — и ModuleContext (--config; без него — описатель подготовленного модуля): тогда контекст
    bslcheck — ModuleContext.module_kind(), BSL — как у onecpp bsl --config (тот же транслятор), а имена конфигурации и
    собственные — не опечатка."""
    config = (context if isinstance(context, ModuleContext)
              else module.context if isinstance(module, Prepared) else None)
    if config is not None:
        extern = frozenset(extern) | config.config_names
    kind = (config.module_kind() if config is not None else context if isinstance(context, ModuleKind)
            else context_kind(context) if context else UNKNOWN)
    if transpiled is None:
        # Синтетический контекст нужен для генерации команды. Сам по себе он
        # не означает, что вызывающий уже проверил чтения имён через E100/W100.
        generation = standalone_context("command") if config is None and kind.command else config
        module = prepare(module, generation, extern=extern)
        # вид модуля без описателя — по --context, как у onecpp bsl --context: делят ли директивы клиент и сервер
        t = BSLTranspiler(context=generation, form=None if generation is not None or kind is UNKNOWN else kind.directives)
        transpiled = (t, t.transpile(module))
    if isinstance(module, Prepared):
        if config is module.context:
            extern = frozenset(extern) | module.extern
        module = module.module
    t, bsl = transpiled
    positions = None
    reported = set()
    bsl_lines = normalize_newlines(bsl).split("\n")
    source_lines = normalize_newlines(source).split("\n") if source is not None else []
    out = []
    for d in check(bsl, kind=kind, extern={n.lower() for n in extern}, env=env):
        if (d.code == "B005" and d.kind in ("p", "e") and config
                and (d.name.lower() in THIS_OBJECT
                     or kind.directives and d.name.lower() in FORM_CONTEXT_VALUES
                     or kind.checks_absent_values and d.name.lower() in ABSENT_VALUES
                     or config.complete and kind.measured_values and d.name.lower() in common_value_modes())):
            continue  # E100 или W100 сообщает о том же чтении по исходному дереву.
        line = t.source_line(d.line)
        if d.code not in PLATFORM_CODES or not line or not 1 <= d.line <= len(bsl_lines) \
                or is_suppressed(module, d.code, line):
            continue
        if d.code == "B024":
            col = d.col
            if line <= len(source_lines):
                original, generated = source_lines[line - 1], bsl_lines[d.line - 1]
                start = original.find("#")
                if start >= 0:
                    prefix = generated[generated.find("#"):d.col - 1]
                    col = start + 1 + (len(prefix) if original.startswith(prefix, start) else 0)
            out.append(Diagnostic(d.code, d.message, line, col))
            continue
        text = bsl_lines[d.line - 1]
        word = (d.name or _WORD.match(text, d.col - 1).group()).lower()
        if positions is None:
            positions = _source_positions(module, t.source_map)
        # У «Новый Имя(…)» и вызова функции одинаковое продолжение после имени.
        if d.kind == "t" or text.endswith("Новый ", 0, d.col - 1):
            role = NewObj
        else:
            role = FuncCall if d.kind == "m" or d.code == "B006" else VarRef
        matches = positions.get((line, word, role))
        if matches:
            line, col = matches.popleft() if len(matches) > 1 else matches[0]
            # Транслятор может вывести один и тот же шаг цикла перед каждым Продолжить.
            key = line, col, d.code, d.message
            if key in reported or is_suppressed(module, d.code, line):
                continue
            reported.add(key)
        else:
            col = 1
        out.append(Diagnostic(d.code, d.message, line, col))
    return sorted(out, key=lambda d: (d.line, d.col, d.code))


def merge_platform_diagnostics(diagnostics, platform):
    """При известном контексте E101 уточняет B006 для того же вызова."""
    unknown_calls = {(d.line, d.col) for d in diagnostics if d.code == "E101"}
    combined = diagnostics + [d for d in platform if d.code != "B006" or (d.line, d.col) not in unknown_calls]
    return sorted(combined, key=lambda d: (d.line, d.col, d.code))


def config_errors(module: Module, context: ModuleContext, extern=frozenset()) -> list[Diagnostic]:
    """E100 и E101 модуля в известной конфигурации без остальных правил анализатора — у каталога (check_modules) их
    даёт анализатор склеенного модуля. module — после lower (Prepared.module)."""
    try:
        out = []
        if context.complete:
            out.extend(Diagnostic("E100", undefined_text(u), u.node.line, u.node.col)
                       for u in undefined_reads(module, extern, context))
        out.extend(Diagnostic("E101", undefined_call_text(u), u.node.line, u.node.col)
                   for u in undefined_calls(module, context, extern))
    except RecursionError:
        raise too_deep() from None
    return sorted(out, key=lambda d: (d.line, d.col, d.code))


def configuration_warnings(module: Module, context: ModuleContext, extern=frozenset(), linked_modules=frozenset()
                           ) -> list[Diagnostic]:
    """Проверки выгрузки до склейки. Сигнатуры модулей каталога проверяет компоновщик по текущему исходнику."""
    try:
        analyzer = Analyzer(module, extern, context)
        for scope in analyzer.scopes():
            analyzer.configuration_rules(scope, linked_modules)
    except RecursionError:
        raise too_deep() from None
    return [d for d in analyzer.diags if not is_suppressed(module, d.code, d.line)]
