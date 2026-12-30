# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Командная строка 1C++.

    onecpp bsl программа.1cpp [-o модуль.bsl] [--tabs] [--check] [--comments] [--context …]   транспиляция в код 1С
    onecpp bytecode программа.1cpp [-o листинг.txt]                 листинг байт-кода
    onecpp run программа.1cpp|модуль.bsl [--engine vm|oscript] [--entry Метод] [--max-steps N] [--now ДАТА]
               [--file-root КАТАЛОГ [--allow-write]] [--http-scenario ФАЙЛ] [--timeout С] [арг ...]
    onecpp run каталог --entry Модуль.Метод [--include-bsl] [--max-steps N] [--now ДАТА]
               [--file-root КАТАЛОГ [--allow-write]] [--http-scenario ФАЙЛ] [арг ...]
    onecpp test файл.1cpp|модуль.bsl|каталог [--list | --watch] [--format text|json|junit] [-k ИМЯ] [--tag ТЕГ] [--exclude-tag ТЕГ]
                [--strict] [--fail-fast] [--max-steps N] [--now ДАТА] [--file-root КАТАЛОГ] [--http-scenario ФАЙЛ]
    onecpp verify файл.1cpp|модуль.bsl|каталог [--strict] [--format text|json|junit]  анализ, запросы и тесты
    onecpp check программа.1cpp [--strict] [--info] [--style] [--extern ФАЙЛ] [--context …] [--module common]   только разбор и
                                                                    проверки (common — общий модуль: без Перем и тела)
    onecpp check каталог [--strict] [--info] [--style] [--extern ФАЙЛ] [--context …] то же для конфигурации: <Имя>.1cpp —
                                                                    общий модуль Имя, проверки через модули
    onecpp bslcheck модуль.bsl|каталог … [--context …] [--config ВЫГРУЗКА]    проверка BSL
    onecpp frombsl модуль.bsl [-o модуль.1cpp]                 перевод BSL в 1C++

check и verify принимают --style, --audit и --performance. В verify проверка запросов
включена всегда. В check и bslcheck выберите --queries или --query-style.
--config ВЫГРУЗКА задаёт каталог XML для bsl, check, bslcheck, verify и run в эмуляторе.
bsl, check и verify проверяют имена и вызовы по данным конфигурации (E100, E101).
Для bsl, check, bslcheck, verify и run укажите --metadata-extension ВЫГРУЗКА для каждого расширения.

--extern ФАЙЛ — имена глобального контекста конфигурации, которых нет среди
проверяемых модулей: общие модули на BSL (МойОбщийМодуль), Перем … Экспорт
модуля приложения (ПараметрыПриложения). Через пробел, запятую или с новой строки,
«//» — комментарий; на них нет W100. Ключ можно повторить.

check показывает и B005, B006 bslcheck по BSL транслятора: метода, свойства, перечисления
или типа нет в контексте модуля, опечатка в функции или типе платформы. --context server|client|extconn|form|object|command
задаёт контекст модуля. Без него и без выгрузки B005 молчит. Служебные функции bsl получают в форме
&НаКлиентеНаСервереБезКонтекста, в команде (--context command) — &НаКлиентеНаСервере.
В общем модуле они остаются без директивы. Без подсказок модуль с директивами считается формой.

run выполняет программу в ВМ. Для отдельного файла 1C++ доступен --engine oscript.
Предел --max-steps N по умолчанию у test и verify равен 2 млн операций на случай,
у run ограничения нет. Для OneScript --timeout задаётся в секундах (по умолчанию 120).
bsl --check проверяет результат через oscript -check.

Коды выхода. 0 — успех, 1 — ошибка выполнения, сбой проверки или блокирующее
предупреждение, 2 — ошибка входных данных, компиляции или пустая выборка,
3 — нарушение модели байт-кода, 4 — ограничение ВМ или таймаут OneScript,
130 — прервано Ctrl+C. Для отчётов test и verify используйте --format json или junit.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

from . import __version__
from .errors import CompileError
from .lexer import read_source
from .preproc import CONTEXT_MODES
from .runtime_base import EmulatorLimit, OneCError, VMError, from_utf16


def _arg(text: str):
    """Аргумент командной строки -> значение: число (по правилам Число() 1С — «NaN», «1e5»
    остаются строками), Истина/Ложь или строка."""
    from .numbers import parse_number

    low = text.lower()
    if low in ("истина", "true"):
        return True
    if low in ("ложь", "false"):
        return False
    try:
        return parse_number(text) if text.strip() else text
    except OneCError:
        return text


def _clock_factory(text: str):
    from datetime import datetime

    from .clock import VirtualClock

    try:
        if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{3})?(?:Z|[+-]\d\d:[0-5]\d)?", text, re.ASCII):
            raise ValueError
        now = datetime.fromisoformat(text.replace("Z", "+00:00"))
        VirtualClock(now)  # проверить также границы UTC до чтения модуля
    except (ValueError, OverflowError):
        raise argparse.ArgumentTypeError("ожидается дата и время вида 2024-02-29T23:59:59.999+03:00") from None
    return partial(VirtualClock, now)


def _tag(text: str) -> str:
    if not text.strip():
        raise argparse.ArgumentTypeError("тег не может быть пустым")
    return text.strip()


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value <= 0:
        raise argparse.ArgumentTypeError("ожидается положительное целое число")
    return value


def _stream(stream, text: str) -> None:
    if getattr(stream, "buffer", None) is not None and not stream.isatty():
        stream.flush()
        stream.buffer.write(text.encode("utf-8", "backslashreplace"))
    else:
        encoding = getattr(stream, "encoding", None)
        if encoding:
            text = text.encode(encoding, "backslashreplace").decode(encoding)
        stream.write(text)


class _Parser(argparse.ArgumentParser):
    def _print_message(self, message, file=None):
        if message:
            _stream(file or sys.stderr, message)


def _error(text: str) -> None:
    _stream(sys.stderr, text + "\n")


def _where(path, line=0, col=0) -> str:
    if not line:
        return str(path)
    return f"{path}:{line}:{col}" if col else f"{path}:{line}"


def _print(text: str) -> None:
    _stream(sys.stdout, text + "\n")


def _write(text: str, out: str | None, *, bsl: bool = False) -> None:
    if not text.endswith("\n"):
        text += "\n"
    if out:
        # У файла для Конфигуратора BOM. Переводы строк у файла и потока одинаковые.
        Path(out).write_bytes(text.encode("utf-8-sig" if bsl else "utf-8"))
    else:
        _stream(sys.stdout, text)


def _warn(warnings: list[str], path: str) -> None:
    for w in warnings:
        _error(f"{path}: предупреждение: {w}")


def read_extern(files: list[str]) -> frozenset[str]:
    """Имена из файлов --extern: через пробел, запятую или с новой строки; «//» до конца строки — комментарий."""
    names: set[str] = set()
    for f in files:
        for line in read_source(f).splitlines():
            names.update(x for x in re.split(r"[\s,;]+", line.split("//", 1)[0]) if x)
    return frozenset(names)


def _entry_outside_preproc(module, entry: str, engine: str) -> str:
    """Текст ошибки, если у точки входа нет варианта, активного в этой среде (эмулятор — символы внешнего
    соединения, OneScript — все символы ложны); пустая строка — вариант есть."""
    from .preproc import OSCRIPT_SYMBOLS, VM_SYMBOLS, guard_active, guard_text

    named = [m for m in module.methods if m.name.lower() == entry.lower()]
    symbols, where = ((OSCRIPT_SYMBOLS, "OneScript считает ложными все символы препроцессора") if engine == "oscript"
                      else (VM_SYMBOLS, "эмулятор выполняет код внешнего соединения (" + ", ".join(sorted(VM_SYMBOLS)) + ")"))
    if any(guard_active(m.preproc, symbols) for m in named):
        return ""
    return f"метод {entry} объявлен только под {guard_text(named[0].preproc)}, а {where} — в модуле его нет"


def config_context(config: str, path: str | Path, context: str | None, module=None, *, extensions=(), common=False):
    """Выгрузка задаёт вид существующего модуля. Для нового модуля вид задаёт --context.
    У отдельного файла без --module common и --context определяем форму по директивам."""
    from .configuration import read_configuration

    cfg = read_configuration(config, extensions=extensions)
    return _module_config_context(cfg, Path(path).stem, context, module, common=common)


def _module_config_context(cfg, stem: str, context: str | None, module=None, *, common=False):
    from .configuration import module_context
    from .context import form_module

    inferred = not common and context is None and module is not None and form_module(module)
    ctx = module_context(cfg, stem, default_context="form" if inferred else context, common=common)
    return replace(ctx, inferred_form=True) if inferred and not ctx.kind else ctx


def _source_diagnostics(module, source, ctx, a, extern):
    """Проверка отдельного исходника, в том числе модуля выгрузки в смешанном каталоге."""
    from .lint import lint, merge_platform_diagnostics, platform_rules
    from .semantic import check_methods_only, prepare

    common = a.module == "common"
    form = False if common and ctx is None else None
    if common and (ctx is None or ctx.kind not in ("Common", "CommandModule")):
        check_methods_only(module, ctx)
    # lower+analyze — один раз на анализатор и BSL для bslcheck; с --config описатель модуля (ModuleContext)
    # даёт E100/E101, а platform_rules — контекст bslcheck, BSL и имена конфигурации
    prepared = prepare(module, ctx, extern=extern, form=form)
    diags = lint(prepared, info=a.info, extern=extern, form=form,
                 audit=a.audit, performance=a.performance, queries=a.queries, query_style=a.query_style, style=a.style)
    platform = platform_rules(prepared, source, a.context, extern=extern)
    return merge_platform_diagnostics(diags, platform)


def _check_dir(path: Path, a, extern: frozenset[str]) -> int:
    """Склеиваем общие модули. С --config остальные модули выгрузки проверяем по одному."""
    from .linker import LinkError, check_modules, module_files, read_modules
    from .parser import parse

    try:
        files = module_files(path)
        sources = read_modules(path, files=files)
    except (OSError, ValueError) as e:
        _error(f"{path}: {e}")
        return 2
    if not sources:
        _error(f"{path}: нет модулей *.1cpp")
        return 2
    by_file = {name: [] for name in files}
    contexts = None
    if a.config is not None:
        from .configuration import module_place, read_configuration

        try:
            cfg = read_configuration(a.config, extensions=a.metadata_extension)
        except (OSError, ValueError) as e:
            _error(f"{path}: --config: {e}")
            return 2

        def context_for(name, module):
            try:
                return _module_config_context(cfg, name, a.context, common=True)
            except (OSError, ValueError) as e:
                raise LinkError(name, f"--config: {e}") from None

        contexts = context_for
        for name in files:
            place = module_place(name)
            if not place or place[0] == "Common":
                continue
            source = sources.pop(name)
            try:
                module = parse(source)
                ctx = _module_config_context(cfg, name, a.context, module, common=a.module == "common")
                by_file[name] = _source_diagnostics(module, source, ctx, a, extern)
            except CompileError as e:
                _error(f"{_where(files[name], e.line, e.col)}: {e.message}")
                return 2
            except (OSError, ValueError) as e:
                _error(f"{files[name]}: --config: {e}")
                return 2

    try:
        if sources:
            _, diags = check_modules(sources, info=a.info, extern=extern, context=a.context, contexts=contexts,
                                     audit=a.audit, performance=a.performance, queries=a.queries,
                                     query_style=a.query_style, style=a.style)
            for d in diags:
                by_file.setdefault(d.module, []).append(d)
    except OSError as e:
        # Сигнатуры вызываемых модулей выгрузки читаются при анализе места вызова.
        _error(f"{path}: --config: {e}")
        return 2
    except LinkError as e:
        where = files.get(e.module, path)
        _error(f"{_where(where, e.line, e.col)}: {e.message}")
        return 2
    found = [(name, d) for name, diags in by_file.items() for d in diags]
    for module, d in found:
        _print(f"{_where(files.get(module, path), d.line, d.col)}: {d.code} {d.message}")
    warnings = sum(d.code[0] in "WB" for _, d in found)
    errors = sum(d.code[0] == "E" for _, d in found)
    summary = (f"ошибок {errors}, предупреждений {warnings}" if errors else
               f"ошибок нет, предупреждений {warnings}" if warnings else "ошибок и предупреждений нет")
    _print(f"{path}: модулей {len(files)}, {summary}")
    return 2 if errors else 1 if a.strict and warnings else 0


def _execute_vm(program, a, entry):
    from .http_transport import HTTPMismatch, HTTPScenario
    from .local_files import LocalFiles
    from .runtime import serialize
    from .vm import VM

    http = HTTPScenario.load(a.http_scenario) if a.http_scenario is not None else None
    files = LocalFiles(a.file_root, writable=a.allow_write) if a.file_root is not None else None
    clock = a.clock_factory() if a.clock_factory else None
    vm = VM(program, max_steps=a.max_steps, env=a.env, clock=clock, files=files, http=http)
    try:
        vm.run_main()
        if entry:
            result = serialize(vm.deref(vm.call(entry, *[_arg(x) for x in a.args])))
        if vm.http is not None:
            vm.http.verify()
        vm.files.finish()
    except BaseException as e:
        vm.files.abort()
        if isinstance(e, HTTPMismatch):
            raise OneCError(e.message, e.line, col=e.col) from None
        raise
    finally:
        for message in vm.messages:
            _print(message)
    if entry:
        _print(f"=> {result}")
    return 0


def _vm_files(path, *, include_bsl):
    from .linker import module_files

    files = module_files(path, suffixes=(".1cpp", ".bsl")) if include_bsl else module_files(path)
    if not files:
        raise ValueError("нет модулей *.1cpp и *.bsl" if include_bsl else "нет модулей *.1cpp")
    return files


def _run_dir(path: Path, a) -> int:
    """До запуска точки входа разбираем и компилируем все выбранные общие модули."""
    from .bytecode import compile_program
    from .linker import LinkError, link, link_error, read_modules

    if a.engine != "vm":
        _error(f"{path}: каталог выполняется только в эмуляторе (--engine vm)")
        return 2
    module_name, _, method = (a.entry or "").rpartition(".")
    if not module_name or not method:
        _error(f"{path}: для каталога нужен --entry Модуль.Метод")
        return 2
    current = path
    linked = None

    def parse_source(name, text):
        nonlocal current
        current = files[name]
        return _vm_source(current, text)

    try:
        files = _vm_files(path, include_bsl=a.include_bsl)
        sources = read_modules(path, files=files)
        linked = link(sources, vm_only=True, parse_source=parse_source)
        try:
            entry = linked.qualified(module_name, method)
        except KeyError:
            _error(f"{path}: метод {a.entry} не найден")
            return 2
        if missing := _entry_outside_preproc(linked.module, entry, a.engine):
            _error(f"{path}: {linked.display(missing)}")
            return 2
        try:
            program = compile_program(linked.module)
        except CompileError as e:
            raise link_error(linked, e) from None
        _warn([linked.display(w) for w in program.warnings], path)
        return _execute_vm(program, a, entry)
    except LinkError as e:
        where = files.get(e.module, path)
        _error(f"{_where(where, e.line, e.col)}: {e.message}")
        return 2
    except OneCError as e:
        module, line = linked.origin(e.line)
        where = f"{files.get(module, path)}:{line}" if e.line else str(path)
        _error(f"{where}: ошибка выполнения: {linked.display(from_utf16(e.message))}")
        return 1
    except EmulatorLimit as e:
        if linked is None:
            where = _where(current, e.line, e.col)
        else:
            module, line = linked.origin(e.line)
            where = f"{files.get(module, path)}:{line}" if e.line else str(path)
        _error(f"{where}: эмулятор: {e.message}")
        return 4
    except KeyboardInterrupt:
        _error(f"{path}: прервано")
        return 130
    except VMError as e:
        _error(f"{path}: нарушение модели байт-кода: {e}")
        return 3
    except (OSError, ValueError) as e:
        _error(f"{path}: {e}")
        return 2


def _module_tree(root: Path, suffix: str, *, on_error=None) -> list[Path]:
    """Модули во вложенных каталогах. Без обработчика первая ошибка прерывает обход."""
    files = []
    pending = [root]
    while pending:
        folder = pending.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(Path(entry.path))
                        elif Path(entry.name).suffix.lower() == suffix and entry.is_file():
                            files.append(Path(entry.path))
                    except OSError as e:
                        if on_error is None:
                            raise
                        on_error(entry.path, e)
        except OSError as e:
            if on_error is None:
                raise
            on_error(folder, e)
    return sorted(files)


def _bsl_context(path, cfg, context):
    from .configuration import bsl_module_context, context_kind

    if cfg is not None:
        return None, bsl_module_context(cfg, path, default_context=context)
    return context_kind(context) if context else None, None


def _bslcheck(paths: list[str], context: str, config: str | None = None, *, extensions=(),
              queries: bool = False, query_style: bool = False) -> int:
    """Проверка файлов BSL и вложенных каталогов."""
    from .bslcheck import check_file
    from .configuration import read_configuration

    try:
        cfg = read_configuration(config, extensions=extensions) if config else None
    except (OSError, ValueError) as e:
        _error(f"--config: {e}")
        return 2
    if context == "auto":
        context = None
    failures = 0

    def read_error(path, error):
        nonlocal failures
        failures += 1
        _error(f"{path}: {error}")

    batch = len(paths) > 1
    files: list[Path] = []
    for p in map(Path, paths):
        try:
            if p.is_dir():
                batch = True
                files.extend(_module_tree(p, ".bsl", on_error=read_error))
            else:
                files.append(p)
        except OSError as e:
            read_error(p, e)
            if not batch:
                return 2
    if not files and not failures:
        _error(f"{', '.join(paths)}: нет модулей *.bsl")
        return 2
    checked = found = 0
    for f in files:
        try:
            kind, ctx = _bsl_context(f, cfg, context)
            diags = check_file(f, kind, config=ctx, queries=queries, query_style=query_style)
        except (OSError, ValueError) as e:
            read_error(f, e)
            if not batch:
                return 2
            continue
        checked += 1
        for d in diags:
            found += 1
            _print(f"{f}:{d.line}:{d.col}: {d.code} {d.message}")
    if failures:
        _error(f"проверено файлов {checked}, замечаний {found}, ошибок чтения {failures}")
        return 2
    _error(f"файлов {checked}, замечаний {found}" if found else f"файлов {checked}, замечаний нет")
    return 1 if found else 0


def _frombsl(path: str, output: str | None) -> int:
    """BSL -> 1C++; что не передано дословно — в stderr (комментарии внутри многострочных строк, Перейти…)."""
    from . import frombsl

    try:
        res = frombsl.convert(read_source(path))
        if not res.notes.unsupported:
            _write(res.code, output)
    except CompileError as e:
        _error(f"{_where(path, e.line, e.col)}: {e.message}")
        return 2
    except (OSError, ValueError) as e:
        _error(f"{path}: {e}")
        return 2
    n = res.notes
    if n.inner_comments:
        _error(f"{path}: комментариев внутри многострочных строк — {n.inner_comments}: в 1C++ строке им места нет, "
              f"они не перенесены")
    for line, what in n.unsupported:
        _error(f"{path}:{line}: 1C++ не умеет: {what} — перевод не записан")
    return 2 if n.unsupported else 0


def _run_file(module, a) -> int:
    path = a.file
    if a.entry and not any(m.name.lower() == a.entry.lower() for m in module.methods):
        _error(f"{path}: метод {a.entry} не найден в модуле")
        return 2
    if a.entry and (missing := _entry_outside_preproc(module, a.entry, a.engine)):
        _error(f"{path}: {missing}")
        return 2
    if a.engine == "oscript":
        from . import oscript

        res = oscript.run(module, a.entry, [_arg(x) for x in a.args], timeout=a.timeout)
        for m in res.messages:
            _print(m)
        if res.error:
            where = f"{path}:{res.error.line}" if res.error.line else path
            _error(f"{where}: ошибка (OneScript): {res.error.message}")
            return 1
        if a.entry:
            _print(f"=> {res.result}")
        return 0

    from .bytecode import compile_program

    program = compile_program(module)
    _warn(program.warnings, path)
    return _execute_vm(program, a, a.entry)


def _vm_source(path: Path, source: str):
    if path.suffix.lower() == ".bsl":
        from .dynamic_bsl import parse_module

        return parse_module(source)
    from .parser import parse

    return parse(source)


def _print_result(result, *, cached=False):
    status = result.status
    where = _where(result.file, result.line, result.col)
    detail = f" — {result.message}" if result.message and len(result.problems) < 2 else ""
    prefix = "Из кэша " if cached else ""
    _print(f"{prefix}{status} {where} {result.case.title} ({result.duration * 1000:.2f} мс){detail}")
    if len(result.problems) > 1:
        for issue in result.problems:
            _print(f"  {issue.phase} {_where(issue.file, issue.line, issue.col)} — {issue.message}")
    if status != "PASS":
        for message in result.messages:
            _print(f"  {message}")


def _verify_diagnostics(path, files, sources, source, a):
    """Статический анализ того же снимка, который пойдёт в ВМ."""
    from . import bslcheck
    from .configuration import read_configuration, standalone_context
    from .linker import check_modules
    from .testing import Finding

    cfg = read_configuration(a.config, extensions=a.metadata_extension) if a.config else None
    if files:
        contexts = None
        if cfg:
            contexts = {name: _module_config_context(cfg, name, a.context, common=True) for name in files}
        originals = {name: (file, source.sources[name]) for name, file in files.items()}
        _, found = check_modules(sources, context=a.context, contexts=contexts, originals=originals,
                                 info=a.info, style=a.style, audit=a.audit, performance=a.performance,
                                 queries=True, query_style=a.query_style)
    elif path.suffix.lower() == ".bsl":
        kind, ctx = _bsl_context(path, cfg, a.context)
        found = bslcheck.check(sources[""], path, kind, config=ctx, queries=True, query_style=a.query_style)
        if ctx is not None:
            from .lint import config_errors, merge_platform_diagnostics
            from .semantic import prepare

            errors = config_errors(prepare(source, ctx).module, ctx)
            found = merge_platform_diagnostics(errors, found)
    else:
        ctx = (_module_config_context(cfg, path.stem, a.context, source) if cfg
               else standalone_context(a.context) if a.context else None)
        found = _source_diagnostics(source, sources[""], ctx, a, frozenset())
    return tuple(Finding(str(files[d.module] if files else path), d.module if files else "",
                         d.line, d.col, d.code, d.message,
                         d.code.startswith("E") or a.strict and d.code.startswith(("B", "W")))
                 for d in found)


def _test_report(path: Path, a, watch=None):
    from .clock import Clock
    from .http_transport import HTTPScenario
    from .linker import LinkError, link, read_modules
    from .local_files import LocalFiles
    from .storage import MemoryFiles
    from .testing import Problem, Report, plan_tests, report_tests
    from .vm import DEFAULT_MAX_STEPS

    files = {}
    pattern = a.keyword.casefold()
    current = path
    plan = None
    analysis_pending = a.command == "verify"
    diagnostics = () if analysis_pending else None

    def parse_source(name, text):
        nonlocal current
        current = files.get(name, path)
        if watch:
            return watch.parse(name, lambda: _vm_source(current, text))
        return _vm_source(current, text)

    try:
        if path.is_dir():
            files = _vm_files(path, include_bsl=True)
            sources = read_modules(path, files=files)
        elif path.suffix.lower() in (".1cpp", ".bsl"):
            sources = {"": read_source(path)}
        else:
            raise ValueError("укажите файл .1cpp, .bsl или каталог общих модулей")
        required = {tag.casefold() for tag in a.tag}
        excluded = {tag.casefold() for tag in a.exclude_tag}

        def selected(case):
            tags = {tag.casefold() for tag in case.tags}
            return (pattern in case.title.casefold() and (not required or not tags.isdisjoint(required))
                    and tags.isdisjoint(excluded))

        if watch:
            watch.update(files or {"": path}, sources)
            if watch.source_error is not None:
                return watch.source_error
            plan = watch.plan
        if plan is None:
            source = (link(sources, vm_only=True, parse_source=parse_source) if files
                      else parse_source("", sources[""]))
            current = path
            if analysis_pending:
                diagnostics = _verify_diagnostics(path, files, sources, source, a)
                analysis_pending = False
                if any(d.code.startswith("E") for d in diagnostics):
                    return Report(None, (), 2, "analysis", diagnostics=diagnostics)
            plan = plan_tests(source, select=selected,
                              files={k: str(v) for k, v in files.items()} or {"": str(path)})
        http = local = None
        if a.http_scenario is not None:
            current = Path(a.http_scenario)
            http = HTTPScenario.load(current)
        if plan.selected and not a.list_tests and a.file_root is not None:
            current = Path(a.file_root)
            local = LocalFiles(a.file_root)
    except (CompileError, EmulatorLimit, OSError, ValueError) as e:
        module = e.module if isinstance(e, LinkError) else ""
        file = files.get(module, current)
        message = getattr(e, "message", str(e))
        if getattr(e, "filename", None):
            file = Path(e.filename)
            if isinstance(e, OSError):
                message = e.strerror or message
        status = "UNSUPPORTED" if isinstance(e, EmulatorLimit) else "ERROR"
        issue = Problem("analysis", status, message, str(file),
                        module or (file.stem if file in files.values() else ""),
                        getattr(e, "line", getattr(e, "lineno", 0)), getattr(e, "col", getattr(e, "colno", 0)))
        report = Report(plan, (), 4 if status == "UNSUPPORTED" else 2, "analysis", a.list_tests, (issue,),
                        diagnostics, analysis_incomplete=analysis_pending)
        if watch:
            watch.failed(report, source_error=plan is None and isinstance(e, (CompileError, EmulatorLimit)))
        return report
    options = dict(strict=a.strict, fail_fast=a.fail_fast, files_factory=local.fork if local else MemoryFiles,
                   clock_factory=a.clock_factory or Clock, http=http,
                   on_result=_print_result if a.format == "text" and diagnostics is None else None,
                   max_steps=a.max_steps or DEFAULT_MAX_STEPS)
    if watch:
        report = watch.run(plan, environment=(local._original if local else None, http._steps if http else None),
                           on_cached_stop=partial(_print_result, cached=True), **options)
        if report is None:
            return None
    else:
        report = report_tests(plan, listing=a.list_tests, **options)
    if diagnostics is not None:
        code = report.exit_code or int(any(d.blocking for d in diagnostics))
        report = replace(report, diagnostics=diagnostics, exit_code=code)
    if report.stop == "empty":
        message = "не найдено тестов" + (f" по фильтру «{a.keyword}»" if pattern else "")
        for key, tags in (("--tag", a.tag), ("--exclude-tag", a.exclude_tag)):
            message += "".join(f" {key} «{tag}»" for tag in tags)
        return replace(report, problems=(Problem("selection", "ERROR", message, str(path), "", 0, 0),))
    return report


def _show_report(report, a, reused=0) -> int:
    if a.format != "text":
        from .reports import json_report, junit_report

        _print(json_report(report) if a.format == "json" else junit_report(report))
        return report.exit_code
    if report.analysis_incomplete:
        _print("Анализ и запросы не завершены")
    elif report.diagnostics is not None:
        for d in report.diagnostics:
            _print(f"{_where(d.file, d.line, d.col)}: {d.code} {d.message}")
        _print(f"Анализ и запросы. Замечаний {len(report.diagnostics)}")
        for result in report.results:
            _print_result(result)
        if report.stop == "analysis" and not report.problems:
            return report.exit_code
    if report.problems:
        for issue in report.problems:
            _error(f"{issue.status} {_where(issue.file, issue.line, issue.col)}: {issue.message}")
        if report.stop == "analysis":
            return report.exit_code
    elif report.listing:
        for case, _ in report.items():
            reason = f" — SKIP {case.skip}" if case.skip else ""
            label = f" — {case.label}" if case.label else ""
            tags = f" ({', '.join(case.tags)})" if case.tags else ""
            _print(f"{case.id} {_where(case.file, case.line, case.col)}{label}{tags}{reason}")
    else:
        _print(f"Всего {len(report.results)}. " + ", ".join(f"{k} {v}" for k, v in report.statuses.items()))
    c = report.counts
    _print(f"Найдено {c['found']}, исключено {c['filtered']}, выбрано {c['selected']}, "
           f"запущено {c['started']}, пропущено {c['skipped']}, не запущено {c['not_run']}"
           + (f". Из кэша {reused}" if reused else ""))
    if report.stop == "fail_fast":
        _print(f"Остановка по --fail-fast ({report.results[-1].status})")
    return report.exit_code


def _test(path: Path, a) -> int:
    if not a.watch:
        return _show_report(_test_report(path, a), a)
    if a.list_tests or a.format != "text":
        _error("--watch требует текстового вывода без --list")
        return 2
    from time import sleep

    from .watch import Watch

    watch = Watch()
    _print("Наблюдение за изменениями. Для остановки нажмите Ctrl+C.")
    previous_error = ()
    while True:
        report = _test_report(path, a, watch)
        if report is not None:
            if not report.problems or report.problems != previous_error:
                _show_report(report, a, watch.reused)
                sys.stdout.flush()
                sys.stderr.flush()
            previous_error = report.problems
        sleep(0.5)


def main(argv: list[str] | None = None) -> int:
    ap = _Parser(prog="onecpp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)
    p_bsl = sub.add_parser("bsl", help="транспилировать в код 1С")
    p_bsl.add_argument("file")
    p_bsl.add_argument("-o", "--output")
    p_bsl.add_argument("--tabs", action="store_true", help="отступы табуляцией, как в Конфигураторе")
    p_bsl.add_argument("--check", action="store_true", help="проверить результат через oscript -check")
    p_bsl.add_argument("--comments", action="store_true",
                       help="перенести и комментарии внутри методов (описание метода и шапка файла — всегда)")
    p_bsl.add_argument("--context", choices=tuple(CONTEXT_MODES), default=None,
                       help="виды компиляции для проверки объявлений, вызовов и генерации служебных функций")
    p_bsl.add_argument("--config", metavar="ВЫГРУЗКА",
                       help="выгрузка конфигурации: неизвестные имена и вызовы — ошибки компиляции E100/E101, как в 1С")
    p_bc = sub.add_parser("bytecode", help="листинг байт-кода")
    p_bc.add_argument("file")
    p_bc.add_argument("-o", "--output")
    p_run = sub.add_parser("run", help="выполнить в эмуляторе", allow_abbrev=False)
    p_run.add_argument("file", help="программа .1cpp, модуль .bsl (ВМ) или каталог общих модулей <Имя>.1cpp (тогда "
                                    "--entry Модуль.Метод)")
    p_run.add_argument("--engine", choices=["vm", "oscript"], default="vm",
                       help="vm — эмулятор байт-кода, oscript — OneScript")
    p_run.add_argument("--entry", help="метод модуля, который вызвать после тела модуля")
    p_run.add_argument("--include-bsl", action="store_true",
                       help="при запуске каталога включить общие модули .bsl вместе с .1cpp")
    p_run.add_argument("--max-steps", type=_positive_int, default=None,
                       help="эмулятор: остановиться после N операций (по умолчанию предела нет)")
    p_run.add_argument("--language", metavar="КОД", help="эмулятор: язык НСтр (по умолчанию ru)")
    p_run.add_argument("--allow-write", action="store_true",
                       help="сохранить изменения и удаления в --file-root после успешного запуска")
    p_run.add_argument("--config", metavar="ВЫГРУЗКА",
                       help="проверять отсутствие производных типов по полной выгрузке конфигурации (эмулятор)")
    p_run.add_argument("--absent-type", action="append", default=[], metavar="ИМЯ",
                       help="эмулятор: тип отсутствует в базе (можно повторить)")
    p_run.add_argument("--absent-function", action="append", default=[], metavar="ИМЯ",
                       help="эмулятор: глобальная функция недоступна в Вычислить и Выполнить (можно повторить)")
    p_run.add_argument("--timeout", type=_positive_int, default=120,
                       help="OneScript: остановить через столько секунд (по умолчанию 120)")
    p_run.add_argument("args", nargs="*")
    p_test = sub.add_parser("test", help="выполнить тесты в отдельных ВМ", allow_abbrev=False)
    p_verify = sub.add_parser("verify", help="проверить код и запросы, запустить тесты", allow_abbrev=False)
    p_verify.set_defaults(list_tests=False, watch=False, queries=True, module=None)
    p_verify.add_argument("--strict", action="store_true", help="считать ошибкой предупреждения и пропуски")
    p_test.add_argument("--list", dest="list_tests", action="store_true", help="показать выборку без запуска ВМ")
    p_test.add_argument("--watch", action="store_true", help="при изменениях повторять затронутые тесты до Ctrl+C")
    p_test.add_argument("--strict", action="store_true", help="считать пропущенный тест ошибкой")
    for parser in (p_test, p_verify):
        parser.add_argument("file", help="файл .1cpp, .bsl или каталог общих модулей")
        parser.add_argument("--format", choices=("text", "json", "junit"), default="text", help="формат отчёта")
        parser.add_argument("--tag", action="append", default=[], type=_tag, help="включить любой из заданных тегов")
        parser.add_argument("--exclude-tag", action="append", default=[], type=_tag, help="исключить тег")
        parser.add_argument("-k", dest="keyword", default="", metavar="ИМЯ", help="часть имени теста без учёта регистра")
        parser.add_argument("--fail-fast", action="store_true", help="остановиться на первой ошибке")
        parser.add_argument("--max-steps", type=_positive_int, help="лимит инструкций на один случай")
    for parser in (p_run, p_test, p_verify):
        parser.add_argument("--http-scenario", metavar="ФАЙЛ", help="сценарий HTTP в формате JSON без доступа к сети")
        parser.add_argument("--file-root", metavar="КАТАЛОГ", help="загрузить в ВМ снимок локального каталога")
        parser.add_argument("--now", dest="clock_factory", type=_clock_factory, metavar="ДАТА",
                            help="начало виртуального времени ВМ, например 2024-02-29T23:59:59.999+03:00 (без зоны UTC)")
    p_chk = sub.add_parser("check", help="статический анализ: ошибки компиляции и предупреждения (onecpp.lint)")
    p_chk.add_argument("file", help="файл .1cpp или каталог конфигурации из общих модулей <Имя>.1cpp")
    p_chk.add_argument("--strict", action="store_true", help="есть предупреждения — код 1")
    p_chk.add_argument("--queries", action="store_true", help="проверить постоянные тексты запросов (W8xx)")
    p_chk.add_argument("--extern", action="append", default=[], metavar="ФАЙЛ",
                       help="имена глобального контекста вне проверяемых модулей (модули на BSL, ПараметрыПриложения)")
    p_chk.add_argument("--module", choices=["common"], default=None,
                       help="вид модуля: common — общий модуль (только методы: Перем и операторы вне методов — ошибка)")
    for parser in (p_chk, p_verify):
        parser.add_argument("--audit", action="store_true", help="проверить рискованные пути выполнения и операции (W6xx)")
        parser.add_argument("--performance", action="store_true", help="проверить дорогие операции и контекст 1С (W7xx)")
        parser.add_argument("--query-style", action="store_true", help="проверить запросы и их стиль (W8xx, W9xx)")
        parser.add_argument("--style", action="store_true", help="проверять стиль 1C++ (W5xx)")
        parser.add_argument("--info", action="store_true", help="показывать и подсказки (I4xx)")
        parser.add_argument("--context", choices=tuple(CONTEXT_MODES), default=None,
                           help="виды компиляции для проверки объявлений, вызовов и доступности имён платформы")
        parser.add_argument("--config", metavar="ВЫГРУЗКА",
                           help="выгрузка конфигурации: неизвестные имена и вызовы — ошибки E100/E101 "
                                "(модуль — по имени файла, Имя, Documents.Имя.ObjectModule…)")
    p_bslchk = sub.add_parser("bslcheck", help="проверить синтаксис, имена и обращения к известным типам в BSL")
    p_bslchk.add_argument("paths", nargs="+", metavar="ПУТЬ", help="модуль .bsl или каталог выгрузки")
    p_bslchk.add_argument("--context", choices=("auto", *CONTEXT_MODES), default="auto",
                          help="контекст модуля; auto — по пути в выгрузке (модуль формы, объекта, общий модуль…)")
    p_bslchk.add_argument("--config", metavar="ВЫГРУЗКА", help="Выгрузка для проверки типов, запросов и расширений (W338, W341)")
    for parser in (p_bsl, p_run, p_chk, p_bslchk, p_verify):
        parser.add_argument("--metadata-extension", action="append", default=[], metavar="ВЫГРУЗКА",
                            help="добавить метаданные расширения к --config (можно повторить)")
    p_bslchk.add_argument("--query-style", action="store_true", help="проверить запросы и их стиль (W8xx, W9xx)")
    p_bslchk.add_argument("--queries", action="store_true", help="проверить постоянные тексты запросов (W8xx)")
    p_from = sub.add_parser("frombsl", help="перевести модуль 1С (.bsl) на 1C++")
    p_from.add_argument("file", help="модуль .bsl")
    p_from.add_argument("-o", "--output")
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "run":
        # В Python 3.10 argparse может завершить args перед --entry и оставить значения
        # после ключа неразобранными. Повторный разбор применим только к самой подкоманде.
        a, rest = p_run.parse_known_args(argv[1:])
        if rest:
            a = p_run.parse_intermixed_args(argv[1:])
        a.command = "run"
        from .runtime import RuntimeEnv

        if a.include_bsl and not Path(a.file).is_dir():
            _error("Для --include-bsl укажите каталог общих модулей")
            return 2
        if a.allow_write and not a.file_root:
            _error("Для --allow-write нужен --file-root")
            return 2
        if a.engine != "vm" and a.file_root is not None:
            _error("Параметр --file-root действует только в эмуляторе")
            return 2
        if a.engine != "vm" and a.http_scenario is not None:
            _error("Параметр --http-scenario действует только в эмуляторе")
            return 2
        if a.engine != "vm" and a.clock_factory is not None:
            _error("Параметр --now действует только в эмуляторе")
            return 2
        if a.engine != "vm" and a.config:
            _error("Параметр --config при запуске действует только в эмуляторе")
            return 2
        if a.engine != "vm" and (a.language is not None or a.absent_type or a.absent_function):
            _error("Параметры --language, --absent-type и --absent-function действуют только в эмуляторе")
            return 2
        try:
            options = dict(language=a.language if a.language is not None else "ru",
                           absent_types=frozenset(a.absent_type), absent_functions=frozenset(a.absent_function))
            a.env = (RuntimeEnv.from_dump(a.config, extensions=a.metadata_extension, **options)
                     if a.config else RuntimeEnv(**options))
        except (ValueError, OSError) as exc:
            _error(str(exc))
            return 2
    else:
        a = ap.parse_args(argv)
    if getattr(a, "metadata_extension", None) and not a.config:
        _error("Для --metadata-extension нужна основная конфигурация --config")
        return 2
    if a.command == "run" and a.args and not a.entry:
        _error(f"{a.file}: аргументы требуют --entry")
        return 2

    if a.command == "bslcheck":
        return _bslcheck(a.paths, a.context, a.config, extensions=a.metadata_extension,
                         queries=a.queries, query_style=a.query_style)
    if a.command == "frombsl":
        return _frombsl(a.file, a.output)
    from .oscript import OScriptTimeout
    from .parser import parse

    path = a.file
    try:
        extern = read_extern(a.extern) if a.command == "check" else frozenset()
    except OSError as e:
        _error(f"{path}: --extern: {e}")
        return 2
    common = a.command == "check" and a.module == "common"
    ctx = None
    try:
        if a.command in ("test", "verify"):
            return _test(Path(path), a)
        if a.command in ("check", "run") and Path(path).is_dir():
            if a.command == "run":
                return _run_dir(Path(path), a)
            return _check_dir(Path(path), a, extern)
        source = read_source(path)
        if a.command == "run":
            if Path(path).suffix.lower() == ".bsl" and a.engine != "vm":
                _error(f"{path}: прямое исполнение BSL доступно только в ВМ")
                return 2
            return _run_file(_vm_source(Path(path), source), a)
        module = parse(source)
        form = None
        if a.command in ("check", "bsl"):
            if a.config:
                try:
                    ctx = config_context(a.config, path, a.context, module, common=common,
                                         extensions=a.metadata_extension)
                except (OSError, ValueError) as e:
                    _error(f"{path}: --config: {e}")
                    return 2
            if ctx is None and a.context is not None:
                from .configuration import standalone_context

                ctx = standalone_context(a.context, common=common)
        if a.command == "bsl":
            from .semantic import prepare, undefined_error
            from .transpiler import BSLTranspiler

            # ошибки — в том же порядке, что у check --config: проверки компилятора (prepare), затем E100/E101
            prepared = prepare(module, ctx, form=form)
            if ctx is not None and (err := undefined_error(prepared.module, ctx)) is not None:
                raise err
            t = BSLTranspiler(indent="\t" if a.tabs else "    ", keep_comments=a.comments, form=form, context=ctx)
            text = t.transpile(prepared)
            _warn(t.warnings, path)
            if a.check:
                from . import oscript

                err, _ = oscript.check(module, t, text)  # тот же текст, что выведен (--comments, --tabs)
                if err:
                    _error(f"{_where(path, err.line)}: oscript -check: {err.message}")
                    return 2
            _write(text, a.output, bsl=True)
        elif a.command == "bytecode":
            from .bytecode import compile_program

            program = compile_program(module)
            _warn(program.warnings, path)
            _write(program.listing(), a.output)
        elif a.command == "check":
            diags = _source_diagnostics(module, source, ctx, a, extern)
            for d in diags:
                _print(f"{_where(path, d.line, d.col)}: {d.code} {d.message}")
            warnings = sum(d.code[0] in "WB" for d in diags)
            errors = sum(d.code[0] == "E" for d in diags)
            if errors:
                _print(f"{path}: ошибок {errors}, предупреждений {warnings}")
                return 2
            _print(f"{path}: ошибок нет, предупреждений {warnings}" if warnings else f"{path}: ошибок и предупреждений нет")
            if a.strict and warnings:
                return 1
    except CompileError as e:
        _error(f"{_where(path, e.line, e.col)}: {e.message}")
        return 2
    except OneCError as e:
        where = f"{path}:{e.line}" if e.line else path
        _error(f"{where}: ошибка выполнения: {from_utf16(e.message)}")
        return 1
    except EmulatorLimit as e:
        where = f"{path}:{e.line}" if e.line else path
        _error(f"{where}: эмулятор: {e.message}")
        return 4
    except OScriptTimeout as e:  # run --engine oscript (--timeout) и bsl --check
        _error(f"{path}: {e}" + (" (--timeout)" if a.command == "run" else ""))
        return 4
    except KeyboardInterrupt:
        _error(f"{path}: прервано")
        return 130
    except VMError as e:
        _error(f"{path}: нарушение модели байт-кода: {e}")
        return 3
    except (OSError, ValueError) as e:
        _error(f"{path}: {e}")
        return 2
    return 0
