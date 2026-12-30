# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Конфигурация из нескольких общих модулей: компоновка в один модуль."""

from __future__ import annotations

import copy
import errno
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from functools import cache, cached_property
from pathlib import Path

from .ast_utils import transform, walk
from .configuration import standalone_context
from .context import ALL_VIEWS, ModuleContext, missing_exports
from .errors import CompileError, too_deep
from .lexer import normalize_newlines, read_source, tokenize
from .lint import config_errors, configuration_warnings, lint, merge_platform_diagnostics, platform_rules
from .lint.style import style_warnings
from .lowering import lower
from .nodes import (
    ASSIGNMENTS,
    ExprStmt,
    ForEachStmt,
    FuncCall,
    FuncDecl,
    MethodCall,
    Module,
    Node,
    VarRef,
)
from .parser import Parser, parse
from .preproc import OSCRIPT_SYMBOLS, VM_SYMBOLS, Block, Region, guard_active, guard_text
from .semantic import (
    Prepared,
    analyzed_module,
    call_sites,
    check_declarations,
    check_methods_only,
    coexists,
    is_suppressed,
    method_call_error,
    method_modes,
    method_table,
    method_variants,
    prepare,
    resolve_calls,
    site_active,
)
from .symbols import local_names as symbols_local_names
from .symbols import method_shadow
from .transpiler import BSLTranspiler

LINE_STRIDE = 100_000
SEPARATOR = "__"


class LinkError(CompileError):
    """Ошибка компиляции в одном из модулей конфигурации (module — его имя)."""

    def __init__(self, module: str, message: str, line: int = 0, col: int = 0):
        self.module = module
        super().__init__(message, line, col)


@dataclass
class LinkWarning:
    module: str
    line: int
    col: int
    code: str
    message: str


@dataclass
class Linked:
    module: Module  # склеенный модуль: методы всех общих модулей с именами Модуль__Метод
    names: list[str]  # имена модулей по порядку; модуль k (с 1) — строки k * LINE_STRIDE + n
    sources: dict[str, Module] = field(default_factory=dict)  # разобранные модули по именам
    warnings: list[LinkWarning] = field(default_factory=list)

    def origin(self, line: int) -> tuple[str, int]:
        """Строка склеенного модуля -> (имя модуля, строка его исходника)."""
        k, n = divmod(line, LINE_STRIDE)
        return (self.names[k - 1] if 1 <= k <= len(self.names) else "?"), n

    @cached_property
    def _qualified_names(self) -> frozenset[str]:
        return frozenset(m.name.lower() for m in self.module.methods if m.origin)

    def display(self, text: str) -> str:
        """В готовом тексте ошибки восстанавливаем только полные имена методов склейки."""
        if SEPARATOR not in text:
            return text

        def original(match):
            name = match[0]
            return name.replace(SEPARATOR, ".", 1) if name.lower() in self._qualified_names else name

        return re.sub(r"\w+", original, text)

    def qualified(self, module: str, method: str) -> str:
        """Имя метода в склеенном модуле: Модуль__Метод (как объявлен, с регистром объявления)."""
        mod = self.sources[_key(self.names, module)]
        decl = method_table(mod)[method.lower()]
        return f"{_key(self.names, module)}{SEPARATOR}{decl.name}"


def _key(names: list[str], name: str) -> str:
    for n in names:
        if n.lower() == name.lower():
            return n
    raise KeyError(name)


def local_names(m: FuncDecl) -> set[str]:
    """Имена, которые в методе — переменные: параметры, Перем, присваивания, переменные циклов (начало Для (;;) —
    присваивание, его walk обходит)."""
    return {p.name.lower() for p in m.params} | symbols_local_names(m.body)


@cache
def _position_fields(cls: type[Node]) -> tuple[str, ...]:
    """Дополнительные координаты узла. *_line — строка, *_position — пара (строка, колонка),
    множественное число — кортеж таких значений. Общие line и ends есть у всех узлов."""
    return tuple(f.name for f in fields(cls)
                 if f.name == "comment_end" or f.name.endswith(("_line", "_lines", "_position", "_positions")))


def _shift_lines(tree: FuncDecl, offset: int, blocks: dict[Block | Region, Block | Region]):
    """Копия метода со строками склейки. У всех методов одного блока общая копия его позиций."""
    def shifted(line: int | None) -> int | None:
        return line + offset if line else line

    def shift(position):
        line, col = position
        return (line + offset, col) if line else position

    for block, _ in tree.nest:
        if block not in blocks:
            clone = replace(block, line=shifted(block.line), end_line=shifted(block.end_line))
            if isinstance(clone, Block):
                clone.branch_lines = [shifted(line) for line in clone.branch_lines]
            blocks[block] = clone
    tree = copy.deepcopy(tree, {id(b): blocks[b] for b, _ in tree.nest})
    roots = [tree]
    if tree.test_marks:
        tree.test_marks = tuple(replace(mark, line=shifted(mark.line)) for mark in tree.test_marks)
        roots.extend(mark.value for mark in tree.test_marks if mark.value is not None)
    for n in walk(roots):
        if n.line:
            n.line += offset
        for name in _position_fields(type(n)):
            value = getattr(n, name)
            move = shift if name.endswith(("_position", "_positions")) else shifted
            setattr(n, name, tuple(map(move, value)) if name.endswith("s") else move(value))
        if n.ends:
            n.ends = tuple(e + offset if e else e for e in n.ends)
    return tree


def _at(new: Node, old: Node) -> Node:
    new.line, new.col = old.line, old.col
    return new


def _checked_exports(views, caller, target, dest, variants):
    """Вид вызова → локальная копия или сервер. Недоступность самого модуля проверяет E100."""
    modes = {}
    for k in views:
        if k in dest.modes:
            modes[k] = k
        elif k in "TW" and "S" in dest.modes and target.lower() in caller.names.get(k, ()):
            modes[k] = "S"
    exported, covered = [], set()
    for v in variants:
        if not v.export:
            continue
        compiled = {k for k, _ in method_modes(None, v, dest, dest.directives_split, for_checks=False)}
        available = {k for k, actual in modes.items() if actual in compiled}
        if available:
            exported.append(v)
            covered.update(available)
    return exported, missing_exports(modes, covered)


def _module_sites(module: Module, ctx: ModuleContext, modules: set[str], known: set[str], *,
                  for_check: bool, vm_only: bool):
    """Для каждого обращения оставляем виды, где имя обозначает общий модуль."""
    sites = {}
    visible = {}
    kinds = (MethodCall, VarRef, ForEachStmt)
    modes = {}
    for n, conds, caller in call_sites(module, kinds):
        if isinstance(n, MethodCall):
            sites[n.line, n.col, n.method.lower()] = conds
            continue
        key = (n.var if isinstance(n, ForEachStmt) else n.name).lower()
        if key not in modules:
            continue
        if id(caller) not in modes:
            views = method_modes(module, caller, ctx, ctx.directives_split, for_checks=False)
            if not for_check:
                # ВМ исполняет и клиентские методы с символами внешнего соединения.
                if not any(k == "X" for k, _ in views):
                    views.append(("X", VM_SYMBOLS))
                if not vm_only:
                    views.append(("", OSCRIPT_SYMBOLS))
            modes[id(caller)] = [(k, s, method_shadow(caller, s) if caller else set()) for k, s in views]
        bindings = {k: key not in shadow for k, s, shadow in modes[id(caller)] if site_active(conds, s)}
        if not for_check:
            # Ветви, недоступные обоим движкам, всё равно проверяем по их видам 1С.
            if "X" in bindings and "" in bindings and bindings["X"] != bindings[""]:
                raise CompileError(f"{key}: в эмуляторе и OneScript имя по-разному перекрывает общий модуль",
                                   n.line, n.col)
            bindings = {k: bindings[k] for k in ("X", "") if k in bindings} or bindings
        active = {k for k, bound in bindings.items() if bound
                  and (not ctx.complete or key not in known or key in ctx.names.get(k, ()))}
        if active:
            visible[id(n)] = active
    return sites, visible


def _check_module_name(name: str) -> None:
    try:
        word = Parser(tokenize(name)).ident()
    except CompileError:
        word = None
    if word is None or word.value != name:
        hint = ". Модуль выгрузки проверяйте отдельно по пути файла" if "." in name else ""
        raise LinkError(name, f"Недопустимое имя общего модуля «{name}»: нужен идентификатор 1C++{hint}")


def link(sources: dict[str, str], for_check: bool = False, *, vm_only: bool = False,
         context_for: Callable[[str, Module], ModuleContext | None] | None = None,
         parse_source: Callable[[str, str], Module] | None = None) -> Linked:
    """{имя общего модуля: исходник 1C++} -> склеенный модуль. Ошибка — LinkError с именем модуля.
    for_check — статический анализ по видам компиляции вызова, независимо от символов VM и OneScript.
    vm_only — исполнение только в эмуляторе, с обычными ошибками вызова недоступного метода.
    context_for передаёт описатели модулей для проверки каталога."""
    names = list(sources)
    lowered = [n.lower() for n in names]
    if len(set(lowered)) != len(lowered):
        raise LinkError("", "имена общих модулей повторяются")
    for name in names:
        if SEPARATOR in name:
            # А + Б__В и А__Б + В дали бы в склеенном модуле одно имя А__Б__В
            raise LinkError(name, f"имя общего модуля с «{SEPARATOR}» — компоновщик так не умеет: в склеенном модуле "
                                  f"метод — Модуль{SEPARATOR}Метод")
        _check_module_name(name)
    parsed: dict[str, Module] = {}
    checked: dict[str, Module] = {}
    contexts: dict[str, ModuleContext] = {}
    variants: dict[str, dict[str, list[FuncDecl]]] = {}  # и варианты метода из веток #Если
    for name in names:
        try:
            module = parse_source(name, sources[name]) if parse_source else parse(sources[name])
            ctx = context_for(name, module) if for_check and context_for is not None else None
            check_declarations(module, ctx)
            if ctx is None or ctx.kind not in ("Common", "CommandModule"):
                check_methods_only(module, ctx)
            checked[name] = analyzed_module(module, ctx)
            if ctx is not None:
                contexts[name] = ctx
            method_table(module, ctx)
            variants[name.lower()] = method_variants(checked[name])
        except CompileError as e:
            raise LinkError(name, e.message, e.line, e.col) from None
        except RecursionError:
            raise LinkError(name, too_deep().message) from None
        parsed[name] = module

    known = {key.lower() for key, dest in contexts.items() if dest.found_in_dump}
    modules = set(lowered)
    default = ModuleContext(ALL_VIEWS, complete=False)
    methods: list[FuncDecl] = []
    warnings: list[LinkWarning] = []
    suppress: dict[int, set[str]] = {}
    notes: list = []
    for k, name in enumerate(names, start=1):
        offset = k * LINE_STRIDE
        blocks: dict[Block | Region, Block | Region] = {}
        ctx = contexts.get(name)
        try:
            # transform может заменить вызов вместе с его аргументами. Привязка — по месту до преобразования.
            bound = {(c.node.line, c.node.col): c for c in resolve_calls(parsed[name], ctx, for_checks=False)
                     if c.own}
            sites, visible = _module_sites(parsed[name], ctx or default, modules, known,
                                           for_check=for_check, vm_only=vm_only)
        except CompileError as e:
            raise LinkError(name, e.message, e.line, e.col) from None
        except RecursionError:
            raise LinkError(name, too_deep().message) from None
        for m in checked[name].methods:
            caller = ctx or default
            views = method_modes(parsed[name], m, caller, caller.directives_split)
            if ctx is not None and not views and not method_modes(parsed[name], m, ctx, ctx.directives_split,
                                                                  for_checks=False):
                continue
            # Запись в общий модуль без своей Перем в 1С падает при выполнении.
            clash = set()
            for stmt in walk(m.body):
                if isinstance(stmt, ASSIGNMENTS) and id(stmt.target) in visible:
                    clash.add(stmt.target.name.lower())
                if isinstance(stmt, ForEachStmt) and id(stmt) in visible:
                    clash.add(stmt.var.lower())
            if clash:
                raise LinkError(name, f"{m.name}: переменная {min(clash)} названа как общий модуль — в 1С присваивание ей "
                                      f"падает при выполнении («Поле объекта недоступно для записи»), переименуйте",
                                m.line, m.col)
            # По месту, как sites: transform снизу вверх копирует MethodCall вместе с изменённым аргументом.
            stmt_calls = {(n.expr.line, n.expr.col, n.expr.method.lower()) for n in walk(m)
                          if isinstance(n, ExprStmt) and isinstance(n.expr, MethodCall)}

            def relink(node: Node, bound=bound, name=name, sites=sites, stmt_calls=stmt_calls,
                       visible=visible, views=views, caller=caller) -> Node:
                if isinstance(node, FuncCall) and (call := bound.get((node.line, node.col))):
                    return replace(node, name=f"{name}{SEPARATOR}{call.own[0].name}", platform_name=call.platform_name)
                if isinstance(node, MethodCall) and isinstance(node.obj, VarRef) and id(node.obj) in visible:
                    # Этот узел — получатель вызова, даже если его не удалось
                    # связать с экспортом. Ниже запрещаем только модуль как значение.
                    active = visible.pop(id(node.obj))
                    target = _key(names, node.obj.name)
                    # варианты метода из веток #Если: экспортный может быть не в каждой (Экспорт — у варианта); в счёт —
                    # те, с которыми вызов может оказаться в одном виде компиляции
                    conds = sites.get((node.line, node.col, node.method.lower()), ())
                    every = variants[target.lower()].get(node.method.lower(), [])
                    if for_check:
                        dest = contexts.get(target, default)
                        module_views = {k for k, _ in views if k in active}
                        exported, absent = _checked_exports(module_views, caller, target, dest, every)
                        what = f"нет среди экспортных ({absent})" if absent else ""
                    else:
                        found = [v for v in every if coexists(conds, v)]
                        exported = [m for m in found if m.export]
                        what = "нет среди экспортных" if len(exported) < len(found) else ""
                        if not found:
                            what = "нет там, где стоит вызов" if every else "нет"
                    if what and not is_suppressed(parsed[name], "W201", node.line):
                        if not exported and len(every) == 1:
                            v = every[0]
                            guard = guard_text(v.preproc) or (f"&{v.directive}" if v.directive else "")
                            if guard:
                                what += f" (он только под {guard})"
                        warnings.append(LinkWarning(
                            name, node.line, node.col, "W201",
                            f"метода {target}.{node.method} {what} — 1С скомпилирует, а при выполнении «Метод объекта "
                            f"не обнаружен ({node.method})»",
                        ))
                    # эмулятор выполняет вариант внешнего соединения (VM_SYMBOLS): нет его или неэкспортный — та же
                    # ошибка, что в 1С. Вызов там, где эмулятор его не выполнит (#Если ТонкийКлиент), — по вариантам,
                    # с которыми он компилируется: есть экспортный — обычный вызов, его аргументы проверяются
                    def missing_in(symbols) -> bool:
                        if not site_active(conds, symbols):
                            return not exported
                        active = next((m for m in every if guard_active(m.preproc, symbols)), None)
                        return active is None or not active.export

                    missing = not exported if for_check else missing_in(VM_SYMBOLS)
                    if not (for_check or vm_only) and missing != missing_in(OSCRIPT_SYMBOLS):
                        # склеенный модуль один и для эмулятора, и для OneScript (все символы ложны)
                        raise LinkError(name, f"вызов {target}.{node.method}: в эмуляторе и в OneScript — разные варианты "
                                              f"метода, экспортный и нет; склеенный модуль так не выразить",
                                        node.line, node.col)
                    partial = for_check and any(k not in active and site_active(conds, s) for k, s in views)
                    if missing or partial or (for_check and contexts):
                        # После склейки виды исходных модулей теряются. Проверяем каждый доступный экспорт
                        # здесь, пока известны обе стороны вызова, а также перед подменой отсутствующего метода.
                        statement = (node.line, node.col, node.method.lower()) in stmt_calls
                        for v in exported:
                            error = method_call_error(v, len(node.args), statement=statement,
                                                      qualified=f"{target}.{node.method}")
                            if error:
                                raise LinkError(name, error, node.line, node.col)
                    if missing or partial:
                        if for_check:
                            # В части видов получателем может быть локальная переменная.
                            return node
                        return _at(MethodCall(_at(FuncCall("ИнформацияОбОшибке", []), node), node.method, node.args),
                                   node)
                    return _at(FuncCall(f"{target}{SEPARATOR}{exported[0].name}", node.args, exported_only=True), node)
                return node

            try:
                body = transform(m.body, relink)
                params = transform(m.params, relink)
                # Поля метода, области и позиции нужны и склеенному модулю для дальнейшей генерации BSL.
                decl = replace(m, name=f"{name}{SEPARATOR}{m.name}", params=params, body=body, origin=(name, m.name))
                shifted = _shift_lines(decl, offset, blocks)
            except LinkError:
                raise
            except CompileError as e:
                raise LinkError(name, e.message, e.line or m.line, e.col or m.col) from None
            except RecursionError:
                raise LinkError(name, too_deep().message, m.line, m.col) from None
            for n in walk(body):
                if isinstance(n, VarRef) and id(n) in visible:
                    raise LinkError(name, f"общий модуль {n.name} значением (присвоить, передать, свойство) 1С принимает, "
                                          f"а эмулятор и анализатор — нет: вызывайте его методы напрямую", n.line, n.col)
            methods.append(shifted)
        # по числу строк текста, а не по узлам: «}» метода и комментарии после последнего оператора — тоже строки
        # модуля, и 1cpp-ignore-file действует на них (опечатка в 1cpp-ignore в конце файла — W001 и при проверке каталога)
        last = normalize_newlines(sources[name]).count("\n") + 1
        if last >= LINE_STRIDE:
            # строки модуля k — k * LINE_STRIDE + n: длиннее — и origin() отнёс бы хвост к следующему модулю
            raise LinkError(name, f"модуль длиннее {LINE_STRIDE - 1} строк — компоновщик так не умеет", last)
        for line, codes in parsed[name].suppress.items():
            for target_line in (range(1, last + 1) if line == 0 else [line]):
                suppress.setdefault(offset + target_line, set()).update(codes)
        notes += [(offset + note[0], *note[1:]) for note in parsed[name].ignore_notes]
    linked = Module([], methods, [], suppress=suppress, ignore_notes=notes, linked_modules=tuple(names))
    return Linked(linked, names, parsed, warnings)


def link_error(linked: Linked | None, e: CompileError) -> LinkError:
    """Ошибка проверки склеенного модуля -> ошибка в строке исходного модуля."""
    if isinstance(e, LinkError) or linked is None:
        return e if isinstance(e, LinkError) else LinkError("", e.message, e.line, e.col)
    module, line = linked.origin(e.line)
    return LinkError(module, linked.display(e.message), line, e.col)


@dataclass
class ModuleDiagnostic:
    module: str
    line: int
    col: int
    code: str
    message: str


def module_files(path: str | Path, *, suffixes=(".1cpp",)) -> dict[str, Path]:
    """Реальные пути модулей без вложенных каталогов. Имена в 1С не различают регистр."""
    paths = {}
    seen = {}
    for file in sorted(Path(path).iterdir()):
        if file.suffix.lower() not in suffixes or not file.is_file():
            continue
        key = file.stem.lower()
        if key in seen:
            raise ValueError(f"имена общих модулей повторяются: {seen[key]} и {file.name}")
        seen[key] = file.name
        paths[file.stem] = file
    return paths


def read_modules(path: str | Path, *, files: dict[str, Path] | None = None) -> dict[str, str]:
    """Каталог конфигурации: файл <Имя>.1cpp — общий модуль Имя (по алфавиту)."""
    if files is None:
        files = module_files(path)
    sources = {}
    for name, file in files.items():
        try:
            sources[name] = read_source(file)
        except OSError as exc:
            if exc.filename is not None:
                raise
            # При ошибке декодирования read_source возвращает только описание и смещение байта.
            raise OSError(errno.EILSEQ, str(exc), str(file)) from None
    return sources


def check_modules(sources: dict[str, str], info: bool = False, extern=frozenset(), context: str | None = None,
                  contexts: Mapping[str, ModuleContext | None] | Callable[[str, Module], ModuleContext | None] | None = None,
                  *, originals: Mapping[str, tuple[Path, Module]] | None = None,
                  audit: bool = False, performance: bool = False,
                  queries: bool = False, query_style: bool = False, style: bool = False) -> tuple[Linked, list[ModuleDiagnostic]]:
    """Проверяет вызовы между общими модулями и возвращает сообщения с координатами исходных файлов."""
    limited = standalone_context(context, common=True) if context and contexts is None else None
    resolve = contexts
    contexts = {} if resolve is not None else None

    def context_for(name: str, module: Module) -> ModuleContext | None:
        if resolve is None:
            return limited
        config = resolve(name, module) if callable(resolve) else resolve.get(name)
        if config is not None:
            contexts[name] = config
        return config

    def parsed(name, text):
        return originals[name][1] if originals is not None else parse(text)

    linked = link(sources, for_check=True, context_for=context_for, parse_source=parsed)
    # общие модули каталога — тоже имена глобального контекста: Модуль.Метод() — не имя платформы не из контекста
    new_modules = frozenset(n for n in sources if contexts is not None
                            and not (contexts.get(n) and contexts[n].found_in_dump))
    linked_modules = frozenset(n.lower() for n in sources)
    linked_names = linked_modules | frozenset(n.lower() for n in extern)
    bsl_modules = {name for name in sources if originals is not None and originals[name][0].suffix.lower() == ".bsl"}
    config_extern = frozenset(extern) | new_modules
    platform: list[ModuleDiagnostic] = []
    for name in sources:
        config = contexts.get(name) if contexts else limited
        try:
            form = config.directives_split if config else False
            prepared = prepare(linked.sources[name], config, extern=config_extern, form=form)
            if name in bsl_modules:
                from .bslcheck import check

                # Для BSL сохраняем исходные ветви препроцессора и позиции запроса.
                found = check(sources[name], originals[name][0], config=config, queries=queries,
                              query_style=query_style, extern=linked_names)
            else:
                t = BSLTranspiler(context=config, form=form)
                bsl = t.transpile(prepared)
                found = platform_rules(prepared, sources[name], context, (t, bsl), linked_names)
                if queries or query_style:
                    from .lint import query_warnings
                    found.extend(query_warnings(prepared, query_style))
                if style:
                    found.extend(style_warnings(prepared))
            if config is not None:
                # Для известных модулей видимость задаёт выгрузка. Сигнатуры модулей каталога берутся из его файлов.
                errors = config_errors(prepared.module, config, config_extern)
                found = merge_platform_diagnostics(errors, found)
                if config.complete and name not in bsl_modules:
                    found.extend(configuration_warnings(prepared.module, config, config_extern, linked_modules))
        except CompileError as e:
            raise LinkError(name, e.message, e.line, e.col) from None
        platform += [ModuleDiagnostic(name, d.line, d.col, d.code, d.message) for d in found]
    # Перем … Экспорт модулей приложения — общие на всю выгрузку: запись в них — не своя переменная склейки (W304, W302)
    try:
        # Без описателя каталог содержит общие модули. По директивам склейки форму не определяем.
        # Даже с неполными описателями каждый исходник прошёл prepare в своих видах, а квалифицированные вызовы проверил link.
        # Повторный compile_checks без описателей проверил бы серверный вызов и по клиентским заголовкам.
        if contexts:
            module = Prepared(lower(linked.module), extern=linked_names, form=False)
        else:
            module = prepare(linked.module, limited, extern=linked_names, form=limited.directives_split if limited else False)
        # Сигнатуры и тела BSL нужны для проверки вызывающего кода 1C++.
        diags = [] if len(bsl_modules) == len(sources) else lint(
            module, info=info, audit=audit, performance=performance, linked_contexts=contexts)
    except CompileError as e:
        raise link_error(linked, e) from None
    out = [ModuleDiagnostic(w.module, w.line, w.col, w.code, w.message) for w in linked.warnings] + platform
    for d in diags:
        if d.code == "E101":
            # Вызовы проверены до склейки. При частичной видимости имя меняется лишь у части вариантов.
            continue
        module, line = linked.origin(d.line)
        if module in bsl_modules:
            continue  # Локальные замечания BSL уже дал bslcheck по исходному тексту.
        if d.code == "W100" and contexts and module in contexts and contexts[module].complete:
            continue  # имена модуля знает описатель: чтение неизвестного имени — E100
        out.append(ModuleDiagnostic(module, line, d.col, d.code, d.message))
    order = {n: i for i, n in enumerate(linked.names)}
    out.sort(key=lambda d: (order.get(d.module, len(order)), d.line, d.col, d.code))
    return linked, out
