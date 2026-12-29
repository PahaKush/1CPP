# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Проход между парсером и бэкендами: подготовка модуля (prepare), проверки компилятора и анализ имён.

Один и тот же проход используется и транспилятором, и генератором байт-кода, и анализатором, поэтому правила (что
считается ошибкой, какое имя где определено) у них не расходятся; понижение сахара — lowering.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from functools import cached_property

from .ast_utils import byref_cells as byref_cells
from .ast_utils import chain_head as chain_head
from .ast_utils import check_placement, child_fields, directive_key, walk
from .ast_utils import same as same
from .ast_utils import transform as transform
from .context import (
    CHECK_MODES,
    FORM_CLIENT_SIDES,
    NO_CONTEXT_DIRECTIVES,
    SHARED_HEADER,
    SHARED_HEADER_SYMBOLS,
    ModuleContext,
    directive_compiled,
    directives_split,
    header_conflicts,
    header_scopes,
    inferred_directed_views,
    method_views,
    remote_clients,
    remote_symbols,
    server_header_visible,
)
from .errors import CompileError, too_deep
from .lexer import AWAIT_WORDS, EXECUTE_WORDS, EXPRESSION_ONLY_CALLS
from .lowering import lower
from .nodes import (
    AssignStmt,
    AugAssign,
    CForStmt,
    ExprStmt,
    ForEachStmt,
    FuncCall,
    FuncDecl,
    Module,
    NewObj,
    Node,
    PreprocIf,
    RegionMark,
    SkippedArg,
    VarDecl,
    VarRef,
)
from .platform_data import (
    CATALOG_MANAGER_SIGNATURES,
    FORM_CONTEXT_VALUES,
    GLOBAL_CONTEXT_1C,
    GLOBAL_FUNCTION_NAMES_1C,
    THIS_OBJECT,
    available_in,
    declaration_conflict,
    extra_declaration_conflict,
    function_annotation_error,
    module_var_conflict,
    platform_context,
    platform_signature,
    readable_globals,
)
from .preproc import (
    CONTEXTS,
    active_body,
    exclusive,
    exhaustive,
    guard_active,
    guard_text,
    stmt_branch_active,
)
from .runtime import DATE_ARITIES, GLOBAL_PROCEDURES, builtin_arity, builtin_rejects_skip
from .signatures import COLLECTION_CONSTRUCTORS
from .symbols import declared_names
from .symbols import local_names as local_names


def method_table(module: Module, context: ModuleContext | None = None) -> dict[str, FuncDecl]:
    """Имя -> первый вариант по тексту. Проверка повторов по видам компиляции заголовков."""
    if context is not None:
        kind = context.module_kind()
        context = context.syntax_context()

    def scopes(m):
        side = directive_key(m.directive) if m.directive else None
        return header_scopes({k: side for k, _ in context.active_views(m)}, kind)

    def overlap(a, b):
        if context is None:
            return not exclusive(a.preproc, b.preproc)
        return not scopes(a).isdisjoint(scopes(b))

    table: dict[str, FuncDecl] = {}
    variants: dict[str, list[FuncDecl]] = {}
    for m in module.methods:
        key = m.name.lower()
        if context is not None and context.is_command and form_side(m) in NO_CONTEXT_DIRECTIVES:
            continue
        seen = variants.setdefault(key, [])
        if any(overlap(m, prev) for prev in seen):
            hint = " (одно имя в двух ветках, которые могут компилироваться вместе)" if m.preproc else ""
            raise CompileError(f"Метод {m.name} уже объявлен{hint}", m.line, m.col)
        seen.append(m)
        table.setdefault(key, m)
    return table


def required_args(m: FuncDecl) -> int:
    """Сколько аргументов обязательно передать: до последнего параметра без умолчания."""
    return max((i + 1 for i, p in enumerate(m.params) if p.default is None), default=0)


def _arity_error(name: str, count: int, required: int, total: int) -> str | None:
    if required <= count <= total:
        return None
    reason = "Недостаточно" if count < required else "Слишком много"
    return f"{reason} фактических параметров в вызове {name}"


def method_call_error(method: FuncDecl, count: int, *, statement: bool, qualified: str | None = None) -> str | None:
    """Проверка одного выбранного метода. Место вызова и ветку знает вызывающий проход."""
    if not method.is_func and not statement:
        if qualified is not None:
            return f"Обращение к процедуре {qualified} как к функции"
        return f"Процедура {method.name} не может быть вызвана как функция"
    return _arity_error(qualified or method.name, count, required_args(method), len(method.params))


def active_statements(body, symbols):
    """Один уровень операторов после выбора ветвей препроцессора."""
    for node in body:
        if isinstance(node, PreprocIf):
            yield from active_statements(active_body(node.branches, node.else_body, symbols), symbols)
        elif not isinstance(node, RegionMark):
            yield node


def check_methods_only(module: Module, context: ModuleContext | None = None) -> None:
    """B015. Состав модуля с учётом активных веток."""
    kind = context.module_kind() if context is not None else None
    where = f"в {kind.methods_location}" if kind else "в общем модуле"
    views = None
    if kind and kind.modes is not None:
        symbols = kind.view_symbols()
        views = [symbols[k] for k in kind.modes]

    for d in module.variables:
        if views is None or any(guard_active(d.preproc, s) for s in views):
            raise CompileError(f"{where} нет Перем модуля (1С: «Данный модуль может содержать только определения "
                               "процедур и функций»)", d.line, d.col)
    if module.body:
        active = (next(active_statements(module.body, s), None) for s in (CONTEXTS.values() if views is None else views))
        s = min((n for n in active if n is not None), key=lambda n: (n.line, n.col), default=None)
        if s is not None:
            raise CompileError(f"{where} нет операторов вне методов (1С: «Обнаружено логическое завершение "
                               "исходного текста модуля»)", s.line, s.col)


def check_client_headers(module: Module, context: ModuleContext) -> None:
    """B020. При автоопределении конфликт должен быть доказан и для формы, и для команды."""
    def conflicts(command):
        headers = []
        shared = []
        for m in module.methods:
            side = form_side(m)
            if side == SHARED_HEADER and guard_active(m.preproc, SHARED_HEADER_SYMBOLS):
                shared.append((m.name.lower(), m))
            if guard_active(m.preproc, remote_symbols(command)):
                headers.append((m.name.lower(), "S", side, m))
            for k, _ in context.active_views(m):
                if k in "TW":
                    headers.append((m.name.lower(), k, side, m))
        return header_conflicts(headers, command=command, shared=shared)

    possible = {(id(m), k) for m, k, _ in conflicts(True)} if context.inferred_form else None
    for m, k, _ in conflicts(context.is_command):
        if possible is not None and (id(m), k) not in possible:
            continue
        at = m.name_position if m.name_position[0] else (m.line, m.col)
        raise CompileError(f"Метод {m.name} уже объявлен на сервере ({CHECK_MODES[k][1]})", *at)


def check_declarations(module: Module, context: ModuleContext | None = None) -> None:
    """Повторный Перем и Перем с именем параметра — ошибка компиляции в 1С и OneScript
    («Symbol already defined» в oscript -check). Локальный Перем
    с именем переменной модуля допустим — он её перекрывает. Делят ли директивы Перем по сторонам — по описателю
    (directives_split: форма и команда — да, модуль объекта — нет), без него — по директивам в тексте."""

    kind = context.module_kind() if context is not None else None
    if kind is not None:
        if kind.methods_only:
            check_methods_only(module, context)
        if (context.form or context.kind in ("Form", "CommandModule")) and "S" in context.modes:
            check_client_headers(module, context)

    def check(decls, seen: set[str]) -> None:
        started = False
        for d in decls:
            if isinstance(d, RegionMark):
                continue
            if not isinstance(d, VarDecl):
                started = True
                continue
            if started:
                raise CompileError("Перем — только в начале метода", d.line, d.col)
            for name, _ in d.names:
                if name.lower() in seen:
                    raise CompileError(f"Переменная {name} уже объявлена", d.line, d.col)
                seen.add(name.lower())

    # Одно имя Перем допустимо в разных контекстах формы (&НаКлиенте и &НаСервере)
    # и в непересекающихся ветках препроцессора.
    declared: dict[str, list[VarDecl]] = {}
    form = directives_split(module, context)
    syntax = context.syntax_context() if context is not None else None
    kinds = syntax.active_views() if syntax is not None else []
    viewed: dict[str, set[str]] = {}

    def side(d: VarDecl) -> str | None:
        return directive_key(d.directive) if d.directive else "насервере" if form else None

    for d in module.variables:
        modes = None
        if kind is not None:
            modes = "".join(k for k, symbols in kinds if guard_active(d.preproc, symbols))
            modes = kind.variable_views(side(d), modes)
            for name, _ in d.names:
                seen = viewed.setdefault(name.lower(), set())
                if not seen.isdisjoint(modes):
                    raise CompileError(f"Переменная {name} уже объявлена", d.line, d.col)
                seen.update(modes)
        else:
            for name, _ in d.names:
                for other in declared.get(name.lower(), []):
                    apart = side(d) is not None and side(other) is not None and side(d) != side(other)
                    if not apart and not exclusive(d.preproc, other.preproc):
                        raise CompileError(f"Переменная {name} уже объявлена", d.line, d.col)
                declared.setdefault(name.lower(), []).append(d)
        for i, (name, _) in enumerate(d.names):
            conflict = module_var_conflict(name, modes, context.own_vars if context else frozenset(), form,
                                           bool(context and context.object_properties_known),
                                           object_module=bool(context and context.kind == "ObjectModule"))
            if conflict:
                pos = d.name_positions[i] if i < len(d.name_positions) else (d.line, d.col)
                raise CompileError(f"Переменная с указанным именем уже определена ({name}): это {conflict}", *pos)
    for m in module.methods:
        params = {p.name.lower() for p in m.params}
        if any(isinstance(s, PreprocIf) for s in m.body) and any(isinstance(n, VarDecl) for n in walk(m.body)):
            # В исходном BSL локальные Перем могут находиться в альтернативных ветках.
            for _, symbols in method_modes(module, m, syntax, form, for_checks=False):
                check(active_statements(m.body, symbols), params.copy())
        else:
            check(m.body, params)
        if m.extension and context and context.extension_headers:
            target = m.extension[1]
            headers = context.extension_headers()
            for mode, _ in method_modes(module, m, context, form, for_checks=False):
                if mode not in headers:
                    continue
                signature = headers[mode].get(target.lower())
                if signature is None:
                    raise CompileError(f'Не найден метод "{target}", указанный в аннотации метода "{m.name}"',
                                       m.extension_line, m.extension_col or m.col)
                if signature.is_func != m.is_func:
                    raise CompileError(f"Вид метода {m.name} не соответствует {target} (функция или процедура)",
                                       m.line, m.col)
                if signature.by_value != tuple(p.by_val for p in m.params):
                    raise CompileError(f"Список параметров метода {m.name} не соответствует методу {target} "
                                       "(количество или Знач)", m.line, m.col)
        if m.extension and m.is_func and (message := function_annotation_error(m.extension[0])):
            if syntax is None or syntax.active_views(m):
                raise CompileError(message, m.extension_line, m.extension_col or m.col)
        if m.is_async:
            check_await_names(m)
        key = m.name.lower()
        conflict = builtin_arity(key) is not None or key in GLOBAL_PROCEDURES or key in GLOBAL_FUNCTION_NAMES_1C
        if syntax is not None:
            info = platform_context().methods.get(key)
            if not conflict and info is None:
                continue
            if key in EXPRESSION_ONLY_CALLS:
                conflict = conflict and bool(syntax.active_views(m))
            else:
                active = method_modes(module, m, syntax, form)
                base = conflict and any(k in CHECK_MODES and (info is None or declaration_conflict(info[1], k))
                                        for k, _ in active)
                conflict = base or info is not None and any(extra_declaration_conflict(info[0], k) for k, _ in active)
        elif conflict and m.preproc and key not in EXPRESSION_ONLY_CALLS:
            info = platform_context().methods.get(key)
            if info and info[1] and not declaration_conflict(info[1], "W"):
                # Без описателя &НаКлиенте возможна в общем модуле, форме и команде.
                active = method_modes(module, m, None, False)
                if form:
                    active.extend(inferred_directed_views(m))
                    active.extend(inferred_directed_views(m, command=True))
                conflict = not active or any("ВебКлиент" not in symbols for _, symbols in active)
        if conflict:
            raise CompileError(
                f"{m.name} — функция глобального контекста 1С, свой метод так назвать нельзя (в 1С — «Ожидается "
                f"имя функции» или «Процедура или функция с указанным именем уже определена»)",
                m.line, m.col,
            )


def check_await_names(m: FuncDecl) -> None:
    named = [(p.name, (p.line, p.col)) for p in m.params]
    for n in walk(m.body):
        if isinstance(n, VarDecl):
            named.extend((name, n.name_positions[i] if i < len(n.name_positions) else (n.line, n.col))
                         for i, (name, _) in enumerate(n.names))
        elif isinstance(n, VarRef):
            named.append((n.name, (n.line, n.col)))
        elif isinstance(n, ForEachStmt):
            named.append((n.var, (n.line, n.col)))
    for name, at in named:
        if name.lower() in AWAIT_WORDS:
            raise CompileError(f"{name} в async fn — оператор, не имя: 1С такой метод не компилирует («Ожидается "
                               f"выражение»); переименуйте", *at)


def check_constructors(module: Module) -> None:
    for n in walk(module):
        if isinstance(n, NewObj) and (rule := COLLECTION_CONSTRUCTORS.get(n.type_name.lower())):
            if len(n.args) not in rule.counts:
                raise CompileError(rule.message, n.line, n.col)


def method_variants(module: Module) -> dict[str, list[FuncDecl]]:
    """Имя -> все объявления метода по тексту, включая взаимоисключающие варианты."""
    out: dict[str, list[FuncDecl]] = {}
    for m in module.methods:
        out.setdefault(m.name.lower(), []).append(m)
    return out


def analyzed_module(module: Module, context: ModuleContext | None) -> Module:
    """Исключить из анализа методы команды, которые 1С не компилирует ни в одном виде."""
    if context is None or not context.is_command:
        return module
    methods = [m for m in module.methods if form_side(m) not in NO_CONTEXT_DIRECTIVES]
    return replace(module, methods=methods) if len(methods) != len(module.methods) else module


def call_sites(module: Module, kinds: tuple = (FuncCall,)) -> list[tuple[Node, tuple, FuncDecl | None]]:
    """Узел, ветки #Если и содержащий метод (None для тела модуля). Ветки: ("guard", ветки метода) или ("stmt", ветки
    PreprocIf, номер)."""
    sites: list[tuple[Node, tuple, FuncDecl | None]] = []

    def visit(node, conds: tuple) -> None:
        if isinstance(node, (list, tuple)):
            for x in node:
                visit(x, conds)
            return
        if not isinstance(node, Node):
            return
        if isinstance(node, kinds):
            sites.append((node, conds, owner))
        if isinstance(node, PreprocIf):
            for k, (_, body) in enumerate(node.branches):
                visit(body, (*conds, ("stmt", node.branches, k)))
            visit(node.else_body or [], (*conds, ("stmt", node.branches, len(node.branches))))
            return
        for name in child_fields(type(node)):
            visit(getattr(node, name), conds)

    for owner in module.methods:
        visit([owner.params, owner.body], (("guard", owner.preproc),) if owner.preproc else ())
    owner = None
    visit(module.body, ())
    return sites


def site_active(conds: tuple, symbols) -> bool:
    return all(
        guard_active(c[1], symbols) if c[0] == "guard" else stmt_branch_active(c[1], c[2], symbols) for c in conds
    )


def coexists(conds: tuple, m: FuncDecl) -> bool:
    """Может ли вызов оказаться в одном модуле с этим объявлением метода — хоть при одном виде компиляции."""
    if not conds and not m.preproc:
        return True
    return any(site_active(conds, s) and guard_active(m.preproc, s) for s in CONTEXTS.values())


def check_calls(module: Module, table: dict[str, FuncDecl], context: ModuleContext | None = None, *,
                resolved: Collection[str] = ()) -> None:
    """Вызов своего метода проверяется по каждому его варианту из веток #Если, с которым может оказаться в одном
    модуле: 1С компилирует модуль для каждого вида клиента, и вызов Где() при Где(А) в ветке #Иначе не скомпилируется
    там, где эта ветка (в эмуляторе — внешнее соединение) активна; проверка только по первому варианту дала бы в
    эмуляторе молча Неопределено. Вызов через имя общего модуля, даже своего, видит только экспортные варианты."""
    stmt_calls = {id(n.expr) for n in walk(module) if isinstance(n, ExprStmt) and isinstance(n.expr, FuncCall)}
    # Без описателя допустимы обе проверенные сигнатуры: диапазон менеджера включает глобальный.
    manager_signatures = CATALOG_MANAGER_SIGNATURES if context is None or not context.complete or context.catalog_manager else {}
    for call in resolve_calls(module, context.syntax_context() if context else None):
        n = call.node
        key = n.name.lower()
        if key in resolved:  # Динамический текст проверяет эти вызовы по сигнатурам загруженной программы.
            continue
        if not call.active and key not in EXPRESSION_ONLY_CALLS and key not in EXECUTE_WORDS:
            continue
        vs = call.own if key in table else ()
        if not vs or call.platform_fallback:
            if n.name.lower() in EXECUTE_WORDS and id(n) not in stmt_calls:
                raise CompileError(
                    f"{n.name} — оператор 1С, а не функция: в выражении его быть не может (в 1С — «Ожидается выражение»)",
                    n.line, n.col,
                )
            if n.name.lower() in EXECUTE_WORDS and (len(n.args) != 1 or isinstance(n.args[0], SkippedArg)):
                raise CompileError(f"{n.name} — ровно один аргумент, текст кода (в 1С — ошибка компиляции)",
                                   n.line, n.col)
            sig = manager_signatures.get(n.name.lower()) or platform_signature(n.name)
            if sig is not None and not sig[3] and id(n) not in stmt_calls:
                raise CompileError(f"Обращение к процедуре как к функции ({n.name})", n.line, n.col)
            if key in EXPRESSION_ONLY_CALLS and id(n) in stmt_calls:
                raise CompileError(f"Встроенная функция может быть использована только в выражении. ({n.name}): "
                                   f"результат нужно присвоить", n.line, n.col)
            skip = next((a for a in n.args if isinstance(a, SkippedArg)), None)
            if skip is not None and builtin_rejects_skip(n.name, first=skip is n.args[0], count=len(n.args)):
                raise CompileError(
                    f"Ожидается выражение: {n.name} не принимает пропущенный аргумент (в 1С — ошибка компиляции; "
                    f"пропуск можно у СтрНайти, СтрШаблон, СтрРазделить, СтрСоединить, СтрСравнить, своих методов, "
                    f"методов объектов и Новый)", skip.line, skip.col,
                )
            if n.name.lower() in ("дата", "date") and len(n.args) not in DATE_ARITIES:
                raise CompileError(f"{n.name} — 1, 3 или 6 аргументов: строка или дата; год, месяц, день; и час, минута, "
                                   f"секунда (в 1С — «Ожидается символ ','»)", n.line, n.col)
            if sig is not None and (error := _arity_error(n.name, len(n.args), sig[1], sig[2])):
                raise CompileError(error, n.line, n.col)
        for v in vs:
            if error := method_call_error(v, len(n.args), statement=id(n) in stmt_calls):
                where = f" (вариант под {guard_text(v.preproc)})" if len(vs) > 1 else ""
                raise CompileError(error + where, n.line, n.col)


W100_TEXT = (
    "переменная {name} читается до присваивания (в 1С — «Переменная не определена», "
    "если это не свойство глобального контекста)"
)


W323_TEXT = (
    "переменная {name} читается в правой части своего первого присваивания. Для локальной переменной "
    "1С берёт Неопределено, OneScript сообщает «Неизвестный символ»"
)


def external_name_hint(context: ModuleContext | None) -> str:
    if context is not None and context.complete:
        return ""
    return ". Если имя внешнее, проверьте модуль с --config или --extern"


def undeclared_reads(module: Module, context: ModuleContext | None = None, *,
                     extern=frozenset(), form: bool | None = None) -> list[str]:
    """Чтение переменной раньше первого присваивания по тексту — предупреждение W100, Х = Х + 1 без Х выше — W323.

    W100 в 1С — ошибка компиляции «Переменная не определена», но имя может оказаться именем конфигурации (общий
    модуль, реквизит), которого компилятор не знает, поэтому без конфигурации (--config) это предупреждение.
    """
    undefined, own = read_analysis(module, extern, context, form)
    # С полной конфигурацией неизвестное имя проверяет E100. Самочтение остаётся W323.
    found = [] if context is not None and context.complete else [(u.node, "W100", W100_TEXT) for u in undefined]
    found.extend((n, "W323", W323_TEXT + external_name_hint(context)) for n in own)
    return [
        f"строка {n.line}, колонка {n.col}: {text.format(name=n.name)} [{code}]"
        for n, code, text in sorted(found, key=lambda x: (x[0].line, x[0].col))
        if not is_suppressed(module, code, n.line)
    ]


def is_suppressed(module: Module, code: str, line: int) -> bool:
    """Отключено ли правило комментарием «// 1cpp-ignore» (Module.suppress, parser.suppressions)."""
    for key in (0, line):
        codes = module.suppress.get(key, ())
        if "*" in codes or code in codes:
            return True
    return False


def first_reads(stmts: list[Node], declared: set[str], *, platform: bool = True,
                symbols: frozenset[str] | None = None, self_reads: list[VarRef] | None = None,
                every: bool = False, check_steps: bool = False) -> list[VarRef]:
    """Первые чтения до присваивания. В Для (;;) шаг исполняется после тела. При check_steps
    запрещаем в нём зависимость от имён, объявленных только телом. Тогда положение шага в BSL
    не влияет на видимость переменных. При platform=False проверяем и имена справки платформы."""
    declared = set(declared)
    reported: set[str] = set()
    found: list[VarRef] = []

    def known(name: str) -> bool:
        return name in declared or (platform and name in readable_globals())

    def own_reads(name: str, expr) -> None:
        """Х = …Х… — чтение до объявления, которое 1С принимает: в self_reads, имя — объявлено."""
        if known(name):
            return
        if name in reported:
            declared.add(name)  # присваивание объявляет имя на весь оператор, второй E100 на Х = Х + 1 не нужен
            return
        reads = [n for n in walk(expr) if isinstance(n, VarRef) and n.name.lower() == name]
        if reads:
            self_reads.append(reads[0])
        declared.add(name)

    def visit(node) -> None:
        if isinstance(node, (list, tuple)):
            for x in node:
                visit(x)
            return
        if not isinstance(node, Node):
            return
        if isinstance(node, VarDecl):
            declared.update(name.lower() for name, _ in node.names)
            return
        if isinstance(node, AssignStmt) and isinstance(node.target, VarRef):
            # Сначала правая часть: в Х = Х + 1 переменная ещё не определена
            # (oscript -check: «Неизвестный символ: Х»); в 1С — определена (self_reads).
            if self_reads is not None:
                own_reads(node.target.name.lower(), node.expr)
            visit(node.expr)
            declared.add(node.target.name.lower())
            return
        if isinstance(node, ForEachStmt):
            visit(node.iterable)
            declared.add(node.var.lower())
            visit(node.body)
            return
        if isinstance(node, CForStmt):
            visit(node.init)
            visit(node.cond)
            pending = []
            if check_steps and node.step is not None:
                step = node.step
                # В Х = … простой приёмник только записывается. В Х += …, Х.П и Х[И] он читается.
                if isinstance(step, AssignStmt) and isinstance(step.target, VarRef):
                    step = step.expr
                pending = [n for n in walk(step) if isinstance(n, VarRef) and n.name.lower() not in declared]
            visit(node.body)
            for ref in pending:
                key = ref.name.lower()
                if key not in declared:
                    continue
                if key in GLOBAL_CONTEXT_1C:
                    raise CompileError(f"Имя {ref.name} в шаге Для доступно только для чтения. "
                                       f"Выберите другое имя или объявите Перем {ref.name} в начале метода",
                                       ref.line, ref.col)
                raise CompileError(f"Переменная {ref.name} в шаге Для впервые задана в теле цикла. "
                                   "Объявите её или присвойте значение до цикла", ref.line, ref.col)
            visit(node.step)
            return
        if isinstance(node, AugAssign) and isinstance(node.target, VarRef):
            if self_reads is not None:  # Х += 1 в BSL — Х = Х + 1
                own_reads(node.target.name.lower(), node.target)
            visit(node.target)
            visit(node.expr)
            declared.add(node.target.name.lower())
            return
        if isinstance(node, PreprocIf) and symbols is not None:
            visit(active_body(node.branches, node.else_body, symbols))
            return
        if isinstance(node, PreprocIf):
            # 1С компилирует только активную ветку: присваивание в #Если ТонкийКлиент не объявляет имя для
            # #Иначе, а после #КонецЕсли имя объявлено, только если присвоено во всех ветках; без #Иначе — пустая
            # ветка, кроме условий на каждый вид компиляции (#Если Клиент … #ИначеЕсли Сервер)
            before = set(declared)
            outs = []
            bodies = [b for _, b in node.branches]
            if node.else_body is not None:
                bodies.append(node.else_body)
            elif not exhaustive([c for c, _ in node.branches]):
                bodies.append([])
            for body in bodies:
                declared.clear()
                declared.update(before)
                visit(body)
                outs.append(set(declared))
            declared.clear()
            declared.update(set.intersection(*outs))
            return
        if isinstance(node, VarRef):
            key = node.name.lower()
            if (every or key not in reported) and not known(key):
                reported.add(key)
                found.append(node)
            return
        for name in child_fields(type(node)):
            visit(getattr(node, name))

    visit(stmts)
    return found


def _visible_var(v: VarDecl, m: FuncDecl | None, symbols: frozenset[str], form: bool) -> bool:
    if v.preproc and not guard_active(v.preproc, symbols):
        return False
    if not form:
        return directive_compiled(v.directive, "НаКлиенте" in symbols, "НаСервере" in symbols, False)
    side = form_side(m) if m is not None else "наклиенте" if "НаКлиенте" in symbols else "насервере"
    return side not in NO_CONTEXT_DIRECTIVES and (side == "наклиентенасервере" or form_side(v) == side)


def sees_var(v: VarDecl, m: FuncDecl | None, form: bool) -> bool:
    return any(_visible_var(v, m, symbols, form) for _, symbols in method_modes(None, m, None, form))


def module_vars_of(module: Module, m: FuncDecl | None, every: bool = False,
                   context: ModuleContext | None = None, form: bool | None = None) -> set[str]:
    """Имена Перем модуля, которые видит метод m хоть в одном виде, где он есть, а с every — в каждом; объявления из
    разных веток #Если объединяются: ∀ вид ∃ объявление, а не наоборот. В теле формы нужны обе стороны. Виды — модуля
    по описателю (без него — все preproc.CONTEXTS), делят ли директивы клиент и сервер — тоже по нему
    (context.directives_split): &НаКлиенте-метод общего модуля, который 1С компилирует в тонком клиенте и на сервере,
    Перем под #Если Сервер не видит, а без описателя видит — в толстом клиенте Сервер истинен. form — делят ли
    директивы клиент и сервер, если вызывающий это знает, а описателя нет (склейка общих модулей каталога)."""
    form = directives_split(module, context) if form is None else form
    if not every and context is None:
        return {name.lower() for d in module.variables if sees_var(d, m, form) for name, _ in d.names}
    states = [symbols for _, symbols in method_modes(module, m, context, form, for_checks=False)]
    if not states:
        return set()
    seen = [vars_in_mode(module, m, symbols, form) for symbols in states]
    return set.intersection(*seen) if every else set.union(*seen)


# ---------- чтение до присваивания по видам компиляции (W100) ----------
# 1С компилирует модуль отдельно в каждом виде, где он есть, — только активные ветки #Если — и в каждом проверяет
# «Переменная не определена». Виды — context.CHECK_MODES, модуль в конфигурации — context.ModuleContext.


@dataclass(frozen=True)
class UndefinedRead:
    node: VarRef
    modes: tuple[str, ...]  # где имя не определено: буквы CHECK_MODES, без конфигурации — имена preproc.CONTEXTS

    def where(self) -> str:
        return ", ".join(CHECK_MODES[k][1] if k in CHECK_MODES else k for k in self.modes)


@dataclass(frozen=True)
class UndefinedCall:
    node: FuncCall
    modes: tuple[str, ...]  # виды CHECK_MODES, где процедуры или функции с таким именем нет
    hidden_modes: tuple[str, ...] = ()

    @property
    def hidden_form_method(self) -> bool:
        return bool(self.hidden_modes) and self.hidden_modes == self.modes

    def where(self, modes=None) -> str:
        return ", ".join(CHECK_MODES[k][1] if k in CHECK_MODES else k for k in (modes or self.modes))


def form_side(d) -> str:
    """Сторона метода или Перем модуля формы: без директивы — сервер."""
    return directive_key(d.directive) if d.directive else "насервере"


def method_modes(module: Module | None, m: FuncDecl | None, context: ModuleContext | None,
                 form: bool, *, for_checks: bool = True) -> list[tuple[str, frozenset[str]]]:
    if context is not None:
        kinds = context.active_views(m)
    elif form:
        return list(inferred_directed_views(m))
    else:
        kinds = [(k, s) for k, s in CONTEXTS.items() if not m or not m.preproc or guard_active(m.preproc, s)]
    if m is None:
        return kinds
    side = directive_key(m.directive) if m.directive else None
    if context is not None and (form or context.is_command):
        command = context.is_command
        if for_checks and not command and side == "наклиентенасервере":
            return []
        active = method_views(side, "".join(k for k, _ in kinds), True, command=command)
        return [(k, s) for k, s in kinds if k in active]
    return [(k, s) for k, s in kinds if directive_compiled(side, "НаКлиенте" in s, "НаСервере" in s, form)]


def visible_declarations(module: Module, m: FuncDecl | None, symbols: frozenset[str], form: bool):
    """Объявления Перем для одного вида компиляции метода либо тела модуля."""
    for d in module.variables:
        if _visible_var(d, m, symbols, form):
            yield d


def vars_in_mode(module: Module, m: FuncDecl | None, symbols: frozenset[str], form: bool) -> set[str]:
    return {name.lower() for d in visible_declarations(module, m, symbols, form) for name, _ in d.names}


def _has_preproc(stmts) -> bool:
    return any(isinstance(n, PreprocIf) for n in walk(stmts))


def _declared_by_mode(module, m, context, form, kinds, names, *, for_step=False):
    """Имена перед входом в тело метода или модуля для каждого активного вида компиляции."""
    if m is not None:
        names = names | {p.name.lower() for p in m.params}
    external = {}
    if for_step:
        if context is not None:
            names = names | context.outer_for(m)
    elif context is None:
        if not (form and m and form_side(m) in NO_CONTEXT_DIRECTIVES):
            names = names | (FORM_CONTEXT_VALUES if form else THIS_OBJECT)
    else:
        external = context.names
        if m is not None and form and form_side(m) in NO_CONTEXT_DIRECTIVES and context.shared_names is not None:
            external = context.shared_names
    return {key: vars_in_mode(module, m, symbols, form) | names | external.get(key, frozenset())
            for key, symbols in kinds}


def check_loop_steps(module: Module, extern, context: ModuleContext | None, form: bool | None) -> None:
    """Шаг не должен зависеть от местоположения его копий в BSL. Проверяем и виды без E100."""
    form = directives_split(module, context) if form is None else form
    names = {name.lower() for name in extern}
    for m in [*module.methods, None]:
        body = m.body if m is not None else module.body
        if not any(isinstance(n, CForStmt) and n.step is not None for n in walk(body)):
            continue
        kinds = method_modes(module, m, context, form, for_checks=False)
        if not kinds:
            continue
        # К объявлениям добавляем только внешние переменные. Чтение глобального имени не разрешает запись.
        declared = _declared_by_mode(module, m, context, form, kinds, names, for_step=True)
        if _has_preproc(body):
            for key, symbols in kinds:
                first_reads(body, declared[key], symbols=symbols, check_steps=True)
        else:
            first_reads(body, set.intersection(*declared.values()), check_steps=True)


def read_analysis(module: Module, extern=frozenset(), context: ModuleContext | None = None,
                  form: bool | None = None, *, context_of=None) -> tuple[list[UndefinedRead], list[VarRef]]:
    """Чтения до присваивания по тексту (по одному на имя в методе или теле модуля) с видами компиляции, где имя не
    определено, и чтения Х в правой части первого присваивания (Х = Х + 1 — 1С компилирует, значение Неопределено).
    extern — имена конфигурации, которых нет среди проверяемых модулей (onecpp check --extern), context — модуль в
    известной конфигурации (onecpp check --config). Перем модуля метод видит в своём виде компиляции: &НаКлиенте Перем
    Х в &НаСервере-методе и Перем под #Если Клиент в методе без #Если — «Переменная не определена». form — как у
    module_vars_of."""
    names = frozenset(n.lower() for n in extern)
    form = directives_split(module, context) if form is None else form
    undefined: list[UndefinedRead] = []
    own: dict[int, VarRef] = {}

    def key_of(n: VarRef):
        return id(n) if every else n.name.lower()

    for m in [*module.methods, None]:
        body = m.body if m is not None else module.body
        owner = context_of(m) if context_of else context
        split = owner.directives_split if context_of and owner else form
        kinds = method_modes(module, m, owner, split)
        if not kinds:
            continue
        every = owner is not None and owner.complete
        declared = _declared_by_mode(module, m, owner, split, kinds, names)
        found: dict = {}
        if _has_preproc(body):  # ветки #Если — каждый вид отдельно
            for key, symbols in kinds:
                sr: list[VarRef] = []
                for n in first_reads(body, declared[key], symbols=symbols, self_reads=sr, every=every,
                                     platform=not every):
                    rec = found.setdefault(key_of(n), [n, []])
                    if (n.line, n.col) < (rec[0].line, rec[0].col):
                        rec[0] = n
                    rec[1].append(key)
                own.update((id(n), n) for n in sr)
        else:  # текст один во всех видах: имя не определено там, где его нет среди объявленных до тела
            base = set.intersection(*declared.values())
            sr = []
            for n in first_reads(body, base, self_reads=sr, every=every, platform=not every):
                modes = [key for key in declared if n.name.lower() not in declared[key]]
                if modes:
                    found[key_of(n)] = [n, modes]
            own.update((id(n), n) for n in sr)
        undefined += sorted((UndefinedRead(n, tuple(ms)) for n, ms in found.values()),
                            key=lambda u: (u.node.line, u.node.col))
    return undefined, sorted(own.values(), key=lambda n: (n.line, n.col))


def method_callable_modes(m: FuncDecl, context: ModuleContext, split: bool, *, shared: bool = False) -> set[str]:
    side = form_side(m)
    if shared and side not in NO_CONTEXT_DIRECTIVES:
        return set()
    if context.inferred_form and side == "наклиентенасервере":
        # По одним директивам нельзя исключить команду, где метод доступен для вызова.
        modes = {k for k, _ in context.active_views(m)}
    else:
        modes = {k for k, _ in method_modes(None, m, context, split)}
    if split:
        kinds = (False, True) if context.inferred_form else (context.is_command,)
        for command in kinds:
            if not server_header_visible(side, command=command):
                continue
            for server, (clients, no_context) in remote_clients(command).items():
                if server in context.modes and guard_active(m.preproc, remote_symbols(command, server)):
                    modes.update(k for k in (no_context if shared else clients) if k in context.modes)
    return modes


def _callable_variants(variants: list[FuncDecl], context: ModuleContext, split: bool, shared: bool):
    hidden_client_modes: set[str] = set()
    for m in variants:
        modes = method_callable_modes(m, context, split, shared=shared)
        if context.is_command:
            side = form_side(m)
            if side in NO_CONTEXT_DIRECTIVES:
                # Первое объявление в ветке команды может скрыть серверный вызов из клиента.
                hidden_client_modes.update(k for k, _ in context.active_views(m) if k in FORM_CLIENT_SIDES)
            elif side == "насервере":
                modes -= hidden_client_modes
        yield m, modes


@dataclass(frozen=True)
class ResolvedCall:
    node: FuncCall
    active: bool
    own: tuple[FuncDecl, ...]
    missing: tuple[str, ...]
    platform_fallback: bool = False
    own_in_all_views: bool = False

    @property
    def platform_name(self) -> str | None:
        """После склейки имя собственного метода изменено, имя платформы остаётся исходным."""
        if self.node.platform_name is not None:
            return self.node.platform_name
        return self.node.name if self.active and (not self.own or self.platform_fallback) else None


def resolve_calls(module: Module, context: ModuleContext | None, *, for_checks: bool = True):
    """Связать прямые вызовы до склейки, пока известны вызывающий метод, ветки и виды компиляции."""
    variants = method_variants(module)
    split = directives_split(module, context)
    if context is not None:
        declared = {}
        views = {id(m): method_modes(module, m, context, split, for_checks=for_checks)
                 for m in (*module.methods, None)}
    for n, conds, caller in call_sites(module):
        key = n.name.lower()
        if context is None:
            own = tuple(v for v in variants.get(key, ()) if (not n.exported_only or v.export) and coexists(conds, v))
            yield ResolvedCall(n, True, own, ())
            continue
        active = [k for k, s in views[id(caller)] if site_active(conds, s)]
        shared = split and caller is not None and form_side(caller) in NO_CONTEXT_DIRECTIVES
        functions = context.shared_functions if shared and context.shared_functions is not None else context.functions
        uncovered = set(active)
        own = []
        if key in variants and (key, shared) not in declared:
            declared[key, shared] = list(_callable_variants(variants[key], context, split, shared))
        for v, modes in declared.get((key, shared), ()):
            if n.exported_only and not v.export:
                continue
            if not modes.isdisjoint(active):
                own.append(v)
                uncovered -= modes
        missing = tuple(k for k in active if k in uncovered and key not in functions.get(k, ()))
        # Свой метод может подменять платформу лишь в части видов. В остальных действует её сигнатура.
        fallback = False
        if own and uncovered and (info := platform_context().methods.get(key)):
            fallback = any(k in CHECK_MODES and available_in(info[1], k) and (not context.complete or k not in missing)
                           for k in uncovered)
        yield ResolvedCall(n, bool(active), tuple(own), missing, fallback, bool(own) and not uncovered)


def undefined_calls(module: Module, context: ModuleContext, extern=frozenset()) -> list[UndefinedCall]:
    try:
        return _undefined_calls(module, context, extern)
    except RecursionError:
        raise too_deep() from None


def _undefined_calls(module, context, extern):
    known = frozenset(n.lower() for n in extern) | EXECUTE_WORDS
    hidden: dict[str, set[str]] = {}
    if context.confirmed_form:
        for m in module.methods:
            if form_side(m) == "наклиентенасервере":
                hidden.setdefault(m.name.lower(), set()).update(
                    k for k, _ in method_modes(module, m, context, True, for_checks=False))
    if not context.complete and not hidden:
        return []
    out = []
    for call in resolve_calls(module, context):
        key = call.node.name.lower()
        if not call.missing or key in known:
            continue
        blocked = tuple(k for k in call.missing if k in hidden.get(key, ()))
        if context.complete or blocked:
            out.append(UndefinedCall(call.node, call.missing if context.complete else blocked, blocked))
    return sorted(out, key=lambda u: (u.node.line, u.node.col))


def undefined_call_text(u: UndefinedCall) -> str:
    if u.hidden_form_method:
        return (f"метод формы с &НаКлиентеНаСервере недоступен для прямого вызова "
                f"(в 1С — «Процедура или функция с указанным именем не определена ({u.node.name})»: {u.where()})")
    if u.hidden_modes:
        absent = tuple(k for k in u.modes if k not in u.hidden_modes)
        return (f"процедура или функция {u.node.name} не определена ({u.where(absent)}), "
                f"метод формы с &НаКлиентеНаСервере недоступен для прямого вызова ({u.where(u.hidden_modes)})")
    return (f"процедура или функция {u.node.name} не определена (в 1С — «Процедура или функция с указанным именем "
            f"не определена ({u.node.name})»: {u.where()})")


def undefined_reads(module: Module, extern=frozenset(), context: ModuleContext | None = None) -> list[UndefinedRead]:
    try:
        return read_analysis(module, extern, context)[0]
    except RecursionError:
        raise too_deep() from None


def undeclared_read_nodes(module: Module, extern=frozenset()) -> list[VarRef]:
    """Узлы первых чтений до присваивания — W100 (read_analysis без конфигурации)."""
    return [u.node for u in undefined_reads(module, extern)]


def undefined_error(module: Module, context: ModuleContext, extern=frozenset()) -> CompileError | None:
    """С известной конфигурацией чтение неизвестного имени и вызов несуществующей функции — ошибка компиляции,
    как в 1С: первое из таких мест по тексту."""
    found: list[tuple[int, int, str]] = []
    if context.complete:
        found += [(u.node.line, u.node.col, undefined_text(u)) for u in undefined_reads(module, extern, context)]
    found += [(u.node.line, u.node.col, undefined_call_text(u)) for u in undefined_calls(module, context, extern)]
    if not found:
        return None
    line, col, message = min(found)
    return CompileError(message, line, col)


def undefined_text(u: UndefinedRead) -> str:
    return (f"переменная {u.node.name} не определена (в 1С — «Переменная не определена ({u.node.name})»: "
            f"{u.where()})")


def compile_checks(module: Module, context: ModuleContext | None = None, *,
                   extern=frozenset(), form: bool | None = None) -> None:
    """Ошибки компилятора, общие для бэкендов."""
    check_placement(module)
    table = method_table(module, context)
    check_declarations(module, context)
    check_calls(module, table, context)
    check_constructors(module)
    check_loop_steps(module, extern, context, form)


def analyze(module: Module, context: ModuleContext | None = None, extern=frozenset()) -> list[str]:
    """Проверки, общие для бэкендов. Ошибки — исключением (compile_checks), остальное — предупреждениями W100 и W323
    (undeclared_reads). context — модуль в известной конфигурации: тогда чтение до присваивания и неизвестный вызов —
    ошибки E100/E101 (undefined_error), а не W100."""
    compile_checks(module, context, extern=extern)
    if context is not None:
        err = undefined_error(module, context, extern)
        if err is not None:
            raise err
    return undeclared_reads(module, context, extern=extern)


def method_scopes(module: Module):
    """(метод или None для тела модуля, операторы, имена, перекрывающие Перем модуля)."""
    for m in module.methods:
        shadow = {p.name.lower() for p in m.params}
        shadow |= declared_names(m.body)
        yield m, m.body, shadow
    yield None, module.body, set()


def as_module(ast) -> Module:
    """Принимает Module или список верхнего уровня из parse_program()."""
    if isinstance(ast, Module):
        return ast
    variables = [n for n in ast if isinstance(n, VarDecl)]
    methods = [n for n in ast if isinstance(n, FuncDecl)]
    body = [n for n in ast if not isinstance(n, (VarDecl, FuncDecl))]
    return Module(variables, methods, body)


@dataclass(frozen=True)
class Prepared:
    """Модуль после общего прохода, один раз на конвейер: сахар понижен (lower), ошибки компилятора проверены
    (compile_checks). context — описатель модуля в известной конфигурации (ModuleContext) или None. lint,
    platform_rules, BSLTranspiler.transpile и compile_program принимают его вместо дерева и проход не повторяют."""

    module: Module
    context: ModuleContext | None = None
    extern: frozenset[str] = frozenset()
    form: bool | None = None

    @cached_property
    def warnings(self) -> tuple[str, ...]:
        """Ленивые W100 и W323 используют те же имена и вид модуля, что и при подготовке."""
        try:
            return tuple(undeclared_reads(self.module, self.context, extern=self.extern, form=self.form))
        except RecursionError:
            raise too_deep() from None


def prepare(ast, context: ModuleContext | None = None, *, extern=frozenset(), form: bool | None = None) -> Prepared:
    """Понижает дерево один раз. В том же контексте явно переданные имена дополняют известные."""
    try:
        names = frozenset(n.lower() for n in extern)
        if isinstance(ast, Prepared):
            module = ast.module
            if context is None or context is ast.context:
                context = ast.context
                names |= ast.extern
                if form is None:
                    form = ast.form
                if form == ast.form:
                    # Дополнительные внешние имена не отменяют уже пройденные проверки.
                    return ast if names == ast.extern else replace(ast, extern=names)
        else:
            module = lower(as_module(ast))
        compile_checks(module, context, extern=names, form=form)
        return Prepared(module, context, names, form)
    except RecursionError:
        raise too_deep() from None
