# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Проход анализатора по модулю: Analyzer собирает правила из примесей (effects, types, rules_runtime, rules_logic) и
проходит по каждой области — методу и телу модуля."""

from __future__ import annotations

from ..ast_utils import CALLS, walk
from ..context import ModuleContext, directives_split
from ..metadata_flow import CallBindings
from ..nodes import FuncDecl, Module, Node, StringLit, VarRef
from ..platform_data import GLOBAL_CONTEXT_1C
from ..semantic import (
    W100_TEXT,
    W323_TEXT,
    analyzed_module,
    call_sites,
    external_name_hint,
    method_scopes,
    method_variants,
    module_vars_of,
    read_analysis,
    resolve_calls,
    undefined_call_text,
    undefined_calls,
    undefined_text,
)
from .audit import EXTERNAL, audit_private, audit_scope
from .common import Scope, attached_handlers
from .diagnostics import PLATFORM_CODES, RULES, Diagnostic
from .effects import Effects
from .flow import Flow
from .performance import performance_rules
from .rules_logic import LogicRules
from .rules_runtime import RuntimeRules
from .types import Types


class Analyzer(Effects, Types, RuntimeRules, LogicRules):
    def __init__(self, module: Module, extern=frozenset(), context: ModuleContext | None = None,
                 form: bool | None = None, *, audit: bool = False, performance: bool = False, linked_contexts=None,
                 env=None):
        self.performance = performance
        self.audit = audit
        self.source_module = module  # для разрешения вызовов важен исходный порядок методов команды
        module = analyzed_module(module, context)
        self.module = module
        self.extern = extern
        self.context = context
        self.linked_contexts = linked_contexts
        # делят ли директивы клиент и сервер: по описателю, без него — по директивам текста (форма), если вызывающий не
        # знает точнее (склейка общих модулей каталога — нет)
        self.form = directives_split(module, context) if form is None else form
        self._nodes: dict[int, tuple] = {}
        self.variants = method_variants(module)  # больше одного — ветки #Если: эффекты по всем
        # Пересечения объявлений уже проверены при подготовке каждого исходного модуля в его видах.
        self.bound = {}
        self.bindings = CallBindings(self.variants)
        self.platform_calls = {}
        for call in resolve_calls(self.source_module, context, for_checks=False):
            if call.own:
                self.bound[id(call.node)] = call.own
                if audit and call.own_in_all_views:
                    self.bindings.bind(call.node, call.own)
            if audit and (name := call.platform_name):
                self.platform_calls[id(call.node)] = name.lower()
        # параметры по позициям всех вариантов: на позиции — параметр первого варианта, у которого она есть
        # (Заполнить(А) под #Если Сервер и Заполнить(А, Б) под #Иначе — Б тоже параметр)
        self.params: dict[str, list] = {}
        for key, ms in self.variants.items():
            longest = max(ms, key=lambda m: len(m.params))
            self.params[key] = [next(m.params[i] for m in ms if i < len(m.params)) for i in range(len(longest.params))]
        self._byref_pos: dict[str, set[int]] = {}
        self.module_vars = {n.lower() for d in module.variables for n, _ in d.names}
        self.extern_names = frozenset(n.lower() for n in extern)
        self._vars_of: dict[int, set[str]] = {}
        self._sites: dict[int, tuple] | None = None
        self.diags: list[Diagnostic] = []
        # методы, которые вызывает платформа со своей сигнатурой: параметр в них не лишний (W305) — обработчики событий
        # из выгрузки и назначенные из кода. Обработчик ОписаниеОповещения экспортный,
        # а W305 применяется только к неэкспортным методам.
        self.handlers = set(attached_handlers(module))
        for method in module.methods:
            owner = self.context_of(method)
            name = method.origin[1] if method.origin else method.name
            if method.extension or owner and name.lower() in owner.event_handlers:
                self.handlers.add(method.name.lower())
        self.param_flows: dict[tuple[int, str, bool], tuple[bool, bool | None]] = {}  # (id объявления, параметр, strict)
        self._effect_types: dict[int, dict[str, str]] = {}
        self._pending_types: dict[int, tuple[dict[str, str], set[str], set[str]]] = {}
        self.result_types: dict[int, str] = {}
        self.external_types: dict[int, str] = {}
        self.services = env.service_types if env else {}
        if self.services:
            self.service_constructors()
        if audit:
            self.infer_external_results()
            self.infer_results()
        self.effects = self.method_effects()
        self.work_params = self.working_params()

    def call_guard(self, node: Node) -> tuple:
        """Ветки #Если вокруг вызова или чтения, включая условия объявления метода."""
        if self._sites is None:
            kinds = (*CALLS, VarRef, StringLit) if self.audit else CALLS
            self._sites = {id(n): guards for n, guards, _ in call_sites(self.module, kinds) if guards}
        return self._sites.get(id(node), ())

    def add(self, code: str, node: Node, message: str) -> None:
        self.diags.append(Diagnostic(code, message, node.line, node.col))

    def context_of(self, m: FuncDecl | None) -> ModuleContext | None:
        if self.linked_contexts and m and m.origin:
            return self.linked_contexts.get(m.origin[0], self.context)
        return self.context

    def outer_of(self, m: FuncDecl | None) -> frozenset[str]:
        """Записываемые имена снаружи модуля, которые видит метод m (onecpp.symbols): --extern и с выгрузкой реквизиты,
        собственные свойства и Перем … Экспорт приложения. В методе формы «…БезКонтекста» реквизитов и свойств формы
        нет — присваивание такому имени там создаёт свою переменную (как shared_names у E100)."""
        context = self.context_of(m)
        return self.extern_names if context is None else self.extern_names | context.outer_for(m)

    def vars_of(self, m: FuncDecl | None) -> set[str]:
        """Перем модуля, которые метод видит хоть в одном виде компиляции (semantic.sees_var): &НаКлиенте Перем Х
        в &НаСервере-методе — не она, Х = 1 там — своя переменная метода."""
        key = id(m)
        if key not in self._vars_of:
            self._vars_of[key] = module_vars_of(self.module, m, context=self.context, form=self.form)
        return self._vars_of[key]

    def nodes(self, body) -> tuple:
        """Узлы тела по порядку текста, один обход на тело (как Scope.nodes). Ключ — тождество списка; сам список
        хранится рядом, чтобы его id не достался другому."""
        hit = self._nodes.get(id(body))
        if hit is None or hit[0] is not body:
            hit = self._nodes[id(body)] = (body, tuple(walk(body)))
        return hit[1]

    def scopes(self):
        for method, body, shadow in method_scopes(self.module):
            yield Scope(method, body, shadow, self.vars_of(method), self.outer_of(method), nodes=self.nodes(body))

    def configuration_rules(self, scope: Scope, linked_modules=frozenset()) -> None:
        self.common_call_rules(scope, linked_modules)
        self.metadata_rules(scope)

    def run(self) -> None:
        self.ignore_notes()
        undefined, own = read_analysis(self.module, self.extern, self.context, self.form,
                                       context_of=self.context_of if self.linked_contexts else None)
        known = self.context is not None and self.context.complete
        for u in undefined:
            if known:
                self.add("E100", u.node, undefined_text(u))
            else:
                self.add("W100", u.node, W100_TEXT.format(name=u.node.name))
        if self.context is not None:
            for u in undefined_calls(self.source_module, self.context, self.extern):
                self.add("E101", u.node, undefined_call_text(u))
        if self.audit:
            audit_private(self)
        self_reads = {id(n) for n in own}
        w100_ids = {id(u.node) for u in undefined} | self_reads
        for scope in self.scopes():
            method, body = scope.method, scope.body
            skip = set()
            for n in scope.nodes:
                if id(n) in w100_ids:
                    skip.add(n.name.lower())
                    if id(n) in self_reads:
                        self.add("W323", n, W323_TEXT.format(name=n.name) + external_name_hint(self.context_of(method)))
            # Символы = 1 без своей Перем — запись в свойство глобального контекста (W201), а не переменная: свойство
            # определено всегда, W302 о нём ложный (как и эмулятор: операция LdGlb)
            written = {n for n in self.written_names(body) if n not in GLOBAL_CONTEXT_1C or n in scope.shadow}
            candidates = written | scope.declared
            self.literal_rules(scope)
            self.extension_rules(scope)
            self.condition_rules(body)
            pending = self._pending_types.pop(id(method), None)
            inferred = pending if pending is not None else self.infer_types(scope)
            types = inferred[0]
            if method is not None:
                self._effect_types[id(method)] = types
            flow = Flow(self, scope, skip, candidates, written, types)
            start = frozenset(scope.params) | scope.visible_module | scope.visible_outer
            if self.audit and method and (method.export or method.name.lower() in self.handlers):
                start |= {(EXTERNAL, name) for name in scope.params}
            end = flow.block(body, start)
            if self.audit:
                audit_scope(self, scope, flow, end)
            self.type_rules(scope, inferred, flow)
            if self.performance:
                performance_rules(self, scope, types, flow)
            self.configuration_rules(scope)
            self.global_write_rules(scope)
            self.alias_rules(scope)
            self.usage_rules(scope)
            self.loop_rules(body, flow)
            self.case_rules(scope)
            self.element_byref_rules(body)
            self.deprecated_rules(scope)
            self.callback_rules(scope)
            self.loop_var_rules(scope, body, {})
            self.final_write_rules(scope, flow)
            self.duplicate_rules(body)
            self.unused_result_rules(body)
            self.same_branch_rules(body)
            self.oscript_rules(body, scope)
            self.dead_store_rules(scope)
            self.error_info_rules(body)
        self.async_rules()

    def ignore_notes(self) -> None:
        for line, col, codes, bad, blocked in self.module.ignore_notes:
            at = Node(line=line, col=col)
            if blocked == "preproc":
                self.add("W001", at, "1cpp-ignore на строке #Если/#Область ничего не отключает — ставьте его на строку кода")
                continue
            words = "«" + "», «".join(bad) + "»"
            if len(bad) == 1 and bad[0].startswith("1cpp-ignore-") and not codes:
                self.add("W001", at, f"неизвестная директива {bad[0]} — ничего не отключено")
            elif bad and not codes:
                self.add("W001", at, f"в комментарии 1cpp-ignore нет кода правила (вида W304): {words} — ничего не отключено")
            elif bad:
                self.add("W001", at, f"{words} в 1cpp-ignore — не код правила (вида W304); пояснение отделяйте тире")
            fixed = sorted(code for code in codes if code.startswith("E") and code in RULES)
            if fixed:
                self.add("W001", at, f"ошибки компиляции {', '.join(fixed)} отключить нельзя — 1С их тоже не пропустит")
            unknown = codes - {"*"} - set(RULES) - set(PLATFORM_CODES)
            for code in sorted(unknown):
                self.add("W001", at, f"неизвестный код правила {code} в 1cpp-ignore")
            if blocked == "eof" and not (bad or fixed or unknown):
                self.add("W001", at, "после 1cpp-ignore нет строки кода для подавления предупреждений")
