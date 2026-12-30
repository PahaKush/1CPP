# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Таблица имён области (метода или тела модуля): чем в ней является имя.

Параметр (по ссылке или Знач), своя переменная (Перем, присваивание, переменная цикла), Перем модуля, которую область
видит (semantic.module_vars_of), или записываемое имя снаружи модуля: реквизит, табличная часть, собственное свойство
формы или объекта (ModuleContext.own_vars), Перем … Экспорт приложения (ModuleContext.app_vars) — вместе
ModuleContext.outer_names, — и имена --extern. Запись имени снаружи — запись в свойство или общую переменную, а не новая
локальная: реквизит объекта в его модуле 1С пишет без ЭтотОбъект. Общие модули и имена платформы (GLOBAL_CONTEXT_1C,
справка) сюда не входят: присваивание им — своя локальная (например HTTPМетод), а запись в свойство глобального контекста
решает вызывающий (lint — W201).

Таблицу читают анализаторы 1C++ и BSL и транслятор. Зависимости —
nodes и ast_utils: semantic импортирует отсюда, а не наоборот.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ast_utils import walk
from .nodes import ASSIGNMENTS, ForEachStmt, Node, Param, PreprocIf, RegionMark, VarDecl, VarRef


def active_statements(body, symbols):
    """Один уровень операторов после выбора ветвей препроцессора."""
    for node in body:
        if isinstance(node, PreprocIf):
            yield from active_statements(node.active_body(symbols), symbols)
        elif not isinstance(node, RegionMark):
            yield node


def declared_names(body: list, symbols=None) -> set[str]:
    """Локальные Перем выбранного вида. Без вида учитываем безусловные объявления."""
    items = body if symbols is None else active_statements(body, symbols)
    return {n.lower() for d in items if isinstance(d, VarDecl) for n, _ in d.names}


def method_shadow(method, symbols=None) -> set[str]:
    return {p.name.lower() for p in method.params} | declared_names(method.body, symbols)


def local_names(stmts: list[Node], module_vars=frozenset()) -> set[str]:
    """Все локальные имена тела: Перем, присваивания и переменные циклов.
    Присваивание или цикл по Перем модуля локальное имя не создают; локальный Перем её перекрывает."""
    out: set[str] = set()
    for n in walk(stmts):
        if isinstance(n, VarDecl):
            out.update(name.lower() for name, _ in n.names)
        elif isinstance(n, ASSIGNMENTS) and isinstance(n.target, VarRef):
            if n.target.name.lower() not in module_vars:
                out.add(n.target.name.lower())
        elif isinstance(n, ForEachStmt) and n.var.lower() not in module_vars:
            out.add(n.var.lower())
    return out


@dataclass(frozen=True)
class Symbols:
    params: dict            # имя (нижний регистр) -> Param
    declared: frozenset     # свои Перем области
    module_vars: frozenset  # Перем модуля, которые область видит
    outer: frozenset        # записываемые имена снаружи модуля

    @property
    def shadow(self) -> frozenset[str]:
        """Объявления, скрывающие одноимённый реквизит или коллекцию менеджеров."""
        return self.declared.union(self.params, self.module_vars)

    @property
    def bound_names(self) -> frozenset[str]:
        """Имена ячеек до первой записи. Обращение по такому имени не ведёт к общему модулю."""
        return self.shadow | self.outer

    def shared(self, name: str) -> bool:
        """Общая ячейка: Перем модуля или имя снаружи, не перекрытые параметром или своей Перем."""
        key = name.lower()
        return key not in self.params and key not in self.declared and (key in self.module_vars or key in self.outer)

    def is_local(self, name: str) -> bool:
        """Своя переменная области: не параметр и не общая ячейка (имя, которого нет нигде, — тоже своё). Имена
        платформы таблица не различает: is_local("Символы") — истина, свойство глобального контекста отделяет
        вызывающий (lint.common.Scope)."""
        key = name.lower()
        return key not in self.params and not self.shared(key)

    def may_alias(self, name: str) -> bool:
        """Может ли параметр по ссылке или общая переменная обозначать ту же ячейку, что и другое имя."""
        p = self.params.get(name.lower())
        if p is not None:
            return not p.by_val
        return self.shared(name)

    def possible_alias(self, first: str, second: str) -> bool:
        """Разные имена могут указывать на одну ячейку через параметр по ссылке."""
        a, b = first.lower(), second.lower()
        return (a in self.params or b in self.params) and self.may_alias(a) and self.may_alias(b)


def scope_symbols(body: list, params: list[Param] | tuple = (), module_vars=frozenset(), outer=frozenset(), *,
                  symbols=None) -> Symbols:
    """Таблица области: body — её операторы, params — параметры метода (у тела модуля — нет), module_vars — Перем модуля,
    которые она видит, outer — записываемые имена снаружи модуля."""
    declared = frozenset(declared_names(body, symbols))
    module_vars = frozenset(n.lower() for n in module_vars)
    outer = frozenset(n.lower() for n in outer)
    return Symbols({p.name.lower(): p for p in params}, declared, module_vars, outer)
