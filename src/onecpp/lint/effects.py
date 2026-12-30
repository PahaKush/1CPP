# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Что вызов метода модуля делает с аргументами и Перем модуля: эффекты методов, параметры по ссылке, рабочие
параметры, пробный проход по параметру — примесь Analyzer."""

from __future__ import annotations

from dataclasses import replace

from ..ast_utils import byref_cells, eval_touched
from ..lexer import EXECUTE_WORDS
from ..nodes import (
    ACCESSES,
    ASSIGNMENTS,
    ForEachStmt,
    FuncCall,
    FuncDecl,
    MethodCall,
    Node,
    VarRef,
)
from ..platform_data import global_argument_effects, method_write_args
from ..symbols import declared_names
from .common import (
    Scope,
    is_property_out,
    navigated_params,
    platform_method,
    platform_method_table,
    property_out_cells,
    reads_receiver,
    root_name,
)
from .flow import OUTPUT_HINT, Flow, Probe, join


class Effects:
    """Вызовы методов модуля (примесь Analyzer)."""

    # ----- вызовы методов модуля -----

    def user_method(self, n: Node) -> FuncDecl | None:
        methods = self.bound.get(id(n))
        return methods[0] if methods else None

    def byref_args(self, call: FuncCall, direct: bool = False) -> list[tuple[int, object, VarRef]]:
        m = self.user_method(call)
        if m is None:
            return []
        out = []
        byref = self.call_byref(call)
        for i, (p, a) in enumerate(zip(self.params[m.name.lower()], call.args, strict=False)):
            if i in byref:
                out += [(i, p, c) for c in ([a] if direct else byref_cells(a)) if isinstance(c, VarRef)]
        return out

    def call_byref(self, call: FuncCall) -> set[int]:
        return {i for m in self.bound[id(call)] for i, p in enumerate(m.params) if not p.by_val}

    def byref_positions(self, name: str) -> set[int]:
        """Позиции параметров по ссылке — хоть в одном варианте метода из веток #Если: П(Знач А) под #Если Сервер и
        П(А) под #Иначе — в клиентской ветке переданная переменная — ячейка вызывающего (параметры — self.params)."""
        key = name.lower()
        if key not in self._byref_pos:
            self._byref_pos[key] = {i for m in self.variants.get(key, []) for i, p in enumerate(m.params)
                                    if not p.by_val}
        return self._byref_pos[key]

    def method_effects(self) -> dict[str, dict[str, set[str]]]:
        """Для каждого метода: к каким Перем модуля и записываемым именам снаружи (реквизиты, Перем … Экспорт
        приложения — outer_of) обращается и какие меняет, какие свои параметры меняет — с учётом вызовов (writes_mod,
        touches — общие ячейки, не только Перем). Передача переменной в параметр другого метода считается записью,
        только если тот метод этот параметр меняет (иначе любой вызов Сумма(А, Б) без Знач сделал бы
        параметры «изменяемыми» — ложный W301).

        Параметры — по позиции, по всем вариантам метода из веток #Если: меняет, если меняет хоть один вариант
        (writes_pos): при Заполнить(А) / Заполнить(Б) с Б = 2 переданная переменная получает значение. Правила
        сверяют позиции, а не имена: у вариантов имена на одной позиции могут быть разными."""
        eff: dict[str, dict[str, set]] = {}
        # Для метода объекта сначала нужен тип получателя (Добавить у массива не меняет аргумент).
        receivers = []
        # метод -> (вызываемый, позиция у вызываемого, ("p", позиция своего параметра) или ("m", Перем модуля))
        passes: dict[str, list[tuple[str, int, tuple]]] = {}
        # Объект параметра или его поле/элемент передаётся другому методу.
        shared: dict[str, list[tuple[str, int, int, bool]]] = {}
        callees: dict[str, set[str]] = {}
        for name, variants in self.variants.items():
            # writes_* снимают факты даже при возможной записи. Для W301 и W310 нужна явная запись.
            e = {k: set() for k in ("writes_pos", "writes_mod", "assigns_pos", "assigns_mod", "touches", "mutates_pos")}
            passes[name], shared[name], callees[name] = [], [], set()
            for m in variants:
                params = {p.name.lower(): i for i, p in enumerate(m.params)}
                byref = {i for i, p in enumerate(m.params) if not p.by_val}
                shadow = params.keys() | declared_names(m.body)
                direct = self.direct_writes(m.body)
                refs = {n.name.lower() for n in self.nodes(m.body) if isinstance(n, VarRef)}
                # общие ячейки метода: Перем модуля, которые он видит, и имена снаружи (запись в них — не своя переменная)
                cells = self.vars_of(m) | self.outer_of(m)
                e["assigns_pos"] |= {params[p] for p in direct & params.keys()} & byref
                e["assigns_mod"] |= direct & cells - shadow
                candidates = cells - shadow | params.keys()
                methods = []
                for n in self.nodes(m.body):
                    if isinstance(n, FuncCall) and not self.user_method(n):
                        changed = self.changed_arguments(n, {})
                        direct.update(candidates if changed is None else changed)
                    elif isinstance(n, MethodCall) and any(
                        isinstance(a, VarRef) and a.name.lower() in candidates
                        for arg in n.args for a in byref_cells(arg)
                    ):
                        methods.append(n)
                if methods:
                    scope = Scope(m, m.body, shadow, self.vars_of(m), self.outer_of(m), nodes=self.nodes(m.body))
                    receivers.append((e, scope, methods, params, byref, cells - shadow))
                e["writes_pos"] |= {params[p] for p in direct & params.keys()} & byref
                e["writes_mod"] |= direct & cells - shadow
                e["touches"] |= (refs | direct) & cells - shadow
                e["mutates_pos"] |= {params[p] for p in self.mutated_objects(m.body, params) & params.keys()}
                calls = [n for n in self.nodes(m.body) if self.user_method(n)]
                for c in calls:
                    for i, _, a in self.byref_args(c):
                        arg = a.name.lower()
                        if arg in params:
                            if params[arg] in byref:
                                passes[name].append((c.name.lower(), i, ("p", params[arg])))
                        elif arg in cells and arg not in shadow:
                            passes[name].append((c.name.lower(), i, ("m", arg)))
                    for i, a in enumerate(c.args):
                        for cell in byref_cells(a):
                            root = root_name(cell)
                            if root in params:
                                shared[name].append((c.name.lower(), i, params[root], not isinstance(cell, VarRef)))
                callees[name] |= {c.name.lower() for c in calls}
            eff[name] = e
        self.effects = eff  # infer_types учитывает запись через вызовы своих методов
        self.shared_args = shared
        blocked = {}
        changed = True
        while changed:
            changed = False
            for name, e in eff.items():
                before = tuple(len(v) for v in e.values())
                for callee, i, (kind, target) in passes[name]:
                    if i in eff[callee]["assigns_pos"]:
                        e["assigns_pos" if kind == "p" else "assigns_mod"].add(target)
                    if i not in eff[callee]["writes_pos"]:
                        continue  # вызываемый метод этот параметр не меняет
                    if kind == "p":
                        e["writes_pos"].add(target)
                    else:
                        e["writes_mod"].add(target)
                        e["touches"].add(target)
                e["mutates_pos"].update(self.shared_mutations(name))
                for callee in callees[name]:
                    e["assigns_mod"] |= eff[callee]["assigns_mod"]
                    e["writes_mod"] |= eff[callee]["writes_mod"]
                    e["touches"] |= eff[callee]["touches"]
                changed |= before != tuple(len(v) for v in e.values())
            # Потеря типа из-за вызова может открыть запись по ссылке в другом методе.
            if changed:
                continue
            for e, scope, methods, params, byref, cells in receivers:
                mid = id(scope.method)
                lost = {a.name.lower() for n in scope.nodes if self.user_method(n) for a in self.out_args(n)}
                # Новая запись через общее имя тоже может лишить получателя типа.
                inputs = lost, self.aliased_parameters(scope)
                if blocked.get(mid) == inputs:
                    continue
                blocked[mid] = inputs
                inferred = self._pending_types[mid] = self.infer_types(scope)
                types = self._effect_types[mid] = inferred[0]
                outputs = {a.name.lower() for call in methods for a in self.overwritten(call, types)}
                pos = {params[p] for p in outputs & params.keys()} & byref
                shared_writes = outputs & cells
                if pos - e["writes_pos"] or shared_writes - e["writes_mod"]:
                    e["writes_pos"] |= pos
                    e["writes_mod"] |= shared_writes
                    changed = True
        self.passes = passes
        return eff

    def aliased_parameters(self, scope: Scope) -> set[str]:
        """Параметры, которые возможная запись в другую ячейку по ссылке лишает общего типа."""
        if not scope.params:
            return set()
        effects = self.effects[scope.method.name.lower()]
        writes = effects["writes_pos"]
        return {p.name.lower() for i, p in enumerate(scope.method.params)
                if not p.by_val and (effects["writes_mod"] or writes - {i})}

    def shared_mutations(self, name):
        for callee, i, own, nested in self.shared_args[name]:
            effects = self.effects[callee]
            if i in effects["mutates_pos"] or nested and i in effects["writes_pos"]:
                yield own

    def mutated_objects(self, body: list[Node], params=frozenset(), *, reads=None) -> set[str]:
        """Переменные, чей объект метод может изменить сам: поле или элемент слева от присваивания (О.Флаг = …,
        О[0] = …), метод объекта (О.Вставить(…)), передача в вызов не встроенной функции и не своего метода
        (ЗаполнитьЗначенияСвойств(О, …)) или в метод объекта; Выполнить и Вычислить — любые. Свой метод — по его
        mutates_pos (method_effects). Аргумент Усл ? О : 0 — его ветки (byref_cells)."""
        out: set[str] = set()
        for n in self.nodes(body):
            if isinstance(n, ASSIGNMENTS) and isinstance(n.target, ACCESSES):
                out.add(root_name(n.target))
            elif isinstance(n, MethodCall):
                kind = reads.get(id(n.obj)) if reads else None
                table = platform_method_table(kind) if kind else None
                key, entry = platform_method(kind, table, n.method.lower()) if table else (None, None)
                if not (entry and entry[-3] <= len(n.args) <= entry[-2] and reads_receiver(kind, key, len(n.args))):
                    out.add(root_name(n.obj))
                out |= {root_name(c) for a in n.args for c in byref_cells(a)}
            elif isinstance(n, FuncCall):
                touched = eval_touched(n)
                if touched is None:
                    out |= {x.name.lower() for x in self.nodes(body) if isinstance(x, VarRef)} | set(params)
                elif touched:
                    out |= set(touched)
                elif not self.user_method(n):
                    effects = global_argument_effects(n.name)
                    out |= {root_name(c) for a in effects.mutated(n.args) for c in byref_cells(a)}
                    out |= {root_name(c) for a in effects.written(n.args) for c in byref_cells(a) if isinstance(c, ACCESSES)}
        out.discard(None)
        return out

    def flow_at(self, call: FuncCall, i: int, strict: bool = False) -> tuple[bool, bool | None]:
        """param_flow параметра i по всем вариантам метода: читает раньше, чем присвоит, — хоть в одном;
        присваивает на всех путях — во всех (варианта без такого параметра — осторожно: читает и не присваивает)."""
        flows = [self.param_flow(m, m.params[i].name, strict) if i < len(m.params) else (True, False)
                 for m in self.bound[id(call)]]
        # True — присвоение, None — возможный выход, False — путь без записи.
        assigned = False if any(f[1] is False for f in flows) else True if all(f[1] for f in flows) else None
        return any(f[0] for f in flows), assigned

    def working_params(self) -> dict[str, set[int]]:
        """Параметры по ссылке, которые метод держит как рабочую переменную (для W310). Переход по структуре
        (navigated_params) — в любом методе: у вызывающего останется последний узел. В функции — и параметр,
        который она сначала читает как вход, а потом переприсваивает: результат функция отдаёт значением, а
        параметр по привычке C считает своей копией (Текст = СокрЛП(Текст); env = Bind(func, args) в Лиспе
        подменяет глобальное окружение st.Global). Чистый выходной параметр (присвоен раньше чтения: Х у
        РасширенныйЕвклид) и процедура, которая пишет в параметр (Обменять, Ограничить, Увеличить), —
        выходные: элемент туда передают намеренно. Через вызовы: параметр, отданный в рабочий параметр другого
        метода, — тоже рабочий. Позиции — по всем вариантам метода из веток #Если."""
        work: dict[str, set[int]] = {}
        for name, variants in self.variants.items():
            writes = self.effects[name]["assigns_pos"]
            own: set[int] = set()
            for m in variants:
                navigated = navigated_params(m)
                own |= {i for i, p in enumerate(m.params) if p.name.lower() in navigated}
                if m.is_func:
                    own |= {i for i, p in enumerate(m.params)
                            if not p.by_val and i in writes and self.param_flow(m, p.name)[0]}
            work[name] = own & writes
        changed = True
        while changed:
            changed = False
            for name in self.variants:
                byref = self.byref_positions(name)
                for callee, i, (kind, target) in self.passes[name]:
                    if kind == "p" and i in work[callee] and target in byref - work[name]:
                        work[name].add(target)
                        changed = True
        return work

    def direct_writes(self, body: list[Node]) -> set[str]:
        """Присваивание, +=, переменная цикла, второй аргумент Свойство."""
        out: set[str] = set()
        for n in self.nodes(body):
            if isinstance(n, ASSIGNMENTS) and isinstance(n.target, VarRef):
                out.add(n.target.name.lower())
            elif isinstance(n, ForEachStmt):
                out.add(n.var.lower())
            elif is_property_out(n):
                out |= {c.name.lower() for c in property_out_cells(n)}
        return out

    def written_names(self, body: list[Node]) -> set[str]:
        """Что может получить значение в этой области: прямые записи и передача по ссылке в параметр,
        который вызываемый метод меняет, а не любой параметр без Знач: Перем Х, переданная в
        Прочитать(П) { Возврат П; }, не присвоена — W302."""
        out = self.direct_writes(body)
        for n in self.nodes(body):
            if isinstance(n, FuncCall):
                out |= {a.name.lower() for a in self.out_args(n)}
        return out

    def out_args(self, call: FuncCall) -> list[VarRef]:
        """Переменные, переданные по ссылке в параметры, которые вызываемый метод меняет."""
        m = self.user_method(call)
        if m is None:
            return []
        writes = self.effects[m.name.lower()]["writes_pos"]
        return [a for i, _, a in self.byref_args(call) if i in writes]

    def overwritten(self, call: Node, types: dict[str, str]) -> list[VarRef]:
        """Переменные, которые вызов может переписать. Свой метод — переданные в параметры, которые он меняет
        (out_args). Функция не из встроенных и не своя (ЗапуститьПриложение(…, КодВозврата), метод общего модуля без
        имени модуля) и метод объекта (Ком.EnumKey(К, В, Ключи)) — всё, что передано целиком: 1С передаёт аргументы
        по ссылке. У известного метода коллекции учитываются только известные выходные аргументы:
        М.Вставить(0, С) С сохраняет, Структура.Свойство(К, С) может изменить С."""
        if isinstance(call, FuncCall):
            if self.user_method(call) is not None:
                return self.out_args(call)
            key = call.name.lower()
            if key in EXECUTE_WORDS:
                return []
            args = global_argument_effects(key).written(call.args)
        elif isinstance(call, MethodCall):
            args = method_write_args(self.expr_type(call.obj, types), call.method, call.args)
        else:
            return []
        return [c for a in args for c in byref_cells(a) if isinstance(c, VarRef)]

    def changed_arguments(self, call: Node, types: dict[str, str]) -> set[str] | None:
        """Возможная замена переменной вызовом. None означает динамический код с неизвестным текстом."""
        touched = eval_touched(call)
        if touched is None:
            return None
        return {a.name.lower() for a in self.overwritten(call, types)} | touched

    def pure_out_args(self, call: FuncCall, strict: bool = False) -> set[int]:
        """id аргументов-переменных, которые уходят в чистый выходной параметр: метод присваивает его
        раньше, чем может прочитать. Неприсвоенная переменная там — не W302: Перем Р; Заполнить(Р)
; а Прибавить(Р) с А = А + 1 внутри — W302. Проверка параметра на
        Неопределено до присваивания — не чтение: такой метод рассчитан на Неопределено. strict — и она
        чтение: значение вызывающего метод смотрит, для W304 это использование."""
        m = self.user_method(call)
        if m is None:
            return set()
        writes = self.effects[m.name.lower()]["assigns_pos" if strict else "writes_pos"]
        return {
            id(a) for i, _, a in self.byref_args(call)
            if i in writes and not self.flow_at(call, i, strict)[0]
        }

    def assigns_in_body(self, name: str, pos: int) -> bool:
        """Присваивает ли метод (хоть один вариант из веток #Если) параметр на позиции pos оператором прямо в теле, а не
        в ветке Если или цикле: дошёл до него — записал."""
        for m in self.variants.get(name.lower(), []):
            if pos >= len(m.params) or m.params[pos].by_val:
                continue
            key = m.params[pos].name.lower()
            for s in m.body:
                if isinstance(s, ASSIGNMENTS) and isinstance(s.target, VarRef) \
                        and s.target.name.lower() == key or isinstance(s, ForEachStmt) and s.var.lower() == key:
                    return True
        return False

    def output_facts(self, call: FuncCall) -> set:
        """Условная запись не снимает W302. Возможный выход на каждом пути даёт лишь подсказку."""
        writes = self.effects[call.name.lower()]["writes_pos"]
        out = set()
        for i, _, arg in self.byref_args(call, direct=True):
            if i in writes:
                assigned = self.flow_at(call, i)[1]
                if assigned is not False:
                    name = arg.name.lower()
                    out.add(name if assigned else (OUTPUT_HINT, name))
        return out

    def reads_param_first(self, m: FuncDecl, name: str) -> bool:
        return self.param_flow(m, name)[0]

    def param_flow(self, m: FuncDecl, name: str, strict: bool = False) -> tuple[bool, bool | None]:
        """(может ли метод прочитать параметр раньше, чем присвоит — хоть на одном пути; присваивает ли
        его на всех путях выхода — конец тела и каждый Возврат) — пробный проход Flow по телу метода, где
        параметр — ещё не присвоенная локальная переменная. strict — проверка на Неопределено тоже чтение."""
        key = (id(m), name.lower(), strict)  # по объявлению: у вариантов метода из веток #Если одно имя
        if key not in self.param_flows:
            # рекурсия — осторожно: читает и присваивает не всегда (так W302 не пропадёт)
            self.param_flows[key] = (True, False)
            probe = Probe(self)
            params = [p for p in m.params if p.name.lower() != name.lower()]
            shadow = {p.name.lower() for p in m.params}
            shadow |= declared_names(m.body)
            visible, outer = self.vars_of(m), self.outer_of(m)
            nodes = self.nodes(m.body)
            scope = Scope(replace(m, params=params), m.body, shadow, visible, outer, nodes=nodes)
            written = set() if strict else self.written_names(m.body)
            typed = self._effect_types.get(id(m))
            if typed is None and any(isinstance(n, MethodCall) and n.args for n in nodes):
                # Пробный Flow исключает параметр, а вывод типов всегда видит исходное объявление.
                inferred = self.infer_types(Scope(m, m.body, shadow, visible, outer, nodes=nodes))
                self._pending_types[id(m)] = inferred
                typed = self._effect_types[id(m)] = inferred[0]
            if typed is None:
                typed = {}
            flow = Flow(probe, scope, set(), {name.lower()}, written, typed)
            end = flow.block(m.body, frozenset(p.name.lower() for p in params) | scope.visible_module
                             | scope.visible_outer)
            done = join([end, *flow.returns])
            assigned = done is not None and name.lower() in done
            if done and not assigned and (OUTPUT_HINT, name.lower()) in done:
                assigned = None
            self.param_flows[key] = (bool(probe.hits), assigned)
        return self.param_flows[key]
