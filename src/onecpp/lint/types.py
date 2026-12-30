# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""W201–W204 по выведенным типам: метод, свойство, индекс и обход, которых у значения нет, запись в свойство
глобального контекста, изменение коллекции в своём обходе — примесь Analyzer."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import replace

from .. import runtime as rt
from ..ast_utils import LOOPS, child_fields, walk
from ..context import CLIENT_VIEWS, ModuleContext, missing_exports
from ..metadata_flow import metadata_results
from ..metadata_types import (
    DERIVED_TYPES,
    EXTERNAL_NO_CONSTRUCTOR,
    METADATA_ROOTS,
    PREDEFINED_FOLDERS,
    REPORT_OBJECT,
    THIN_UNAVAILABLE_METADATA,
    invalid_derived_type_name,
)
from ..nodes import (
    ACCESSES,
    ASSIGNMENTS,
    ArrayLit,
    AssignStmt,
    AugAssign,
    BinOp,
    ExprStmt,
    ForEachStmt,
    FuncCall,
    IndexAccess,
    MethodCall,
    NewDynamic,
    NewObj,
    Node,
    PropAccess,
    ReturnStmt,
    StringLit,
    StructLit,
    TryStmt,
    UnaryOp,
    UndefLit,
    VarRef,
)
from ..platform_data import (
    FUNCTION_RESULT_TYPES,
    GLOBAL_CONTEXT_1C,
    METHOD_RESULT_TYPES,
    PROPERTY_RESULT_TYPES,
    QUERY_TYPES,
    global_write_error,
    method_result_type,
    platform_members,
    receiver_type,
)
from ..semantic import external_name_hint, method_modes, site_active
from .common import (
    BOOL_ERR,
    COLLECTIONS,
    NON_ITERABLE,
    NON_OBJECTS,
    PRIMITIVES,
    UNUSED_RESULT_METHODS,
    Scope,
    augmented_type,
    conditions,
    is_property_out,
    leaves_loop,
    literal_number,
    literal_type,
    method_deprecation,
    non_numeric_type,
    not_a_number,
    outcomes,
    path_key,
    platform_method_table,
    property_out_cells,
    sub_bodies,
)

INDEXED_BY_NUMBER = frozenset({"Массив", "ФиксированныйМассив", "СписокЗначений", "ТаблицаЗначений"})
# колонки таблицы в аргументах методов: позиция и вид — одна колонка, список «А, Б», список с направлением
TABLE_COLUMN_ARGS = {"итог": ((0, "one"),), "выгрузитьколонку": ((0, "one"),), "загрузитьколонку": ((1, "one"),),
                     "найти": ((1, "list"),), "заполнитьзначения": ((1, "list"),),
                     "свернуть": ((0, "list"), (1, "list")), "сортировать": ((0, "sort"),),
                     "скопировать": ((1, "list"),), "скопироватьколонки": ((0, "list"),)}
TABLE_FILTERS = frozenset({"найтистроки", "скопировать"})  # отбор Структура первым аргументом
TABLE_ROW_SOURCES = frozenset({"добавить", "вставить", "получить"})
LIST_ITEM_PROPS = frozenset({"значение", "value", "представление", "presentation", "пометка", "check", "картинка",
                             "picture"})
LIST_ITEM_METHODS = frozenset({"получитьидентификатор", "getid"})
ARITHMETIC = frozenset({"+", "-", "*", "/", "%"})


def _parents(nodes) -> dict[int, Node]:
    """Узел -> его родитель среди nodes (у оператора тела — сам оператор-владелец)."""
    out: dict[int, Node] = {}
    for x in nodes:
        stack = [getattr(x, f) for f in child_fields(type(x))]
        while stack:
            v = stack.pop()
            if isinstance(v, Node):
                out[id(v)] = x
            elif isinstance(v, (list, tuple)):
                stack.extend(v)
    return out


def _count_call(n: Node, base) -> bool:
    return isinstance(n, MethodCall) and not n.args and path_key(n.obj) == base \
        and rt.METHOD_ALIASES.get(n.method.lower(), n.method.lower()) == "количество"


def past_end(n: IndexAccess) -> bool:
    """М[М.Количество()] и М[М.Количество() + k], k ≥ 0 — за последним элементом."""
    base = path_key(n.obj)
    if base is None:
        return False
    i = n.index
    if _count_call(i, base):
        return True
    if isinstance(i, BinOp) and i.op == "+":
        for a, b in ((i.left, i.right), (i.right, i.left)):
            k = literal_number(b)
            if _count_call(a, base) and k is not None and k >= 0:
                return True
    return False


def _type_name_arg(n: Node) -> StringLit | None:
    type_call = isinstance(n, FuncCall) and n.name.lower() in ("тип", "type") and len(n.args) == 1
    if (type_call or isinstance(n, NewDynamic) and n.args) and isinstance(n.args[0], StringLit):
        return n.args[0]
    return None


def _new_of(e: Node | None, kind: str) -> bool:
    return isinstance(e, NewObj) and not e.args and literal_type(e) == kind


def column_items(text: str) -> list[str] | None:
    """Элементы списка колонок «А, Б» как у 1С (tables._names): пустой пропускается, из пробелов — None (ошибка)."""
    out = []
    for item in text.split(","):
        if item == "":
            continue
        if not item.strip():
            return None
        out.append(item.strip())
    return out


class TableColumns:
    """Колонки локальной таблицы значений, если их можно знать: каждое присваивание — Новый ТаблицаЗначений, колонки
    добавляются только Колонки.Добавить("Имя") или Вставить(Н, "Имя") отдельным оператором, а сама таблица и её Колонки
    никуда не уходят (не аргумент вызова, не значение другой переменной, не Возврат, не обход колонок). Иначе — None."""

    @staticmethod
    def find(scope, nodes, parent: dict[int, Node], writes: dict[str, list]) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        params = set(scope.params)
        for name, exprs in writes.items():
            if name in params or not scope.is_local(name) or not all(_new_of(e, "ТаблицаЗначений") for e in exprs):
                continue
            cols = TableColumns.columns(name, nodes, parent)
            if cols:
                out[name] = cols
        return out

    @staticmethod
    def columns(name: str, nodes, parent: dict[int, Node]) -> dict[str, str] | None:
        cols: dict[str, str] = {}
        for v in nodes:
            if not (isinstance(v, VarRef) and v.name.lower() == name):
                continue
            p = parent.get(id(v))
            if isinstance(p, AssignStmt) and p.target is v:
                continue
            if isinstance(p, ForEachStmt) and p.iterable is v or isinstance(p, IndexAccess) and p.obj is v \
                    or isinstance(p, (BinOp, ReturnStmt)):
                continue  # Возврат Т: колонки в этом методе уже не меняются
            if isinstance(p, MethodCall) and p.obj is v:
                if any(isinstance(x, VarRef) and x.name.lower() == name for a in p.args for x in walk(a)):
                    return None
                continue
            if isinstance(p, PropAccess) and p.obj is v:
                prop = p.prop.lower()
                if prop in ("индексы", "indexes"):
                    continue
                if prop not in ("колонки", "columns"):
                    return None
                call = parent.get(id(p))
                if not (isinstance(call, MethodCall) and call.obj is p):
                    return None
                method = rt.METHOD_ALIASES.get(call.method.lower(), call.method.lower())
                owner = parent.get(id(call))
                if method in ("количество", "индекс"):
                    continue
                if method == "найти" and isinstance(owner, MethodCall) and len(owner.args) == 1 \
                        and owner.args[0] is call and path_key(owner.obj) == path_key(p) \
                        and rt.METHOD_ALIASES.get(owner.method.lower(), owner.method.lower()) == "индекс":
                    continue
                if not isinstance(owner, ExprStmt):
                    return None
                pos = {"добавить": 0, "вставить": 1}.get(method)
                if pos is None:
                    if method in ("удалить", "очистить", "сдвинуть"):
                        continue  # имён не добавляют: известные колонки — с запасом, ложного не будет
                    return None
                if len(call.args) <= pos:
                    continue  # колонка без имени
                arg = call.args[pos]
                if not isinstance(arg, StringLit):
                    return None
                if arg.value:
                    cols[arg.value.lower()] = arg.value
                continue
            return None
        return cols


class Types:
    """Типы значений по очевидному — литерал, Новый, одинаковые присваивания — и правила по ним (примесь Analyzer)."""

    # ----- W201–W204 по выведенным типам -----

    def service_constructors(self):
        for scope in self.scopes():
            for n in scope.nodes:
                if isinstance(n, NewObj):
                    name, count = n.type_name, len(n.args)
                elif isinstance(n, NewDynamic):
                    arg = _type_name_arg(n.args[0]) if isinstance(n.args[0], FuncCall) else _type_name_arg(n)
                    if arg is None:
                        continue
                    name = arg.value
                    count = 0 if len(n.args) == 1 else None
                    if len(n.args) == 2 and isinstance(n.args[1], ArrayLit):
                        count = len(n.args[1].elements)
                else:
                    continue
                if service := self.services.get(name.lower()):
                    self.external_types[id(n)] = service.name
                    if message := service.constructor_error(count):
                        self.add("W202", n, message)

    def infer_external_results(self):
        """Тип результата экспортной функции из выгрузки. Связанные исходники имеют приоритет."""
        linked = {name.lower() for name in self.linked_contexts or ()}
        for scope in self.scopes():
            ctx = self.context_of(scope.method)
            if not ctx or not ctx.common_result:
                continue
            modes = method_modes(self.module, scope.method, ctx, ctx.directives_split, for_checks=False)

            def call_modes(call, modes=modes):
                site = self.call_guard(call)
                return "".join(k for k, symbols in modes if site_active(site, symbols))

            self.external_types.update(metadata_results(scope.body, scope.nodes, ctx, scope.symbols,
                                                        "".join(k for k, _ in modes), self.bindings,
                                                        linked=linked, call_modes=call_modes))

    def infer_results(self):
        """От простых возвратов к вызывающим функциям. Цикл без доказанного типа остаётся неизвестным."""
        pending = {}
        callers = {}
        for scope in self.scopes():
            m = scope.method
            if m is None or not m.is_func or m.is_async or "fall" in outcomes(m.body):
                continue
            values = [n.expr for n in self.nodes(m.body) if isinstance(n, ReturnStmt)]
            if not values:
                continue
            # Присваивание непосредственно перед возвратом, без промежуточного вызова.
            if (len(values) == 1 and isinstance(values[0], VarRef) and len(m.body) >= 2
                    and isinstance(m.body[-1], ReturnStmt) and isinstance(a := m.body[-2], AssignStmt)
                    and isinstance(a.target, VarRef) and a.target.name.lower() == values[0].name.lower()
                    and scope.is_local(values[0].name)):
                values = [a.expr]
            pending[id(m)] = values
            for value in values:
                for node in walk(value):
                    for callee in self.bound.get(id(node), ()):
                        callers.setdefault(id(callee), set()).add(id(m))
        work = set(pending)
        while work:
            key = work.pop()
            kinds = {self.expr_type(e, {}) for e in pending[key]}
            if len(kinds) == 1 and None not in kinds and "Объект" not in kinds:
                self.result_types[key] = kinds.pop()
                work.update(callers.get(key, set()) - self.result_types.keys())

    def infer_types(self, scope: Scope) -> tuple[dict[str, str], set[str], set[str]]:
        """Тип локальной ячейки, если его подтверждают все записи в области.

        Сначала выводим типы из присваиваний. По ним определяем эффекты методов объектов, затем снимаем факты,
        которые эти вызовы могли изменить. Потеря типа получателя может открыть новые записи по ссылке.
        """
        assignments: dict[str, list[Node]] = {}
        augmented: dict[str, set[str]] = {}
        subtractions = []
        blocked: set[str] = set()
        methods: list[MethodCall] = []
        for n in scope.nodes:
            if isinstance(n, AssignStmt) and isinstance(n.target, VarRef):
                name = n.target.name.lower()
                if scope.is_local(name) or name in scope.params and name not in scope.input_parameters:
                    assignments.setdefault(name, []).append(n.expr)
            elif isinstance(n, AugAssign) and isinstance(n.target, VarRef):
                augmented.setdefault(n.target.name.lower(), set()).add(n.op)
                if n.op == "-" and literal_number(n.expr) is None:
                    subtractions.append(n)
            elif isinstance(n, ForEachStmt):
                blocked.add(n.var.lower())
            elif isinstance(n, FuncCall):
                changed = self.changed_arguments(n, {})
                if changed is None:
                    return {}, set(), set()
                blocked.update(changed)
            elif isinstance(n, MethodCall) and n.args:
                methods.append(n)

        texts = {name for name, exprs in assignments.items() if "+" not in augmented.get(name, ())
                 and all(isinstance(e, StringLit) and not_a_number(e) for e in exprs)}

        # Тип появляется только после согласования всех присваиваний. Если для выражения
        # не хватает типа переменной, вернёмся к нему при появлении этого типа. Замкнутая
        # цепочка без источника типа так и останется в waiting.
        types: dict[str, str] = {}
        waiting = defaultdict(list)
        dependents = defaultdict(list)
        candidates = {}
        remaining = {name: len(exprs) for name, exprs in assignments.items()}
        queue = deque((name, e) for name, exprs in assignments.items() if name not in blocked for e in exprs)
        while queue:
            name, expr = queue.popleft()
            deps = set()
            kind = self.expr_type(expr, types, deps)
            if kind is None:
                missing = next((k for k in deps if k not in types), None)
                if missing is not None:
                    waiting[missing].append((name, expr))
                continue
            if kind == "Объект" or candidates.setdefault(name, kind) != kind:
                continue
            if methods or subtractions:
                for dep in deps:
                    dependents[dep].append(name)
            remaining[name] -= 1
            if remaining[name] == 0 and (name in texts or all(
                    augmented_type(kind, op) == kind for op in augmented.get(name, ()))):
                types[name] = kind
                queue.extend(waiting.pop(name, ()))

        if types and (methods or subtractions):
            self.revoke_types(types, methods, dependents, subtractions)
        fresh = {name for name in types if all(isinstance(e, (ArrayLit, StructLit, NewObj)) for e in assignments[name])}
        return types, texts & types.keys(), fresh

    def revoke_types(self, types, methods, dependents, subtractions):
        """После возможной записи тип теряют зависимые значения. Если это получатель
        вызова, его аргументы тоже могут оказаться выходными."""
        lost = deque(a.name.lower() for call in methods for a in self.overwritten(call, types)
                     if a.name.lower() in types)
        # Д -= Дата меняет тип на число. Общий для всей области тип Дата можно
        # сохранить, только если справа секунды, в том числе после вызовов по ссылке.
        for stmt in subtractions:
            name = stmt.target.name.lower()
            if types.get(name) == "Дата":
                deps = set()
                if self.expr_type(stmt.expr, types, deps) != "Число":
                    lost.append(name)
                else:
                    for dep in deps:
                        dependents[dep].append(name)
        if not lost:
            return
        receivers = defaultdict(list)
        for call in methods:
            for n in walk(call.obj):
                if isinstance(n, VarRef):
                    receivers[n.name.lower()].append(call)
        while lost:
            name = lost.popleft()
            if types.pop(name, None) is None:
                continue
            lost.extend(dependents.get(name, ()))
            for call in receivers.get(name, ()):
                lost.extend(a.name.lower() for a in self.overwritten(call, types))

    def expr_type(self, e: Node, known: dict | None, deps: set[str] | None = None,
                  reads: dict[int, str | None] | None = None) -> str | None:
        """Тип значения выражения, если он один: литерал и Новый (literal_type), функция платформы, метод значения
        известного типа. Без known учитываем только конкретные чтения переменных.
        В deps попадают только имена, от типов которых зависит результат."""
        if id(e) in self.external_types:
            return self.external_types[id(e)]
        t = literal_type(e)
        if t is not None:
            return t
        if isinstance(e, VarRef):
            if known is None:
                return reads.get(id(e)) if reads is not None else None
            key = e.name.lower()
            if deps is not None:
                deps.add(key)
            kind = known.get(key)
            if reads is not None:
                # Нет гарантии присваивания или потерян тип звена цепочки запроса.
                current = reads.get(id(e), kind)
                if current is None or kind in QUERY_TYPES or current in QUERY_TYPES:
                    return reads.get(id(e))
            return kind
        if isinstance(e, BinOp) and e.op in ("+", "-") and self.expr_type(e.left, known, deps, reads) == "Дата":
            right = self.expr_type(e.right, known, deps, reads)
            if right == "Число":
                return "Дата"
            if right == "Дата" and e.op == "-":
                return "Число"
        if isinstance(e, PropAccess):
            base = receiver_type(self.expr_type(e.obj, known, deps, reads))
            return PROPERTY_RESULT_TYPES.get((base, e.prop.lower()))
        if isinstance(e, FuncCall) and self.user_method(e) is not None:
            results = {self.result_types.get(id(m)) for m in self.bound[id(e)]}
            return results.pop() if len(results) == 1 else None
        if isinstance(e, FuncCall):
            key = rt.BUILTIN_ALIASES.get(e.name.lower(), e.name.lower())
            if key == "base64строка" and len(e.args) == 1:
                return "Строка" if self.expr_type(e.args[0], known, deps, reads) == "ДвоичныеДанные" else None
            return FUNCTION_RESULT_TYPES.get(key)
        if isinstance(e, MethodCall):
            base = self.expr_type(e.obj, known, deps, reads)
            key = rt.METHOD_ALIASES.get(e.method.lower(), e.method.lower())
            if base == "РезультатЗапроса" and key == "выгрузить":
                return None if e.args else "ТаблицаЗначений"  # с обходом по группировкам — дерево значений
            return method_result_type(base, key, len(e.args), results=METHOD_RESULT_TYPES)
        return None

    def global_write_rules(self, scope: Scope) -> None:
        outer = self.outer_of(scope.method)
        for n in scope.nodes:
            if isinstance(n, ASSIGNMENTS) and isinstance(n.target, VarRef):
                cells = [(n.target, n.target.name, "")]
            elif isinstance(n, ForEachStmt):
                cells = [(n, n.var, "")]
            elif is_property_out(n):
                cells = [(c, c.name, " (выходной параметр Свойство)") for c in property_out_cells(n)]
            elif isinstance(n, FuncCall) and (method := self.user_method(n)) is not None:
                cells = [(a, a.name, f" ({method.display_name(n.name)} присваивает параметр, а передан он по ссылке)")
                         for i, _, a in self.byref_args(n, direct=True) if self.assigns_in_body(n.name, i)]
            else:
                continue
            for at, name, how in cells:
                if name.lower() in GLOBAL_CONTEXT_1C and name.lower() not in scope.shadow and name.lower() not in outer:
                    self.add(
                        "W201", at,
                        f"{global_write_error(name)}{how}: запись в свойство глобального контекста 1С. "
                        f"Свою переменную объявите через Перем {name}{external_name_hint(self.context)}",
                    )

    def type_rules(self, scope: Scope, inferred: tuple[dict[str, str], set[str], set[str]], flow) -> None:
        types, texts, fresh = inferred
        read_types = flow.read_types if flow.audit else {}
        zero_reads = flow.zero_reads
        local_types = {name: kind for name, kind in types.items() if name not in scope.params}
        texts = texts - scope.params.keys()
        statements = {id(s.expr) for s in scope.nodes if isinstance(s, ExprStmt)}
        guarded = self.in_try(scope.body)  # W316 в Попытка молчит: вызов ради его ошибки

        def type_of(obj: Node) -> str | None:
            if id(obj) in flow.excluded_reads or flow.audit and id(obj) in flow.audit.empty_receivers:
                return None  # Защищённое чтение или уже выдан W604.
            return receiver_type(read_types.get(id(obj)) or self.expr_type(obj, local_types, reads=flow.read_types))

        def text(side: Node) -> bool:
            return isinstance(side, VarRef) and side.name.lower() in texts

        for n in scope.nodes:
            if isinstance(n, ForEachStmt):
                t = type_of(n.iterable)
                self.own_loop_rules(n, t)
                if t in NON_OBJECTS or t in NON_ITERABLE:
                    self.add("W201", n.iterable, f"Итератор для значения не определен: обход значения типа {t}")
            if isinstance(n, FuncCall) and self.user_method(n) is None:
                self.format_string_rules(n, type_of)
            if isinstance(n, MethodCall):
                t = type_of(n.obj)
                service = self.services.get(t.lower()) if t and self.services else None
                table = service.members.methods if service else platform_method_table(t)
                if table is not None:
                    key = n.method.lower()
                    if not service:
                        key = rt.METHOD_ALIASES.get(key, key)
                    if key not in table:
                        if service or platform_members()[t].methods_complete:
                            self.add("W201", n, f"Метод объекта не обнаружен ({n.method}): у значения типа {t} такого метода нет")
                        continue
                    low, high, is_func = table[key][-3:]
                    if t not in rt.METHOD_TABLES:
                        key = table[key][0].lower()  # русское имя по справке, в том числе для английского вызова
                    if len(n.args) > high:
                        self.add("W202", n, f"Слишком много фактических параметров ({n.method})")
                    elif len(n.args) < low:
                        self.add("W202", n, f"Недостаточно фактических параметров ({n.method})")
                    if not is_func and id(n) not in statements:
                        self.add("W203", n, f"Обращение к процедуре объекта как к функции ({n.method})")
                    if service:
                        continue
                    if id(n) in statements and id(n) not in guarded and (key in UNUSED_RESULT_METHODS.get(t, ()) or (
                            t in ("Структура", "ФиксированнаяСтруктура") and key == "свойство" and len(n.args) == 1)):
                        self.add("W316", n, f"результат {n.method}(…) не используется: метод только читает {t} — "
                                            f"нужно присвоить или проверить")
                    self.method_arg_rules(n, t, key)
                elif t in NON_OBJECTS:
                    self.add("W201", n, f"Значение не является значением объектного типа ({n.method}): здесь {t}")
            elif isinstance(n, PropAccess):
                t = type_of(n.obj)
                if t in NON_OBJECTS:
                    self.add("W201", n, f"Значение не является значением объектного типа ({n.prop}): здесь {t}")
                else:
                    service = self.services.get(t.lower()) if t and self.services else None
                    info = service.members if service else platform_members().get(t or "")
                    if info is not None and info.missing_property(n.prop):
                        self.add("W201", n, f"Поле объекта не обнаружено ({n.prop}): у значения типа {t} такого "
                                            "свойства нет")
            elif isinstance(n, IndexAccess):
                self.index_rules(n, type_of(n.obj), type_of)
            elif isinstance(n, BinOp):
                # для литералов type_of — их литеральный тип, так что одна проверка покрывает и литералы
                self.binop_rules(n, type_of, text, zero_reads, fresh)
                if n.op in ("==", "!="):
                    self.typed_compare_rules(n, type_of)
            elif isinstance(n, AugAssign):
                # Х += 1 — это Х = Х + 1 (транслятор так и пишет): те же проверки
                self.binop_rules(BinOp(n.target, n.op, n.expr, line=n.line, col=n.col), type_of, text, zero_reads)
            elif isinstance(n, UnaryOp) and literal_type(n.operand) is None:
                # -М, !М у коллекции, -С у строки не с числом — как у литералов
                t = type_of(n.operand)
                if n.op in "-+" and (non_numeric_type(t) or t == "Дата" or text(n.operand)):
                    self.add("W204", n, rt.NUMBER_ERR)
                elif n.op == "!" and (non_numeric_type(t) or t == "Дата"):
                    self.add("W204", n, BOOL_ERR)
        for c, _ in conditions(scope.nodes):
            t = type_of(c) if literal_type(c) is None else None
            if non_numeric_type(t) or t == "Дата":
                self.add("W204", c, BOOL_ERR)
        self.table_rules(scope, type_of, types)

    def typed_compare_rules(self, n: BinOp, value_type: Callable[[Node], str | None]) -> None:
        for side, other in ((n.left, n.right), (n.right, n.left)):
            lit = literal_type(other)
            if lit not in PRIMITIVES or literal_type(side) is not None:
                continue
            t = value_type(side)
            if t in PRIMITIVES and t != lit and {t, lit} != {"Число", "Булево"}:
                what = side.name if isinstance(side, VarRef) else "результат " + (
                    side.name if isinstance(side, FuncCall) else side.method if isinstance(side, MethodCall)
                    else side.prop if isinstance(side, PropAccess) else "выражения")
                self.add("W330", n, f"{what} — {t}, а сравнивается с литералом типа {lit}: значения разных типов не "
                                    f"равны — всегда {'Ложь' if n.op == '==' else 'Истина'} (1С ошибки не даёт)")
                return

    def metadata_modes(self, scope: Scope, ctx: ModuleContext | None):
        # В стандартный /CheckModules режим U не входит. Учитываем его для
        # локально проверяемых типов, не расширяя доступность экспортов.
        if ctx and "U" not in ctx.modes and "U" in (ctx.module_kind().modes or ""):
            ctx = replace(ctx, modes=ctx.modes + "U")
        return method_modes(self.module, scope.method, ctx, self.form, for_checks=False)

    def type_name_literal_error(self, n: FuncCall | NewDynamic, scope: Scope) -> bool:
        """Ошибки, доказуемые без XML. Обрабатываем один раз, в том числе при склейке модулей."""
        arg = _type_name_arg(n)
        if arg is None:
            return False
        name = arg.value
        key = name.lower()
        if invalid_derived_type_name(key):
            message = f"Тип не определен ({name}): требуется имя объекта после одной точки"
        elif key in REPORT_OBJECT and isinstance(n, NewDynamic):
            message = f"Конструктор не обнаружен ({name})"
        else:
            return False
        site = self.call_guard(n)
        modes = self.metadata_modes(scope, self.context_of(scope.method))
        if any(site_active(site, symbols) for _, symbols in modes):
            self.add("W204", arg, message)
        return True

    def metadata_rules(self, scope: Scope) -> None:
        ctx = self.context
        if ctx is None or ctx.metadata is None:
            return
        modes = self.metadata_modes(scope, ctx)
        hidden = scope.symbols.bound_names | self.written_names(scope.body)
        for n in scope.nodes:
            arg = _type_name_arg(n)
            if arg is not None and ctx.type_error is not None and not self.user_method(n):
                # Неверная форма имени уже разобрана в правилах литералов.
                name = arg.value
                if not rt.type_name_like(name) or invalid_derived_type_name(name.lower()):
                    continue
                site = self.call_guard(n)
                active = {k for k, symbols in modes if site_active(site, symbols)}
                if not active:
                    continue
                error = ctx.type_error(name)
                prefix, _, obj = name.lower().partition(".")
                if error:
                    self.add("W204", arg, f"{error}: в конфигурации такого объекта нет")
                    continue
                # В частичной выгрузке пропуск ошибки ещё не подтверждает существование объекта.
                if prefix not in THIN_UNAVAILABLE_METADATA or obj not in (ctx.metadata(DERIVED_TYPES[prefix]) or ()):
                    continue
                # Вход в общую клиент-серверную функцию может быть только с сервера.
                if active <= CLIENT_VIEWS and active & {"T", "W"}:
                    where = "тонком клиенте" if "T" in active else "веб-клиенте"
                    self.add("W204", arg, f"Тип не определен ({name}): тип недоступен в {where}")
                elif (prefix in EXTERNAL_NO_CONSTRUCTOR and isinstance(n, NewDynamic)
                      and len(n.args) == 1 and active <= set("SXKU")):
                    self.add("W204", arg, f"Конструктор не обнаружен ({name})")
                continue
            if not isinstance(n, PropAccess):
                continue
            if isinstance(n.obj, VarRef) and n.obj.name.lower() not in hidden:
                objects = ctx.metadata(n.obj.name)
                if objects is not None and n.prop.lower() not in objects:
                    self.add("W201", n, f"Поле объекта не обнаружено ({n.prop}): в конфигурации нет "
                                        f"{n.obj.name}.{n.prop}")
            elif isinstance(n.obj, PropAccess) and isinstance(n.obj.obj, VarRef) \
                    and n.obj.obj.name.lower() not in hidden:
                members = ctx.metadata(n.obj.obj.name, n.obj.prop)
                if members is not None and n.prop.lower() not in members:
                    self.add("W201", n, f"Поле объекта не обнаружено ({n.prop}): у {n.obj.obj.name}.{n.obj.prop} "
                                        f"такого {self.member_kind(n.obj.obj.name)} нет")

    @staticmethod
    def member_kind(root: str) -> str:
        folder = METADATA_ROOTS.get(root.lower(), "")
        return ("значения" if folder == "Enums" else "предопределённого элемента" if folder in PREDEFINED_FOLDERS
                else "свойства")

    def common_call_rules(self, scope: Scope, linked_modules=frozenset()) -> None:
        ctx = self.context
        if ctx is None or ctx.common_methods is None:
            return
        statements = {id(s.expr) for s in scope.nodes if isinstance(s, ExprStmt)}
        modes = method_modes(self.module, scope.method, ctx, self.form, for_checks=False)
        hidden = scope.symbols.bound_names | self.written_names(scope.body) | linked_modules
        for n in scope.nodes:
            if not (isinstance(n, MethodCall) and isinstance(n.obj, VarRef)):
                continue
            mod = n.obj.name.lower()
            if mod in hidden:
                continue
            signatures = ctx.common_methods(mod)
            if signatures is None:
                continue
            site = self.call_guard(n)
            caller = {k for k, symbols in modes if (k not in ctx.names or mod in ctx.names[k]) and site_active(site, symbols)}
            if not caller:
                continue
            variants = signatures.get(n.method.lower())
            label = f"{n.obj.name}.{n.method}"
            if variants is None:
                self.add("W201", n, f"Метод объекта не обнаружен ({n.method}): у общего модуля {n.obj.name} нет "
                                    f"экспортного метода {n.method}")
                continue
            if not variants:
                continue  # метод есть только в других видах (мобильное приложение) — его сигнатуру не проверяем
            variants = [v for v in variants if v.modes is None or caller.intersection(v.modes)]
            exported = {k for v in variants for k in (caller if v.modes is None else v.modes)}
            if missing := missing_exports(caller, exported):
                self.add("W201", n, f"Метод объекта не обнаружен ({n.method}): {label} не экспортируется ({missing})")
            if not variants:
                continue
            k = len(n.args)
            if all(k > v.high for v in variants):
                self.add("W202", n, f"Слишком много фактических параметров: у {label} параметров "
                                    f"{max(v.high for v in variants)}")
            elif all(k < v.low for v in variants):
                self.add("W202", n, f"Недостаточно фактических параметров: у {label} обязательных "
                                    f"{min(v.low for v in variants)}")
            elif not any(v.low <= k <= v.high for v in variants):
                ranges = sorted({(v.low, v.high) for v in variants})
                accepted = ", ".join(str(lo) if lo == hi else f"{lo}–{hi}" for lo, hi in ranges)
                self.add("W202", n, f"Неподходящее число фактических параметров: у {label} допустимо {accepted}, передано {k}")
            if id(n) not in statements and not any(v.func for v in variants):
                self.add("W203", n, f"Обращение к процедуре объекта как к функции ({n.method}): {label} — процедура")
            if all(v.deprecated is not None for v in variants) and (
                    scope.method is None or method_deprecation(scope.method) is None):
                text = " ".join(variants[0].deprecated.split())
                self.add("W314", n, f"{label} помечен устаревшим (в описании «Устарела»)" + (f": {text}" if text else ""))

    def own_loop_rules(self, loop: ForEachStmt, t: str | None) -> None:
        if isinstance(loop.iterable, VarRef) and loop.iterable.name.lower() == loop.var.lower():
            self.add("W339", loop.iterable, f"при первом шаге обхода {loop.var} получит элемент вместо коллекции. "
                                            "Выберите другое имя для элемента")
            return
        key = path_key(loop.iterable)
        if key is None:
            return
        name = "коллекция" if not isinstance(loop.iterable, VarRef) else loop.iterable.name

        def visit(stmts: list[Node], after: list[tuple[list[Node], bool, bool]], nested: bool, in_try: bool) -> None:
            for i, s in enumerate(stmts or []):
                rest = [(stmts[i + 1 :], nested, in_try), *after]
                if isinstance(s, (ExprStmt, AssignStmt)):
                    for call in walk(s.expr):
                        if isinstance(call, MethodCall) and path_key(call.obj) == key:
                            method = rt.METHOD_ALIASES.get(call.method.lower(), call.method.lower())
                            if method in ("удалить", "вставить", "добавить", "очистить") and not leaves_loop(rest):
                                self.own_loop_change(call, method, t, name)
                if isinstance(s, TryStmt):
                    # из тела Попытка ВызватьИсключение ведёт в обработчик, а не к оператору после Попытка
                    visit(s.body, [(s.handler, nested, in_try, "handler"), *rest], nested, True)
                    visit(s.handler, rest, nested, in_try)
                    continue
                inner = isinstance(s, LOOPS)
                for body in sub_bodies(s):
                    visit(body, rest, nested or inner, in_try)

        visit(loop.body, [], False, False)

    def own_loop_change(self, call: MethodCall, method: str, t: str | None, name: str) -> None:
        what = f"{name}.{call.method} в обходе {name}"
        if method == "удалить":
            effect = {
                "Массив": "1С обходит массив по индексу — следующий элемент будет пропущен",
                "Структура": "1С обходит снимок структуры — удалённый ключ всё равно встретится",
                "Соответствие": "1С обходит снимок соответствия — удалённый ключ всё равно встретится",
            }.get(t, "у массива следующий элемент будет пропущен (обход по индексу), у структуры и соответствия "
                     "удалённый ключ всё равно встретится (обход по снимку)")
            self.add("W312", call, f"{what}: {effect}; удаляйте после цикла или обходите индексом с конца")
        elif method == "очистить":
            effect = {
                "Массив": "1С обходит массив по индексу — обход на этом кончится",
                "Структура": "1С обходит снимок структуры — удалённые ключи всё равно встретятся",
                "Соответствие": "1С обходит снимок соответствия — удалённые ключи всё равно встретятся",
            }.get(t, "у массива обход на этом кончится, у структуры и соответствия удалённые ключи всё равно встретятся")
            self.add("W312", call, f"{what}: {effect}, а OneScript падает — «Коллекция была изменена»; очищайте после "
                                   f"цикла или выходите из него сразу (Прервать)")
        elif method == "вставить" and t == "Массив":
            self.add("W312", call, f"{what}: вставленный перед текущим элемент сдвигает его — текущий встретится снова, "
                                   f"цикл может не кончиться")
        else:
            self.add("I402", call, f"{what}: 1С это допускает, OneScript падает — «Коллекция была изменена»")

    def index_rules(self, n: IndexAccess, t: str | None, type_of=literal_type) -> None:
        index = literal_number(n.index)
        index_type = type_of(n.index)
        if t in NON_OBJECTS or t in NON_ITERABLE:
            self.add("W201", n, f"Получение элемента по индексу для значения не определено: здесь {t}")
        elif t in ("Структура", "ФиксированнаяСтруктура") and (
                index is not None or index_type not in (None, "Строка")):
            self.add("W201", n, "Получение элемента по индексу для значения не определено: у структуры индекс — имя ключа")
        elif t in ("Массив", "ФиксированныйМассив") and (isinstance(n.index, StringLit) or index_type == "Строка"):
            label = n.index.value if isinstance(n.index, StringLit) else getattr(n.index, "name", index_type)
            self.add("W201", n, f"Поле объекта не обнаружено ({label}): у массива индекс — число")
        elif t in INDEXED_BY_NUMBER and index is not None and index < 0:
            last = "М.ВГраница()" if t in ("Массив", "ФиксированныйМассив") else "М.Количество() - 1"
            self.add("W201", n, f"{rt.INDEX_ERR}: индекс {index} меньше 0 (последний элемент — М[{last}])")
        elif t in ("Массив", "ФиксированныйМассив") and (index_type in ("Булево", "Неопределено", "NULL", "Дата")
                                or index_type in COLLECTIONS or platform_method_table(index_type) is not None):
            self.add("W201", n, "Получение элемента по индексу для значения не определено: у массива индекс — число")
        elif t in INDEXED_BY_NUMBER and past_end(n):
            name = getattr(n.obj, "name", "М")
            self.add("W201", n, f"{rt.INDEX_ERR}: {name}[{name}.Количество()] — за последним элементом (последний — "
                                f"{name}[{name}.Количество() - 1])")

    def method_arg_rules(self, n: MethodCall, t: str, key: str) -> None:
        if not n.args:
            return
        a = n.args[0]
        if t in ("Массив", "ФиксированныйМассив") and key in ("получить", "установить", "удалить", "вставить"):
            v = literal_number(a)
            if isinstance(a, UndefLit):
                self.add("W204", a, f"Ошибка при вызове метода контекста ({n.method}): индекс Неопределено "
                                    "нельзя привести к числу")
            elif v is not None and rt.int32(v) < 0:
                self.add("W204", a, f"Ошибка при вызове метода контекста ({n.method}): номер элемента {v} — у массива с 0")
        elif t in ("Структура", "ФиксированнаяСтруктура") and key in ("вставить", "свойство", "удалить") \
                and isinstance(a, StringLit) \
                and not rt.valid_key(a.value):
            self.add("W204", a, f"Ошибка при вызове метода контекста ({n.method}): неправильное имя ключа «{a.value}»")

    # ----- колонки локальной таблицы значений, элемент списка и строка таблицы в обходе -----

    def table_rules(self, scope: Scope, type_of, kinds: dict[str, str]) -> None:
        nodes = scope.nodes
        writes: dict[str, list] = {}
        for n in nodes:
            if isinstance(n, AssignStmt) and isinstance(n.target, VarRef):
                writes.setdefault(n.target.name.lower(), []).append(n.expr)
            elif isinstance(n, AugAssign) and isinstance(n.target, VarRef):
                writes.setdefault(n.target.name.lower(), []).append(None)
            elif isinstance(n, ForEachStmt):
                writes.setdefault(n.var.lower(), []).append(None)
            elif isinstance(n, (FuncCall, MethodCall)):
                changed = self.changed_arguments(n, kinds)
                if changed is None:
                    return
                for name in changed:
                    writes.setdefault(name, []).append(None)
        tables = TableColumns.find(scope, nodes, _parents(nodes), writes)

        def row_of(e: Node | None) -> str | None:
            """Таблица, строку которой даёт выражение: Т.Добавить(), Т.Вставить(…), Т.Получить(…), Т[…]."""
            if isinstance(e, MethodCall) and isinstance(e.obj, VarRef) and e.obj.name.lower() in tables \
                    and rt.METHOD_ALIASES.get(e.method.lower(), e.method.lower()) in TABLE_ROW_SOURCES:
                return e.obj.name.lower()
            if isinstance(e, IndexAccess) and isinstance(e.obj, VarRef) and e.obj.name.lower() in tables:
                return e.obj.name.lower()
            return None

        rows: dict[str, str] = {}
        for name, exprs in writes.items():
            sources = {row_of(e) for e in exprs}
            if len(sources) == 1 and None not in sources and name not in scope.params and scope.is_local(name):
                rows[name] = sources.pop()
        for n in nodes:
            if isinstance(n, MethodCall) and isinstance(n.obj, VarRef) and n.obj.name.lower() in tables:
                self.table_method_rules(n, n.obj.name, tables[n.obj.name.lower()])
            elif isinstance(n, ForEachStmt):
                kind = type_of(n.iterable)
                table = n.iterable.name.lower() if isinstance(n.iterable, VarRef) else None
                if scope.is_local(n.var) and (kind in ("СписокЗначений", "ТаблицаЗначений") or table in tables):
                    self.loop_item_rules(n, kind, tables.get(table), getattr(n.iterable, "name", ""), kinds)
            elif isinstance(n, ACCESSES):
                table = row_of(n.obj) or (rows.get(n.obj.name.lower()) if isinstance(n.obj, VarRef) else None)
                if table:
                    self.row_column_rules(n, tables[table], table)

    def table_method_rules(self, n: MethodCall, table: str, cols: dict[str, str]) -> None:
        key = rt.METHOD_ALIASES.get(n.method.lower(), n.method.lower())
        known = ", ".join(cols.values())
        for pos, kind in TABLE_COLUMN_ARGS.get(key, ()):
            if len(n.args) <= pos or not isinstance(n.args[pos], StringLit):
                continue
            text = n.args[pos].value
            items = [text] if kind == "one" else column_items(text)
            if kind == "sort" and items == []:
                self.add("W204", n.args[pos], f"Ошибка при вызове метода контекста ({n.method}): пустой список колонок")
                continue
            if items is None or kind == "sort" and any(len(i.split()) > 2 for i in items):
                self.add("W204", n.args[pos], f"Ошибка при вызове метода контекста ({n.method}): список колонок «{text}» "
                                              f"1С не разбирает (элемент из пробелов или три слова)")
                continue
            names = [i.split()[0] for i in items] if kind == "sort" else items
            bad = [x for x in names if x.lower() not in cols]
            if bad:
                self.add("W204", n.args[pos], f"Ошибка при вызове метода контекста ({n.method}): у таблицы {table} "
                                              f"колонки «{bad[0]}» нет (колонки: {known})")
        if key in TABLE_FILTERS and n.args:
            f = n.args[0]
            keys = [k for k, _ in f.items] if isinstance(f, StructLit) else \
                [k.strip() for k in f.args[0].value.split(",") if k.strip()] if isinstance(f, NewObj) \
                and literal_type(f) == "Структура" and f.args and isinstance(f.args[0], StringLit) else []
            bad = [k for k in keys if k.lower() not in cols]
            if bad:
                self.add("W204", f, f"Ошибка при вызове метода контекста ({n.method}): у таблицы {table} колонки "
                                    f"«{bad[0]}» нет (колонки: {known})")

    def row_column_rules(self, n: PropAccess | IndexAccess, cols: dict[str, str], table: str) -> None:
        name = n.prop if isinstance(n, PropAccess) else n.index.value if isinstance(n.index, StringLit) else None
        if name is not None and name.lower() not in cols:
            self.add("W201", n, f"Поле объекта не обнаружено ({name}): у строк таблицы {table} колонки {name} нет "
                                f"(колонки: {', '.join(cols.values())})")

    def loop_item_rules(self, loop: ForEachStmt, kind: str | None, cols: dict[str, str] | None, owner: str,
                        kinds: dict[str, str]) -> None:
        var = loop.var.lower()
        body = list(walk(loop.body))

        def is_var(x: Node) -> bool:
            return isinstance(x, VarRef) and x.name.lower() == var

        for x in body:
            if isinstance(x, ASSIGNMENTS) and is_var(x.target) \
                    or isinstance(x, ForEachStmt) and x.var.lower() == var:
                return
            if isinstance(x, (FuncCall, MethodCall)):
                changed = self.changed_arguments(x, kinds)
                if changed is None or var in changed:
                    return
        item = kind == "СписокЗначений"
        what = "элемент списка значений" if item else "строка таблицы значений"
        for x in body:
            if isinstance(x, PropAccess) and is_var(x.obj):
                if item and x.prop.lower() not in LIST_ITEM_PROPS:
                    self.add("W201", x, f"Поле объекта не обнаружено ({x.prop}): {loop.var} — {what} (Значение, "
                                        f"Представление, Пометка, Картинка)")
                elif not item and cols is not None:
                    self.row_column_rules(x, cols, owner)
            elif isinstance(x, IndexAccess) and is_var(x.obj) and not item and cols is not None:
                self.row_column_rules(x, cols, owner)
            elif item and isinstance(x, MethodCall) and is_var(x.obj) \
                    and rt.METHOD_ALIASES.get(x.method.lower(), x.method.lower()) not in LIST_ITEM_METHODS:
                self.add("W201", x, f"Метод объекта не обнаружен ({x.method}): {loop.var} — {what}")
            elif isinstance(x, BinOp) and x.op in ARITHMETIC and (is_var(x.left) or x.op != "+" and is_var(x.right)) \
                    and kind in ("СписокЗначений", "ТаблицаЗначений"):
                self.add("W204", x, f"{rt.NUMBER_ERR}: {loop.var} — {what}"
                                    + (f", значение — {loop.var}.Значение" if item else ""))
