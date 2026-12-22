# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Логические правила: общая ячейка (W301), использование переменных (W304, W305, W307), бесконечный цикл (W306),
элемент в параметр по ссылке (W310), переменная вложенного цикла (W317), повторы (W318, W321), условия по значениям
(W325), перезапись без чтения (W322), результат отдельным оператором (W316), async на сервере (W319),
устаревший метод (W314), регистр имени (W309), ИнформацияОбОшибке вне обработчика (W335) и переносимость в OneScript
(I403–I406) — примесь Analyzer."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from functools import partial

from .. import runtime as rt
from ..ast_utils import CALLS, LOOPS, byref_cells, directive_key, eval_touched, walk
from ..context import CONTEXT_OPTIONS, NO_CONTEXT_DIRECTIVES, VIEW_SYMBOLS
from ..lexer import EVALUATE_WORDS, EXECUTE_WORDS
from ..nodes import (
    ACCESSES,
    ASSIGNMENTS,
    AssignStmt,
    AugAssign,
    BinOp,
    BoolLit,
    CForStmt,
    ExprStmt,
    ForEachStmt,
    FuncCall,
    FuncDecl,
    IfStmt,
    IndexAccess,
    MethodCall,
    NewObj,
    Node,
    PropAccess,
    RangeForStmt,
    RegionMark,
    ReturnStmt,
    StringLit,
    SwitchStmt,
    Ternary,
    ThrowStmt,
    TryStmt,
    UnaryOp,
    UndefLit,
    VarDecl,
    VarRef,
    WhileStmt,
)
from ..paths import cfor_bounds, first_iteration
from ..platform_data import (
    BEFORE_AFTER_ANNOTATIONS,
    CALLBACK_RUNNERS,
    CALLBACK_TYPES,
    GLOBAL_CONTEXT_1C,
    UNUSED_RESULT_FUNCTIONS,
    discardable_result,
    method_argument_outputs,
    preserves_args,
    stable_global_result,
)
from ..preproc import guard_active
from ..semantic import method_callable_modes, method_modes, sees_var, site_active
from .common import (
    COLLECTIONS,
    MUTATORS,
    Scope,
    constant_key,
    diagnostic_number,
    exits,
    expr_key,
    is_property_out,
    is_true,
    literal_number,
    literal_type,
    loop_variable,
    may_raise,
    method_deprecation,
    onescript_or_trap,
    path_key,
    property_out_cells,
    statement_lists,
    sub_bodies,
    walk_until,
)

ERROR_INFO_FUNCTIONS = frozenset({"информацияобошибке", "описаниеошибки"})

# ----- W325: сравнение места с литералом как множество значений -----

FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "==": "==", "!=": "!="}
NEGATE = {"<": ">=", ">=": "<", ">": "<=", "<=": ">", "==": "!=", "!=": "=="}


def value_atom(e: Node) -> tuple[tuple, str, tuple] | None:
    negated = False
    while isinstance(e, UnaryOp) and e.op == "!":
        e, negated = e.operand, not negated
    if not isinstance(e, BinOp) or e.op not in FLIP:
        return None
    op, place, value = e.op, path_key(e.left), constant_key(e.right)
    if place is None or value is None:
        op, place, value = FLIP[e.op], path_key(e.right), constant_key(e.left)
    if place is None or value is None or (op not in ("==", "!=") and value[0] != "n"):
        return None
    return place, NEGATE[op] if negated else op, value


def atom_holds(atom: tuple, sample: tuple) -> bool:
    """Верно ли сравнение для значения sample: ("n", число) или ("o", constant_key другого литерала). Строки — как
    есть (регистр и пробелы в конце значимы), числа — по значению; <, > не числа в 1С — ошибка, истинным не бывает."""
    _, op, value = atom
    kind, v = sample
    if op in ("==", "!="):
        same = (kind == "n" and value[0] == "n" and v == value[1]) or (kind == "o" and v == value)
        return same if op == "==" else not same
    if kind != "n":
        return False
    return {"<": v < value[1], "<=": v <= value[1], ">": v > value[1], ">=": v >= value[1]}[op]


def atom_samples(a: tuple, b: tuple) -> list[tuple] | None:
    kinds = {a[2][0], b[2][0]}
    if "b" in kinds and kinds != {"b"}:
        return None
    nums = sorted({x[2][1] for x in (a, b) if x[2][0] == "n"})
    half, one = Decimal("0.5"), Decimal(1)
    points = [*nums, *(rt.EXACT.multiply(rt.EXACT.add(p, q), half) for p, q in zip(nums, nums[1:], strict=False))]
    points += [rt.EXACT.subtract(nums[0], one), rt.EXACT.add(nums[-1], one)] if nums else [Decimal(0)]
    return [("n", p) for p in points] + [("o", x[2]) for x in (a, b) if x[2][0] != "n"] + [("o", ("другое",))]


def chain(e: Node, op: str) -> list[Node]:
    if isinstance(e, BinOp) and e.op == op:
        return chain(e.left, op) + chain(e.right, op)
    return [e]


def implies(a: Node, b: Node) -> bool:
    """Если a истинно, то и b (a и b без вызовов): по частям && и || и по множествам значений сравнений одного места."""
    if expr_key(a) == expr_key(b):
        return True
    if isinstance(b, BinOp) and b.op == "&&":
        return all(implies(a, y) for y in chain(b, "&&"))
    if isinstance(a, BinOp) and a.op == "||":
        return all(implies(x, b) for x in chain(a, "||"))
    if isinstance(a, BinOp) and a.op == "&&" and any(implies(x, b) for x in chain(a, "&&")):
        return True
    if isinstance(b, BinOp) and b.op == "||" and any(implies(a, y) for y in chain(b, "||")):
        return True
    x, y = value_atom(a), value_atom(b)
    if x is None or y is None or x[0] != y[0]:
        return False
    samples = atom_samples(x, y)
    return samples is not None and all(atom_holds(y, s) for s in samples if atom_holds(x, s))


class LogicRules:
    """Логические правила (примесь Analyzer)."""

    # ----- W335: ИнформацияОбОшибке вне обработчика -----

    def error_info_rules(self, body: list[Node]) -> None:
        inside = {id(x) for t in self.nodes(body) if isinstance(t, TryStmt) for x in walk(t.handler)}
        for n in self.nodes(body):
            if isinstance(n, FuncCall) and id(n) not in inside \
                    and rt.BUILTIN_ALIASES.get(n.name.lower(), n.name.lower()) in ERROR_INFO_FUNCTIONS:
                self.add("W335", n, f"{n.name}() вне блока Исключение: в 1С здесь пустое описание — ошибка видна только "
                                    f"в обработчике Исключение того же метода (в вызванном из него методе — тоже "
                                    f"пусто); передайте ИнформацияОбОшибке() из обработчика параметром")

    # ----- W301: общая ячейка в вызове -----

    def alias_rules(self, scope: Scope) -> None:
        for call in scope.nodes:
            m = self.user_method(call)
            if m is None:
                continue
            eff = self.effects[m.name.lower()]
            paths: dict[tuple, tuple[int, object]] = {}
            byref = self.byref_positions(m.name)
            for i, (p, arg) in enumerate(zip(self.params[m.name.lower()], call.args, strict=False)):
                if i not in byref:
                    continue
                keys = {}  # ветки одного ?: с одним путём (Усл ? С.А : С.А) — одна передача, а не две
                for a in byref_cells(arg):
                    key = path_key(a) if isinstance(a, ACCESSES) else None
                    if key is not None:
                        keys.setdefault(key, a)
                for key, a in keys.items():
                    if key in paths:
                        j, q = paths[key]
                        if {i, j} & eff["assigns_pos"]:
                            self.add(
                                "W301", a,
                                f"одно и то же {'свойство' if isinstance(a, PropAccess) else 'элемент'} передано в два "
                                f"параметра {m.name} по ссылке ({q.name}, {p.name}): это одна ячейка, запись в одном "
                                f"меняет и другой",
                            )
                    else:
                        paths[key] = (i, p)
            # ветки одного ?: с одной переменной (Усл ? Х : Х) — одна передача, а не две
            refs = list({(i, a.name.lower()): (i, p, a) for i, p, a in self.byref_args(call)}.values())
            for k, (i, p, a) in enumerate(refs):
                for j, q, b in refs[k + 1 :]:
                    written = {i, j} & eff["assigns_pos"]
                    if i != j and a.name.lower() == b.name.lower() and written:
                        self.add(
                            "W301", b,
                            f"переменная {a.name} передана в два параметра {m.name} по ссылке ({p.name}, {q.name}): "
                            f"внутри это одна ячейка, запись в одном меняет и другой",
                        )
                key = a.name.lower()
                if key in scope.visible_module | scope.visible_outer and key in eff["touches"] and (
                    i in eff["assigns_pos"] or key in eff["assigns_mod"]
                ):
                    what = "Перем модуля" if key in scope.visible_module else "имя снаружи модуля (реквизит, Перем приложения)"
                    self.add(
                        "W301", a,
                        f"{what} {a.name} передана по ссылке в {m.name}, который обращается к ней и сам: "
                        f"параметр {p.name} и {a.name} — одна ячейка",
                    )

    # ----- W304, W305, W307: использование переменных -----

    def passes_value_out(self, n: Node) -> bool:
        """Вызов, в который значение уходит наружу: свой метод, метод объекта, неизвестная функция.
        Чистые функции глобального контекста (Строка, СтрШаблон из $"{Х}", Макс…) — нет."""
        if isinstance(n, MethodCall):
            return True
        if isinstance(n, FuncCall):
            key = rt.BUILTIN_ALIASES.get(n.name.lower(), n.name.lower())
            return self.user_method(n) is not None or not preserves_args(key) or key == "сообщить"
        return False

    def sends_out(self, x: Node, base: str) -> bool:
        """passes_value_out, кроме метода самой переменной base: М.Количество() в М.Добавить(М.Количество()) и
        Х.Количество() в Х = Х.Количество() — её чтение ради записи в себя же, значение никуда не ушло. Но
        М.Свойство("А", Значение) значение выводит наружу — в Значение, и внутри М.Вставить(…) тоже."""
        return self.passes_value_out(x) and not (
            isinstance(x, MethodCall) and isinstance(x.obj, VarRef) and x.obj.name.lower() == base
            and not is_property_out(x))

    def write_only_collections(self, scope: Scope) -> set[str]:
        """Локальные коллекции, в которые только пишут: М = [1, 2]; М[0] = 10; М.Добавить(3) — и больше
        М нигде нет (М внутри М[0] = 10 — не чтение). Только свежая
        коллекция — каждое присваивание литерал или Новый: в полученный извне объект запись видна
        снаружи. Запись — М[…] = …, М.Поле = … (и op=) и вызов Добавить, Вставить, Установить,
        Удалить, Очистить отдельным оператором; любое другое упоминание — использование."""
        fresh: set[str] = set()
        spoiled: set[str] = set()
        writes: set[int] = set()  # id узлов VarRef, через которые только пишут
        for n in scope.nodes:
            if isinstance(n, AssignStmt) and isinstance(n.target, VarRef):
                ok = literal_type(n.expr) in COLLECTIONS
                (fresh if ok else spoiled).add(n.target.name.lower())
            elif isinstance(n, AugAssign) and isinstance(n.target, VarRef):
                spoiled.add(n.target.name.lower())
            elif isinstance(n, ForEachStmt):
                spoiled.add(n.var.lower())
            elif isinstance(n, FuncCall):
                spoiled |= {a.name.lower() for _, _, a in self.byref_args(n)}
            elif is_property_out(n):
                spoiled |= {c.name.lower() for c in property_out_cells(n)}
            if isinstance(n, ASSIGNMENTS) and isinstance(n.target, ACCESSES):
                if isinstance(n.target.obj, VarRef):
                    writes.add(id(n.target.obj))
            elif isinstance(n, ExprStmt) and isinstance(n.expr, MethodCall) and isinstance(n.expr.obj, VarRef):
                if rt.METHOD_ALIASES.get(n.expr.method.lower(), n.expr.method.lower()) in MUTATORS:
                    writes.add(id(n.expr.obj))
        targets = {id(n.target) for n in scope.nodes if isinstance(n, ASSIGNMENTS)}
        # М[1] = М[0] + 1, М.Добавить(М.Количество()) — коллекция читается только ради записи в себя же: это не
        # использование, как Х = Х + 1 у переменной. Но М.Добавить(Лог(М)) — значение ушло в вызов (свой метод,
        # Сообщить), это использование, как Х = Обработать(Х); метод самой М (М.Количество()) — её чтение
        own: set[int] = set()
        sends_out = self.sends_out
        for n in scope.nodes:
            base = None
            if isinstance(n, ASSIGNMENTS) and isinstance(n.target, ACCESSES) \
                    and isinstance(n.target.obj, VarRef):
                base, parts = n.target.obj.name.lower(), [n.target, n.expr]
            elif isinstance(n, ExprStmt) and isinstance(n.expr, MethodCall) and isinstance(n.expr.obj, VarRef) \
                    and rt.METHOD_ALIASES.get(n.expr.method.lower(), n.expr.method.lower()) in MUTATORS:
                base, parts = n.expr.obj.name.lower(), n.expr.args
            if base is not None:
                own |= {id(r) for r in walk_until(parts, lambda x, b=base: sends_out(x, b))
                        if isinstance(r, VarRef) and r.name.lower() == base}
        used = {
            n.name.lower() for n in scope.nodes if isinstance(n, VarRef) and id(n) not in writes | targets | own
        }
        written = {n.name.lower() for n in scope.nodes if isinstance(n, VarRef) and id(n) in writes}
        return {k for k in (fresh - spoiled) & written - used if scope.is_local(k)}

    def usage_rules(self, scope: Scope) -> None:
        eval_reads: set[str] = set()
        for n in scope.nodes:
            touched = eval_touched(n)
            if touched is None:
                return  # Выполнить или Вычислить с динамическим текстом может использовать любое имя
            eval_reads |= touched
        # второй аргумент Свойство и аргумент чисто выходного параметра своего метода (на входящее значение
        # метод не смотрит вовсе) — запись, не чтение
        outs: list[Node] = [c for n in scope.nodes for c in property_out_cells(n)]
        outs += [a for n in scope.nodes if isinstance(n, FuncCall) for _, _, a in self.byref_args(n)
                 if id(a) in self.pure_out_args(n, strict=True)]
        out_ids = {id(a) for a in outs}
        targets = {
            id(n.target) for n in scope.nodes if isinstance(n, ASSIGNMENTS) and isinstance(n.target, VarRef)
        } | out_ids
        # Х = Х + 1 и Х = Х.Количество() — чтение только ради перезаписи самой себя: как и Х += 1, не использование.
        # Но Х = Обработать(Х) — значение ушло в вызов, это использование
        self_updates = {
            id(v)
            for n in scope.nodes
            if isinstance(n, ASSIGNMENTS) and isinstance(n.target, VarRef)
            for v in walk_until(n.expr, partial(self.sends_out, base=n.target.name.lower()))
            if isinstance(v, VarRef) and v.name.lower() == n.target.name.lower()
        }
        reads = {n.name.lower() for n in scope.nodes if isinstance(n, VarRef) and id(n) not in targets | self_updates}
        reads |= eval_reads
        spare = self.spare_outputs(scope, reads)
        loop_vars = {loop_variable(n).lower() for n in scope.nodes if isinstance(n, (ForEachStmt, RangeForStmt))}
        mentioned = {n.name.lower() for n in scope.nodes if isinstance(n, VarRef)} | loop_vars | eval_reads
        first: dict[str, tuple[Node, str, bool]] = {}  # имя -> (узел, имя как написано, присвоена ли)
        for n in scope.nodes:
            if isinstance(n, ASSIGNMENTS) and isinstance(n.target, VarRef):
                key = n.target.name.lower()
                node, name, _ = first.get(key, (n.target, n.target.name, True))
                first[key] = (node, name, True)
                if (isinstance(n, AssignStmt) and isinstance(n.expr, VarRef) and n.expr.name.lower() == key
                        and id(n) not in scope.range_initializers):
                    self.add("W307", n, f"присваивание переменной {n.target.name} самой себе")
            elif isinstance(n, VarRef) and id(n) in out_ids:
                node, name, _ = first.get(n.name.lower(), (n, n.name, True))
                first[n.name.lower()] = (node, name, True)
            elif isinstance(n, VarDecl) and scope.method is not None:
                for name, _ in n.names:
                    first.setdefault(name.lower(), (n, name, False))
        write_only = self.write_only_collections(scope) - eval_reads
        for key, (node, name, assigned) in first.items():
            if key in loop_vars or not scope.is_local(key):
                continue
            if key in write_only:
                self.add("W304", node, f"в коллекцию {name} только пишут — она нигде не читается и не передаётся")
            elif key in reads or key in spare:
                continue
            elif assigned:
                self.add("W304", node, f"переменная {name} присвоена, но нигде не читается")
            else:
                self.add("W304", node, f"переменная {name} объявлена, но не используется")
        if scope.method is not None and not scope.method.export and scope.method.name.lower() not in self.handlers:
            # обработчик события или оповещения (Analyzer.handlers) — сигнатуру задаёт платформа, параметр не убрать.
            # Вариант метода из ветки #Если: параметр нужен, если его использует другой вариант — вызовы те же
            others = [v for v in self.variants.get(scope.method.name.lower(), []) if v is not scope.method]
            def used_in(v: FuncDecl, i: int) -> bool:
                if i >= len(v.params):
                    return False
                name = v.params[i].name.lower()
                touched = set()
                for n in self.nodes(v.body):
                    names = eval_touched(n)
                    if names is None:
                        return True
                    touched |= names
                return name in touched or any(
                    isinstance(n, VarRef) and n.name.lower() == name or isinstance(n, ForEachStmt) and n.var.lower() == name
                    for n in self.nodes(v.body))

            for i, p in enumerate(scope.method.params):
                if p.name.lower() not in mentioned and not any(used_in(v, i) for v in others):
                    at = p if p.line else scope.method
                    self.add("W305", at, f"параметр {p.name} метода {scope.method.name} не используется")

    def spare_outputs(self, scope: Scope, reads: set[str]) -> set[str]:
        statements = {id(s.expr) for s in scope.nodes if isinstance(s, ExprStmt)}
        spare: set[str] = set()
        for n in scope.nodes:
            if not isinstance(n, FuncCall):
                continue
            pure = self.pure_out_args(n, strict=True)
            outs = self.out_args(n)
            for a in outs:
                if id(a) not in pure:
                    continue
                others = {b.name.lower() for b in outs} - {a.name.lower()}
                if id(n) not in statements or others & reads:
                    spare.add(a.name.lower())
        return spare

    # ----- W306: бесконечный цикл -----

    def loop_rules(self, body: list[Node], flow) -> None:
        for n in self.nodes(body):
            endless = (isinstance(n, WhileStmt) and is_true(n.cond)) or (
                isinstance(n, CForStmt) and (n.cond is None or is_true(n.cond))
            )
            if endless and not exits(n.body):
                self.add("W306", n, "бесконечный цикл: в теле нет Прервать, Возврат или ВызватьИсключение, выходящих из него")
            elif isinstance(n, RangeForStmt):
                start, stop = literal_number(n.init.expr), literal_number(n.stop)
                if start is not None and stop is not None and start > stop:
                    bounds = f"{diagnostic_number(start)} .. {diagnostic_number(stop)}"
                    self.add("W327", n, f"начало диапазона больше конца ({bounds}), тело не выполнится ни разу")
            elif isinstance(n, CForStmt):
                self.cfor_rules(n, flow)

    def cfor_rules(self, n: CForStmt, flow) -> None:
        """W327: Для (i = Н; i < К; шаг) с числами-литералами — условие ложно уже в начале (тело не выполнится ни разу)
        или шаг уводит от границы (i < К и i--): условие не станет ложным, а выхода в теле нет; тело i не пишет."""
        bounds = cfor_bounds(n)
        if bounds is None or bounds[1] in ("==", "!="):
            return
        start, op, bound = bounds
        init = n.init
        var = init.target.name.lower()
        head = f"{init.target.name} = {diagnostic_number(start)}; {init.target.name} {op} {diagnostic_number(bound)}"
        if not first_iteration(n):
            self.add("W327", n, f"условие ложно уже в начале ({head}): тело не выполнится ни разу")
            return
        delta = self.cfor_delta(n.step, var)
        if delta is None:
            return
        writes, everything, _, _ = flow.writes(n.body)
        if everything or var in writes:
            return
        if (delta <= 0 and op in ("<", "<=") or delta >= 0 and op in (">", ">=")) and not exits(n.body):
            self.add("W327", n, f"шаг {diagnostic_number(delta)} не ведёт к границе ({head}): условие не станет ложным — "
                                f"цикл не кончится")

    @staticmethod
    def cfor_delta(step, var: str):
        """Шаг Для (;;) числом: i++, i += 2, i = i - 1 (i-- — AugAssign «-» 1); иначе None."""
        if isinstance(step, AugAssign) and isinstance(step.target, VarRef) and step.target.name.lower() == var \
                and step.op in "+-" and (k := literal_number(step.expr)) is not None:
            return k if step.op == "+" else k.copy_negate()
        if isinstance(step, AssignStmt) and isinstance(step.target, VarRef) and step.target.name.lower() == var \
                and isinstance(step.expr, BinOp) and step.expr.op in "+-" and isinstance(step.expr.left, VarRef) \
                and step.expr.left.name.lower() == var and (k := literal_number(step.expr.right)) is not None:
            return k if step.expr.op == "+" else k.copy_negate()
        return None

    # ----- W310: элемент или свойство — в переприсваиваемый параметр по ссылке -----

    def element_byref_rules(self, body: list[Node]) -> None:
        for n in self.nodes(body):
            m = self.user_method(n)
            if m is None:
                continue
            work = self.work_params[m.name.lower()]
            byref = self.byref_positions(m.name)
            for i, (p, arg) in enumerate(zip(self.params[m.name.lower()], n.args, strict=False)):
                if i not in byref or i not in work:
                    continue
                for a in byref_cells(arg):  # и Evaluate(Усл ? x[k] : y[k], env) — элемент ветки
                    if not isinstance(a, ACCESSES):
                        continue
                    what = "передан элемент коллекции" if isinstance(a, IndexAccess) else "передано свойство"
                    self.add("W310", a, f"{m.name} держит параметр {p.name} как рабочую переменную (переприсваивает "
                                        f"его, прочитав), а {what}: в 1С изменится и у вызывающего (параметр по "
                                        f"ссылке) — объявите Знач {p.name}")

    # ----- W317: вложенный цикл с той же переменной -----

    def loop_var_rules(self, scope: Scope, body: list[Node], outer: dict[str, Node]) -> None:
        """Цикл внутри цикла с той же переменной: в 1С у метода одна область видимости. Для (i = 0; …) { Для (i = 0;
        …) } — внутренний меняет счётчик внешнего, и тот зацикливается или пропускает шаги. Внешний Для (Э : М1) берёт
        следующий элемент сам. Здесь ошибочно чтение Э после внутреннего цикла до нового присваивания."""
        for s in body:
            var = loop_variable(s)
            inner = outer
            if var is not None:
                host = outer.get(var.lower())
                if isinstance(host, (CForStmt, RangeForStmt)):
                    self.add("W317", s, f"цикл по {var} внутри цикла по счётчику {var}: внутренний меняет счётчик "
                                        f"внешнего — в 1С у метода одна область видимости, нужна другая переменная")
                elif host is not None and scope.read_index.read_after(host, s, var.lower()):
                    self.add("W317", s, f"цикл по {var} внутри обхода по {var}: после него {var} — последний элемент "
                                        f"внутреннего цикла, а не внешнего (в 1С у метода одна область видимости)")
                inner = {**outer, var.lower(): s}
            for sub in sub_bodies(s):
                self.loop_var_rules(scope, sub, inner)

    def final_write_rules(self, scope: Scope, types: dict[str, str]) -> None:
        byval = {name for name, p in scope.params.items() if p.by_val}
        loops = [n for n in scope.nodes if isinstance(n, ForEachStmt) and scope.is_local(n.var)]
        if not (byval or loops) or any(eval_touched(n) != frozenset() for n in scope.nodes):
            return
        outputs = Counter(id(c) for n in scope.nodes if isinstance(n, MethodCall)
                          and (cells := property_out_cells(n))
                          and method_argument_outputs(self.expr_type(n.obj, types), n.method) == {1} for c in cells)
        # Один узел ручного AST может встретиться и в ключе, и в выходе. Учитываем вхождения, а не только id.
        occurrences = Counter(id(n) for n in scope.nodes if id(n) in outputs) if outputs else outputs
        write_only = scope.assignment_targets | {ref for ref, count in outputs.items() if occurrences[ref] == count}
        self.loop_write_rules(scope, loops, write_only)
        self.byval_write_rules(scope, byval, write_only)

    def byval_write_rules(self, scope: Scope, byval: set[str], write_only: set[int]) -> None:
        """W326: Процедура П(Знач Р) { Р = СокрЛП(Р); } — присваивание Знач-параметру, после которого Р не читают
        (read_later): Знач — копия, вызывающий значения не увидит, а метод его не использует. Только окончательная
        запись; без Выполнить и Вычислить в методе."""
        for a in scope.nodes if byval else []:
            if isinstance(a, ASSIGNMENTS) and isinstance(a.target, VarRef) \
                    and a.target.name.lower() in byval and id(a) not in scope.range_initializers \
                    and not scope.read_index.read_later(a, a.target.name.lower(), write_only):
                self.add("W326", a, f"присваивание Знач-параметру {a.target.name} дальше не читается: Знач — копия, "
                                    f"вызывающий значения не увидит (нужно вернуть результат или убрать Знач)")

    def loop_write_rules(self, scope: Scope, loops: list[ForEachStmt], write_only: set[int]) -> None:
        """W334: Для (Э : М) { Э = СокрЛП(Э); } — присваивание переменной обхода элемент коллекции не меняет, а дальше Э
        не читают (read_later: ни в теле, ни после цикла): значение теряется на следующем шаге. Только локальная
        переменная, присваивание не во вложенном цикле, без Выполнить и Вычислить в методе."""
        def direct_statements(body):
            for stmt in body:
                yield stmt
                if isinstance(stmt, CForStmt):
                    yield stmt.init
                    yield stmt.step
                elif not isinstance(stmt, LOOPS):
                    for sub in sub_bodies(stmt):
                        yield from direct_statements(sub)

        for loop in loops:
            key = loop.var.lower()
            for a in direct_statements(loop.body):
                if isinstance(a, ASSIGNMENTS) and isinstance(a.target, VarRef) \
                        and a.target.name.lower() == key \
                        and not scope.read_index.read_later(a, key, write_only, loop):
                    self.add("W334", a, f"присваивание переменной обхода {a.target.name} элемент коллекции не меняет, "
                                        f"а дальше {a.target.name} не читается — значение теряется на следующем шаге "
                                        f"(менять нужно сам элемент: М[i] = …, Стр.Поле = …)")

    # ----- W318: повтор условия и значения Кейс, сравнение с самим собой -----

    def calls_may_change_values(self, calls: list[Node]) -> bool:
        """У чистой функции без своего метода аргументы и внешнее состояние остаются прежними."""
        return any(not isinstance(c, FuncCall) or self.user_method(c) is not None or not stable_global_result(c.name)
                   for c in calls)

    def duplicate_rules(self, body: list[Node]) -> None:
        """Если (У) {…} ИначеЕсли (У) {…} — вторая ветка не выполнится (условие без вызовов); Кейс 1: … Кейс 1: — тоже
        (Выбор — цепочка Если); Х == Х, С.А < С.А — всегда Истина или Ложь (NaN в 1С нет)."""
        chained: set[int] = set()
        for n in self.nodes(body):
            if isinstance(n, BinOp) and n.op in ("&&", "||") and id(n) not in chained:
                self.chain_rules(n, chained)
            if isinstance(n, IfStmt):
                seen: list[tuple[tuple, Node]] = []
                for cond, _ in n.branches:
                    calls = [x for x in walk(cond) if isinstance(x, CALLS)]
                    if calls:
                        if self.calls_may_change_values(calls):
                            seen.clear()
                        continue
                    key = expr_key(cond)
                    first = next((c for k, c in seen if k == key), None)
                    if first is not None:
                        self.add("W318", cond, f"условие повторяет условие ветки выше (строка {first.line}): эта "
                                               f"ветка не выполнится")
                    else:
                        # W325: ИначеЕсли (А && Б) после Если (А), ИначеЕсли (Х > 10) после Если (Х > 5)
                        wider = next((c for _, c in seen if implies(cond, c)), None)
                        if wider is not None:
                            self.add("W325", cond, f"ветка не выполнится: когда это условие истинно, истинно и "
                                                   f"условие ветки выше (строка {wider.line})")
                    seen.append((key, cond))
            elif isinstance(n, SwitchStmt):
                values: dict[tuple, Node] = {}
                for vals, _ in n.cases:
                    for v in vals:
                        key = constant_key(v)
                        if key is not None and key in values:
                            self.add("W318", v, f"Кейс с этим значением уже есть выше (строка {values[key].line}): "
                                                f"эта ветка не выполнится")
                        elif key is not None:
                            values[key] = v
            elif isinstance(n, BinOp) and n.op in ("==", "!=", "<", ">", "<=", ">="):
                left = path_key(n.left)
                if left is not None and left == path_key(n.right):
                    always = "Истина" if n.op in ("==", "<=", ">=") else "Ложь"
                    self.add("W318", n, f"сравнение с самим собой ({n.op}) — всегда {always}")
                # W320: !А == Б — (!А) == Б, а пишущий по BSL («Не А = Б» — Не (А = Б)) ждёт «не равно». С Истина или
                # Ложь справа смысл совпадает только у ==/!=; (!А) == Б в скобках — намеренно
                if isinstance(n.left, UnaryOp) and n.left.op == "!" and not n.left.parens \
                        and (n.op not in ("==", "!=") or not isinstance(n.right, BoolLit)):
                    self.add("W320", n.left, f"«!» относится только к левой части: сравнивается !(…) {n.op} …, а не "
                                             f"«не ({n.op})»; в 1С «Не» слабее сравнения. Нужно сравнение — "
                                             f"!(А {n.op} Б) или обратная операция, нужно именно так — (!А) {n.op} Б")

    def chain_rules(self, n: BinOp, done: set[int]) -> None:
        """W318 в цепочке && или ||: часть повторяется (А && А — лишняя) или противоречит другой (А && !А — всегда
        Ложь, А || !А — всегда Истина); части без вызовов, имена без учёта регистра (expr_key)."""
        parts: list[Node] = []

        def flat(e: Node) -> None:
            if isinstance(e, BinOp) and e.op == n.op:
                done.add(id(e))
                flat(e.left)
                flat(e.right)
            else:
                parts.append(e)

        flat(n)
        seen: dict[tuple, Node] = {}
        atoms: list[tuple[tuple, Node]] = []
        always = "Ложь" if n.op == "&&" else "Истина"
        for p in parts:
            calls = [x for x in walk(p) if isinstance(x, CALLS)]
            if calls:
                if self.calls_may_change_values(calls):
                    seen.clear()
                    atoms.clear()
                continue
            if literal_type(p) is not None:
                continue  # литерал — заглушка (Ложь || Ложь «по стандарту»)
            key = expr_key(p)
            neg = expr_key(p.operand) if isinstance(p, UnaryOp) and p.op == "!" else ("!", key)
            atom = value_atom(p)
            if key in seen:
                self.add("W318", p, f"часть условия повторяется (строка {seen[key].line}): «{n.op}» с ней же лишнее")
            elif neg in seen:
                self.add("W318", p, f"часть условия противоречит другой (строка {seen[neg].line}): с «{n.op}» — всегда "
                                    f"{always}")
            elif atom is not None:
                # W325: Х == 1 && Х == 2 — ни одно значение; Х != 1 || Х != 2 — любое
                for other, q in atoms:
                    samples = other[0] == atom[0] and atom_samples(other, atom)
                    if samples and (all(not (atom_holds(other, s) and atom_holds(atom, s)) for s in samples)
                                    if n.op == "&&" else all(atom_holds(other, s) or atom_holds(atom, s) for s in samples)):
                        self.add("W325", p, f"части условия по значениям {'несовместимы' if n.op == '&&' else 'покрывают все значения'} "
                                            f"(строка {q.line}): с «{n.op}» — всегда {always}")
                        break
            if self.audit and key not in seen and neg not in seen:
                for q in seen.values():
                    if (not (atom and value_atom(q)) and not any(
                            isinstance(v, BinOp) and v.op in ("&&", "||") for v in (p, q))):
                        continue
                    if implies(q, p) or implies(p, q):
                        self.add("W612", p, f"части условия поглощают друг друга (строка {q.line}). Проверьте {n.op}")
                        break
            if atom is not None:
                atoms.append((atom, p))
            seen.setdefault(key, p)
            if isinstance(p, UnaryOp) and p.op == "!":
                seen.setdefault(("!", expr_key(p.operand)), p)


    def oscript_rules(self, body: list[Node], scope: Scope) -> None:
        if scope.method is not None and scope.method.is_async:
            self.add("I405", scope.method, "async fn: OneScript 1.9 и 2.2 Асинх и Ждать не компилируют (1.9 — "
                                           "«Неизвестная операция», 2.2 — исключение .NET)")
        for n in self.nodes(body):
            if isinstance(n, FuncCall) and len(n.args) >= 2:
                key = rt.BUILTIN_ALIASES.get(n.name.lower(), n.name.lower())
                if key == "стрчисловхождений" and isinstance(n.args[1], StringLit) and n.args[1].value == "":
                    self.add("I403", n, "СтрЧислоВхождений(…, \"\"): в 1С — 0, OneScript 1.9.4 и 2.2 зацикливаются")
                elif key == "стрразделить" and len(n.args) >= 3 and isinstance(n.args[2], UndefLit):
                    self.add("I404", n.args[2], "СтрРазделить(…, Неопределено): 1С считает Неопределено как Ложь и "
                                                "выбрасывает пустые части, OneScript 1.9 и 2.2 — оставляет")
            elif isinstance(n, ThrowStmt) and n.args is not None:
                self.add("I405", n, "ВызватьИсключение(Текст, …) — форма 8.3.21+: OneScript 1.9 и 2.2 её не "
                                    "компилируют")
            elif isinstance(n, BinOp) and n.op == "||" and onescript_or_trap(n.right):
                self.add("I406", n.right, "справа от «||» — «переменная ± * число > … && …»: OneScript 1.9.4 считает "
                                          "всё условие Ложь, даже если слева Истина (1С и 2.2 — верно); скобок вокруг "
                                          "&& транслятор не ставит — в OneScript 1.9 такое условие проверять вручную")

    # ----- W321: одинаковые ветки -----

    def same_branch_rules(self, body: list[Node]) -> None:
        """У ? Е : Е и Если (У) { Б } Иначе { Б } (все ветки, и ИначеЕсли, — один код): от условия ничего не зависит —
        обычно ошибка копирования."""
        for n in self.nodes(body):
            if isinstance(n, Ternary) and expr_key(n.then) == expr_key(n.other):
                self.add("W321", n, "обе ветки ?: одинаковы — результат от условия не зависит")
            elif isinstance(n, IfStmt) and n.else_body:
                bodies = [b for _, b in n.branches] + [n.else_body]
                if all(expr_key(b) == expr_key(bodies[0]) for b in bodies):
                    self.add("W321", n, "все ветки Если одинаковы — от условия ничего не зависит")

    # ----- W322: перезапись без чтения -----

    def dead_store_rules(self, scope: Scope) -> None:
        """Х = Е1; … Х = Е2; в одном блоке, и между ними (и в Е2) Х не читается: значение Е1 пропадает. Только локальная
        переменная (Перем модуля и параметр по ссылке читает и вызванный метод), без Выполнить и Вычислить между. Е1 —
        без вызовов, кроме встроенных функций без побочного действия: Х = Блокировка.Добавить(…) нужен ради вызова,
        Х = Справочники.Х.ПустаяСсылка() и литерал (Х = Неопределено, 0, "") часто служат объявлением.
        В Попытка Е1 не лишнее, если между записями или в Е2 может
        случиться исключение, а обработчик не кончается ВызватьИсключение или Возврат: ниже Попытка Х — первое
        значение. Кончается ВызватьИсключение — исключение уходит в объемлющую Попытка, и решает её обработчик."""
        def kept_after(t: TryStmt | None) -> bool:
            # видно ли первое значение после исключения в теле t: обработчик не выходит; ВызватьИсключение — то же
            # для объемлющей Попытка (в чьём теле стоит t), Возврат — нет; #КонецОбласти в конце — не оператор
            while t is not None:
                last = next((x for x in reversed(t.handler or []) if not isinstance(x, RegionMark)), None)
                if not isinstance(last, (ThrowStmt, ReturnStmt)):
                    return True
                if isinstance(last, ReturnStmt):
                    return False
                t = tries.get(id(t))
            return False

        def pure(e: Node) -> bool:
            return not any(isinstance(x, CALLS) and not (isinstance(x, FuncCall)
                and self.user_method(x) is None and discardable_result(x.name))
                for x in walk(e))

        def reads(nodes, name: str) -> bool:
            for x in walk(nodes):
                if isinstance(x, VarRef) and x.name.lower() == name:
                    return True
                if isinstance(x, FuncCall) and x.name.lower() in EXECUTE_WORDS | EVALUATE_WORDS:
                    return True
                if isinstance(x, ForEachStmt) and x.var.lower() == name:
                    return True
            return False

        def handler_reads(stmt, name):
            owner = tries.get(id(stmt))
            while owner is not None:
                if reads(owner.handler, name):
                    return True
                owner = tries.get(id(owner))
            return False

        guarded = self.in_try(scope.body)
        # оператор -> ближайшая Попытка, в теле которой он стоит (внешняя раньше по тексту — внутренняя перекрывает)
        tries = {id(x): t for t in scope.nodes if isinstance(t, TryStmt) for x in walk(t.body)}
        for block in statement_lists(scope.body):
            for i, s in enumerate(block):
                if not (isinstance(s, AssignStmt) and isinstance(s.target, VarRef)):
                    continue
                name = s.target.name.lower()
                in_try = id(s) in guarded
                if not scope.is_local(name) or name in scope.params or literal_type(s.expr) is not None \
                        or not pure(s.expr) or handler_reads(s, name) \
                        or in_try and may_raise(s.expr):
                    continue
                # после исключения первое значение видно ниже Попытка, если обработчик не кончается выходом
                # (ВызватьИсключение, Возврат: тогда ниже — только путь без исключения) — с учётом объемлющих
                kept = kept_after(tries.get(id(s)))
                raising = False  # между записями может случиться исключение
                for later in block[i + 1:]:
                    if isinstance(later, AssignStmt) and isinstance(later.target, VarRef) \
                            and later.target.name.lower() == name and not reads(later.expr, name):
                        if not (kept and (raising or may_raise(later.expr))):
                            self.add("W322", s, f"значение {s.target.name} перезаписано на строке {later.line}, не "
                                                f"прочитанное: присваивание лишнее (или ниже не та переменная)")
                        break
                    if isinstance(later, RegionMark):
                        continue  # #Область — не оператор: путь между записями она не меняет
                    if reads(later, name) or not isinstance(later, (*ASSIGNMENTS, ExprStmt, VarDecl)):
                        break
                    raising = raising or kept and may_raise(later)
                    if isinstance(later, AugAssign) and isinstance(later.target, VarRef) \
                            and later.target.name.lower() == name:
                        break

    # ----- W316: результат отдельным оператором -----

    def unused_result_rules(self, body: list[Node]) -> None:
        guarded = self.in_try(body)
        for n in self.nodes(body):
            if id(n) in guarded:
                continue
            if isinstance(n, ExprStmt) and isinstance(n.expr, FuncCall):
                key = rt.BUILTIN_ALIASES.get(n.expr.name.lower(), n.expr.name.lower())
                if key in UNUSED_RESULT_FUNCTIONS and self.user_method(n.expr) is None and discardable_result(n.expr.name):
                    self.add("W316", n.expr, f"результат {n.expr.name}(…) не используется: функция ничего не меняет — "
                                             f"нужно присвоить (Х = {n.expr.name}(…))")

    def in_try(self, body: list[Node]) -> set[int]:
        """id узлов внутри тела Попытка (не обработчика)."""
        return {id(x) for n in self.nodes(body) if isinstance(n, TryStmt) for x in walk(n.body)}

    # ----- W337: ПродолжитьВызов в расширении -----

    def extension_rules(self, scope: Scope) -> None:
        m = scope.method
        if not m or not m.extension or m.extension[0].lower() not in BEFORE_AFTER_ANNOTATIONS:
            return
        modes = method_modes(self.module, m, self.context, self.form, for_checks=False)
        for n in scope.nodes:
            if not isinstance(n, FuncCall) or n.name.lower() not in ("продолжитьвызов", "proceedwithcall"):
                continue
            if any(site_active(self.call_guard(n), symbols) for _, symbols in modes):
                self.add("W337", n, f"{n.name} в &{m.extension[0]} вызовет ошибку метода контекста при выполнении")

    # ----- W336: ОписаниеОповещения для текущей формы -----

    def callback_rules(self, scope: Scope) -> None:
        """В тонком клиенте конструктор проверяет экспорт, ВыполнитьОбработкуОповещения — число параметров."""
        if self.context is None or not self.context.form:
            return
        m = scope.method
        if m and m.directive and directive_key(m.directive) in NO_CONTEXT_DIRECTIVES:
            return
        candidates = [n for n in scope.nodes if isinstance(n, NewObj) and len(n.args) >= 2
                      and n.type_name.lower() in CALLBACK_TYPES
                      and isinstance(n.args[0], StringLit) and isinstance(n.args[1], VarRef)]
        if not candidates:
            return
        modes = method_modes(self.module, m, self.context, True, for_checks=False)
        if not any(k == "T" for k, _ in modes):
            return
        wrong_size = {}
        for n in candidates:
            name, receiver = n.args[:2]
            key = receiver.name.lower()
            if key not in ("этаформа", "этотобъект", "thisform", "thisobject"):
                continue
            if key in scope.shadow or key in self.module_vars or scope.is_local(key):
                continue
            if not site_active(self.call_guard(n), VIEW_SYMBOLS["T"]):
                continue
            exports = [v for v in self.variants.get(name.value.lower(), ())
                       if v.export and "T" in method_callable_modes(v, self.context, True)]
            if not exports:
                self.add("W336", name, f"в тонком клиенте у формы нет доступного экспортного обработчика "
                                       f"«{name.value}» для {n.type_name}")
            elif all(len(v.params) != 2 for v in exports):
                wrong_size[id(n)] = name.value
        if not wrong_size:
            return
        # У других мест вызова оповещения другая сигнатура. После промежуточного оператора
        # переменная могла сменить значение, поэтому связываем лишь соседние операторы одного блока.
        for block in statement_lists(scope.body):
            for i, stmt in enumerate(block):
                if not isinstance(stmt, ExprStmt) or not isinstance(stmt.expr, FuncCall):
                    continue
                call = stmt.expr
                if (call.name.lower() not in CALLBACK_RUNNERS
                        or not call.args or self.user_method(call) is not None):
                    continue
                arg = call.args[0]
                if isinstance(arg, VarRef) and i:
                    prev = block[i - 1]
                    if (isinstance(prev, AssignStmt) and isinstance(prev.target, VarRef)
                            and prev.target.name.lower() == arg.name.lower()
                            and not any(isinstance(v, CALLS) for v in walk(call.args[1:]))):
                        arg = prev.expr
                if id(arg) in wrong_size:
                    self.add("W336", call, f"для {call.name} обработчик «{wrong_size[id(arg)]}» должен принимать "
                                           "ровно два параметра, включая необязательные")

    # ----- W319: асинхронные методы на сервере -----

    def async_rules(self) -> None:
        for m in self.module.methods:
            if not m.is_async:
                continue
            ctx = self.context_of(m)
            side = directive_key(m.directive) if m.directive else None
            if ctx is not None:
                kind = ctx.module_kind()
                symbols = ctx.view_symbols(m)
                mode = next((k for k in kind.modes or () if kind.forbids_async(k, side)
                             and guard_active(m.preproc, symbols[k])), None)
                if mode:
                    label = f"с &{m.directive}" if m.directive else "без директивы"
                    where = "во внешнем соединении" if mode == "X" else "на сервере"
                    self.add("W319", m, f"асинхронный метод {label} компилируется {where}, "
                                        "где 1С отклоняет такое объявление")
            elif side and CONTEXT_OPTIONS["form"].forbids_async("S", side):
                self.add("W319", m, f"async fn с &{m.directive}: в модуле формы 1С не компилирует («Недопустимое "
                                    f"объявление асинхронной процедуры или функции»), в общем модуле с &НаСервере — "
                                    f"тоже, на сервере и во внешнем соединении (с «…БезКонтекста» метода там нет ни в "
                                    f"одном виде); "
                                    f"Асинх — только &НаКлиенте или &НаКлиентеНаСервере")

    # ----- W314: вызов устаревшего метода -----

    def deprecated_rules(self, scope: Scope) -> None:
        """Предупреждает о вызовах устаревших методов из актуального кода."""
        if scope.method is not None and method_deprecation(scope.method) is not None:
            return
        for n in scope.nodes:
            variants = self.bound.get(id(n), ())
            m = next((v for v in variants if method_deprecation(v) is not None), None)
            if m is not None:
                text = method_deprecation(m)
                tip = f": {' '.join(text.split())}" if text else ""
                how = f"&{m.deprecated_word}" if m.deprecated is not None else "в описании «Устарела»"
                self.add("W314", n, f"{m.name} помечен устаревшим ({how}){tip}")

    # ----- W309: одна переменная в разном регистре -----

    def case_rules(self, scope: Scope) -> None:
        """W309 указывает на первую запись той же переменной с другим регистром букв."""
        seen: dict[str, str] = {}
        reported: set[str] = set()

        def note(name: str, node: Node) -> None:
            first = seen.setdefault(name.lower(), name)
            if first != name and name not in reported:
                reported.add(name)
                self.add("W309", node, f"{name} и {first} — одна переменная: имена в 1С без учёта регистра")

        params = scope.method.params if scope.method is not None else []
        for p in params:
            note(p.name, p if p.line else scope.method)
        module_spellings: dict[str, set[str]] = {}
        for d in self.module.variables:
            for name, _ in d.names:
                # только Перем, которую метод видит: &НаКлиенте Перем Кэш и кэш в &НаСервере fn — разные переменные
                visible = name.lower() in scope.visible_module
                if visible and (scope.method is None or sees_var(d, scope.method, self.form)):
                    module_spellings.setdefault(name.lower(), set()).add(name)
        for key, spellings in module_spellings.items():
            if len(spellings) == 1:  # в разных ветках/режимах может быть свой регистр — единого эталона тогда нет
                seen[key] = next(iter(spellings))
        def is_global(name: str) -> bool:  # свойство глобального контекста: затереть им нечего (символы.таб — можно)
            return name.lower() in GLOBAL_CONTEXT_1C and name.lower() not in scope.shadow

        for n in scope.nodes:
            if isinstance(n, VarRef) and not is_global(n.name):
                note(n.name, n)
            elif isinstance(n, ForEachStmt) and not is_global(n.var):
                note(n.var, n)
            elif isinstance(n, VarDecl):
                for name, _ in n.names:
                    note(name, n)
