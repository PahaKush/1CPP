# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Пути выполнения (Flow): присваивания и достижимость (W302, W303), нулевые делители (W204).
Пробный проход без замечаний (Probe)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..ast_utils import CALLS, LOOPS, byref_cells, eval_touched, walk
from ..lexer import EVALUATE_WORDS, EXECUTE_WORDS
from ..metadata_flow import structure_guard
from ..nodes import (
    ACCESSES,
    ASSIGNMENTS,
    AssignStmt,
    AugAssign,
    AwaitExpr,
    BinOp,
    BreakStmt,
    CForStmt,
    ContinueStmt,
    ExprStmt,
    ForEachStmt,
    FuncCall,
    IfStmt,
    IndexAccess,
    MethodCall,
    NewDynamic,
    NewObj,
    Node,
    NullLit,
    PreprocIf,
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
    VarRef,
    WhileStmt,
)
from ..paths import LoopPaths, branch_states, first_iteration, literal_iterations
from ..platform_data import (
    QUERY_CHAIN_METHODS,
    QUERY_TYPES,
    global_argument_effects,
    guard_type,
    method_argument_outputs,
    method_write_args,
    platform_type_names,
)
from ..preproc import evaluate, exhaustive
from ..semantic import method_modes
from .audit import (
    CONSTANT,
    EMPTY,
    EXTERNAL,
    KIND,
    TX,
    UNDEF,
    UNREACHABLE,
    USED,
    Audit,
    depths,
    handler_node,
    known_kinds,
    merged_kinds,
    narrow,
)
from .common import (
    EMPTY_TYPES,
    FILLED,
    TYPEOF,
    UNDEF_CHECKS,
    Scope,
    children,
    expr_key,
    is_property_out,
    is_true,
    literal_number,
    literal_type,
    path_key,
    path_root,
    safe_prefix,
    under,
)

if TYPE_CHECKING:
    from .analyzer import Analyzer

# ---------- W302, W303: пути выполнения ----------


# Факт в состоянии Flow, рядом с именами: (FACT, ключ условия, исход, имя) — «если условие с этим исходом, имя
# присвоено». На слиянии путей он, как и имя, остаётся, только если верен на каждом
FACT = "?"
# (ZERO, имя) — локальная переменная равна числовому нулю на всех путях до этой точки.
ZERO = "ноль"
EXCLUDED = "исключённый тип"
# Исход условия несовместим с известным нулём. Путь исключён только для W204.
ZERO_UNREACHABLE = ("невозможный исход для W204",)
# Возможный выходной параметр снимает W302, но не гарантирует запись.
OUTPUT_HINT = "возможный выход"
COLLECTION = "ссылка на коллекцию"


def _collection_id(state, key):
    return next((x[2] for x in state if isinstance(x, tuple) and x[:2] == (COLLECTION, key)), None)


def join(states: list) -> frozenset | None:
    live = [s for s in states if s is not None]
    if not live:
        return None
    common = frozenset.intersection(*live)
    if len(live) == 1:
        return common
    # W302 и W303 по-прежнему учитывают обе ветки. Для нулей пересекаем только
    # возможные выходы. Если их нет, маркер остаётся в common до внешнего слияния.
    if ZERO_UNREACHABLE not in common and any(ZERO_UNREACHABLE in s for s in live):
        reachable = frozenset.intersection(*(s for s in live if ZERO_UNREACHABLE not in s))
        common |= {x for x in reachable if isinstance(x, tuple) and x[0] == ZERO}
    # Когда на одних путях значение присвоено, а на других действует подсказка, остаётся более слабый факт.
    hints = {x for state in live for x in state - common if isinstance(x, tuple) and x[0] == OUTPUT_HINT}
    if any(isinstance(x, tuple) and x[0] == KIND for state in live for x in state - common):
        common |= set(merged_kinds(live, common))
    possible = {x for s in live for x in s - common if isinstance(x, tuple) and x[0] in (EXTERNAL, TX)}
    return common | possible | {hint for hint in hints if all(hint[1] in state or hint in state for state in live)}


def assignments_of(state) -> set:
    return {x for x in state if isinstance(x, str) or x[0] == OUTPUT_HINT and x[1] not in state}


def atom(e: Node) -> tuple[Node, bool]:
    """Условие без отрицаний и его исход: !Ф — (Ф, Ложь), !!Ф — (Ф, Истина)."""
    pol = True
    while isinstance(e, UnaryOp) and e.op == "!":
        e, pol = e.operand, not pol
    return e, pol


def one_var_call(e: Node, names: set[str]) -> VarRef | None:
    if isinstance(e, FuncCall) and e.name.lower() in names and len(e.args) == 1 and isinstance(e.args[0], VarRef):
        return e.args[0]
    return None


def undef_check_var(e: Node) -> VarRef | None:
    """Переменная, которую читают ради проверки на Неопределено: Х == Неопределено, Х != Неопределено,
    ЗначениеЗаполнено(Х), ТипЗнч(Х). Такое чтение намеренное — W302 о нём молчит."""
    if isinstance(e, BinOp) and e.op in ("==", "!="):
        for a, b in ((e.left, e.right), (e.right, e.left)):
            if isinstance(a, VarRef) and isinstance(b, UndefLit):
                return a
    return one_var_call(e, UNDEF_CHECKS)


def comparison_guard(analyzer, e: BinOp) -> tuple[VarRef, str | None, bool] | None:
    """Переменная, проверяемый тип и признак прямого сравнения с пустым значением."""
    for left, right in ((e.left, e.right), (e.right, e.left)):
        if isinstance(left, VarRef) and isinstance(right, (UndefLit, NullLit)):
            return left, UNDEF if isinstance(right, UndefLit) else "NULL", True
        var = one_var_call(left, TYPEOF)
        if (var is not None and isinstance(right, FuncCall) and right.name.lower() in ("тип", "type")
                and len(right.args) == 1 and isinstance(right.args[0], StringLit)
                and not analyzer.user_method(left) and not analyzer.user_method(right)):
            return var, guard_type(right.args[0].value), False
    return None


class Probe:
    """Анализатор для пробного прохода Flow (Analyzer.reads_param_first): замечаний не выдаёт, считает W302."""

    def __init__(self, analyzer: Analyzer):
        self.analyzer = analyzer
        self.hits = 0

    def add(self, code: str, node: Node, message: str) -> None:
        self.hits += code == "W302"

    def __getattr__(self, name: str):
        return getattr(self.analyzer, name)


class Flow:
    """Какие переменные присвоены на всех путях до каждой точки (None — сюда не доходит).

    Язык структурный, без перехода на метку, поэтому пути считаются по дереву: после Если —
    пересечение веток, после цикла — возможные выходы без итераций, после тела и через Прервать.
    Шаг Для (;;) — после тела и в точках Продолжить, после Попытка — пересечение тела
    и обработчика (ошибка — в любом месте тела). Локальный Перем значения не задаёт (Неопределено).
    Условие делит путь на «истинно» и «ложно»: проверка на Неопределено задаёт переменную в своей
    ветке (Flow.cond), так что Х != Неопределено && Х.Поле, тело Если (ЗначениеЗаполнено(Х)) и код
    после Если (Х == Неопределено) { Возврат; } — без W302.

    Связанные условия: после Если (Флаг) { Х = 1; } состояние помнит факт «Флаг истинно → Х присвоена», и в
    следующем Если (Флаг) Х задана. Условие — без вызовов; факт пропадает,
    когда переменную условия могут переписать (присваивание, передача по ссылке, метод, который меняет Перем модуля,
    Выполнить), у условия С.Поле — и когда объект С могут изменить (свой метод, метод объекта С или с С в
    аргументах); на входе в цикл — всё, что цикл переписывает, в обработчике Попытка — что переписывает её тело."""

    def __init__(self, analyzer: Analyzer, scope: Scope, skip: set[str], candidates: set[str], written: set[str],
                 types: dict[str, str] | None = None):
        self.a = analyzer
        self.scope = scope
        self.skip = skip  # о них уже W100
        self.candidates = candidates  # присваиваются или объявлены в этой области
        self.written = written  # где-то в области получают значение
        self.types = types if types is not None else {}
        self.track_types = not isinstance(analyzer, Probe) and (
            analyzer.audit or analyzer.performance or not QUERY_TYPES.isdisjoint(self.types.values())
            or any(isinstance(n, FuncCall) and n.name.lower() in FILLED
                   or isinstance(n, NewObj) and platform_type_names().get(n.type_name.lower()) in QUERY_TYPES
                   or isinstance(n, MethodCall) and n.method.lower() in QUERY_CHAIN_METHODS
                   for n in scope.nodes))
        # Тип получателя до записи выходного параметра нужен и пробному проходу W302.
        if not self.track_types and scope.params:
            self.track_types = any(is_property_out(n) for n in scope.nodes)
        self.read_types: dict[int, str | None] = {}
        self.excluded_reads: set[int] = set()
        self.audit = Audit(analyzer, self.types) if not isinstance(analyzer, Probe) and analyzer.audit else None
        self.track_zeros = not isinstance(analyzer, Probe) and any(
            isinstance(n, (BinOp, AugAssign)) and n.op in ("/", "%") for n in scope.nodes)
        self.zero_reads: set[int] = set()  # id чтения, а не имя: вызов слева может изменить делитель
        self.reported: set[str] = set()
        self.loops: list[LoopPaths] = []
        self.track_collections = not isinstance(analyzer, Probe) and any(isinstance(n, ForEachStmt) for n in scope.nodes)
        self.collections: dict[int, int] = {}  # обход и вызов метода → одна и та же коллекция
        self.returns: list = []  # состояния в точках Возврат
        # ключ условия -> (его переменные, есть ли С.Поле, пути полей и элементов, есть ли путь сложнее)
        self.fact_info: dict[tuple, tuple[frozenset, bool, frozenset, bool]] = {}
        self.views = None  # виды компиляции, оставшиеся внутри внешних #Если
        self._writes: dict[int, tuple] = {}

    # ----- факты связанных условий -----

    def fact_key(self, e: Node | None) -> tuple[tuple, bool] | None:
        """(ключ, исход) условия для фактов — у условия без вызовов и Ждать, с переменными; иначе None. Ключ — без учёта
        регистра имён и записи чисел (expr_key): С.Флаг и С.флаг — одно поле."""
        if e is None:
            return None
        e, pol = atom(e)
        nodes = list(walk(e))
        if any(isinstance(x, CALLS) for x in nodes):
            return None
        variables = frozenset(x.name.lower() for x in nodes if isinstance(x, VarRef))
        if not variables:
            return None
        key = expr_key(e)
        cells = [path_key(x) for x in nodes if isinstance(x, ACCESSES)]
        # пути полей и элементов условия — для поля, переданного по ссылке; путь сложнее (М[i + 1]) — грубо, по
        # переменным
        self.fact_info[key] = (variables, bool(cells), frozenset(c for c in cells if c is not None), None in cells)
        return key, pol

    def finish_receiver(self, call: MethodCall | IndexAccess, state) -> None:
        # Ячейка получателя разыменовывается после вычисления аргументов или индекса.
        obj = call.obj
        if self.track_collections and self.loops and isinstance(call, MethodCall):
            if token := _collection_id(state, path_key(obj)):
                self.collections[id(call)] = token
        if isinstance(obj, VarRef) and id(obj) in self.read_types and not known_kinds(state, obj.name.lower()):
            self.read_types[id(obj)] = None

    def receiver_kind(self, call: MethodCall) -> str | None:
        # До обхода тела цикла доступен только общий тип.
        if id(call.obj) in self.read_types:
            return self.read_types[id(call.obj)]
        return self.a.expr_type(call.obj, self.types)

    def writes(self, s) -> tuple[frozenset, bool, frozenset, frozenset]:
        """(имена, которые оператор может переписать; Выполнить — всё; переменные, чьи объекты он может изменить:
        объект метода, переданные целиком, Перем модуля, к которым обращается свой метод, «*» — любые (Ждать: пока метод
        ждёт, выполняется другой код); поля и элементы, переданные по ссылке, — их пути)."""
        hit = self._writes.get(id(s))
        if hit is not None and hit[0] is s:
            return hit[1]
        names: set[str] = set()
        bases: set[str] = set()
        cells: set[tuple] = set()
        everything = False

        def passed(args) -> set[str]:
            # объект, переданный целиком (Ф(С), Ф(Усл ? С : Д)), метод может изменить
            return {c.name.lower() for a in args for c in byref_cells(a) if isinstance(c, VarRef)}

        def fields(args, nested: bool = False) -> set[str]:
            out: set[str] = set()
            for c in (c for a in args for c in byref_cells(a) if isinstance(c, ACCESSES)):
                key = path_key(c)
                if key is None:
                    out |= {x.name.lower() for x in walk(c.obj) if isinstance(x, VarRef)}
                else:
                    cells.add(("вложенное", key) if nested else key)
            return out
        for n in walk(s):
            if isinstance(n, ASSIGNMENTS):
                if isinstance(n.target, VarRef):
                    names.add(n.target.name.lower())
                else:
                    bases |= {x.name.lower() for x in walk(n.target) if isinstance(x, VarRef)}
            elif isinstance(n, ForEachStmt):
                names.add(n.var.lower())
            elif isinstance(n, FuncCall):
                key = n.name.lower()
                if key in EXECUTE_WORDS or key in EVALUATE_WORDS:
                    # Вычислить("Изм(Х)") меняет Х и объект в нём; Выполнить и текст не литерал — что угодно
                    touched = eval_touched(n)
                    if touched is None:
                        everything = True
                    else:
                        names |= touched
                        bases |= touched
                elif self.a.user_method(n):
                    # переписать свой метод может только параметр, который он меняет (сам или через вызовы), и Перем
                    # модуля; изменить — переданный объект и объект в Перем модуля, к которой он обращается
                    # поле — только в параметр, который метод меняет и получает по ссылке, как переменная (out_args)
                    pos = self.a.effects[key]["writes_pos"]
                    byref = self.a.call_byref(n)
                    names |= {a.name.lower() for a in self.a.out_args(n)}
                    names |= self.a.effects[key]["writes_mod"]
                    # поле и элемент: присвоенный параметр по ссылке меняет само поле, а параметр, чей объект метод
                    # меняет (mutates_pos: Изменить(Знач О) с О.Флаг = …), — вложенное: Изменить(С.Под) — С.Под.Флаг
                    assigned = pos & byref
                    mutated = self.a.effects[key]["mutates_pos"] - assigned
                    bases |= passed(n.args) | fields([a for i, a in enumerate(n.args) if i in assigned])
                    bases |= fields([a for i, a in enumerate(n.args) if i in mutated], nested=True)
                    bases |= self.a.effects[key]["touches"]
                else:
                    effects = global_argument_effects(key)
                    written, changed = effects.written(n.args), effects.mutated(n.args)
                    names |= passed(written)
                    bases |= fields(written) | passed(changed) | fields(changed, nested=True)
            elif isinstance(n, MethodCall):
                # Сама ячейка меняется только по ссылке. Изменение переданного объекта учитывается отдельно.
                assigned = method_write_args(self.receiver_kind(n), n.method, n.args)
                names |= passed(assigned)
                bases |= {x.name.lower() for x in walk(n.obj) if isinstance(x, VarRef)} | passed(n.args)
                bases |= fields(n.args, nested=True) | fields(assigned)
            elif isinstance(n, (NewObj, NewDynamic)):
                # Новый(Тип, Параметры) получает массив значений. У конструкторов
                # коллекций нет выходных аргументов. Вложенные вызовы учитывает walk.
                if isinstance(n, NewObj) and literal_type(n) not in {
                    "Структура", "ФиксированнаяСтруктура", "Массив", "ФиксированныйМассив",
                }:
                    names |= passed(n.args)
                bases |= passed(n.args) | fields(n.args)
            elif isinstance(n, AwaitExpr):
                # пока метод ждёт, выполняется другой код: Перем модуля, имена снаружи (реквизиты, Перем приложения) и
                # любые объекты могли измениться, локальные — нет
                names |= self.a.module_vars | self.scope.visible_outer
                bases.add("*")
        out = (frozenset(names), everything, frozenset(bases), frozenset(cells))
        self._writes[id(s)] = (s, out)
        return out

    def spoils(self, key: str, s) -> bool:
        variables, path, paths, coarse = self.fact_info[key]
        names, everything, bases, cells = self.writes(s)
        return everything or bool(variables & names) or path and (
            bool(variables & bases) or "*" in bases
            or any(under(p, q[1]) and p != q[1] if q[0] == "вложенное" else under(p, q) for p in paths for q in cells)
            or coarse and any(path_root(q[1] if q[0] == "вложенное" else q) in variables for q in cells))

    def invalidate(self, state, s):
        """Убрать факты, которые оператор (или тело) s может сделать неверными."""
        if state is None or all(isinstance(x, str) for x in state):
            return state

        def valid(x):
            if isinstance(x, str):
                return True
            if x[0] == COLLECTION:
                names, everything, bases, _ = self.writes(s)
                key = x[1]
                if everything or path_root(key) in names:
                    return False
                if key[0] == "v":
                    return True
                if isinstance(s, ASSIGNMENTS) and (target := path_key(s.target)):
                    return not under(key, target)
                if isinstance(s, MethodCall) and path_key(s.obj) == key and not s.args:
                    return True
                return path_root(key) not in bases and "*" not in bases
            if x[0] in (ZERO, USED, EMPTY, KIND, EXTERNAL, CONSTANT, EXCLUDED):
                names, everything, _, _ = self.writes(s)
                if everything or x[1] in names:
                    return False
                if x[0] in (KIND, EXCLUDED) and self.scope.params:
                    return not any(self.scope.symbols.possible_alias(x[1], key) for key in names)
                return True
            return x[0] != FACT or not self.spoils(x[1], s)

        def kept(x):
            # Запись в условие снимает только связь с ним. Сама транзакция остаётся.
            if isinstance(x, tuple) and x[0] == TX and x[2] and self.spoils(x[2][0], s):
                return TX, x[1], None
            return x

        return frozenset(kept(x) for x in state if valid(x))

    def implied(self, state, fact: tuple[str, bool] | None):
        """Имена, присвоенные по фактам этого условия с этим исходом."""
        if state is None or fact is None:
            return state
        key, pol = fact
        if self.audit:
            state -= {x for x in depths(state) if x[2] == (key, not pol)}
        add = {x[3] for x in state if isinstance(x, tuple) and x[0] == FACT and x[1] == key and x[2] == pol}
        return state | add if add else state

    def record(self, s: IfStmt, before, outs: list):
        """Связанные условия: на ветке сохраняются присваивания и локальные подсказки о выходных параметрах.
        На остальных путях условие должно иметь другой исход и сохранять своё значение."""
        fact = self.fact_key(s.branches[0][0])
        if fact is None or before is None:
            return outs
        key, pol = fact
        # Достаточно одной связи с простым флагом. Не строим формулы для
        # вложенных условий и не считаем заново выражения с вызовами.
        if self.audit and len(s.branches) == 1 and isinstance(atom(s.branches[0][0])[0], VarRef):
            sides = [depths(o) for o in outs]
            for i, body in enumerate((s.branches[0][1], s.else_body or [])):
                only = {x for x in sides[i] - sides[1 - i] if x[2] is None}
                if only and not self.spoils(key, body):
                    guard = (key, pol if i == 0 else not pol)
                    outs[i] = (outs[i] - only) | {(TX, d, guard) for _, d, _ in only}
        base = assignments_of(before)
        rest = [b for _, b in s.branches[1:]] + [c for c, _ in s.branches[1:]] + [s.else_body or []]
        facts = set()
        if outs[0] is not None and not any(self.spoils(key, b) for b in rest):
            facts |= {(FACT, key, pol, n) for n in assignments_of(outs[0]) - base}
        if len(s.branches) == 1 and s.else_body is not None and outs[1] is not None \
                and not self.spoils(key, s.branches[0][1]):
            facts |= {(FACT, key, not pol, n) for n in assignments_of(outs[1]) - base}
        return [o | facts if o is not None and facts else o for o in outs]

    def never_written(self, name: str) -> bool:
        """Перем Х, которой нигде ничего не присваивают, — всегда Неопределено: проверка на
        Неопределено у неё не намеренная, а ошибка."""
        key = name.lower()
        return self.scope.is_local(key) and key not in self.written

    def check(self, n: VarRef, state) -> None:
        key = n.name.lower()
        if self.track_zeros and (ZERO, key) in state and ZERO_UNREACHABLE not in state:
            self.zero_reads.add(id(n))
        if (
            key in self.candidates and key not in state and (OUTPUT_HINT, key) not in state and key not in self.skip
            and self.scope.is_local(key)
        ):
            # Даже после первого W302 последующие чтения могут предшествовать присваиванию.
            self.read_types[id(n)] = None
            if key in self.reported:
                return
            self.reported.add(key)
            self.a.add(
                "W302", n,
                f"переменная {n.name} нигде не получает значения — здесь всегда Неопределено" if self.never_written(key)
                else f"переменная {n.name} присвоена не на всех путях до этого места — здесь может быть Неопределено",
            )

    def value_kind(self, e: Node) -> str | None:
        if (isinstance(e, UnaryOp) and e.op == "!" or
                isinstance(e, BinOp) and e.op in ("==", "!=", "<", ">", "<=", ">=", "&&", "||")):
            return "Булево"
        return self.a.expr_type(e, None, reads=self.read_types)

    def read(self, e: Node | None, state):
        """Вычислить выражение слева направо: проверить чтения, вернуть состояние после (переданные
        по ссылке в свой метод и второй аргумент Свойство — присвоены)."""
        if e is None or state is None:
            return state
        if self.audit:
            state = self.audit.expression(e, state)
        if isinstance(e, BinOp) and e.op in ("&&", "||"):
            return join(list(self.cond(e, state)))
        if isinstance(e, Ternary):
            yes, no = self.cond(e.cond, state)
            return join([self.read(e.then, yes), self.read(e.other, no)])
        if isinstance(e, VarRef):
            self.check(e, state)
            if self.track_types and len(kinds := known_kinds(state, e.name.lower())) == 1:
                self.read_types[id(e)] = next(iter(kinds))
            key = e.name.lower()
            kind = self.types.get(key)
            if self.audit and kind not in EMPTY_TYPES:
                kind = self.read_types.get(id(e))
            if kind in EMPTY_TYPES and (EXCLUDED, key, kind) in state:
                self.excluded_reads.add(id(e))
            return state
        if isinstance(e, FuncCall) and e.name.lower() in FILLED and len(e.args) == 1 and not self.a.user_method(e):
            arg = e.args[0]
            if isinstance(arg, VarRef) and not self.never_written(arg.name):
                boolean = known_kinds(state, arg.name.lower()) == {"Булево"}
            else:
                # Для цепочки вызовов нужны типы получателей в момент чтения.
                state = self.read(arg, state)
                boolean = self.value_kind(arg) == "Булево"
            if boolean:
                self.a.add("W340", e, f"{e.name} для Булево всегда возвращает Истина, даже для Ложь. "
                                      "Проверьте само значение")
            return state
        checked = undef_check_var(e)
        if checked is not None and not self.never_written(checked.name):
            return state  # Х == Неопределено, ЗначениеЗаполнено(Х), ТипЗнч(Х) — чтение ради проверки
        # факты, которые вызов может сделать неверными, снимаются сразу после него: в Если (Изм(Флаг) && Флаг) правая
        # часть и тело видят Флаг уже после Изм
        if is_property_out(e):
            state = self.read(e.args[0], self.read(e.obj, state))
            cells = byref_cells(e.args[1])
            names = {c.name.lower() for c in cells if isinstance(c, VarRef)}

            def read_out(c: Node, current):
                if isinstance(c, Ternary):
                    yes, no = self.cond(c.cond, current)
                    return join([read_out(c.then, yes), read_out(c.other, no)])
                if isinstance(c, VarRef) and c.name.lower() in names:
                    return current  # чистый выходной параметр: старое значение не читается
                return self.read(c, current)

            state = read_out(e.args[1], state)
            # присвоена точно — только одна переменная-ячейка; Усл ? Х : С2.Поле Х не гарантирует
            self.finish_receiver(e, state)
            kind = self.receiver_kind(e)
            if len(names) == 1 and all(isinstance(c, VarRef) for c in cells):
                if method_argument_outputs(kind, e.method) == {1}:
                    state |= names
                elif kind is None and not isinstance(self.a, Probe):
                    state |= {(OUTPUT_HINT, name) for name in names}
            return self.invalidate(state, e)
        if isinstance(e, (FuncCall, MethodCall)):
            pure = set()
            outputs = set()
            if self.a.user_method(e):
                pure = self.a.pure_out_args(e)
                outputs = self.a.output_facts(e)
            elif isinstance(self.a, Probe):
                # Сторонний вызов может заполнять параметр. Пробный проход передаёт подсказку
                # вызывающему только при таком выходе на всех путях. Прямое чтение остаётся чтением.
                external = {id(a) for a in self.a.overwritten(e, self.types)}
                for arg in e.args:
                    if id(arg) in external:
                        pure.add(id(arg))
                        outputs.add((OUTPUT_HINT, arg.name.lower()))
                touched = eval_touched(e)
                for key in self.candidates if touched is None else self.candidates & touched:
                    outputs.add((OUTPUT_HINT, key))
            for c in children(e):
                state = self.read_arg(c, state, pure)
            if isinstance(e, MethodCall):
                self.finish_receiver(e, state)
            return self.invalidate(state | outputs if outputs else state, e)
        for c in children(e):
            state = self.read(c, state)
        if isinstance(e, IndexAccess):
            self.finish_receiver(e, state)
        return self.invalidate(state, e) if isinstance(e, CALLS) else state

    def read_arg(self, c: Node, state, pure: set[int]):
        """Аргумент своего метода: в чистый выходной параметр значение не уходит — и из ветки ?: тоже
        (Заполнить(Усл ? А : Б) с пустыми А и Б — не W302)."""
        if id(c) in pure:
            return state
        if isinstance(c, Ternary) and any(id(x) in pure for x in byref_cells(c)):
            yes, no = self.cond(c.cond, state)
            return join([self.read_arg(c.then, yes, pure), self.read_arg(c.other, no, pure)])
        return self.read(c, state)

    def cond(self, e: Node | None, state):
        """cond_core и факты связанных условий: Если (Флаг) после Если (Флаг) { Х = 1; } — Х присвоена."""
        yes, no = self.cond_core(e, state)
        fact = self.fact_key(e)
        if fact is None:
            return yes, no
        return self.implied(yes, fact), self.implied(no, (fact[0], not fact[1]))

    def cond_core(self, e: Node | None, state):
        """(состояние, если условие истинно; если ложно). Проверка на Неопределено сужает: после
        Х != Неопределено, ЗначениеЗаполнено(Х), ТипЗнч(Х) == Тип("Строка") в ветке «истинно» Х
        задана, после Х == Неопределено — в ветке «ложно». && и || — с коротким замыканием, как И и
        ИЛИ в 1С: правая часть вычисляется уже в суженном состоянии."""
        if e is None or state is None:
            return state, state
        if isinstance(e, UnaryOp) and e.op == "!":
            yes, no = self.cond(e.operand, state)
            return no, yes
        if isinstance(e, BinOp) and e.op == "&&":
            lyes, lno = self.cond(e.left, state)
            ryes, rno = self.cond(e.right, lyes)
            return ryes, join([lno, rno])
        if isinstance(e, BinOp) and e.op == "||":
            lyes, lno = self.cond(e.left, state)
            ryes, rno = self.cond(e.right, lno)
            return join([lyes, ryes]), rno
        state = self.read(e, state)
        if self.audit:
            self.audit.conversion(e, state)
        yes, no = state, self.transaction_false(e, state)
        if self.audit and id(e) in self.audit.property_results:
            key, kind = self.audit.property_results[id(e)]
            yes = (yes - {(KIND, key, known_kinds(yes, key))}) | {(KIND, key, frozenset({kind}))}
        filled = one_var_call(e, FILLED)
        if filled is not None and not self.a.user_method(e):
            name = filled.name.lower()
            if not self.never_written(name):
                yes |= {name}
            if self.types.get(name) in EMPTY_TYPES or self.audit:
                yes |= {(EXCLUDED, name, t) for t in EMPTY_TYPES}
        elif isinstance(e, BinOp) and e.op in ("==", "!=") and (guard := comparison_guard(self.a, e)):
            var, kind, direct = guard
            eq, ne = self.comparison_states(var, kind, direct, state)
            yes, no = (eq, ne) if e.op == "==" else (ne, eq)
        if self.track_zeros:
            return self.zero_guard(e, yes, no)
        return yes, no

    def transaction_false(self, cond, state):
        """Ложный исход проверки транзакции без повторного чтения условия."""
        if self.audit and cond is not None and state is not None:
            call, positive = atom(cond)
            if (positive and isinstance(call, FuncCall) and not call.args
                    and self.a.platform_calls.get(id(call)) in ("транзакцияактивна", "transactionactive")):
                return state - depths(state)
        return state

    def comparison_states(self, var, kind, direct, state):
        name = var.name.lower()
        eq = ne = state
        if not self.never_written(name):
            if kind == UNDEF:
                ne |= {name}
            elif not direct:
                eq |= {name}
        if kind and (self.types.get(name) in EMPTY_TYPES or self.audit):
            eq |= {(EXCLUDED, name, t) for t in EMPTY_TYPES if t != kind}
            if kind in EMPTY_TYPES:
                ne |= {(EXCLUDED, name, kind)}
        if kind and (self.audit or self.track_types and self.a.performance and name in self.scope.params):
            if self.audit and direct and kind == UNDEF:
                if (USED, name) in state:
                    self.a.add("W604", var, f"{var.name} уже разыменована до проверки на Неопределено")
                eq |= {(EMPTY, name)}
            eq, ne = narrow(name, kind, eq, ne)
        return eq, ne

    @staticmethod
    def zero_guard(e: Node, yes, no):
        """Не переносить ноль в ветку под защитой Д != 0. Достижимость и факты W302 не меняются."""
        v = e if isinstance(e, VarRef) else one_var_call(e, FILLED)
        if v is not None and (ZERO, v.name.lower()) in yes:
            return yes | {ZERO_UNREACHABLE}, no
        if isinstance(e, BinOp) and e.op in ("==", "!=", "<", ">", "<=", ">="):
            for v, bound in ((e.left, e.right), (e.right, e.left)):
                if isinstance(v, VarRef) and literal_number(bound) == 0 and (ZERO, v.name.lower()) in yes:
                    if e.op in ("==", "<=", ">="):
                        return yes, no | {ZERO_UNREACHABLE}
                    return yes | {ZERO_UNREACHABLE}, no
        return yes, no

    def block(self, stmts: list[Node] | None, state):
        for index, s in enumerate(stmts or []):
            if isinstance(s, RegionMark):
                continue  # #КонецОбласти после Возврат — не недостижимый код
            if state is None:
                self.a.add("W303", s, "недостижимый код: выполнение сюда не доходит")
                return None
            if self.audit:
                if index and isinstance(s, IfStmt):
                    cond = s.branches[0][0]
                    if guard := structure_guard(stmts, index, cond, self.scope.is_local):
                        key, value = guard
                        if kind := self.value_kind(value):
                            self.audit.property_results[id(cond)] = key, kind
            state = self.stmt(s, state)
        return state

    def stmt(self, s: Node, state):  # noqa: C901 — разбор по видам операторов
        if isinstance(s, ASSIGNMENTS):
            if self.audit and self.audit.counters:
                self.audit.check_write(s.target)
            # Вызовы снимают факты в read, в порядке вычисления. Только запись в цель
            # происходит после правой части, в том числе в инициализации и шаге цикла.
            if isinstance(s, AugAssign) or not isinstance(s.target, VarRef):
                state = self.read(s.target, state)
            source = None
            if self.audit and isinstance(s.target, VarRef):
                # Слева у += участвует прежнее значение, до сброса фактов о цели.
                source = self.audit.text_source(s.expr if isinstance(s, AssignStmt) else s, state)
            state = self.read(s.expr, state)
            alias = (self.track_collections and isinstance(s, AssignStmt)
                     and isinstance(s.target, VarRef) and path_key(s.expr))
            if alias:
                token = _collection_id(state, alias) or id(s)
            state = self.invalidate(state, s)
            if alias:
                state |= {(COLLECTION, path_key(s.target), token)}
                if path_root(alias) != s.target.name.lower():
                    state |= {(COLLECTION, alias, token)}
            if isinstance(s.target, VarRef):
                name = s.target.name.lower()
                state |= {name}
                if source:
                    state |= {(source, name)}
                if self.track_types and isinstance(s, AssignStmt) and (self.scope.is_local(name) or name in self.scope.params):
                    kind = self.value_kind(s.expr)
                    if kind:
                        state |= {(KIND, name, frozenset({kind}))}
                if (self.track_zeros and isinstance(s, AssignStmt)
                        and (literal_number(s.expr) == 0 or id(s.expr) in self.zero_reads)
                        and (self.scope.is_local(name) or name in self.scope.params and self.scope.params[name].by_val)):
                    state |= {(ZERO, name)}
            return state
        if isinstance(s, ExprStmt):
            result = self.read(s.expr, state)
            return self.audit.transaction(s.expr, result) if self.audit else result
        if isinstance(s, ReturnStmt):
            if self.audit:
                self.audit.exit(s, state)
            self.returns.append(self.read(s.expr, state))  # для Analyzer.param_flow: что присвоено на выходе
            return None
        if isinstance(s, ThrowStmt):
            if self.audit:
                self.audit.raise_point(state, s)
            for e in s.args if s.args is not None else [s.expr]:
                state = self.read(e, state)
            return None
        if isinstance(s, (BreakStmt, ContinueStmt)):
            is_break = isinstance(s, BreakStmt)
            assert self.loops, "положение оператора цикла проверяется до анализа потока"
            paths = self.loops[-1]
            (paths.breaks if is_break else paths.continues).append(state)
            return None
        if isinstance(s, IfStmt):
            outs = branch_states(s, state, self.cond, self.block)
            return join(self.record(s, state, outs))
        if isinstance(s, LOOPS):
            # init и iterable выполняются один раз до тела — факты снимаются только после них; дальше тело может
            # выполняться не раз, и его изменения нельзя считать верными на входе
            if isinstance(s, ForEachStmt):
                state = self.read(s.iterable, state)
                if self.track_collections and (key := path_key(s.iterable)):
                    self.collections[id(s)] = _collection_id(state, key) or id(s)
                if self.audit:
                    self.audit.conversion(s.iterable, state, iterator=True)
            elif isinstance(s, (CForStmt, RangeForStmt)) and s.init is not None:
                if self.audit and isinstance(s, RangeForStmt):
                    self.audit.conversion(s.init.expr, state)
                state = self.stmt(s.init, state)
                if isinstance(s, RangeForStmt):
                    state = self.read(s.stop, state)
                    if self.audit:
                        self.audit.conversion(s.stop, state)
            first = first_iteration(s)
            if first is not False:
                state = self.invalidate(state, s)
        if isinstance(s, PreprocIf):
            # Вложенный #Если видит только виды, оставшиеся в своей ветке.
            if self.views is None:
                m = self.scope.method
                ctx = self.a.context_of(m)
                split = ctx.directives_split if ctx else self.a.form
                self.views = [symbols for _, symbols in method_modes(self.a.module, m, ctx, split, for_checks=False)]

            def branch_state():
                # Транзакция платформы открыта только на сервере. В клиентской ветке
                # тот же вызов мог обратиться к собственному методу общего модуля.
                if self.audit and self.views and not any("НаСервере" in view for view in self.views):
                    return state - depths(state)
                return state

            initial = remaining = self.views
            outs = []
            for cond, body in s.branches:
                self.views = [symbols for symbols in remaining if evaluate(cond, symbols)]
                if self.views or not initial:
                    outs.append(self.block(body, branch_state()))
                remaining = [symbols for symbols in remaining if symbols not in self.views]
            # Даже для неактивного метода проверяем текст. У исчерпывающего #Если нет пустого пути.
            if remaining or not initial and (s.else_body or not exhaustive([cond for cond, _ in s.branches])):
                self.views = remaining
                outs.append(self.block(s.else_body, branch_state()))
            self.views = initial
            return join(outs)
        if isinstance(s, ForEachStmt):
            inside = state | {s.var.lower()}
            if token := self.collections.get(id(s)):
                # Источник вычислен один раз. До первой записи его имя ещё указывает на прежний объект.
                inside |= {(COLLECTION, path_key(s.iterable), token)}
            paths, end = self.loop(s, inside, first)
            return join(paths.exits(state, end, first=first))
        if isinstance(s, RangeForStmt):
            if self.audit:
                self.audit.counters.append(s.init.target.name.lower())
            paths, end = self.loop(s, state, first)
            if self.audit:
                self.audit.counters.pop()
            return join(paths.exits(state, end, first=first))
        if isinstance(s, (WhileStmt, CForStmt)):
            yes, no = self.cond(s.cond, state)
            paths, end = self.loop(s, yes, first)
            step = s.step if isinstance(s, CForStmt) else None
            if step is not None and end is not None:
                end = self.stmt(step, end)
            elif step is not None and yes is not None and s.body:
                self.a.add("W303", step, "недостижимый шаг: каждый путь в теле выходит из цикла (Возврат, Прервать, "
                                         "ВызватьИсключение) — цикл выполнится не больше одного раза")
            # Прервать обходит шаг и проверку условия.
            end = self.transaction_false(s.cond, end)
            return join(paths.exits(no, end, first=first, forever=s.cond is None or is_true(s.cond)))
        if isinstance(s, SwitchStmt):
            state = self.read(s.expr, state)
            outs = []
            for vals, body in s.cases:
                # Кейс 1, Ф(У): значения сравниваются по очереди до совпадения (Или с коротким
                # замыканием) — тело видит состояние после любого из них
                prefixes = []
                for v in vals:
                    state = self.read(v, state)
                    prefixes.append(state)
                outs.append(self.block(body, join(prefixes)))
            outs.append(self.block(s.default_body, state) if s.default_body is not None else state)
            return join(outs)
        if isinstance(s, TryStmt):
            # в обработчик — из любого места тела, где может случиться исключение: присваивания в начале тела, которым
            # бросить нечем, уже выполнены (safe_prefix); факты, которые остальное тело может сделать неверными, там
            # не верны
            if self.audit:
                self.audit.handlers.append(None)
            k = safe_prefix(s.body)
            mid = self.block(s.body[:k], state)
            end = self.block(s.body[k:], mid)
            entry = self.invalidate(mid, s.body[k:])
            if self.audit:
                open_at_error = self.audit.handlers.pop()
                if entry is not None:
                    # Остальные правила сохраняют прежнюю консервативную оценку обработчика.
                    errors = (self.invalidate(frozenset(open_at_error), s.body[k:])
                              if open_at_error is not None else {UNREACHABLE})
                    entry = (entry - depths(entry)) | errors
            handled = self.block(s.handler, entry)
            if self.audit and depths(handled) and UNREACHABLE not in handled:
                self.a.add("W607", handler_node(s), "после Исключение возможна незавершённая транзакция")
            return join([end, handled])
        return state

    def iteration_count(self, stmt):
        """Известное число проходов прямого тела. Не разворачиваем цикл."""
        count = literal_iterations(stmt)
        if count is not None and not isinstance(stmt, ForEachStmt):
            names, everything, _, _ = self.writes(stmt.body)
            if everything or stmt.init.target.name.lower() in names:
                return None
        return count

    def loop(self, stmt, inside, first):
        """Выходы через Прервать и состояние после тела или Продолжить."""
        if self.audit and first is False:
            inside |= {UNREACHABLE}
        self.loops.append(LoopPaths())
        end = self.block(stmt.body, inside)
        ctx = self.loops.pop()
        after = join([end, *ctx.continues])
        if (self.audit and first is True and after is not None and depths(inside) != depths(after)
                and all(isinstance(s, (ExprStmt, *ASSIGNMENTS, ContinueStmt, RegionMark)) for s in stmt.body)):
            count = self.iteration_count(stmt)
            if count and count > 1:
                after = self.audit.repeat_transactions(inside, after, count)
        return ctx, after
