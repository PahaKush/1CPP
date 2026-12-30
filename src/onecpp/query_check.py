# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Связь текста запросов с исходными деревьями 1C++ и BSL."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import Enum, auto
from sys import maxsize

from . import bsl_parser as b
from . import nodes as c
from .ast_utils import CALLS, LOOPS, children
from .metadata_types import FAMILIES, METADATA_ROOTS, QUERY_FOLDERS, QUERY_SLICES
from .paths import (
    LoopPaths,
    branch_states,
    first_iteration,
    literal_iterations,
    literal_number,
    loop_variable,
    numeric_iterations,
)
from .platform_data import QUERY_EXECUTE_METHODS, global_argument_effects
from .preproc import exhaustive
from .query_text import exact_source, inspect_statement, parse_text
from .runtime import EmulatorLimit, join_limited, template_parts

_NAME = (b.Name, c.VarRef)
_PROP = (b.Prop, c.PropAccess)
_METHOD = (b.Method, c.MethodCall)
_NEW = (b.New, c.NewObj)
_SET_PARAMETER = ("установитьпараметр", "setparameter")
_INSERT = ("вставить", "insert")
_DELETE = ("удалить", "delete")
_MANAGER = ("менеджервременныхтаблиц", "temptablesmanager")
_ASSIGN = (b.Assign, c.AssignStmt)
_MAY_RAISE = (*CALLS, c.PropAccess, c.IndexAccess, c.BinOp, c.UnaryOp, c.Ternary, c.AugAssign,
              b.Call, b.Method, b.New, b.Await, b.Prop, b.Index, b.Bin, b.Un, b.Tern, b.Execute)


@dataclass
class Names:
    """Известные имена и состояние остальных. У внешнего менеджера начальный состав неизвестен."""

    keys: dict[str, bool | None] = field(default_factory=dict)
    default: bool | None = False

    def reset(self, *, unknown=False):
        self.keys.clear()
        self.default = None if unknown else False

    def merge(self, other):
        """Разногласие по одному имени не отменяет проверку остальных."""
        default = self.default if self.default == other.default else None
        merged = {}
        for key in self.keys.keys() | other.keys.keys():
            here = self.has(key)
            there = other.has(key)
            value = here if here == there else None
            if value != default:
                merged[key] = value
        self.default = default
        self.keys = merged

    def has(self, key):
        return self.keys.get(key, self.default)

    def change(self, name, present):
        if name is None:
            # Вставка неизвестного ключа сохраняет установленные, удаление — отсутствующие.
            if present:
                self.default = None
                self.keys = {k: True for k, v in self.keys.items() if v}
            else:
                for key, value in self.keys.items():
                    if value:
                        self.keys[key] = None
        elif present == self.default:
            self.keys.pop(name.lower(), None)
        else:
            self.keys[name.lower()] = present


@dataclass
class Parameters(Names):
    """Значение остаётся в коллекции после выполнения, но повторно проверяется только после записи."""

    unused: set[str] = field(default_factory=set)

    def reset(self, *, unknown=False):
        super().reset(unknown=unknown)
        self.unused.clear()

    def change(self, name, present):
        super().change(name, present)
        if name is not None:
            if present:
                self.unused.add(name.lower())
            else:
                self.unused.discard(name.lower())
        elif not present:
            self.unused.clear()

    def merge(self, other):
        super().merge(other)
        self.unused.intersection_update(other.unused)


@dataclass
class TempTables(Names):
    """Состав таблиц одного менеджера."""

    closed: bool = False

    def merge(self, other):
        super().merge(other)
        self.closed = self.closed and other.closed


@dataclass
class ManagerOwner:
    """Известна связь с менеджером, но объект может быть структурой или результатом функции."""
    manager: TempTables | None = field(default=None, compare=False)


@dataclass
class Query(ManagerOwner):
    text: str | None = ""
    origins: tuple = field(default=(), compare=False, repr=False)
    parsed: tuple | None = None
    inherited_text: bool = field(default=False, compare=False)
    reported: Counter = field(default_factory=Counter, compare=False)
    syntax: set[int] = field(default_factory=set, compare=False)
    parameters: Parameters = field(default_factory=Parameters, compare=False)
    # Копии запроса на разных путях разделяют запрет подстановки после первого выполнения.
    template_key: object = field(default_factory=object, compare=False, repr=False)

    def __deepcopy__(self, memo):
        # После разбора текст и пакет запроса заменяются только целиком.
        return replace(self, manager=deepcopy(self.manager, memo), parameters=deepcopy(self.parameters, memo),
                       reported=self.reported.copy(), syntax=self.syntax.copy())

    def forget_text(self):
        self.text = self.parsed = None
        self.origins = ()
        self.reported.clear()
        self.syntax.clear()


class Columns(Names):
    """У каждой выгрузки своя коллекция, общая для всех её строк."""

    def rename(self, old, new):
        if old is not None and self.has(old.lower()) is False:
            return
        # По номеру колонки нельзя восстановить её имя из множества полей.
        # При неизвестном новом имени оно могло остаться прежним.
        if new is not None:
            self.change(old, False)
        self.change(new, True)

    def update(self, method, args, env):
        if method in ("очистить", "clear"):
            self.reset()
        elif method in ("добавить", "add", "вставить", "insert", "удалить", "delete"):
            index = 1 if method in ("вставить", "insert") else 0
            name = _string(args[index], env) if index < len(args) else None
            self.change(name, method not in ("удалить", "delete"))


@dataclass
class Result:
    columns: Columns = field(compare=False)
    kind: str
    unload_names: frozenset[str] | None = None


@dataclass(slots=True)
class QueryState:
    """Состояние одного пути. Имя связано либо с объектом, либо с неизменяемым значением."""

    objects: dict[str | int, ManagerOwner | Names | Result] = field(default_factory=dict)
    scalars: dict[str, "int | bool | str | Availability | _Template"] = field(default_factory=dict)
    # None означает проверку самого отсутствующего объекта. Проверка реквизита
    # у известного объекта не подтверждает наличие виртуальной таблицы.
    guards: dict[tuple[str, str], frozenset[str] | None] = field(default_factory=dict)
    unfinished: set[int] = field(default_factory=set)

    def get(self, name):
        return self.objects.get(name, self.scalars.get(name))

    def counter(self, name):
        value = self.scalars.get(name)
        return value if type(value) is int else None

    def bind(self, name, value):
        self.objects.pop(name, None)
        self.scalars.pop(name, None)
        if isinstance(value, (ManagerOwner, Names, Result)):
            self.objects[name] = value
        elif value is not None:
            self.scalars[name] = value

    def clear(self):
        self.objects.clear()
        self.scalars.clear()
        self.guards.clear()
        self.unfinished.clear()

    def __deepcopy__(self, memo):
        # Один граф для запросов, менеджеров, параметров и колонок.
        return QueryState(deepcopy(self.objects, memo), self.scalars.copy(), self.guards.copy(), self.unfinished.copy())


def _aliases(env, common):
    """Сравниваем связи по именам, а не по адресам объектов после копирования."""
    groups = {}
    # Имя из одной ветки не меняет связь общих запросов, менеджеров и коллекций.
    for key in common:
        value = env[key]
        if isinstance(value, (ManagerOwner, Names)):
            groups.setdefault(id(value), set()).add(key)
        if isinstance(value, Result):
            groups.setdefault(id(value.columns), set()).add(key)
        if isinstance(value, Query):
            groups.setdefault(id(value.parameters), set()).add((key, "parameters"))
        if isinstance(value, ManagerOwner) and value.manager is not None:
            groups.setdefault(id(value.manager), set()).add((key, "manager"))
    return {key: group for group in groups.values() for key in group}


def _shared_objects(live):
    """Сначала сверяем связи на всех путях, пока содержимое объектов не менялось."""
    first = live[0]
    common = set(first).intersection(*live[1:])
    groups, *others = [_aliases(env, common) for env in live]

    def linked(key):
        return all(groups.get(key) == aliases.get(key) for aliases in others)

    owners = {}
    shared = {}
    for key in common:
        if not linked(key):
            continue
        value = first[key]
        if isinstance(value, ManagerOwner):
            if not all(isinstance(env[key], ManagerOwner) for env in live):
                continue
            if all(isinstance(env[key], Query) for env in live):
                if not linked((key, "parameters")):
                    continue
            else:
                # Один объект для всех псевдонимов. О тексте и параметрах судить нельзя.
                value = owners.setdefault(id(value), ManagerOwner(value.manager))
            if not linked((key, "manager")):
                # Неизвестная связь не означает, что запрос работает без менеджера.
                value.manager = TempTables(default=None)
        elif isinstance(value, Names):
            if not all(type(env[key]) is type(value) for env in live):
                continue
        elif not all(type(env[key]) is type(value) and env[key] == value for env in live):
            continue
        shared[key] = value
    return shared


def _merge_objects(objects):
    shared = _shared_objects(objects)
    for other in objects[1:]:
        for key, value in shared.items():
            if isinstance(value, Query):
                # Текст мог различаться при том же менеджере. Таблицы изменит только выполнение.
                if value.text != other[key].text:
                    value.forget_text()
                else:
                    value.syntax.update(other[key].syntax)
                    if value.origins is not other[key].origins:
                        value.origins = ()
                value.parameters.merge(other[key].parameters)
            if isinstance(value, ManagerOwner) and value.manager is not None and other[key].manager is not None:
                value.manager.merge(other[key].manager)
            elif isinstance(value, Names):
                value.merge(other[key])
            elif isinstance(value, Result):
                value.columns.merge(other[key].columns)
    return shared


def _join(states):
    """Оставить в первом живом состоянии совпадающие значения и связи всех путей."""
    live = [s for s in states if s is not None]
    if len(live) < 2:
        return live[0] if live else None
    first = live[0]
    scalars = first.scalars
    guards = first.guards
    for other in live[1:]:
        for key in list(scalars):
            value, incoming = scalars[key], other.scalars.get(key)
            if type(value) is not type(incoming) or value != incoming:
                del scalars[key]
        for table in list(guards):
            if table not in other.guards or (guards[table] is None) != (other.guards[table] is None):
                del guards[table]
            elif guards[table] is not None:
                guards[table] &= other.guards[table]
        # Продолжение в одной ветке не снимает ошибку на остальных путях.
        first.unfinished |= other.unfinished
    if first.objects:
        first.objects = _merge_objects([s.objects for s in live])
    return first


def _known_text(env):
    if env is None:
        return {}
    texts = {key: v for key, v in env.scalars.items() if isinstance(v, str)}
    texts.update((key, v.text) for key, v in env.objects.items() if isinstance(v, Query) and v.text is not None)
    return texts


def _member(expr):
    return (expr.method if isinstance(expr, c.MethodCall) else
            expr.prop if isinstance(expr, c.PropAccess) else expr.name).lower()


def _flat_unload(args):
    if not args:
        return True
    mode = args[0]
    return (len(args) == 1 and isinstance(mode, _PROP) and isinstance(mode.obj, _NAME)
            and mode.obj.name.lower() in ("обходрезультатазапроса", "queryresultiteration")
            and _member(mode) in ("прямой", "linear"))


def _text_owner(expr, env):
    if isinstance(expr, _PROP) and _member(expr) in ("текст", "text") and isinstance(expr.obj, _NAME):
        obj = env.get(expr.obj.name.lower())
        if isinstance(obj, Query):
            return obj
    return None


def _addition(expr):
    if isinstance(expr, c.AugAssign) and expr.op == "+":
        return expr.target, expr.expr
    if isinstance(expr, (b.Bin, c.BinOp)) and expr.op == "+":
        return expr.left, expr.right
    return None


class _Template(Enum):
    DYNAMIC = auto()
    LOCALIZED = auto()


def _template_kind(left, right):
    """Динамическая подстановка существенна и в части строки, и в одном из вариантов текста."""
    if left is _Template.DYNAMIC or right is _Template.DYNAMIC:
        return _Template.DYNAMIC
    if (left is _Template.LOCALIZED and isinstance(right, (str, _Template))
            or right is _Template.LOCALIZED and isinstance(left, str)):
        return _Template.LOCALIZED
    return None


def _string(expr, env):
    value = _text_value(expr, env)
    return value if isinstance(value, str) else None


def _branch_value(expr, env, values):
    value = values[id(expr)]
    return _text_value(expr, env, values=values) if value is None else value


def _text_value(expr, env, *, prefix=None, values=None) -> str | _Template | None:
    """Точный текст, подстановка переменной или константа в формате сеанса."""
    if values and isinstance(value := values.get(id(expr)), (str, _Template)):
        return value
    if isinstance(expr, c.StringLit):
        return expr.value
    if isinstance(expr, b.Lit) and expr.kind == "str":
        return expr.text
    if isinstance(expr, _NAME):
        value = env.get(expr.name.lower())
        return value if isinstance(value, str) else None
    if isinstance(expr, _PROP):
        query = _text_owner(expr, env)
        if query is not None:
            return "" if query is prefix else query.text
    if parts := _addition(expr):
        left = _text_value(parts[0], env, prefix=prefix, values=values)
        right = _text_value(parts[1], env, values=values)
        if marker := _template_kind(left, right):
            return marker
        if left is not None and right is not None:
            return left + right
    return None


def _origins(expr, offset, env, values, skip):
    """Начала частей склейки. Источник ИЗ может появиться в следующем присваивании."""
    pending = [expr]
    while pending:
        node = pending.pop()
        if node is skip:
            continue
        if parts := _addition(node):
            pending.extend(reversed(parts))
            continue
        text = _text_value(node, env, values=values)
        if not isinstance(text, str):
            return
        if text:
            yield offset, node
            offset += len(text)


def _position(node):
    line, col = getattr(node, "name_position", (0, 0))
    return line or node.line, col or getattr(node, "col", 0) or 1


def _text_position(origins, offset):
    for base, node in reversed(origins):
        if offset < base:
            continue
        if not isinstance(node, (c.StringLit, b.Lit)):
            return _position(node)
        text = node.value if isinstance(node, c.StringLit) else node.text
        offset -= base
        row = text.count("\n", 0, offset)
        start = text.rfind("\n", 0, offset) + 1
        if not row:
            line, col = node.line, node.col + 1
        elif isinstance(node, c.StringLit):
            line, col = node.line + row, 1
        elif row <= len(node.continuations):
            line, col = node.continuations[row - 1]
        else:
            return None
        return line, col + offset - start + text.count('"', start, offset)
    return None


def _template(args, env, values):
    text = _text_value(args[0], env, values=values)
    if not isinstance(text, str):
        return _Template.DYNAMIC if len(args) > 1 else text
    parts = template_parts(text)
    if parts is None:
        return None
    indices = {p for p in parts if isinstance(p, int)}
    if len(args) - 1 > max(indices, default=0):
        return None  # Неверный шаблон проверяет отдельное правило.
    replacements = {}
    localized = False
    for i in indices:
        if i >= len(args) or isinstance(args[i], (c.SkippedArg, b.Skip)):
            continue
        arg = args[i]
        value = _text_value(arg, env, values=values)
        if value is _Template.LOCALIZED:
            localized = True
            continue
        if isinstance(value, str):
            replacements[i] = value
            continue
        number = _bsl_number(arg) if isinstance(arg, b.Node) else literal_number(arg)
        if number is not None and number.as_tuple().exponent == 0 and -999 <= number <= 999:
            replacements[i] = str(int(number))
        elif number is not None or isinstance(arg, (c.BoolLit, c.DateLit, c.NullLit, c.UndefLit, b.Lit)):
            # Даты, дробные числа, разделитель групп и Булево зависят от настроек сеанса.
            localized = True
        else:
            return _Template.DYNAMIC
    if localized:
        return _Template.LOCALIZED
    try:
        return join_limited((p if isinstance(p, str) else replacements.get(p, "") for p in parts), "", "СтрШаблон")
    except EmulatorLimit:
        return None


@dataclass(frozen=True)
class Availability:
    folder: str
    name: str
    attribute: str = ""
    positive: bool = True


def _metadata_find(call, env):
    """Метаданные.Справочники.Найти(имя) или Метаданные.Справочники.X.Реквизиты.Найти(имя)."""
    if not (isinstance(call, _METHOD) and _member(call) in ("найти", "find") and len(call.args) == 1):
        return None
    parts = []
    node = call.obj
    while isinstance(node, _PROP):
        parts.append(_member(node))
        node = node.obj
    if not isinstance(node, _NAME) or node.name.lower() not in ("метаданные", "metadata") or not parts:
        return None
    folder = METADATA_ROOTS.get(parts.pop())
    key = _string(call.args[0], env)
    if folder in FAMILIES and key:
        if not parts:
            return Availability(folder, key.lower())
        if len(parts) == 2 and parts[0] in ("реквизиты", "attributes"):
            return Availability(folder, parts[1], key.lower())
    return None


def _undefined(expr):
    return isinstance(expr, c.UndefLit) or isinstance(expr, b.Lit) and expr.kind == "undef"


def _availability_test(expr, env, functions):
    """Объект или реквизит и ветка, в которой требуется его наличие."""
    if isinstance(expr, _NAME):
        value = env.get(expr.name.lower())
        return value if isinstance(value, Availability) else None
    if isinstance(expr, (b.Un, c.UnaryOp)) and expr.op.lower() in ("не", "!", "not"):
        test = _availability_test(expr.operand, env, functions)
        return replace(test, positive=not test.positive) if test else None
    if isinstance(expr, (b.Call, c.FuncCall)) and not expr.args and expr.name.lower() in functions:
        return functions[expr.name.lower()]
    if isinstance(expr, (b.Bin, c.BinOp)) and expr.op in ("=", "==", "<>", "!="):
        for arg, other in ((expr.left, expr.right), (expr.right, expr.left)):
            if _undefined(other):
                found = _metadata_find(arg, env)
                if found:
                    return replace(found, positive=expr.op in ("<>", "!="))
    return None


def _local_requirement(method):
    """На пути к успеху функция без аргументов должна проверить найденный объект метаданных."""
    if not method.is_func or method.params or not method.body:
        return None
    env = {}
    checked = set()
    for stmt in method.body:
        if isinstance(stmt, _ASSIGN) and isinstance(stmt.target, _NAME):
            expr = stmt.value if isinstance(stmt, b.Assign) else stmt.expr
            value = _metadata_find(expr, env) or _string(expr, env)
            if value is None:
                break
            env[stmt.target.name.lower()] = value
        elif isinstance(stmt, (b.If, c.IfStmt)) and len(stmt.branches) == 1 and not stmt.else_body:
            cond, body = stmt.branches[0][:2]
            if len(body) != 1 or not isinstance(body[0], (b.Return, c.ReturnStmt)):
                break
            result = body[0].expr
            if not (isinstance(result, c.BoolLit) and not result.value or isinstance(result, b.Lit) and result.kind == "false"):
                break
            # Нужны оба свидетельства: проверка полного пути и чтение свойства
            # результата Найти для того же объекта. Имя функции ничего не доказывает.
            if isinstance(cond, (b.Un, c.UnaryOp)) and cond.op.lower() in ("не", "!", "not"):
                call = cond.operand
                if isinstance(call, (b.Call, c.FuncCall)) and len(call.args) == 1 and not isinstance(call.args[0], _NAME):
                    path = _string(call.args[0], env)
                    if path:
                        checked.add(path.lower())
                        continue
            node = cond
            while isinstance(node, (*_METHOD, *_PROP)):
                if isinstance(node, _PROP) and isinstance(node.obj, _NAME):
                    found = env.get(node.obj.name.lower())
                    if isinstance(found, Availability) and not found.attribute:
                        family = FAMILIES[found.folder]
                        if any(f"{root.lower()}.{found.name}" in checked for root in (family.collection, found.folder)):
                            return found
                node = node.obj
            break
        else:
            break
    return None


def _execute(query, report, variant):
    params = query.parameters
    if not query.parsed:
        if query.text is None:
            # Динамический текст мог использовать любой ключ. Состав коллекции известен по-прежнему.
            params.unused.clear()
        return None
    expected, batch = query.parsed
    for missing in sorted(k for k in expected if params.has(k) is False):
        report("W801", f"перед выполнением не установлен параметр &{missing}")
    params.unused.difference_update(expected)
    if any(not stmt.tokens for stmt in batch):
        # Неразобранный оператор мог использовать остальные параметры.
        params.unused.clear()
    for extra in sorted(params.unused):
        report("W802", f"параметр {extra} отсутствует в тексте запроса")
    tables = query.manager if query.manager is not None else TempTables()
    for stmt in batch:
        if tables.closed and (stmt.create or stmt.drop or stmt.sources):
            report("W805", "используется закрытый менеджер временных таблиц")
            break
        for name in sorted(stmt.sources):
            if tables.has(name) is False:
                report("W805", f"временная таблица {name} ещё не создана")
        if stmt.drop:
            if tables.has(stmt.drop) is False:
                report("W805", f"уничтожение неизвестной временной таблицы {stmt.drop}")
            tables.change(stmt.drop, False)
        if stmt.create:
            if query.manager is None and len(batch) == 1:
                report("W805", f"для помещения в таблицу {stmt.create} требуется менеджер временных таблиц")
            if tables.has(stmt.create):
                report("W805", f"повторное помещение в таблицу {stmt.create}")
            tables.change(stmt.create, True)
    if batch[-1].columns and not batch[-1].create:
        # Выборка принимает имена обоих языков, выгрузка — варианта встроенного языка.
        columns = batch[-1].columns
        return Result(Columns(dict.fromkeys(columns.names(), True)), "result", columns.names(variant))
    return None


def _bsl_number(node):
    sign = isinstance(node, b.Un) and node.op in ("+", "-")
    literal = node.operand if sign else node
    if isinstance(literal, b.Lit) and literal.kind == "num":
        value = Decimal(literal.text)
        return value.copy_negate() if sign and node.op == "-" else value
    return None


def _scalar(node, env):
    """Флаг или целый счётчик. Вычисляем только простой шаг, без разбора произвольной арифметики."""
    if isinstance(node, _NAME):
        value = env.get(node.name.lower())
        return value if isinstance(value, int) else None
    if isinstance(node, c.BoolLit):
        return node.value
    if isinstance(node, b.Lit) and node.kind in ("true", "false"):
        return node.kind == "true"
    if isinstance(node, (b.Bin, c.BinOp, c.AugAssign)) and node.op in ("+", "-"):
        left, right = (node.target, node.expr) if isinstance(node, c.AugAssign) else (node.left, node.right)
        if not isinstance(left, _NAME) or not isinstance(right, (c.NumberLit, b.Lit)):
            return None
        start, step = _scalar(left, env), _scalar(right, env)
        if type(start) is not int or type(step) is not int:
            return None
        value = start + step if node.op == "+" else start - step
    else:
        value = _bsl_number(node) if isinstance(node, b.Node) else literal_number(node)
    if value is not None and -maxsize <= value <= maxsize and value == int(value):
        return int(value)
    return None


def _known_bool(cond, env, values=None):
    if values is not None and isinstance(value := values.get(id(cond)), bool):
        return value
    if isinstance(cond, (b.Bin, c.BinOp)):
        a, bnd = _scalar(cond.left, env), _scalar(cond.right, env)
        if a is not None and type(a) is type(bnd):
            return {"<": a < bnd, "<=": a <= bnd, ">": a > bnd, ">=": a >= bnd,
                    "=": a == bnd, "==": a == bnd, "!=": a != bnd, "<>": a != bnd}.get(cond.op)
    value = _scalar(cond, env)
    return value if isinstance(value, bool) else None


def _collection(obj, key):
    if isinstance(obj, ManagerOwner) and key in _MANAGER:
        return obj.manager
    if isinstance(obj, Query) and key in ("параметры", "parameters"):
        return obj.parameters
    if isinstance(obj, Result) and obj.kind == "table" and key in ("колонки", "columns"):
        return obj.columns
    return None


class Queries:
    def __init__(self, context, style, methods):
        self.own = {m.name.lower() for m in methods}
        self.requirements = {}
        if context and context.query_fields:
            for method in methods:
                if found := _local_requirement(method):
                    self.requirements[method.name.lower()] = found
        self.script_variant = context.script_variant if context else None
        self.lookup = context.query_fields if context else None
        self.sources = context.query_sources if context else None
        self.style = style
        self.issues = []
        self.templates = {}
        self.confirmed_syntax = set()
        self.completed_syntax = set()
        self.loops: list[LoopPaths] = []
        self.repeating = False
        self.unstable_text: dict[int, set] = {}
        self.handlers: list[QueryState | None] = []

    def finish_path(self, env):
        if env is not None:
            self.confirmed_syntax.update(env.unfinished)

    def possible_failure(self, env):
        """Обработчик видит только факты, общие для всех достигнутых мест исключения."""
        if not self.handlers:
            return
        previous = self.handlers[-1]
        # _join меняет первый путь. Рабочее состояние и его связи должны остаться нетронутыми.
        if previous is None:
            self.handlers[-1] = deepcopy(env)
        else:
            self.handlers[-1] = _join((previous, env))

    def report(self, node):
        def add(code, message, position=None):
            line, col = position or _position(node)
            self.issues.append((line, col, code, message))
        return add

    def replace_source(self, query, expr, env, pending):
        """Снять только W806 для явно заменённого пути до первого выполнения."""
        if not (query.text and isinstance(expr, (b.Call, c.FuncCall)) and len(expr.args) == 3
                and expr.name.lower() in ("стрзаменить", "strreplace") and expr.name.lower() not in self.own
                and _text_owner(expr.args[0], env) is query):
            return None
        name = _string(expr.args[1], env)
        if not name or not exact_source(query.text, name):
            return None
        path = tuple(name.lower().split("."))
        for table, index in pending:
            if table == path:
                query.reported[self.issues[index][2:]] -= 1
                self.issues[index] = None
        replacement = _string(expr.args[2], env)
        if replacement is not None:
            return query.text.replace(name, replacement)
        return None

    def set_text(self, query, expr, env, values, *, append=False):
        # Для З.Текст = З.Текст + А + Б отделяем прежний текст только слева.
        head = expr
        while parts := _addition(head):
            head = parts[0]
        extends = append or head is not expr and _text_owner(head, env) is query
        text = _text_value(expr, env, prefix=query if extends and not append else None, values=values)
        computed = append or head is not expr or isinstance(expr, c.InterpString)
        if self.style and (text is _Template.DYNAMIC or text is None and computed):
            self.report(expr)("W906", "текст запроса составлен из переменных. Для значений используйте параметры")
        value = text if isinstance(text, str) else None
        prefix_length = 0
        if extends:
            # При накоплении в цикле префикс мог измениться на предыдущей итерации.
            known = query.text is not None and not (self.loops and query.inherited_text)
            prefix_length = len(query.text) if known else 0
            value = query.text + value if known and value is not None else None
        pending = self.templates.pop(query.template_key, None)
        replacement = self.replace_source(query, expr, env, pending) if pending and not append else None
        if replacement is not None:
            value = replacement
        origins = query.origins if extends else ()
        if value is not None:
            if replacement is not None:
                origins = ((0, expr),)
            else:
                skip = head if extends and not append else None
                origins += tuple(_origins(expr, prefix_length, env, values, skip))
        query.origins = origins if value is not None else ()
        query.inherited_text = False
        query.text = value
        query.parsed = None
        previous = query.reported if extends or replacement is not None else Counter()
        query.reported = Counter()
        partial = query.syntax
        query.syntax = set()

        def report(code, message, *, source=None, incomplete=False, offset=None):
            key = code, message
            query.reported[key] += 1
            if query.reported[key] > previous[key]:
                position = _text_position(query.origins, offset) if offset is not None else None
                self.report(expr)(code, message, position)
                if source is not None:
                    self.templates.setdefault(query.template_key, []).append((source, len(self.issues) - 1))
                if code == "W804" or incomplete:
                    index = len(self.issues) - 1
                    query.syntax.add(index)
                    env.unfinished.add(index)

        query.parsed = parsed = parse_text(value, report) if value is not None else None
        if parsed and (self.lookup or self.style):
            def lookup(table):
                schema = self.lookup(table)
                guard = env.guards.get(table[:2], frozenset())
                if guard is None and schema is False:
                    return None
                if schema and guard and (len(table) == 2 or (
                        len(table) == 3 and table[2] in QUERY_SLICES
                        and QUERY_FOLDERS.get(table[0]) == "InformationRegisters")):
                    fields, dims, balances = schema
                    return fields | guard, dims, balances
                return schema

            for statement in parsed[1]:
                inspect_statement(statement, lookup if self.lookup else None, self.style, report, self.sources)
        if extends:
            # Продолжение может закрыть скобку или добавить источник. Сохраняем
            # исходную позицию, если то же замечание осталось в новом тексте.
            for index in partial:
                issue = self.issues[index]
                if value is None and issue and issue[2] == "W804":
                    continue
                if issue and query.reported[issue[2:]]:
                    query.syntax.add(index)
                else:
                    self.completed_syntax.add(index)
                    env.unfinished.discard(index)

    def resolve(self, expr, env, values):
        if isinstance(expr, _NAME):
            return env.get(expr.name.lower())
        if isinstance(expr, c.BoolLit) or isinstance(expr, b.Lit) and expr.kind in ("true", "false"):
            return _scalar(expr, env)
        if isinstance(expr, c.StringLit) or isinstance(expr, b.Lit) and expr.kind == "str":
            return _string(expr, env)
        if isinstance(expr, (b.Un, c.UnaryOp)) and expr.op in ("Не", "!"):
            value = _known_bool(expr.operand, env, values)
            return not value if value is not None else None
        if isinstance(expr, (c.FuncCall, b.Call)) and expr.args:
            name = expr.name.lower()
            if name in ("стршаблон", "strtemplate") and name not in self.own:
                return _template(expr.args, env, values)
        if isinstance(expr, _NEW):
            name = (expr.type_name or "").lower()
            if name in ("запрос", "query"):
                query = Query()
                if expr.args:
                    self.set_text(query, expr.args[0], env, values)
                return query
            if name in _MANAGER:
                return TempTables()
        if isinstance(expr, (b.Index, c.IndexAccess)):
            obj = values.get(id(expr.obj))
            if isinstance(obj, Result) and obj.kind == "table":
                return Result(obj.columns, "row")
        if not isinstance(expr, (*_METHOD, *_PROP)):
            return None
        obj = values.get(id(expr.obj))
        key = _member(expr)
        if isinstance(expr, _PROP):
            if key in _MANAGER and obj is None and isinstance(expr.obj, _NAME):
                obj = ManagerOwner(TempTables(default=None))
                env.bind(expr.obj.name.lower(), obj)
            if isinstance(obj, Result) and obj.kind in ("row", "selection") and obj.columns.has(key) is False:
                self.report(expr)("W803", f"в результате запроса нет поля {key}")
            return _collection(obj, key)
        if isinstance(obj, Columns):
            obj.update(key, expr.args, env)
        if isinstance(obj, TempTables) and key in ("закрыть", "close"):
            obj.reset()
            obj.closed = True
        if isinstance(obj, Parameters):
            if key in ("очистить", "clear"):
                obj.reset()
            elif key in (*_INSERT, *_DELETE) and expr.args:
                obj.change(_string(expr.args[0], env), key in _INSERT)
        if isinstance(obj, Query):
            if key in _SET_PARAMETER and expr.args:
                obj.parameters.change(_string(expr.args[0], env), True)
        if isinstance(obj, ManagerOwner) and key in QUERY_EXECUTE_METHODS:
            if (not isinstance(obj, Query) or obj.text is None) and obj.manager is not None:
                obj.manager.reset(unknown=True)
            if isinstance(obj, Query):
                self.templates.pop(obj.template_key, None)
                self.confirmed_syntax.update(obj.syntax)
                obj.syntax.clear()
                if self.handlers and obj.manager is not None and obj.parsed and len(obj.parsed[1]) > 1:
                    # Пакет может прерваться между ПОМЕСТИТЬ и УНИЧТОЖИТЬ.
                    # Для всех промежуточных состояний достаточно одной копии с общим менеджером.
                    partial, tables = deepcopy((env, obj.manager))
                    for stmt in obj.parsed[1][:-1]:
                        if stmt.create or stmt.drop:
                            tables.keys[stmt.create or stmt.drop] = None
                    self.possible_failure(partial)
                result = _execute(obj, self.report(expr), self.script_variant)
                return result if key in ("выполнить", "execute") else None
        if isinstance(obj, Result):
            if obj.kind in ("result", "selection") and key in ("выбрать", "select", "choose"):
                return Result(obj.columns, "selection")
            if obj.kind == "result" and key in ("выгрузить", "unload") and _flat_unload(expr.args):
                if obj.unload_names is not None:
                    return Result(Columns(dict.fromkeys(obj.unload_names, True)), "table")
                return Result(deepcopy(obj.columns), "table")
            if obj.kind == "table" and (
                key in ("получить", "get")
                or key in ("добавить", "add") and not expr.args
                or key in _INSERT and len(expr.args) == 1
            ):
                return Result(obj.columns, "row")
        return None

    def assign(self, target, expr, env, values):
        if isinstance(target, _NAME):
            value = values.get(id(expr))
            if value is None:
                value = _scalar(expr, env)
            if value is None:
                value = _text_value(expr, env, values=values)
            env.bind(target.name.lower(), value)
            return
        if not isinstance(target, (*_PROP, b.Index, c.IndexAccess)):
            return
        receiver = target.obj
        if (isinstance(target, _PROP) and _member(target) in ("имя", "name")
                and isinstance(receiver, (*_PROP, b.Index, c.IndexAccess))
                and isinstance(columns := values.get(id(receiver.obj)), Columns)):
            old = _member(receiver) if isinstance(receiver, _PROP) else _string(receiver.index, env)
            columns.rename(old, _string(expr, env))
            return
        if isinstance(receiver, _NAME):
            obj = env.get(receiver.name.lower())
        elif isinstance(receiver, _PROP) and isinstance(receiver.obj, _NAME):
            obj = _collection(env.get(receiver.obj.name.lower()), _member(receiver))
        else:
            return
        if isinstance(obj, Parameters):
            # Запись по имени или индексу меняет только существующий параметр.
            key = _member(target) if isinstance(target, _PROP) else _string(target.index, env)
            if key is not None and obj.has(key.lower()):
                obj.change(key, True)
            return
        if isinstance(target, _PROP) and isinstance(receiver, _NAME):
            if isinstance(expr, c.AugAssign):
                if not isinstance(obj, Result):
                    self.forget(receiver, env)
                return
            owner = receiver.name.lower()
            query = obj
            key = _member(target)
            if key in _MANAGER:
                manager = values.get(id(expr))
                if _undefined(expr):
                    manager = None
                elif not isinstance(manager, TempTables):
                    manager = TempTables(default=None)
                    # Два запроса могут использовать один входной параметр.
                    if isinstance(expr, _NAME) and env.get(expr.name.lower()) is None:
                        env.bind(expr.name.lower(), manager)
                if query is None:
                    # Запрос мог прийти из функции. Состав таблиц изменится только при выполнении.
                    query = ManagerOwner()
                    env.bind(owner, query)
                if isinstance(query, ManagerOwner):
                    query.manager = manager
            elif isinstance(query, Query) and key in ("текст", "text"):
                self.set_text(query, expr, env, values)

    def argument(self, arg, env, values, keeps_keys):
        if id(arg) not in values:
            return
        if isinstance(arg, (b.Tern, c.Ternary)):
            self.argument(arg.then, env, values, keeps_keys)
            self.argument(arg.other, env, values, keeps_keys)
            return
        # После слияния веток ссылка должна вести к общей коллекции, а не к копии одной ветки.
        value = values[id(arg)]
        if isinstance(arg, _NAME):
            value = env.get(arg.name.lower())
        elif isinstance(arg, _PROP) and isinstance(arg.obj, _NAME):
            value = _collection(env.get(arg.obj.name.lower()), _member(arg))
        if isinstance(value, TempTables):
            # Вызов мог пересоздать таблицы. Связь между пользователями менеджера сохраняется.
            value.reset(unknown=True)
            return
        if (query := _text_owner(arg, env)) is not None:
            query.forget_text()
        if keeps_keys and isinstance(value, (Result, Parameters, Columns)):
            return
        if isinstance(value, Result) and value.kind == "table":
            value.columns.reset(unknown=True)
        if isinstance(value, (Parameters, Columns)):
            value.reset(unknown=True)
        if isinstance(arg, _NAME):
            self.forget(arg, env)

    def operands(self, node, env, values, node_type):
        """Отдаём следующий операнд после вычисления предыдущего, когда известен его результат."""
        if isinstance(node, (b.Bin, c.BinOp)) and node.op in ("И", "Или", "&&", "||"):
            yield node.left, env
            left = _known_bool(node.left, env, values)
            stop = node.op in ("Или", "||")
            if left is stop:
                values[id(node)] = stop
                return
            skipped = deepcopy(env) if left is None else None
            yield node.right, env
            right = _known_bool(node.right, env, values)
            if skipped is not None:
                _join((env, skipped))
            values[id(node)] = right if left is not None or right is stop else None
        elif isinstance(node, (b.Tern, c.Ternary)):
            yield node.cond, env
            taken = _known_bool(node.cond, env, values)
            if taken is not None:
                branch = node.then if taken else node.other
                yield branch, env
                values[id(node)] = _branch_value(branch, env, values)
                return
            memo = {}
            other = deepcopy(env, memo)
            yield node.then, env
            first = _branch_value(node.then, env, values)
            yield node.other, other
            second = _branch_value(node.other, other, values)
            _join((env, other))
            if marker := _template_kind(first, second):
                values[id(node)] = marker
                return
            if isinstance(first, (int, str)):
                same = type(first) is type(second) and first == second
            else:
                # Равенство содержимого двух разных запросов не означает общей ссылки.
                same = second is not None and memo.get(id(first)) is second
            values[id(node)] = first if same else None
        else:
            for child in children(node, node_type):
                yield child, env

    def expression(self, expr, env, *, convert=False):
        """Стек итераторов сохраняет порядок вычисления без рекурсии на длинных цепочках."""
        values = {}
        if expr is None:
            return values
        if convert:
            self.possible_failure(env)
        check_failure = bool(self.handlers) and not convert
        node_type = b.Node if isinstance(expr, b.Node) else c.Node
        stack = [(expr, env, None)]
        while stack:
            node, state, pending = stack.pop()
            if pending is None:
                if check_failure and isinstance(node, _MAY_RAISE):
                    self.possible_failure(state)
                    check_failure = False
                pending = self.operands(node, state, values, node_type)
            child = next(pending, None)
            if child is not None:
                stack.append((node, state, pending))
                stack.append((*child, None))
                continue
            if id(node) not in values:
                values[id(node)] = self.resolve(node, state, values)
            if isinstance(node, (b.Call, c.FuncCall, *_METHOD)):
                self.call_effects(node, state, values)
        return values

    def call_effects(self, n, env, values):
        global_call = isinstance(n, (b.Call, c.FuncCall)) and n.name.lower() not in self.own
        args = n.args
        keeps_keys = False
        if global_call:
            effects = global_argument_effects(n.name)
            if effects.preserves:
                return
            keeps_keys = effects.keeps_keys
            args = effects.affected(args)
        elif isinstance(n, _METHOD):
            obj = values.get(id(n.obj))
            key = _member(n)
            if (isinstance(obj, Query) and key in _SET_PARAMETER
                    or isinstance(obj, Parameters) and key in _INSERT):
                args = args[2:]  # Имя и значение — входные аргументы.
            elif isinstance(obj, Parameters) and key in (*_DELETE, "свойство", "property"):
                args = args[1:]  # У Свойство второй аргумент выходной.
        for arg in args:
            self.argument(arg, env, values, keeps_keys)
        if isinstance(n, (b.Call, c.FuncCall)) and n.name.lower() in ("выполнить", "execute", "вычислить", "eval"):
            self.finish_path(env)
            env.clear()
        # Вызов мог использовать параметры или изменить переданный объект до ошибки.
        self.possible_failure(env)

    def condition(self, cond, env, *, header=False):
        if env is None:
            return None, None
        if self.loops and not header:
            # Не проверяем на первом проходе ветку, доступную лишь после изменения счётчика.
            taken = _known_bool(cond, env)
            if taken is not None:
                self.expression(cond, env, convert=True)
                return (env, None) if taken else (None, env)
        found = _availability_test(cond, env, self.requirements) if self.lookup else None
        # Даже чтение переменной в заголовке может потребовать преобразования типа.
        literal = isinstance(cond, c.BoolLit) or isinstance(cond, b.Lit) and cond.kind in ("true", "false")
        self.expression(cond, env, convert=cond is not None and not literal)
        yes = deepcopy(env)
        if found:
            family = FAMILIES[found.folder]
            schema = self.lookup((family.ru.lower(), found.name))
            if schema is False or (schema and found.attribute and found.attribute not in schema[0]):
                branch = yes if found.positive else env
                for prefix in (family.ru, family.en):
                    table = prefix.lower(), found.name
                    attrs = branch.guards.get(table) or frozenset()
                    branch.guards[table] = None if schema is False else attrs | {found.attribute}
        return yes, env

    def loop(self, stmt, env):
        start = len(self.issues)
        first = first_iteration(stmt) if isinstance(stmt, c.Node) else None
        count = literal_iterations(stmt)
        forever = False
        each = isinstance(stmt, (b.ForEach, c.ForEachStmt))
        if isinstance(stmt, (c.RangeForStmt, c.CForStmt)) and stmt.init is not None:
            env = self.statement(stmt.init, env)
        if each:
            source = stmt.coll if isinstance(stmt, b.ForEach) else stmt.iterable
            rows = self.expression(source, env, convert=True).get(id(source))
            inside, rows = deepcopy((env, rows))
            if isinstance(rows, Result) and rows.kind == "table":
                # Коллекция вычисляется один раз. Переприсваивание строки не меняет источник.
                inside.objects[id(stmt)] = rows
        elif isinstance(stmt, (b.ForTo, c.RangeForStmt)):
            if isinstance(stmt, b.ForTo):
                self.expression(stmt.start, env, convert=True)
                env.bind(stmt.var.lower(), _scalar(stmt.start, env))
                begin, stop = _bsl_number(stmt.start), _bsl_number(stmt.stop)
                if begin is not None and stop is not None:
                    first = begin <= stop
                    count = numeric_iterations(begin, stop)
            self.expression(stmt.stop, env, convert=True)
            inside = deepcopy(env)
        else:
            cond = stmt.cond
            if first is None:
                first = _known_bool(cond, env)
            forever = (cond is None or isinstance(cond, c.BoolLit) and cond.value
                       or isinstance(cond, b.Lit) and cond.kind == "true")
            inside, env = self.condition(cond, env, header=True)

        if first is False:
            return env
        paths, after, count = self.loop_pass(stmt, inside, count)
        again = None
        if after is not None and isinstance(stmt, (b.While, c.WhileStmt, c.CForStmt)):
            again = _known_bool(stmt.cond, after)
            self.expression(stmt.cond, after, convert=stmt.cond is not None)
        mark = len(self.issues)
        proven = forever or count is not None or again is True and first is True
        if after is not None and self.repeating:
            # Вложенный цикл уже проверяли дважды. Один проход не доказывает
            # итог накопления строки, даже когда вход в тело гарантирован.
            for key in self.unstable_text.get(id(stmt), ()):
                value = after.get(key)
                if isinstance(value, Query):
                    value.forget_text()
                elif isinstance(value, str):
                    del after.scalars[key]
        elif after is not None and count != 1 and again is not False:
            # Один дополнительный проход независимо от границ и глубины вложенности.
            self.repeating = True
            repeat = deepcopy(after)
            if not proven:
                # Проход представляет и поздние итерации, например сборку каждой сотой порции.
                for key, value in after.scalars.items():
                    if type(value) is int and value != env.counter(key):
                        del repeat.scalars[key]
            more, second, remaining = self.loop_pass(stmt, repeat, count)
            if second is not None and isinstance(stmt, (b.While, c.WhileStmt, c.CForStmt)):
                self.expression(stmt.cond, second, convert=stmt.cond is not None)
            self.repeating = False
            paths.breaks.extend(more.breaks)
            known = _known_text(after) if self.loops else {}
            if remaining == 2 or second is None and (again is True or count is not None):
                # После первого прохода условие ещё истинно. Выйти можно лишь позже.
                after = second
            else:
                after = _join([after, second])
            if known:
                final = _known_text(after)
                self.unstable_text[id(stmt)] = {k for k in known if known[k] != final.get(k)}
        # Сам текст проверяем и в возможной ветке. Ошибки исполнения требуют доказанного повтора.
        seen = set()
        for i in range(start, len(self.issues)):
            issue = self.issues[i]
            if issue in seen or (i >= mark and not proven and issue and issue[2] in ("W801", "W802", "W803", "W805")):
                self.issues[i] = None
            seen.add(issue)
        if not self.loops:
            self.unstable_text.clear()
        exits = paths.exits(env, after, first=first, forever=forever)
        if each:
            for state in exits:
                if state is not None:
                    state.objects.pop(id(stmt), None)
        return _join(exits)

    def loop_pass(self, stmt, inside, count):
        counter = None
        if isinstance(stmt, (b.ForEach, c.ForEachStmt)):
            key = stmt.var.lower()
            rows = inside.objects.get(id(stmt))
            inside.bind(key, Result(rows.columns, "row") if rows else None)
        elif isinstance(stmt, (b.ForTo, c.RangeForStmt, c.CForStmt)):
            name = stmt.var if isinstance(stmt, b.ForTo) else loop_variable(stmt)
            if name:
                counter = name.lower()
                initial = inside.counter(counter)
        if count is None:
            for value in inside.objects.values():
                if isinstance(value, Query):
                    value.inherited_text = True
        paths = LoopPaths()
        self.loops.append(paths)
        end = self.block(stmt.body, inside)
        self.loops.pop()
        after = _join([end, *paths.continues])
        if after is not None:
            if counter and (initial is None or after.counter(counter) != initial):
                count = None
            if isinstance(stmt, c.CForStmt):
                if stmt.step is not None:
                    after = self.statement(stmt.step, after)
            elif counter and after.counter(counter) is not None:
                after.scalars[counter] += 1
        if counter and initial is not None:
            for state in paths.breaks:
                if state.counter(counter) == initial:
                    del state.scalars[counter]
        return paths, after, count

    def block(self, body, env):
        # Доказанная подстановка должна лежать на одном прямом пути с присваиванием.
        self.templates.clear()
        for stmt in body or ():
            if env is None:
                if not isinstance(stmt, b.Label):
                    continue
                env = QueryState()
            env = self.statement(stmt, env)
        self.templates.clear()
        return env

    def statement(self, stmt, env):
        if isinstance(stmt, (b.If, c.IfStmt)):
            return _join(branch_states(stmt, env, self.condition, self.block))
        if isinstance(stmt, c.PreprocIf):
            branches = [self.block(body, deepcopy(env)) for _, body in stmt.branches]
            if stmt.else_body is not None or not exhaustive([cond for cond, _ in stmt.branches]):
                branches.append(self.block(stmt.else_body, env))
            return _join(branches)
        if isinstance(stmt, (b.Try, c.TryStmt)):
            self.handlers.append(None)
            end = self.block(stmt.body, env)
            failed = self.handlers.pop()
            # Повторный выброс уже относится к внешней Попытке.
            if failed is None:
                return end
            return _join([end, self.block(stmt.handler, failed)])
        if isinstance(stmt, c.SwitchStmt):
            self.expression(stmt.expr, env)
            outs = []
            for labels, body in stmt.cases:
                prefixes = []
                for label in labels:
                    self.expression(label, env)
                    prefixes.append(deepcopy(env))
                outs.append(self.block(body, _join(prefixes)))
            return _join([*outs, self.block(stmt.default_body, env)])
        if isinstance(stmt, (*LOOPS, b.ForEach, b.ForTo, b.While)):
            return self.loop(stmt, env)
        if isinstance(stmt, (b.Break, c.BreakStmt, b.Continue, c.ContinueStmt)):
            if self.loops:
                paths = self.loops[-1]
                (paths.breaks if isinstance(stmt, (b.Break, c.BreakStmt)) else paths.continues).append(env)
            return None
        expr = stmt.value if isinstance(stmt, b.Assign) else stmt.expr if isinstance(stmt, c.AssignStmt) else stmt
        assignment = isinstance(stmt, _ASSIGN)
        target_values = None
        if assignment and not isinstance(stmt.target, _NAME):
            # У известного запроса запись строки в Текст не проверяет синтаксис запроса.
            if _text_owner(stmt.target, env) is None or self.handlers and _string(expr, env) is None:
                target_values = self.expression(stmt.target, env)
        test = _availability_test(expr, env, self.requirements) if assignment and self.lookup else None
        values = self.expression(expr, env)
        if assignment:
            if test:
                values[id(expr)] = test
            if target_values is not None:
                values.update(target_values)
                self.possible_failure(env)
            self.assign(stmt.target, expr, env, values)
        elif isinstance(stmt, c.AugAssign):
            query = _text_owner(stmt.target, env)
            if stmt.op == "+" and query is not None:
                self.set_text(query, stmt.expr, env, values, append=True)
            elif (not isinstance(stmt.target, c.VarRef) or stmt.op == "+"
                  or stmt.op == "-" and env.counter(stmt.target.name.lower()) is not None):
                self.assign(stmt.target, stmt, env, values)
            else:
                self.forget(stmt.target, env)
        elif isinstance(stmt, (b.Raise, c.ThrowStmt)) and self.handlers:
            self.possible_failure(env)
            return None
        elif isinstance(stmt, (b.Return, c.ReturnStmt, b.Raise, c.ThrowStmt)):
            self.finish_path(env)
            return None
        elif isinstance(stmt, (b.Execute, b.Pre, b.Goto, b.Label)):
            self.finish_path(env)
            env.clear()
            if isinstance(stmt, b.Execute):
                self.possible_failure(env)
        return env

    @staticmethod
    def forget(node, env):
        value = env.get(node.name.lower())
        env.bind(node.name.lower(), None)
        if isinstance(value, Query):
            value.forget_text()
            value.parameters.reset(unknown=True)
        if isinstance(value, ManagerOwner):
            value = value.manager
        if isinstance(value, TempTables):
            # Все пользователи менеджера видят изменения его таблиц.
            value.reset(unknown=True)


def query_issues(module, context=None, style=False):
    if isinstance(module, c.Module):
        methods, body = module.methods, module.body
    else:
        methods = [n for n in module if isinstance(n, b.MethodDecl)]
        body = [n for n in module if not isinstance(n, b.MethodDecl)]
    checks = Queries(context, style, methods)
    for method in methods:
        checks.finish_path(checks.block(method.body, QueryState()))
    checks.finish_path(checks.block(body, QueryState()))
    resolved = checks.completed_syntax - checks.confirmed_syntax
    return [issue for i, issue in enumerate(checks.issues) if issue is not None and i not in resolved]


def bsl_queries(toks, pre=(), *, context=None, style=False):
    try:
        return query_issues(b.parse_projected(toks, pre), context, style)
    except (b.BslError, RecursionError):
        return []
