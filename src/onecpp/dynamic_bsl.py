# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""BSL для Вычислить и Выполнить. Из дерева BSL строим узлы компилятора, минуя синтаксис 1C++."""

from __future__ import annotations

from dataclasses import dataclass

from . import bsl_parser as bsl
from . import nodes as ast
from . import preproc
from .ast_utils import check_placement
from .lexer import EXPRESSION_ONLY_CALLS, date_value
from .runtime import EmulatorLimit

_BINARY = {"И": "&&", "Или": "||", "=": "==", "<>": "!="}


# Эти два оператора существуют только в BSL фрагмента, вне грамматики 1C++.
@dataclass
class Label(ast.Node):
    name: str


@dataclass
class Goto(ast.Node):
    name: str


class _Directives:
    """В динамическом тексте все символы ложны, даже символы вызывающего модуля."""

    def __init__(self):
        self.active = True
        # Вид блока, видимость снаружи, была ли уже выбрана ветка.
        self.stack: list[tuple[str, bool, bool]] = []

    def __call__(self, token: bsl.Tok) -> bool:
        try:
            d = preproc.parse_bsl_directive(token.text, token.line, token.col)
        except preproc.ConditionDepthError as exc:
            raise EmulatorLimit(exc.message) from None
        if d.name.lower() in bsl.KEYWORDS:
            raise bsl.BslError("Ожидается имя области", token.line)
        if d.cond is not None:
            _check_symbols(d.cond, token.line)
        # В конце фрагмента 1С допускает незакрытые #Если и #Область.
        if d.kind in ("region", "if"):
            outer, taken = self.active, False
        else:
            if not self.stack:
                raise bsl.BslError("Нет начала блока препроцессора", token.line)
            kind, outer, taken = self.stack.pop()
            if (kind == "region") != (d.kind == "endregion") or (kind == "else" and d.kind != "endif"):
                raise bsl.BslError("Нарушена вложенность директив", token.line)

        if d.kind in ("endif", "endregion"):
            self.active = outer
        elif d.kind == "region":
            self.stack.append((d.kind, outer, False))
        else:
            match = not taken and (d.kind == "else" or preproc.evaluate(d.cond, ()))
            self.stack.append((d.kind, outer, taken or match))
            self.active = outer and match
        return self.active


def _check_symbols(cond, line):
    # Неизвестный идентификатор разрешён. Ключевое слово (например, Истина)
    # запрещено даже в правой части Или, до которой вычисление не дойдёт.
    if isinstance(cond, preproc.Sym):
        if cond.name.lower() in bsl.KEYWORDS:
            raise bsl.BslError("Ожидается символ препроцессора", line)
    elif isinstance(cond, preproc.Not):
        _check_symbols(cond.operand, line)
    else:
        _check_symbols(cond.left, line)
        _check_symbols(cond.right, line)


class _Parser(bsl.Parser):
    """Строгий разбор динамического фрагмента. Для анализа файлов BSL парсер допускает и ошибочные узлы."""

    def statement(self) -> bsl.Node:
        # B002 относится и к цепочке вызовов. Внутри выражения ?(…).Метод() разрешён.
        if self.is_op("?") or (self.cur().low in EXPRESSION_ONLY_CALLS and self.is_op("(", 1)):
            raise self.error("Встроенная функция допустима только в выражении")
        if self.is_op("("):
            raise self.error("Оператор не может начинаться со скобки")
        return super().statement()

    def check_assignment_target(self, start: bsl.Tok, target: bsl.Node) -> None:
        if not isinstance(target, (bsl.Name, bsl.Prop, bsl.Index)):
            raise self.error("Слева ожидается переменная, свойство или элемент", start)

    def raise_stmt(self) -> bsl.Raise:
        if not self.is_op("(", 1):
            return super().raise_stmt()
        # Скобки сразу после ВызватьИсключение открывают список аргументов даже при одном аргументе.
        start = self.eat()
        args = self.args()
        if not 1 <= len(args) <= 5:
            raise self.error("ВызватьИсключение ожидает от 1 до 5 аргументов", start)
        self.end_stmt()
        return bsl.Raise(None, args, line=start.line, end=self.last_end(start))

    def unary(self) -> bsl.Node:
        if (self.is_op("+") or self.is_op("-")) and (self.is_op("+", 1) or self.is_op("-", 1)):
            raise self.error("После унарного знака ожидается выражение", self.peek())
        return super().unary()

    def primary(self) -> bsl.Node:
        # После primary скобки в дереве уже неотличимы от их содержимого. Проверяем до postfix.
        grouped = self.is_op("(")
        if self.is_kw("new") and self.peek().kw is not None:
            raise self.error("После Новый ожидается имя типа", self.peek())
        node = super().primary()
        if self.is_op(".") or self.is_op("["):
            if grouped or isinstance(node, (bsl.Lit, bsl.New)):
                raise self.error("Недопустимое обращение к члену или элементу")
            if isinstance(node, bsl.Tern) and self.is_op("["):
                raise self.error("Индекс сразу после ?(…) недопустим")
        return node


def parse_fragment(text: str, *, execute: bool) -> ast.Module:
    """Разобрать весь текст до исполнения. Для Вычислить создаём единственный неявный возврат."""
    operation = "Выполнить" if execute else "Вычислить"
    if len(text) > 65536:
        raise EmulatorLimit(f"{operation}: длина текста больше 65536")
    tokens, _, _, marks = bsl.tokenize(text, directive=_Directives() if "#" in text else None)
    if marks or any(t.kind == "dir" for t in tokens):
        raise bsl.BslError("Недопустимая директива в динамическом тексте")
    if "#" in text:
        # Директива между двумя строковыми литералами мешает их склейке в лексере.
        tokens = [t for t in tokens if t.kind != "pre"]
    parser = _Parser(tokens)
    if execute:
        module = ast.Module([], [], _body(parser.parse_items()))
        check_placement(module)
        return module
    root = parser.expr()
    if parser.cur().kind != "eof":
        raise parser.error("После выражения остался текст")
    return ast.Module([], [], [ast.ReturnStmt(_expr(root), line=root.line)])


def _args(args: list[bsl.Node]) -> list[ast.Node]:
    # Пропуск передаёт умолчание вызываемого метода. Явное Неопределено передаёт значение.
    return [ast.SkippedArg(line=a.line) if isinstance(a, bsl.Skip) else _expr(a) for a in args]


def _expr(node: bsl.Node) -> ast.Node:
    line = node.line
    match node:
        case bsl.Name(name):
            return ast.VarRef(name, line=line, col=node.col)
        case bsl.Lit("num", text):
            return ast.NumberLit(text.removesuffix("."), line=line)
        case bsl.Lit("str", text):
            return ast.StringLit(text, line=line)
        case bsl.Lit("date", text):
            return ast.DateLit(text, date_value(text, line, 0), line=line)
        case bsl.Lit("true" | "false", _):
            return ast.BoolLit(node.kind == "true", line=line)
        case bsl.Lit("undef", _):
            return ast.UndefLit(line=line)
        case bsl.Lit("null", _):
            return ast.NullLit(line=line)
        case bsl.Un(op, operand):
            return ast.UnaryOp("!" if op == "Не" else op, _expr(operand), line=line)
        case bsl.Bin(op, left, right):
            return ast.BinOp(_expr(left), _BINARY.get(op, op), _expr(right), line=line)
        case bsl.Tern(cond, then, other):
            return ast.Ternary(_expr(cond), _expr(then), _expr(other), line=line)
        case bsl.New(None, args):
            if not args or len(args) > 2 or isinstance(args[0], bsl.Skip):
                raise bsl.BslError("Ожидается Новый(Тип, Параметры)", line)
            return ast.NewDynamic(_args(args), line=line)
        case bsl.New(name, args):
            return ast.NewObj(name, _args(args or []), line=line)
        case bsl.Call(name, args):
            return ast.FuncCall(name, _args(args), line=line, col=node.name_position[1])
        case bsl.Method(obj, name, args):
            return ast.MethodCall(_expr(obj), name, _args(args), line=line, col=node.name_position[1])
        case bsl.Prop(obj, name):
            return ast.PropAccess(_expr(obj), name, line=line, col=node.name_position[1])
        case bsl.Index(obj, index):
            return ast.IndexAccess(_expr(obj), _expr(index), line=line)
        case _:
            raise bsl.BslError("Ожидается выражение BSL", line)


def _body(items: list[bsl.Node]) -> list[ast.Node]:
    return [_stmt(s) for s in items]


def _stmt(node: bsl.Node) -> ast.Node:
    line = node.line
    match node:
        case bsl.Assign(target, value):
            return ast.AssignStmt(_expr(target), _expr(value), line=line)
        case bsl.CallStmt(expr):
            return ast.ExprStmt(_expr(expr), line=line)
        case bsl.Execute(expr):
            return ast.ExprStmt(ast.FuncCall("Выполнить", [_expr(expr)], line=line), line=line)
        case bsl.If(branches, other):
            arms = [(_expr(cond), _body(body)) for cond, body, _, _ in branches]
            return ast.IfStmt(arms, _body(other) if other is not None else None, line=line)
        case bsl.While(cond, body):
            return ast.WhileStmt(_expr(cond), _body(body), line=line)
        case bsl.ForEach(var, coll, body):
            return ast.ForEachStmt(var, _expr(coll), _body(body), var_position=node.var_position, line=line)
        case bsl.ForTo(var, start, stop, body):
            target = ast.VarRef(var, line=node.var_position[0], col=node.var_position[1])
            init = ast.AssignStmt(target, _expr(start), line=line)
            return ast.RangeForStmt(init, _expr(stop), _body(body), line=line)
        case bsl.Break():
            return ast.BreakStmt(line=line)
        case bsl.Continue():
            return ast.ContinueStmt(line=line)
        case bsl.Try(body, handler):
            return ast.TryStmt(_body(body), _body(handler), line=line)
        case bsl.Raise(expr, args):
            values = _args(args) if args is not None else None
            if values and isinstance(values[0], ast.SkippedArg):
                # В Выполнить пропуск текста даёт пустое описание. Raise требует здесь значение.
                values[0] = ast.StringLit("", line=values[0].line)
            return ast.ThrowStmt(_expr(expr) if expr is not None else None, values, line=line)
        case bsl.Goto(label):
            return Goto(label.lower(), line=line)
        case bsl.Label(label):
            return Label(label.lower(), line=line)
        case bsl.Handler():
            raise EmulatorLimit("Выполнить: ДобавитьОбработчик/УдалитьОбработчик")
        case _:
            # Возврат, объявления переменных и методов не входят в язык фрагмента.
            raise bsl.BslError("Недопустимый оператор во фрагменте Выполнить", line)
