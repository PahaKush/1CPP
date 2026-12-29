# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Модули и динамические фрагменты BSL для ВМ. Из дерева BSL строим узлы компилятора напрямую."""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import bsl_parser as bsl
from . import nodes as ast
from . import preproc
from .ast_utils import (
    COMPILE_DIRECTIVES,
    VAR_DIRECTIVES,
    check_placement,
    check_var_list,
    directive_key,
    directive_name,
)
from .errors import too_deep
from .lexer import EXPRESSION_ONLY_CALLS, date_value
from .parser import method_docs
from .runtime import EmulatorLimit, utf16_length

_BINARY = {"И": "&&", "Или": "||", "=": "==", "<>": "!="}
_MAX_FRAGMENT_UNITS = 65_536


# Эти два оператора существуют только в BSL фрагмента, вне грамматики 1C++.
@dataclass
class Label(ast.Node):
    name: str


@dataclass
class Goto(ast.Node):
    name: str


class _Directives:
    """В динамическом тексте все символы ложны. В модуле сохраняем ветки для каждого вида."""

    def __init__(self, *, module=False):
        self.module = module
        self.active = True
        self.stack: list[tuple[preproc.Block | preproc.Region, bool, bool]] = []

    def __call__(self, token: bsl.Tok | bsl.Pre) -> bool:
        self._advance(token)
        return self.active

    def _advance(self, token):
        try:
            d = preproc.parse_bsl_directive(token.text, token.line, token.col, unknown_false=not self.module)
        except preproc.ConditionDepthError as exc:
            raise EmulatorLimit(exc.message, token.line if self.module else 0) from None
        if d.name.lower() in bsl.KEYWORDS:
            raise bsl.BslError("Ожидается имя области", token.line)
        if d.cond is not None:
            _check_symbols(d.cond, token.line)
        if d.kind in ("region", "if"):
            outer, taken = self.active, False
            block = preproc.Region(d.name, token.line) if d.kind == "region" else preproc.Block(line=token.line)
        else:
            if not self.stack:
                raise bsl.BslError("Нет начала блока препроцессора", token.line)
            block, outer, taken = self.stack.pop()
            if isinstance(block, preproc.Region) != (d.kind == "endregion") or (
                    isinstance(block, preproc.Block) and block.has_else and d.kind != "endif"):
                raise bsl.BslError("Нарушена вложенность директив", token.line)

        if d.kind in ("endif", "endregion"):
            block.end_line = token.line
            self.active = outer
        elif d.kind == "region":
            self.stack.append((block, outer, False))
        else:
            if d.kind != "if":
                block.branch_lines.append(token.line)
            if d.kind == "else":
                block.has_else = True
            else:
                block.conds.append(d.cond)
            match = not self.module and not taken and (d.kind == "else" or preproc.evaluate(d.cond, ()))
            self.stack.append((block, outer, taken or match))
            self.active = outer and match
        return d, block

    def items(self, nodes, body):
        parents = []
        for node in nodes:
            if not isinstance(node, bsl.Pre):
                yield node, body
                continue
            d, block = self._advance(node)
            if d.kind == "if":
                parents.append((body, ast.PreprocIf([], None, line=node.line, col=node.col)))
            if d.kind in ("if", "elif"):
                body = []
                parents[-1][1].branches.append((d.cond, body))
            elif d.kind == "else":
                body = []
                parents[-1][1].else_body = body
            elif d.kind == "endif":
                body, branch = parents.pop()
                # У объявлений уже есть nest. Пустое условие не начинает тело модуля.
                if branch.else_body or any(stmts for _, stmts in branch.branches):
                    branch.ends = (*block.branch_lines, block.end_line)
                    body.append(branch)
        # Незакрытый блок допустим только в динамическом фрагменте.
        if self.stack:
            block = self.stack[-1][0]
            end = "#КонецОбласти" if isinstance(block, preproc.Region) else "#КонецЕсли"
            raise bsl.BslError(f"В этом блоке ожидается {end}", block.line)

    def nest(self):
        return tuple((b, len(b.branch_lines) if isinstance(b, preproc.Block) else 0) for b, _, _ in self.stack)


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
    """Строгий разбор для исполнения. Для анализа файлов BSL парсер допускает и ошибочные узлы."""

    def statement(self) -> bsl.Node:
        # B002 относится и к цепочке вызовов. Внутри выражения ?(…).Метод() разрешён.
        if self.is_op("?") or (self.cur().low in EXPRESSION_ONLY_CALLS and self.is_op("(", 1)):
            raise self.error("Встроенная функция допустима только в выражении")
        if self.is_op("("):
            raise self.error("Оператор не может начинаться со скобки")
        col = self.cur().col
        node = super().statement()
        node.col = col
        return node

    def check_assignment_target(self, start: bsl.Tok, target: bsl.Node) -> None:
        if not isinstance(target, (bsl.Name, bsl.Prop, bsl.Index)):
            raise self.error("Слева ожидается переменная, свойство или элемент", start)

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


class _ModuleParser(_Parser):
    def statement(self):
        t = self.cur()
        if t.kind == "label" or t.kw == "goto":
            raise EmulatorLimit("Метки и Перейти в модуле BSL не поддерживаются ВМ", t.line)
        if t.kw in ("addhandler", "removehandler"):
            raise EmulatorLimit(f"{t.text} требует событий платформы", t.line)
        return super().statement()

    def check_default_sign(self, t):
        super().check_default_sign(t)
        if t.kind != "num":
            raise EmulatorLimit("Знак в значении параметра поддерживается только перед числом", t.line)


def _declaration_side(node):
    if not node.directives:
        return None, 0
    if len(node.directives) > 1:
        raise bsl.BslError("Несколько директив перед объявлением", node.directives[1][1])
    text, line = node.directives[0]
    key = directive_name(text)
    if key not in COMPILE_DIRECTIVES:
        raise EmulatorLimit(f"Аннотация {text.partition('(')[0]} не поддерживается ВМ", line)
    if "(" in text and not re.fullmatch(r"&\w+\s*\(\s*\)", re.sub(r"//[^\n]*", "", text)):
        raise bsl.BslError("Директива компиляции не принимает аргументы", line)
    if isinstance(node, bsl.Var) and directive_key(key) not in VAR_DIRECTIVES:
        raise bsl.BslError("Перед Перем допустимы только &НаКлиенте и &НаСервере", line)
    return COMPILE_DIRECTIVES[key], line


def _variable(node, *, local=False):
    check_var_list(node.names, node.name_positions, bsl.BslError)
    if local and any(export for _, export in node.names):
        raise bsl.BslError("Экспорт допустим только у переменных модуля", node.line)
    return ast.VarDecl(node.names, name_positions=node.name_positions, line=node.line, col=node.name_positions[0][1])


def _method(node):
    params, seen = [], set()
    for p in node.params:
        if p.name.lower() in seen:
            raise bsl.BslError(f"Параметр {p.name} объявлен дважды", *p.name_position)
        seen.add(p.name.lower())
        default = _expr(p.default) if p.default is not None else None
        params.append(ast.Param(p.name, p.by_val, default, line=p.line, col=p.name_position[1],
                                name_position=p.name_position))
    body = []
    for s, target in _Directives(module=True).items(node.body, body):
        target.append(_variable(s, local=True) if isinstance(s, bsl.Var) else _stmt(s))
    return ast.FuncDecl(node.is_func, node.name, params, body, export=node.export, is_async=node.is_async,
                        line=node.line, col=node.col, name_position=node.name_position)


def parse_module(text: str) -> ast.Module:
    """Модуль BSL. Символы для веток тела выбирают анализатор и компилятор байт-кода."""
    source = bsl.parse(text, parser=_ModuleParser)
    if source.marked_strings:
        raise EmulatorLimit("Метки расширения в строке BSL не поддерживаются ВМ", source.marked_strings[0])
    module = ast.Module([], [], [])
    directives = _Directives(module=True)
    try:
        for node, target in directives.items(source.items, module.body):
            if not isinstance(node, (bsl.MethodDecl, bsl.Var)):
                target.append(_stmt(node))
                continue
            if module.body or target:
                raise bsl.BslError("Объявления должны предшествовать телу модуля", node.line)
            if isinstance(node, bsl.Var):
                if module.methods:
                    raise bsl.BslError("Перем модуля должна предшествовать методам", node.line)
                decl = _variable(node)
                module.variables.append(decl)
            else:
                decl = _method(node)
                module.methods.append(decl)
            decl.nest = directives.nest()
            decl.directive, decl.directive_line = _declaration_side(node)
            if decl.directive_line and isinstance(decl, ast.FuncDecl):
                decl.directive_col = source.lines[decl.directive_line - 1].find("&") + 1
                decl.head_line = decl.directive_line
    except RecursionError:
        raise too_deep() from None
    method_docs(module, [(c.line, c.col, c.text) for c in source.comments], "\n".join(source.lines))
    check_placement(module)
    return module


def parse_fragment(text: str, *, execute: bool) -> ast.Module:
    """Лимит в единицах UTF-16 относится ко всему исходному тексту до разбора и отбора веток."""
    # Уточняем длину, только если результат зависит от числа символов вне BMP.
    size = len(text)
    if _MAX_FRAGMENT_UNITS // 2 < size <= _MAX_FRAGMENT_UNITS:
        size = utf16_length(text)
    if size > _MAX_FRAGMENT_UNITS:
        operation = "Выполнить" if execute else "Вычислить"
        raise EmulatorLimit(f"{operation}: длина текста больше {_MAX_FRAGMENT_UNITS} единиц UTF-16")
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
        case bsl.Await(operand):
            return ast.AwaitExpr(_expr(operand), line=line)
        case bsl.New(None, args):
            return ast.NewDynamic(_args(args), line=line)
        case bsl.New(name, args):
            return ast.NewObj(name, _args(args or []), line=line, col=node.name_position[1],
                              name_position=node.name_position)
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
    if not any(isinstance(s, bsl.Pre) for s in items):
        return [_stmt(s) for s in items]
    body = []
    for s, target in _Directives(module=True).items(items, body):
        target.append(_stmt(s))
    return body


def _stmt(node: bsl.Node) -> ast.Node:
    line = node.line
    match node:
        case bsl.Assign(target, value):
            return ast.AssignStmt(_expr(target), _expr(value), line=line, col=node.col)
        case bsl.CallStmt(expr):
            return ast.ExprStmt(_expr(expr), line=line, col=node.col)
        case bsl.Execute(expr):
            return ast.ExprStmt(ast.FuncCall("Выполнить", [_expr(expr)], line=line, col=node.col), line=line, col=node.col)
        case bsl.If(branches, other):
            arms = [(_expr(cond), _body(body)) for cond, body, _, _ in branches]
            return ast.IfStmt(arms, _body(other) if other is not None else None, line=line, col=node.col)
        case bsl.While(cond, body):
            return ast.WhileStmt(_expr(cond), _body(body), line=line, col=node.col)
        case bsl.ForEach(var, coll, body):
            return ast.ForEachStmt(var, _expr(coll), _body(body), var_position=node.var_position, line=line, col=node.col)
        case bsl.ForTo(var, start, stop, body):
            target = ast.VarRef(var, line=node.var_position[0], col=node.var_position[1])
            init = ast.AssignStmt(target, _expr(start), line=line, col=node.col)
            return ast.RangeForStmt(init, _expr(stop), _body(body), line=line, col=node.col)
        case bsl.Break():
            return ast.BreakStmt(line=line, col=node.col)
        case bsl.Continue():
            return ast.ContinueStmt(line=line, col=node.col)
        case bsl.Return(expr):
            return ast.ReturnStmt(_expr(expr) if expr is not None else None, line=line, col=node.col)
        case bsl.Try(body, handler):
            return ast.TryStmt(_body(body), _body(handler), line=line, col=node.col)
        case bsl.Raise(expr):
            args = node.args_with_message()
            values = _args(args) if args is not None else None
            return ast.ThrowStmt(_expr(expr) if expr is not None else None, values, line=line, col=node.col)
        case bsl.Goto(label):
            return Goto(label.lower(), line=line, col=node.col)
        case bsl.Label(label):
            return Label(label.lower(), line=line, col=node.col)
        case bsl.Handler():
            raise EmulatorLimit("Выполнить: ДобавитьОбработчик/УдалитьОбработчик")
        case _:
            # Объявления переменных и методов не входят в язык фрагмента.
            raise bsl.BslError("Недопустимый оператор во фрагменте Выполнить", line)
