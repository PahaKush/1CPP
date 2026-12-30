# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Синтаксический анализатор 1C++: токены -> дерево (Module).

Приоритеты (от слабого к сильному):
тернарный ?: -> || -> && -> сравнения -> + - -> * / % -> унарные ! - + -> постфикс . [] ()

Унарное отрицание (! и Не) связывает сильнее сравнения, как в C. Транспилятор
расставляет скобки так, чтобы в 1С смысл не поменялся.
"""

from __future__ import annotations

import re

from .ast_utils import (
    COMPILE_DIRECTIVES,
    VAR_DIRECTIVES,
    check_placement,
    check_var_list,
    directive_key,
    has_statements,
)
from .errors import DYNAMIC_NEW_ARGS, CompileError, line_col, line_locator, raise_arity_error, too_deep
from .lexer import (
    ASYNC_WORDS,
    AWAIT_WORDS,
    EXECUTE_WORDS,
    KEYWORDS,
    RESERVED_1C,
    RESERVED_TYPE_NAMES,
    Token,
    _tokenize,
    normalize_source,
    token_end,
)
from .lexer import RESERVED_PREFIX as RESERVED_PREFIX
from .nodes import (
    LITERALS,
    LVALUES,
    TEST_HOOKS,
    ArrayLit,
    AssignStmt,
    AugAssign,
    AwaitExpr,
    BinOp,
    BoolLit,
    BreakStmt,
    CForStmt,
    ContinueStmt,
    DateLit,
    ExprStmt,
    ForEachStmt,
    FuncCall,
    FuncDecl,
    IfStmt,
    IndexAccess,
    InterpString,
    MethodCall,
    Module,
    NewDynamic,
    NewObj,
    Node,
    NullLit,
    NumberLit,
    Param,
    PreprocIf,
    PropAccess,
    RangeForStmt,
    RegionMark,
    ReturnStmt,
    SkippedArg,
    StringLit,
    StructLit,
    SwitchStmt,
    Ternary,
    TestMark,
    ThrowStmt,
    TryStmt,
    UnaryOp,
    UndefLit,
    VarDecl,
    VarRef,
    WhileStmt,
)
from .platform_data import EDIT_ANNOTATIONS, EXTENSION_ANNOTATIONS
from .preproc import BRANCH_KINDS, Block, Region

# &Устарела и &Deprecated -> слово в первой строке описания метода в BSL
DEPRECATED_WORDS = {"устарела": "Устарела", "deprecated": "Deprecated"}
TEST_MARKS = {"тест", "тег", "параметры", "ожидается", "пропустить"}
CMP_TOKENS = {"OP_EQ": "==", "OP_NEQ": "!=", "OP_GTE": ">=", "OP_LTE": "<="}
MIXED_PREPROC = ("В одном #Если нельзя смешивать объявления и операторы тела модуля. "
                 "Вынесите операторы в отдельный #Если после объявлений")
MIXED_REGION = "В #Область нельзя смешивать объявления и операторы тела модуля. Разнесите их по разным областям"
KEYWORD_TYPES = frozenset(KEYWORDS.values())
# Выбор и Кейс в остальных позициях остаются обычными именами.
SOFT_KEYWORDS = frozenset({"SWITCH", "CASE"})
# Перед границей блока или директивой у голого Возврат / ВызватьИсключение пропущен разделитель.
STMT_END = frozenset({"SEMI", "RBRACE", "EOF", "PREPROC"})
UNMATCHED_REGION = ("#КонецОбласти без #Область в этом блоке: область должна начинаться и кончаться в "
                    "одном блоке { … } (и в одной ветке #Если)")
# С чего начинается операнд Ждать. Вне async fn Ждать — имя, как в 1С; внутри — только оператор (check_await_names)
EXPR_START = frozenset({"NUMBER", "STRING", "ISTRING", "DATE", "IDENT", "TRUE", "FALSE", "UNDEF", "NULL", "NEW",
                        "LPAREN", "LBRACE", "OP_NOT", *SOFT_KEYWORDS})


def check_regions(stmts: list) -> None:
    """#Область и #КонецОбласти между операторами — парами в одном блоке: область не начинается в одной ветке Если
    (или #Если) и не кончается в другой."""
    stack: list[RegionMark] = []
    for s in stmts:
        if isinstance(s, RegionMark):
            if s.name is not None:
                stack.append(s)
            elif not stack:
                raise CompileError(UNMATCHED_REGION, s.line, s.col)
            else:
                stack.pop()
    if stack:
        s = stack[-1]
        raise CompileError(f"#Область {s.name} не закрыта в этом блоке: #КонецОбласти должен стоять в том же блоке "
                           f"{{ … }} (и в той же ветке #Если)", s.line, s.col)


class Parser:
    def __init__(self, tokens: list[Token], code: str = "", comments: list | None = None, *, normalized=False):
        self.tokens = tokens
        self.pos = 0
        self.code = code if normalized else normalize_source(code)
        self._positions = None
        self.comments = comments  # комментарии из выражений внутри $"…{}" (для «// 1cpp-ignore»)
        self.in_method = False
        self.in_async = False
        self.last_end = 0  # строка «}» последнего разобранного блока (Node.ends)

    # ---------- служебное ----------

    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        return self.tokens[min(self.pos + offset, len(self.tokens) - 1)]

    def error(self, message: str, tok: Token | None = None) -> CompileError:
        tok = tok or self.cur()
        return CompileError(message, tok.line, tok.col)

    def eat(self, expected: str | None = None, what: str | None = None) -> Token:
        tok = self.cur()
        if expected and tok.type != expected:
            got = "конец текста" if tok.type == "EOF" else f"'{tok.value}'"
            raise self.error(f"Ожидалось {what or expected}, получено {got}")
        self.pos += 1
        return tok

    def at(self, node: Node, tok: Token) -> Node:
        node.line, node.col = tok.line, tok.col
        return node

    def ident(self, what: str = "имя") -> Token:
        tok = self.eat() if self.cur().type in SOFT_KEYWORDS else self.eat("IDENT", what)
        if tok.value.lower().startswith(RESERVED_PREFIX):
            raise self.error(f"Имена с префиксом {RESERVED_PREFIX} зарезервированы компилятором", tok)
        if tok.value.lower() in RESERVED_1C:
            # в BSL такое имя 1С не скомпилирует (lexer.RESERVED_1C)
            raise self.error(f"{tok.value} — ключевое слово 1С, именем оно быть не может (1С такой модуль не компилирует)", tok)
        return tok

    def member(self, what: str) -> Token:
        tok = self.cur()
        # Вид токена — ключевое слово, а не только текст: строковый литерал с текстом ключевого слова
        # (С."Если", {"Если": 1}) иначе прошёл бы как имя и ушёл в BSL как С.Если
        if tok.type in KEYWORD_TYPES and isinstance(tok.value, str) and tok.value.lower() in KEYWORDS:
            self.pos += 1
            return tok
        return self.eat("IDENT", what)

    def end_stmt(self) -> None:
        if self.cur().type != "SEMI":
            message = "После простого оператора требуется «;». Перенос строки не завершает оператор."
            if self.code:
                # Указать место вставки перед комментарием, даже если следующий токен на другой строке.
                end = token_end(self.code, self.tokens[self.pos - 1])
                raise CompileError(message, *line_col(self.code, end))
            raise self.error(message)
        self.eat()

    # ---------- модуль ----------

    def parse_module(self) -> Module:
        variables: list[VarDecl] = []
        methods: list[FuncDecl] = []
        body: list[Node] = []
        self.markers: list = []
        while self.cur().type != "EOF":
            self.module_item(variables, methods, body, ())
        check_regions(body)
        module = Module(variables, methods, body, markers=self.markers)
        check_placement(module)
        return module

    def is_method_start(self, offset: int = 0) -> bool:
        k = offset + 1 if self.peek(offset).type == "EXPORT" else offset
        if self.is_async_word(k):
            k += 1
        t = self.peek(k).type
        return t in ("FUNC", "PROC") or (k == offset and t == "ANNOTATION")

    def is_async_word(self, offset: int = 0) -> bool:
        """async / Асинх перед fn, proc, Функция, Процедура (в 1С это не ключевое слово: Асинх — и имя)."""
        tok = self.peek(offset)
        return (tok.type == "IDENT" and tok.value.lower() in ASYNC_WORDS
                and self.peek(offset + 1).type in ("FUNC", "PROC"))

    def switch_ahead(self) -> bool:
        """Выбор (Х) { — оператор; иначе Выбор — имя: Выбор = …, Выбор.Значение, Выбор(Х);."""
        if self.peek().type != "LPAREN":
            return False
        depth, k = 0, 1
        while True:
            t = self.peek(k).type
            if t == "EOF":
                return False
            if t in ("LPAREN", "LBRACK", "LBRACE"):
                depth += 1
            elif t in ("RPAREN", "RBRACK", "RBRACE"):
                depth -= 1
                if depth == 0:
                    return self.peek(k + 1).type == "LBRACE"
            k += 1

    def module_item(self, variables: list, methods: list, body: list, guard: tuple) -> None:
        """Одно объявление модуля; guard — ветки #Если и области #Область, внутри которых оно стоит, снаружи внутрь
        (FuncDecl.nest; без областей — FuncDecl.preproc)."""
        tok = self.cur()
        t = tok.type
        if t == "SEMI":
            self.eat()  # пустой оператор — «};» после метода (см. parse_block)
            return
        if t == "PREPROC":
            kind = tok.value.kind
            if kind in BRANCH_KINDS:
                raise self.error(f"{tok.value.word} без #Если", tok)
            if kind == "endregion":
                if guard:
                    raise self.error("#КонецОбласти здесь закрыл бы область, открытую снаружи #Если: области и #Если "
                                     "вокруг методов должны быть вложены, а не пересекаться", tok)
                raise self.error(UNMATCHED_REGION, tok)
            if guard or self.preproc_holds_methods(any(not isinstance(s, RegionMark) for s in body)):
                if kind == "region":
                    self.parse_region_methods(variables, methods, body, guard)
                else:
                    self.parse_preproc_methods(variables, methods, body, guard)
            elif kind == "region":
                self.parse_body_region(body)
            else:
                body.append(self.parse_preproc_stmt())
            return
        directive = None
        if t == "ANNOTATION" and tok.value[1:].lower() in COMPILE_DIRECTIVES and self.peek().type == "VAR":
            if directive_key(tok.value[1:]) not in VAR_DIRECTIVES:
                why = ("1С: «Данный модуль может содержать только определения процедур и функций»"
                       if directive_key(tok.value[1:]).endswith("безконтекста") else
                       "1С её примет, но такую переменную не видят ни клиентские, ни серверные методы")
                raise self.error(f"{tok.value} у Перем: переменная модуля формы — &НаКлиенте или &НаСервере ({why})",
                                 tok)
            self.eat()
            directive, t = COMPILE_DIRECTIVES[tok.value[1:].lower()], "VAR"
        if t == "VAR":
            v = self.parse_var_decl(module_level=True)
            v.comment_end = self.last_comment_line()
            v.nest, v.directive = guard, directive
            if directive:
                v.directive_line = tok.line
            variables.append(v)
        elif self.is_method_start():
            m = self.parse_annotated_method() if t == "ANNOTATION" else self.parse_func_decl()
            m.comment_end = self.last_comment_line()
            m.nest = guard
            methods.append(m)
        elif guard:
            raise self.error(MIXED_REGION if isinstance(guard[-1][0], Region) else MIXED_PREPROC, tok)
        else:
            body.append(self.parse_stmt())

    def last_comment_line(self) -> int:
        """Если после объявления на той же строке есть код, хвост принадлежит ему."""
        line = self.tokens[self.pos - 1].line
        k = 0
        while self.peek(k).line == line and self.peek(k).type == "SEMI":
            k += 1
        return line - 1 if self.peek(k).line == line and self.peek(k).type != "EOF" else line

    def parse_region_methods(self, variables: list, methods: list, body: list, guard: tuple) -> None:
        """#Область Имя … #КонецОбласти вокруг методов (и Перем) модуля."""
        start = self.eat("PREPROC")
        region = Region(start.value.name, start.line)
        nest = (*guard, (region, 0))
        before = len(methods) + len(variables) + len(self.markers)
        while not (self.cur().type == "PREPROC" and self.cur().value.kind == "endregion"):
            c = self.cur()
            if c.type == "EOF":
                raise self.error(f"#Область {start.value.name} из строки {start.line} не закрыта: ожидался "
                                 f"#КонецОбласти", start)
            if c.type == "PREPROC" and c.value.kind in BRANCH_KINDS:
                raise self.error(f"{c.value.word} внутри #Область {start.value.name}, а #Если — снаружи: области и "
                                 f"#Если вокруг методов должны быть вложены, а не пересекаться", c)
            self.module_item(variables, methods, body, nest)
        end = self.eat()
        region.end_line = end.line
        if len(methods) + len(variables) + len(self.markers) == before:  # пустая область — сохранить в BSL на своём месте
            self.markers.append((len(methods), nest))

    def preproc_holds_methods(self, body_started: bool = False) -> bool:
        """Первый содержательный элемент определяет вид блока. Пустые блоки сохраняют позицию."""
        depth = 1
        k = 1
        while (tok := self.peek(k)).type in ("PREPROC", "SEMI"):
            if tok.type == "PREPROC":
                if tok.value.kind in ("if", "region"):
                    depth += 1
                elif tok.value.kind in ("endif", "endregion"):
                    depth -= 1
                    if not depth:
                        return not body_started
            k += 1
        return self.is_method_start(k) or tok.type == "VAR" or (tok.type == "EOF" and not body_started)

    def parse_body_region(self, body: list) -> None:
        """После первого оператора вся область относится к телу. Внутри выражений ключи могут называться Функция."""
        depth = 0
        while self.cur().type != "EOF":
            if self.cur().type == "SEMI":
                self.eat()
                continue
            stmt = self.parse_stmt(MIXED_REGION)
            body.append(stmt)
            if isinstance(stmt, RegionMark):
                depth += 1 if stmt.name is not None else -1
                if not depth:
                    return
        # Незакрытый блок обнаружит общая проверка check_regions.

    def parse_preproc_methods(self, variables: list, methods: list, body: list, guard: tuple) -> None:
        start = self.eat("PREPROC")
        block = Block([start.value.cond], False, start.line)
        index = 0
        before = len(methods) + len(variables)
        before_markers = len(self.markers)
        while True:
            while not (self.cur().type == "PREPROC" and self.cur().value.kind in BRANCH_KINDS):
                if self.cur().type == "EOF":
                    raise self.error(f"#Если из строки {start.line} не закрыт: ожидался #КонецЕсли", start)
                self.module_item(variables, methods, body, (*guard, (block, index)))
            d = self.eat()
            if d.value.kind == "endif":
                block.end_line = d.line
                if len(methods) + len(variables) == before and len(self.markers) == before_markers:
                    # Иначе начало блока уже встретится на пути к методу, переменной или вложенной пустой области.
                    self.markers.append((len(methods), (*guard, (block, 0))))
                return
            if block.has_else:
                raise self.error(f"{d.value.word} после #Иначе", d)
            block.branch_lines.append(d.line)
            if d.value.kind == "elif":
                block.conds.append(d.value.cond)
            else:
                block.has_else = True
            index += 1

    def parse_preproc_stmt(self) -> PreprocIf:
        start = self.eat("PREPROC")
        branches: list = []
        else_body = None
        cond = start.value.cond
        in_else = False
        ends: list[int] = []  # строки #ИначеЕсли / #Иначе / #КонецЕсли — где кончается каждая ветка
        while True:
            stmts: list[Node] = []
            while True:
                c = self.cur()
                if c.type == "EOF":
                    raise self.error(f"#Если из строки {start.line} не закрыт: ожидался #КонецЕсли", start)
                if c.type == "PREPROC" and c.value.kind in BRANCH_KINDS:
                    break
                if c.type == "RBRACE":
                    raise self.error(f"}} внутри ветки #Если из строки {start.line}: блок {{ … }} должен целиком "
                                     f"стоять в одной ветке — закройте его до #Иначе или #КонецЕсли", c)
                if c.type == "SEMI":
                    self.eat()
                    continue
                if c.type == "VAR" and self.in_method:
                    raise self.error("Перем под #Если в методе недопустима. Объявите её в начале метода "
                                     "или поместите в ветки целые методы", c)
                stmts.append(self.parse_stmt(None if self.in_method else MIXED_PREPROC))
            check_regions(stmts)
            d = self.eat()
            ends.append(d.line)
            if in_else:
                else_body = stmts
            else:
                branches.append((cond, stmts))
            if d.value.kind == "endif":
                break
            if in_else:
                raise self.error(f"{d.value.word} после #Иначе", d)
            if d.value.kind == "elif":
                cond = d.value.cond
            else:
                in_else = True
        node = self.at(PreprocIf(branches, else_body), start)
        node.ends = tuple(ends)
        return node

    def parse_program(self) -> list[Node]:
        """Возвращает плоский список узлов верхнего уровня."""
        m = self.parse_module()
        return [*m.variables, *m.methods, *m.body]

    def parse_var_decl(self, module_level: bool) -> VarDecl:
        tok = self.eat("VAR")
        names = []
        positions = []
        while True:
            name = self.ident("имя переменной")
            positions.append((name.line, name.col))
            export = False
            if self.cur().type == "EXPORT":
                if not module_level:
                    raise self.error("Экспорт допустим только у переменных модуля")
                self.eat()
                export = True
            names.append((name.value, export))
            if self.cur().type != "COMMA":
                break
            self.eat()
        check_var_list(names, positions)
        self.end_stmt()
        return self.at(VarDecl(names, name_positions=tuple(positions)), tok)

    def annotation_name(self, tok: Token) -> str:
        name = tok.value[1:]
        key = name.lower()
        if (key not in COMPILE_DIRECTIVES and key not in EXTENSION_ANNOTATIONS
                and key not in DEPRECATED_WORDS and key not in TEST_MARKS):
            raise self.error(f"Неизвестная аннотация {tok.value}: 1C++ знает &Устарела (&Deprecated), "
                             "&Перед, &После, &Вместо, тестовые аннотации и директивы компиляции", tok)
        return name

    def test_literal(self) -> Node:
        tok = self.cur()
        if tok.type == "LBRACK":
            return self.array_literal(self.test_literal)
        if tok.type == "OP" and tok.value in "+-":
            self.eat()
            return self.at(NumberLit(tok.value + self.eat("NUMBER", "число").value), tok)
        if tok.type not in ("NUMBER", "DATE", "STRING", "TRUE", "FALSE", "UNDEF", "NULL"):
            raise self.error("В аннотации теста допустимы только литералы и массивы")
        return self.parse_primary()

    def test_mark(self, tok: Token) -> TestMark:
        kind = tok.value[1:].lower()
        label, value = "", None
        if kind == "тест":
            if self.cur().type == "LPAREN":
                raise self.error("&Тест указывается без скобок")
        else:
            self.eat("LPAREN", "(")
            if kind != "ожидается":
                text = self.eat("STRING", "строка в кавычках")
                label = text.value.strip()
                if not label or "\n" in label:
                    raise self.error(f"{tok.value}: нужна непустая строка без переносов", text)
            if kind == "параметры":
                self.eat("COMMA", ",")
                value = self.array_literal(self.test_literal)
            elif kind == "ожидается":
                value = self.test_literal()
            self.eat("RPAREN", ")")
        return TestMark(kind, tok.line, tok.col, label, value)

    def parse_annotated_method(self) -> FuncDecl:
        """Директива компиляции и аннотации перед методом."""
        head = self.cur()
        tests = []
        seen = set()
        deprecated = None
        mark = None
        mark_end = (0, 0)
        text_line = 0
        extension = None
        extension_line = extension_col = 0
        directive = None
        duplicate = None
        directive_line = directive_col = 0
        word = "Устарела"
        while self.cur().type == "ANNOTATION":
            tok = self.eat()
            name = self.annotation_name(tok)
            if name.lower() in TEST_MARKS:
                annotation = self.test_mark(tok)
                key = annotation.kind, annotation.label.casefold() if annotation.kind in ("тег", "параметры") else ""
                if key in seen:
                    raise self.error(f"Повторная аннотация {tok.value} или имя набора", tok)
                seen.add(key)
                tests.append(annotation)
                continue
            if name.lower() in EDIT_ANNOTATIONS:
                raise self.error(f"{tok.value} требует сохранения текста. Оставьте модуль в BSL и проверьте bslcheck", tok)
            if name.lower() in EXTENSION_ANNOTATIONS:
                if extension:
                    raise self.error("У метода уже есть аннотация расширения", tok)
                self.eat("LPAREN", "(")
                if self.cur().type == "IDENT" and self.cur().value.lower() == "value":
                    self.eat()
                    self.eat("ASSIGN", "=")
                target = self.eat("STRING", "имя расширяемого метода в кавычках")
                if not re.fullmatch(r"[^\W\d]\w*", target.value):
                    raise self.error("Недопустимое имя расширяемого метода", target)
                self.eat("RPAREN", ")")
                extension, extension_line, extension_col = (name, target.value), tok.line, tok.col
                continue
            if name.lower() in COMPILE_DIRECTIVES:
                if self.cur().type == "LPAREN":
                    raise self.error(f"Директива компиляции {tok.value} в 1C++ пишется без скобок и аргументов")
                if directive is not None:
                    duplicate = duplicate or tok
                    continue
                directive = COMPILE_DIRECTIVES[name.lower()]
                directive_line, directive_col = tok.line, tok.col
                continue
            if deprecated is not None:
                raise self.error(f"Аннотация {tok.value} повторяется", tok)
            mark = tok
            mark_end = tok.line, tok.col
            text = ""
            if self.cur().type == "LPAREN":
                self.eat()
                text_tok = self.eat("STRING", "строка с пояснением: &Устарела(\"Следует использовать см. …\")")
                last = self.eat("RPAREN", ")")
                mark_end = last.line, last.col
                text = text_tok.value.strip()
                text_line = text_tok.line + text_tok.value.count("\n", 0, text_tok.value.find(text))
            deprecated, word = text, DEPRECATED_WORDS[name.lower()]
        if duplicate:
            what = "Перем" if self.cur().type == "VAR" else "метода"
            raise self.error(f"У {what} уже есть директива &{directive}", duplicate)
        if self.cur().type == "PREPROC":
            raise self.error("Аннотация должна стоять непосредственно перед объявлением. "
                             "Перенесите её внутрь #Область или в каждую ветку #Если", head)
        if not self.is_method_start() or self.cur().type == "ANNOTATION":
            raise self.error("Аннотация — только перед объявлением метода")
        m = self.parse_func_decl()
        m.test_marks = tuple(tests)
        if tests:
            if not m.is_test:
                raise self.error("Укажите &Тест перед методом без префикса Тест_", head)
            if extension or m.name.lower() in TEST_HOOKS:
                raise self.error("Тест нельзя совмещать с расширением, подготовкой или очисткой", head)
            for mark_test in tests:
                if mark_test.kind == "ожидается" and not m.is_func:
                    raise CompileError("&Ожидается допустима только для функции", mark_test.line, mark_test.col)
        m.extension, m.extension_line, m.extension_col = extension, extension_line, extension_col
        m.deprecated, m.deprecated_word, m.directive = deprecated, word, directive
        if mark is not None:
            m.deprecated_line, m.deprecated_col = mark.line, mark.col
            m.deprecated_text_line = text_line
            m.deprecated_end_position = mark_end
        m.directive_line, m.directive_col = directive_line, directive_col
        m.head_line = head.line
        return m

    def parse_func_decl(self) -> FuncDecl:
        start = self.cur()
        export = False
        if start.type == "EXPORT":
            self.eat()
            export = True
        is_async = self.is_async_word()
        if is_async:
            self.eat()
        kind = self.eat()
        is_func = kind.type == "FUNC"
        name = self.ident("имя метода")
        self.eat("LPAREN", "(")
        params: list[Param] = []
        seen: set[str] = set()
        if self.cur().type != "RPAREN":
            while True:
                params.append(self.parse_param(seen))
                if self.cur().type != "COMMA":
                    break
                self.eat()
        self.eat("RPAREN", ")")
        if self.cur().type == "EXPORT":
            if export:
                raise self.error(f"Экспорт уже указан перед объявлением метода ({start.value})")
            self.eat()
            export = True
        self.in_method, self.in_async = True, is_async
        try:
            body = self.parse_block(allow_var=True)
        finally:
            self.in_method, self.in_async = False, False
        m = self.at(FuncDecl(is_func, name.value, params, body, export, name_position=(name.line, name.col)), start)
        m.is_async = is_async
        m.ends = (self.last_end,)
        return m

    def parse_param(self, seen: set[str]) -> Param:
        tok = self.cur()
        by_val = False
        if tok.type == "VAL":
            self.eat()
            by_val = True
        name_tok = self.ident("имя параметра")
        if name_tok.value.lower() in seen:
            raise self.error(f"Параметр {name_tok.value} объявлен дважды", name_tok)
        seen.add(name_tok.value.lower())
        default = None
        if self.cur().type == "ASSIGN":
            self.eat()
            dtok = self.cur()
            parens = dtok.type == "LPAREN" or (dtok.type == "OP" and dtok.value in "+-"
                                               and self.peek().type == "LPAREN")
            default = self.parse_expr()
            ok = not parens and (isinstance(default, LITERALS) or (
                isinstance(default, UnaryOp) and default.op in "-+" and isinstance(default.operand, NumberLit)
            ))
            if not ok:
                message = "Значение по умолчанию должно быть константой"
                if isinstance(default, UnaryOp) and default.op in ("+", "-"):
                    message += ". В 1C++ знаки + и - допустимы только перед числом"
                raise self.error(message, dtok)
        return self.at(Param(name_tok.value, by_val, default, name_position=(name_tok.line, name_tok.col)), tok)

    # ---------- операторы ----------

    def parse_block(self, allow_var: bool = False) -> list[Node]:
        self.eat("LBRACE", "{")
        stmts: list[Node] = []
        while self.cur().type != "RBRACE":
            if self.cur().type == "EOF":
                raise self.error("Незакрытый блок: ожидалась }")
            if self.cur().type == "SEMI":
                self.eat()
                continue
            if self.cur().type == "VAR":
                if not (allow_var and all(isinstance(s, (VarDecl, RegionMark)) for s in stmts)):
                    raise self.error("Перем допустим только в начале модуля или метода")
                stmts.append(self.parse_var_decl(module_level=False))
                continue
            stmts.append(self.parse_stmt())
        self.last_end = self.eat("RBRACE").line  # Node.ends: где кончился блок (комментарии в конце блока)
        check_regions(stmts)
        return stmts

    def parse_stmt(self, mixed_error: str | None = None) -> Node:
        tok = self.cur()
        t = tok.type
        if t == "ANNOTATION":
            self.annotation_name(tok)
            raise self.error(mixed_error or f"Аннотация {tok.value} — только перед объявлением метода модуля")
        if self.is_method_start():  # и async fn, pub async fn, Асинх Функция
            raise self.error(mixed_error or "Методы объявляются только на уровне модуля")
        if t == "VAR":
            raise self.error(mixed_error or "Перем допустим только в начале модуля или метода")
        if t == "PREPROC":
            if tok.value.kind == "if":
                return self.parse_preproc_stmt()
            if tok.value.kind in ("region", "endregion"):
                self.eat()
                return self.at(RegionMark(tok.value.name if tok.value.kind == "region" else None), tok)
            raise self.error(f"{tok.value.word} без #Если в этом блоке: блок {{ … }} должен целиком стоять в одной "
                             f"ветке директивы", tok)
        if t == "IF":
            return self.parse_if()
        if t == "WHILE":
            return self.parse_while()
        if t == "FOR":
            return self.parse_for()
        if t == "SWITCH" and self.switch_ahead():
            return self.parse_switch()
        if t == "TRY":
            return self.parse_try()
        if t == "RETURN":
            return self.parse_return()
        if t in ("BREAK", "CONTINUE"):
            self.eat()
            self.end_stmt()
            return self.at(BreakStmt() if t == "BREAK" else ContinueStmt(), tok)
        if t == "THROW":
            self.eat()
            if self.cur().type in STMT_END:
                expr = None
            else:
                if self.cur().type == "LPAREN":
                    # ВызватьИсключение(Текст, КатегорияОшибки, …) — или выражение в скобках: ВызватьИсключение (Т) + "!".
                    # При повторном разборе выражения не дублировать комментарии из интерполяции.
                    start, n_comments = self.pos, len(self.comments or ())
                    args = self.parse_args()
                    if message := raise_arity_error(len(args)):
                        raise self.error(message, tok)
                    if isinstance(args[0], SkippedArg):
                        raise self.error("ВызватьИсключение(…): первый аргумент — текст ошибки, его не пропускают",
                                         tok)
                    if len(args) != 1:
                        self.end_stmt()
                        return self.at(ThrowStmt(None, args), tok)
                    self.pos = start
                    if self.comments is not None:
                        del self.comments[n_comments:]
                expr = self.parse_expr()
            self.end_stmt()
            return self.at(ThrowStmt(expr), tok)
        stmt = self.parse_simple_stmt()
        self.end_stmt()
        return stmt

    def parse_return(self) -> ReturnStmt:
        tok = self.eat("RETURN")
        expr = self.parse_expr() if self.cur().type not in STMT_END else None
        self.end_stmt()
        return self.at(ReturnStmt(expr), tok)

    def parse_simple_stmt(self) -> Node:
        """Присваивание, составное присваивание, ++/-- или вызов.

        Используется и для заголовка Для (init; cond; step): Если, Пока и
        другие составные операторы там недопустимы.
        """
        tok = self.cur()
        if tok.type in ("INC", "DEC"):
            self.eat()
            # цель — переменная с цепочкой .Имя и [Индекс], а не выражение: ++Х - 1 — не ++(Х - 1)
            start = self.cur()
            target = self.parse_postfix(self.parse_primary())
            self.check_lvalue(target, start)
            return self.increment(target, tok, tok)
        expr = self.parse_expr()
        t = self.cur()
        if t.type == "ASSIGN":
            self.check_lvalue(expr, tok)
            self.eat()
            return self.at(AssignStmt(expr, self.parse_expr()), tok)
        if t.type == "AUG":
            self.check_lvalue(expr, tok)
            self.eat()
            return self.at(AugAssign(expr, t.value[0], self.parse_expr()), tok)
        if t.type in ("INC", "DEC"):
            self.check_lvalue(expr, tok)
            self.eat()
            return self.increment(expr, t, tok)
        if isinstance(expr, (FuncCall, MethodCall, AwaitExpr)):
            return self.at(ExprStmt(expr), tok)
        raise self.error("Ожидался оператор: присваивание или вызов процедуры", tok)

    def increment(self, target: Node, operator: Token, start: Token) -> AugAssign:
        one = self.at(NumberLit("1"), operator)
        return self.at(AugAssign(target, "+" if operator.type == "INC" else "-", one), start)

    def check_lvalue(self, expr: Node, tok: Token) -> None:
        if not isinstance(expr, LVALUES):
            raise self.error("Слева от присваивания должна быть переменная, свойство или элемент коллекции", tok)
        # У свойства и индекса последний токен — имя или ]. Скобки у объекта допустимы.
        if tok.type == "LPAREN" and self.tokens[self.pos - 1].type == "RPAREN":
            raise self.error("Уберите внешние скобки вокруг цели записи", tok)

    def parse_paren_cond(self) -> Node:
        self.eat("LPAREN", "(")
        cond = self.parse_expr()
        self.eat("RPAREN", ")")
        return cond

    def parse_if(self) -> IfStmt:
        tok = self.eat("IF")
        branches = [(self.parse_paren_cond(), self.parse_block())]
        ends = [self.last_end]
        else_body = None
        while True:
            if self.cur().type == "ELIF":
                self.eat()
            elif self.cur().type == "ELSE" and self.peek().type == "IF":
                # else if / Иначе Если — то же, что ИначеЕсли: привычная форма C
                self.eat()
                self.eat()
            else:
                break
            branches.append((self.parse_paren_cond(), self.parse_block()))
            ends.append(self.last_end)
        else_line = 0
        if self.cur().type == "ELSE":
            else_line = self.eat().line
            else_body = self.parse_block()
            ends.append(self.last_end)
        node = self.at(IfStmt(branches, else_body, else_line=else_line), tok)
        node.ends = tuple(ends)
        return node

    def parse_while(self) -> WhileStmt:
        tok = self.eat("WHILE")
        cond = self.parse_paren_cond()
        node = self.at(WhileStmt(cond, self.parse_block()), tok)
        node.ends = (self.last_end,)
        return node

    def parse_for(self) -> Node:
        tok = self.eat("FOR")
        self.eat("LPAREN", "(")
        if self.cur().type in ("IDENT", *SOFT_KEYWORDS) and self.peek().type == "COLON":
            var = self.ident("имя переменной цикла")
            self.eat("COLON")
            iterable = self.parse_expr()
            self.eat("RPAREN", ")")
            node = self.at(ForEachStmt(var.value, iterable, self.parse_block(),
                                       var_position=(var.line, var.col)), tok)
            node.ends = (self.last_end,)
            return node
        first = self.cur()
        init = None if self.cur().type == "SEMI" else self.parse_simple_stmt()
        if self.cur().type == "RANGE":
            if not (isinstance(init, AssignStmt) and isinstance(init.target, VarRef)
                    and first.type in ("IDENT", *SOFT_KEYWORDS)):
                raise self.error("Для диапазона укажите переменную и начало: Для (i = 1 .. N)", first)
            self.eat()
            stop = self.parse_expr()
            self.eat("RPAREN", ") после границы диапазона")
            node = self.at(RangeForStmt(init, stop, self.parse_block()), tok)
            node.ends = (self.last_end,)
            return node
        self.eat("SEMI", "; после инициализации цикла Для")
        cond = None if self.cur().type == "SEMI" else self.parse_expr()
        self.eat("SEMI", "; после условия цикла Для")
        step = None if self.cur().type == "RPAREN" else self.parse_simple_stmt()
        self.eat("RPAREN", ") в заголовке цикла Для")
        node = self.at(CForStmt(init, cond, step, self.parse_block()), tok)
        node.ends = (self.last_end,)
        return node

    def parse_switch(self) -> SwitchStmt:
        tok = self.eat("SWITCH")
        expr = self.parse_paren_cond()
        self.eat("LBRACE", "{")
        cases: list[tuple[list[Node], list[Node]]] = []
        default_body = None
        ends: list[int] = []
        default_end = 0
        else_line = 0
        while self.cur().type != "RBRACE":
            if self.cur().type == "SEMI":
                self.eat()  # пустой оператор между ветками: «Кейс 1: { … };»
                continue
            if self.cur().type == "CASE":
                if default_body is not None:
                    raise self.error("Кейс после Иначе в Выбор недопустим")
                self.eat()
                vals = [self.parse_expr()]
                while self.cur().type == "COMMA":
                    self.eat()
                    vals.append(self.parse_expr())
                self.eat("COLON", ": после значений Кейс")
                cases.append((vals, self.parse_block()))
                ends.append(self.last_end)
            elif self.cur().type == "ELSE":
                if default_body is not None:
                    raise self.error("Ветка Иначе в Выбор уже есть")
                else_line = self.eat().line
                self.eat("COLON", ": после Иначе")
                default_body = self.parse_block()
                default_end = self.last_end
            else:
                raise self.error("Ожидалось Кейс или Иначе внутри Выбор")
        self.eat("RBRACE")
        node = self.at(SwitchStmt(expr, cases, default_body, else_line=else_line), tok)
        node.ends = (*ends, *([default_end] if default_body is not None else []))
        return node

    def parse_try(self) -> TryStmt:
        tok = self.eat("TRY")
        body = self.parse_block()
        body_end = self.last_end
        catch = self.eat("CATCH", "Исключение")
        handler = self.parse_block()
        # После «}» учитываем пояснение на той же строке только до следующего токена.
        after = self.cur()
        explained = not has_statements(handler) and any(
            catch.line <= line <= self.last_end and (line, col) < (after.line, after.col)
            and text[2:].strip() and not IGNORE_RE.match(text)
            for line, col, text in self.comments or ()
        )
        node = self.at(TryStmt(body, handler, handler_position=(catch.line, catch.col), explained=explained), tok)
        node.ends = (body_end, self.last_end)
        return node

    # ---------- выражения ----------

    def parse_expr(self) -> Node:
        return self.parse_ternary()

    def parse_ternary(self) -> Node:
        tok = self.cur()
        cond = self.parse_or()
        if self.cur().type != "QUESTION":
            return cond
        self.eat()
        then = self.parse_ternary()
        self.eat("COLON", ": в тернарном операторе")
        other = self.parse_ternary()
        return self.at(Ternary(cond, then, other), tok)

    def parse_or(self) -> Node:
        left = self.parse_and()
        while self.cur().type == "OP_OR":
            tok = self.eat()
            left = self.at(BinOp(left, "||", self.parse_and(), spelling=tok.value), tok)
        return left

    def parse_and(self) -> Node:
        left = self.parse_cmp()
        while self.cur().type == "OP_AND":
            tok = self.eat()
            left = self.at(BinOp(left, "&&", self.parse_cmp(), spelling=tok.value), tok)
        return left

    def parse_cmp(self) -> Node:
        left = self.parse_add()
        while True:
            t = self.cur()
            if t.type in CMP_TOKENS:
                op = CMP_TOKENS[t.type]
            elif t.type == "OP" and t.value in ("<", ">"):
                op = t.value
            else:
                return left
            self.eat()
            left = self.at(BinOp(left, op, self.parse_add()), t)

    def parse_add(self) -> Node:
        left = self.parse_mul()
        while self.cur().type == "OP" and self.cur().value in ("+", "-"):
            tok = self.eat()
            left = self.at(BinOp(left, tok.value, self.parse_mul()), tok)
        return left

    def parse_mul(self) -> Node:
        left = self.parse_unary()
        while self.cur().type == "OP" and self.cur().value in ("*", "/", "%"):
            tok = self.eat()
            left = self.at(BinOp(left, tok.value, self.parse_unary()), tok)
        return left

    def parse_unary(self) -> Node:
        tok = self.cur()
        if tok.type == "OP" and tok.value in ("-", "+"):
            self.eat()
            return self.at(UnaryOp(tok.value, self.parse_unary()), tok)
        if tok.type == "OP_NOT":
            self.eat()
            return self.at(UnaryOp("!", self.parse_unary(), spelling=tok.value), tok)
        nxt = self.peek()
        # в async fn Ждать — только оператор, поэтому и «Ждать [П][0]», «Ждать -Х» — его выражение (вне async
        # «Ждать[0]» и «Ждать - 1» — имя Ждать)
        operand_start = nxt.type in EXPR_START or self.in_async and (
            nxt.type == "LBRACK" or nxt.type == "OP" and nxt.value in ("-", "+"))
        if tok.type == "IDENT" and tok.value.lower() in AWAIT_WORDS and operand_start and (
                self.in_async or nxt.line == tok.line and nxt.type != "LPAREN"):
            if not self.in_async:
                raise self.error(f"{tok.value} — только в методе с async (Асинх Функция): объявите метод async fn", tok)
            self.eat()  # Ждать выражение
            return self.at(AwaitExpr(self.parse_unary()), tok)
        return self.parse_postfix(self.parse_primary())

    def parse_args(self, *, dynamic_new: bool = False) -> list[Node]:
        self.eat("LPAREN", "(")
        args: list[Node] = []
        if dynamic_new or self.cur().type != "RPAREN":
            while True:
                arg = self.parse_arg()
                if dynamic_new and isinstance(arg, SkippedArg):
                    raise self.error(DYNAMIC_NEW_ARGS)
                args.append(arg)
                if self.cur().type != "COMMA":
                    break
                if dynamic_new and len(args) == 2:
                    raise self.error(DYNAMIC_NEW_ARGS)
                self.eat()
        self.eat("RPAREN", ")")
        return args

    def parse_arg(self) -> Node:
        if self.cur().type in ("COMMA", "RPAREN"):
            return self.at(SkippedArg(), self.cur())
        return self.parse_expr()

    def parse_postfix(self, node: Node) -> Node:
        while True:
            tok = self.cur()
            if tok.type == "DOT":
                self.eat()
                name = self.member("имя свойства или метода").value
                if self.cur().type == "LPAREN":
                    node = self.at(MethodCall(node, name, self.parse_args()), tok)
                else:
                    node = self.at(PropAccess(node, name), tok)
            elif tok.type == "LBRACK":
                self.eat()
                index = self.parse_expr()
                self.eat("RBRACK", "]")
                node = self.at(IndexAccess(node, index), tok)
            else:
                return node

    def array_literal(self, read_element) -> ArrayLit:
        tok = self.eat("LBRACK", "[")
        elements = []
        while self.cur().type != "RBRACK":
            elements.append(read_element())
            if self.cur().type != "COMMA":
                break
            self.eat()
        self.eat("RBRACK", "]")
        return self.at(ArrayLit(elements), tok)

    def parse_primary(self) -> Node:
        tok = self.cur()
        t = tok.type
        if t == "NUMBER":
            self.eat()
            return self.at(NumberLit(tok.value), tok)
        if t == "DATE":
            self.eat()
            return self.at(DateLit(*tok.value), tok)
        if t == "STRING":
            self.eat()
            return self.at(StringLit(tok.value), tok)
        if t == "ISTRING":
            self.eat()
            return self.at(self.parse_interpolated(tok), tok)
        if t in ("TRUE", "FALSE"):
            self.eat()
            return self.at(BoolLit(t == "TRUE"), tok)
        if t == "UNDEF":
            self.eat()
            return self.at(UndefLit(), tok)
        if t == "NULL":
            self.eat()
            return self.at(NullLit(), tok)
        if t == "LBRACK":
            return self.array_literal(self.parse_expr)
        if t == "LBRACE":
            return self.parse_struct()
        if t == "NEW":
            self.eat()
            if self.cur().type == "LPAREN":  # Новый(ИмяИлиТип, Параметры)
                return self.at(NewDynamic(self.parse_args(dynamic_new=True)), tok)
            type_tok = self.cur()
            if type_tok.type != "IDENT" or type_tok.value.lower() in RESERVED_TYPE_NAMES:
                raise self.error("После Новый ожидалось имя типа")
            self.eat()
            args = self.parse_args() if self.cur().type == "LPAREN" else []
            return self.at(NewObj(type_tok.value, args, name_position=(type_tok.line, type_tok.col)), tok)
        if t == "IDENT" or t in SOFT_KEYWORDS:
            if tok.value.lower() in EXECUTE_WORDS and self.peek().type == "LPAREN":
                # Выполнить(Текст) — оператор 1С, уходит в BSL как есть; в выражении — semantic.check_calls
                self.eat()
                return self.at(FuncCall(tok.value, self.parse_args()), tok)
            name = self.ident().value
            if self.cur().type == "LPAREN":
                return self.at(FuncCall(name, self.parse_args()), tok)
            return self.at(VarRef(name), tok)
        if t == "LPAREN":
            self.eat()
            expr = self.parse_expr()
            self.eat("RPAREN", ")")
            if isinstance(expr, UnaryOp):
                expr.parens = True
            return expr
        got = "конец текста" if t == "EOF" else f"'{tok.value}'"
        raise self.error(f"Неожиданный токен в выражении: {got}")

    def parse_struct(self) -> StructLit:
        tok = self.eat("LBRACE")
        items: list[tuple[str, Node]] = []
        seen: set[str] = set()
        if self.cur().type != "RBRACE":
            while True:
                key_tok = self.member("имя ключа структуры")
                if key_tok.value.lower() in seen:
                    raise self.error(f"Ключ {key_tok.value} в структуре повторяется", key_tok)
                seen.add(key_tok.value.lower())
                self.eat("COLON", ": после ключа структуры")
                items.append((key_tok.value, self.parse_expr()))
                if self.cur().type != "COMMA":
                    break
                self.eat()
                if self.cur().type == "RBRACE":
                    break  # запятая в конце литерала: {А: 1, }
        self.eat("RBRACE", "}")
        return self.at(StructLit(items), tok)

    def parse_interpolated(self, tok: Token) -> InterpString:
        parts: list = []
        for part in tok.value:
            if part[0] == "text":
                parts.append(part[1])
                continue
            _, src, offset, full = part
            # У Parser(tokenize(...)) полный текст может быть только в самом токене.
            if self._positions is None or self._positions[0] is not full:
                self._positions = full, line_locator(full)
            _, locate = self._positions
            # Комментарии внутри {} тоже собираются: «// 1cpp-ignore» в многострочном выражении интерполяции.
            tokens = _tokenize(src, offset, full, self.comments, locate)
            # У вложенного выражения те же правила разбора и тот же метод, включая async.
            if tokens[0].type == "EOF":
                raise CompileError("Пустое выражение {} в интерполированной строке", *locate(offset - 1))
            sub = type(self)(tokens, full, self.comments, normalized=True)
            sub._positions = self._positions
            sub.in_method, sub.in_async = self.in_method, self.in_async
            expr = sub.parse_expr()
            if sub.cur().type != "EOF":
                raise sub.error("Лишний текст в выражении внутри {}")
            parts.append(expr)
        return InterpString(parts)


IGNORE_RE = re.compile(r"//\s*(1cpp-ignore\b(?:-[^\s:—–]*)?)\s*:?(.*)")


def annotation_lines(tokens: list) -> set[int]:
    """Строки, на которых только аннотации и директивы компиляции, — с многострочным пояснением &Устарела("…").
    Строка, где за аннотацией начинается объявление (&НаКлиенте Перем Х; &НаКлиенте fn Ф()), — строка кода."""
    spans: set[int] = set()
    code: set[int] = set()
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.type == "ANNOTATION":
            last = t.line
            if i + 1 < len(tokens) and tokens[i + 1].type == "LPAREN":
                depth = 0
                for j in range(i + 1, len(tokens)):
                    depth += {"LPAREN": 1, "RPAREN": -1}.get(tokens[j].type, 0)
                    if depth == 0:
                        last, i = tokens[j].line, j
                        break
            spans.update(range(t.line, last + 1))
        elif t.type not in ("PREPROC", "EOF"):
            code.add(t.line)
        i += 1
    return spans - code


def suppressions(comments: list, code: str, annotations: set[int] | frozenset = frozenset(),
                 preproc: set[int] | frozenset = frozenset()) -> tuple[dict[int, set[str]], list]:
    """«// 1cpp-ignore W301 W304» — отключить правила анализатора: в конце строки — для этой
    строки, отдельной строкой — для ближайшей строки кода ниже (пустые строки и комментарии
    пропускаются); «// 1cpp-ignore-file W305» — для всего файла. Коды — через пробел или запятую,
    пояснение — после тире. Без кодов (или сразу «— причина») — все правила. Каждое слово до тире
    должно быть кодом: верные коды отключаются, остальное («W34», «W204_todo») — нет, и анализатор
    говорит о нём (W001): опечатка не отключает все правила и не теряется молча рядом с верным кодом.
    annotations — строки только с аннотациями (annotation_lines): их тоже пропускают. preproc — строки с токенами
    #Если/#Область: 1cpp-ignore на них ничего не отключает, анализатор сообщает W001.

    В заметках для W001 сохраняем причину отсутствия адресата (preproc или eof)."""
    lines = code.split("\n")
    result: dict[int, set[str]] = {}
    notes: list = []
    for line, col, text in comments:
        m = IGNORE_RE.match(text)
        if not m:
            continue
        blocked = "preproc" if line in preproc else None
        # Слитный дефис входит в имя директивы. У «ignore- W305» он не начинает пояснение.
        if m.group(1) not in ("1cpp-ignore", "1cpp-ignore-file"):
            notes.append((line, col, set(), [m.group(1)], blocked))
            continue
        rest = m.group(2).strip()
        dash = re.search(r"[—–]|(?:^|\s)--?(?:\s|$)", rest)
        words = [w for w in re.split(r"[\s,;]+", rest[: dash.start()] if dash else rest) if w]
        codes = {w for w in words if re.fullmatch(r"[EWIB]\d{3}", w)}  # B — bslcheck в onecpp check (B005, B006)
        bad = [w for w in words if w not in codes]
        if not words:
            codes = {"*"}
        if not codes or blocked:
            notes.append((line, col, codes, bad, blocked))
            continue
        if m.group(1) == "1cpp-ignore-file":
            target = 0
        elif line not in annotations and lines[line - 1][: col - 1].strip():
            target = line  # комментарий в конце строки кода
        else:
            target = line + 1
            # пустые строки, комментарии, &Устарела и директивы #Если — до строки кода: замечание — на методе или
            # операторе под ними, а не на строке аннотации или директивы. Аннотации — по токенам: «&НаКлиенте Перем Х;»
            # и «&НаКлиенте fn Ф()» — строка кода, а вторая строка пояснения &Устарела("…↵…") — ещё аннотация
            while target <= len(lines) and (target in annotations or target in preproc
                                            or not lines[target - 1].strip() or lines[target - 1].lstrip().startswith("//")):
                target += 1
        if target <= len(lines):
            result.setdefault(target, set()).update(codes)
        else:
            blocked = "eof"
        notes.append((line, col, codes, bad, blocked))
    return result, notes


def parse(code: str) -> Module:
    """Разбирает исходный текст 1C++ в модуль."""
    code = normalize_source(code)
    comments: list = []
    try:
        locate = line_locator(code)
        tokens = _tokenize(code, 0, None, comments, locate)
    except RecursionError:
        # $"{$"{…}"}" и скобки в условии #Если тысячами — разбор вложенного в лексере
        raise too_deep(1, 1) from None
    parser = Parser(tokens, code, comments, normalized=True)
    parser._positions = code, locate
    try:
        module = parser.parse_module()
    except RecursionError:
        tok = parser.cur()  # где разбор был, когда кончился стек
        raise too_deep(tok.line, tok.col) from None
    # Комментарии из подстановок добавлены при разборе выражений после внешних.
    comments.sort()
    preproc = {t.line for t in parser.tokens if t.type == "PREPROC"}
    module.suppress, module.ignore_notes = suppressions(comments, code, annotation_lines(parser.tokens), preproc)
    in_docs = method_docs(module, comments, code)
    # первый токен; в файле из одних комментариев шапка — все они (EOF стоит на строке последнего, если в конце нет
    # перевода строки)
    first = tokens[0].line if tokens[0].type != "EOF" else len(code.split("\n")) + 1
    module.header = [text for line, _, text in comments
                     if line < first and line not in in_docs and not IGNORE_RE.match(text)]
    lines = code.split("\n")
    module.comments = [(line, text, not lines[line - 1][: col - 1].strip()) for line, col, text in comments
                       if line >= first and line not in in_docs and not IGNORE_RE.match(text)]
    return module


def method_docs(module: Module, comments: list, code: str) -> set[int]:
    """FuncDecl.doc: комментарии отдельными строками прямо над методом (над его аннотациями), сверху вниз; пустая
    строка, код или директива их отделяют. Строчное подавление пропускаем, файловое отделяет шапку.
    Возвращает строки, ушедшие в описания (их нет в шапке модуля)."""
    lines = code.split("\n")
    own = {line: text for line, col, text in comments if not lines[line - 1][: col - 1].strip()}
    used: set[int] = set()
    for m in module.methods:
        # Собираем описание перед каждой аннотацией и перед самим заголовком.
        positions = []
        for line, col in ((m.line, m.col), (m.directive_line, m.directive_col),
                          (m.extension_line, m.extension_col), (m.deprecated_line, m.deprecated_col),
                          *((a.line, a.col) for a in m.test_marks)):
            if not line or lines[line - 1][:col - 1].strip():
                continue
            k = line - 1
            while k in own:
                ignore = IGNORE_RE.match(own[k])
                if ignore and ignore[1] == "1cpp-ignore-file":
                    break
                if not ignore:
                    positions.append(k)
                used.add(k)
                k -= 1
        m.doc_lines = tuple(sorted(positions))
        m.doc = [own[k] for k in m.doc_lines]
        if m.test_marks and (setting := next(m.test_comments(), None)):
            _, _, line = setting
            raise CompileError("Не смешивайте аннотации и комментарии теста", line, lines[line - 1].index("//") + 1)
    return used
