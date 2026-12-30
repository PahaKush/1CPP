# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Лексический анализатор 1C++.

Ключевые слова регистронезависимы и двуязычны (RU / EN), как в 1С.
Интерполированные строки $"...{выражение}..." разбираются вручную: внутри
фигурных скобок может быть обычная строка с кавычками.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .errors import CompileError, line_col, line_locator, too_deep
from .preproc import parse_directive

STRING_RE = re.compile(r'"(?:""|[^"])*"')
DATE_RE = re.compile(r"'[^'\n]*'")

TOKEN_SPEC = [
    ("COMMENT", r"//[^\n]*"),
    ("STRING", STRING_RE.pattern),
    # '20260115', '2026.01.15 12:30:45' — литерал даты, как в 1С
    ("DATE", DATE_RE.pattern),
    # #Если … Тогда / #ИначеЕсли / #Иначе / #КонецЕсли — строка целиком, разбор в preproc.parse_directive
    ("PREPROC", r"#[^\n]*"),
    # [0-9], а не \d: \d в Python — любые цифры Юникода, и «١٢ + 1» уходил в BSL как есть
    ("NUMBER", r"[0-9]+(?:\.[0-9]+)?"),
    ("OP_AND", r"&&"),
    ("ANNOTATION", r"&[^\W\d]\w*"),
    ("OP_OR", r"\|\|"),
    ("OP_EQ", r"=="),
    ("OP_NEQ", r"!="),
    ("OP_GTE", r">="),
    ("OP_LTE", r"<="),
    ("INC", r"\+\+"),
    ("DEC", r"--"),
    ("AUG", r"[+\-*/%]="),
    ("ASSIGN", r"="),
    ("COLON", r":"),
    ("SEMI", r";"),
    ("COMMA", r","),
    ("RANGE", r"\.\."),
    ("DOT", r"\."),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("LBRACE", r"\{"),
    ("RBRACE", r"\}"),
    ("LBRACK", r"\["),
    ("RBRACK", r"\]"),
    ("QUESTION", r"\?"),
    ("OP_NOT", r"!"),
    ("OP", r"[+\-*/%<>]"),
    ("IDENT", r"[^\W\d]\w*"),
    ("SKIP", r"[ \t\r\n]+"),
]
MASTER_RE = re.compile("|".join(f"(?P<{name}>{pattern})" for name, pattern in TOKEN_SPEC))

# Ключи — в нижнем регистре: язык регистронезависим.
KEYWORDS = {
    "функция": "FUNC", "fn": "FUNC", "function": "FUNC",
    "процедура": "PROC", "proc": "PROC", "procedure": "PROC",
    "возврат": "RETURN", "return": "RETURN",
    "если": "IF", "if": "IF",
    "иначеесли": "ELIF", "elif": "ELIF", "elseif": "ELIF",
    "иначе": "ELSE", "else": "ELSE",
    "для": "FOR", "for": "FOR",
    "пока": "WHILE", "while": "WHILE",
    "выбор": "SWITCH", "switch": "SWITCH",
    "кейс": "CASE", "case": "CASE",
    "и": "OP_AND", "and": "OP_AND",
    "или": "OP_OR", "or": "OP_OR",
    "не": "OP_NOT", "not": "OP_NOT",
    "истина": "TRUE", "true": "TRUE",
    "ложь": "FALSE", "false": "FALSE",
    "неопределено": "UNDEF", "undefined": "UNDEF",
    "null": "NULL",
    "новый": "NEW", "new": "NEW",
    "прервать": "BREAK", "break": "BREAK",
    "продолжить": "CONTINUE", "continue": "CONTINUE",
    "попытка": "TRY", "try": "TRY",
    "исключение": "CATCH", "catch": "CATCH", "except": "CATCH",
    "вызватьисключение": "THROW", "throw": "THROW", "raise": "THROW",
    "перем": "VAR", "var": "VAR",
    "знач": "VAL", "val": "VAL",
    "экспорт": "EXPORT", "export": "EXPORT", "pub": "EXPORT",
}

RESERVED_1C = frozenset(
    """
    тогда конецесли каждого из по цикл конеццикла конецпопытки конецпроцедуры конецфункции перейти выполнить
    добавитьобработчик удалитьобработчик
    then elsif endif each in to do enddo endtry endprocedure endfunction goto execute addhandler removehandler
    """.split()
)
# Выполнить(Текст) — оператор 1С: 1C++ пропускает его в BSL оператором-вызовом;
# в выражении — ошибка, как в 1С («Ожидается выражение», semantic.check_calls).
EXECUTE_WORDS = frozenset({"выполнить", "execute"})
EVALUATE_WORDS = frozenset({"вычислить", "eval"})

BUILTIN_EXPRESSION_ONLY = frozenset("""
acos asin atan cos exp log log10 pow sin sqrt tan булево врег год дата день деньгода деньнедели добавитьмесяц
информацияобошибке кодсимвола конецгода конецдня конецмесяца лев макс месяц мин минута найти началогода началодня
началомесяца нрег окр описаниеошибки прав пустаястрока секунда символ сокрл сокрлп сокрп сред стрдлина стрзаменить строка
стрполучитьстроку стрчисловхождений стрчислострок текущаядата тип типзнч трег формат цел час число boolean char charcode
errordescription errorinfo int left lower max mid min number right round string strlen stroccurrencecount strreplace
trimall triml trimr type typeof upper
неделягода началоквартала началонедели началочаса началоминуты конецквартала конецнедели конецчаса конецминуты
addmonth begofday begofhour begofminute begofmonth begofquarter begofweek begofyear currentdate date day dayofyear
endofday endofhour endofminute endofmonth endofquarter endofweek endofyear find format hour isblankstring minute month
second strgetline strlinecount title weekday weekofyear year
""".split())
EXPRESSION_ONLY_CALLS = BUILTIN_EXPRESSION_ONLY | EVALUATE_WORDS


def evaluated_names(text: str | None) -> frozenset[str] | None:
    """Имена в буквальном выражении. Вложенное исполнение видит тот же кадр и произвольный текст."""
    if text is None:
        return None
    words = frozenset(w.lower() for w in re.findall(r"\w+", text))
    return None if words & (EVALUATE_WORDS | EXECUTE_WORDS) else words


# Асинх перед Процедура / Функция и оператор Ждать; в других местах 1С пускает их именами, кроме Ждать внутри
# Асинх-метода (semantic.check_await_names)
ASYNC_WORDS = frozenset({"асинх", "async"})
AWAIT_WORDS = frozenset({"ждать", "await"})
RESERVED_TYPE_NAMES = frozenset(KEYWORDS) | RESERVED_1C
RESERVED_SOURCE_NAMES = RESERVED_TYPE_NAMES | EXECUTE_WORDS | ASYNC_WORDS | AWAIT_WORDS
RESERVED_PREFIX = "_1cpp"


@dataclass
class Token:
    type: str
    value: object  # str; для ISTRING — список частей
    line: int
    col: int
    pos: int = field(default=0, compare=False)

    def __repr__(self) -> str:
        return f"{self.type}({self.value!r}) {self.line}:{self.col}"


def normalize_newlines(code: str) -> str:
    return code.replace("\r\n", "\n").replace("\r", "\n")


def normalize_source(code: str) -> str:
    return normalize_newlines(code.removeprefix("\ufeff"))


def read_utf8(path, *, keep_newlines: bool = False) -> str:
    """Смещение ошибки отсчитывается от начала файла, включая байты BOM."""
    from pathlib import Path

    text = Path(path).read_bytes().decode("utf-8").removeprefix("\ufeff")
    return text if keep_newlines else normalize_newlines(text)


def encoding_error(e: UnicodeDecodeError) -> str:
    return f"файл не в кодировке UTF-8 (байт 0x{e.object[e.start]:02X} на смещении {e.start})"


def read_source(path, *, keep_newlines: bool = False) -> str:
    """Текст модуля 1C++ или BSL из файла: UTF-8, с BOM или без (так выгружает Конфигуратор). Другая кодировка —
    OSError с понятным текстом (командная строка: «файл: …», код 2), а не трассировка UnicodeDecodeError; замена
    испорченных байт молча меняла бы текст (И = 1; в cp1251 — уже не И)."""
    try:
        return read_utf8(path, keep_newlines=keep_newlines)
    except UnicodeDecodeError as e:
        raise OSError(f"{encoding_error(e)}: модули 1C++ и BSL читаются в UTF-8") from None


def decode_string(raw: str) -> str:
    """Текст литерала "..." без кавычек, с "" -> "."""
    return raw[1:-1].replace('""', '"')


def date_value(raw: str, line: int, col: int) -> str:
    import calendar

    digits = "".join(c for c in raw[1:-1] if "0" <= c <= "9")
    bad = CompileError(f"Неправильная константа типа Дата: {raw} — нужно 8, 12 или 14 цифр существующих даты и "
                       f"времени, как '20260115' или '20260115123045'", line, col)
    if len(digits) not in (8, 12, 14):
        raise bad
    digits = digits.ljust(14, "0")
    if set(digits) == {"0"}:
        return "00010101000000"
    y, mo, d, h, mi, s = (int(digits[a:b]) for a, b in ((0, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14)))
    if not (1 <= y and 1 <= mo <= 12 and 1 <= d <= calendar.monthrange(y, mo)[1] and h < 24 and mi < 60 and s < 60):
        raise bad
    return digits


NAME_START = re.compile(r"[^\W\d]")
EXPONENT = re.compile(r"[eE][+-]?[0-9]")


def _scan_interpolated(code: str, start: int, src: str | None = None, base: int = 0) -> tuple[list, int]:
    """Разбирает $"..." начиная с позиции символа $. src и base — полный текст файла и смещение code в нём (code —
    выражение внутри {} внешней $"…"): по ним строка и колонка ошибки — в файле, а не во фрагменте.

    Возвращает части: ("text", str) или ("expr", исходный_текст, смещение)
    и позицию сразу за закрывающей кавычкой (tokenize добавляет к "expr" полный текст файла). {{ и }} — литеральные скобки,
    "" в текстовой части — кавычка. Внутри {...} строки пишутся как обычно.
    """
    i = start + 2
    parts: list = []
    text: list[str] = []
    n = len(code)

    def at(k: int) -> tuple[int, int]:
        return line_col(src, base + k) if src is not None else line_col(code, k)

    while True:
        if i >= n:
            raise CompileError("Незакрытая интерполированная строка", *at(start))
        ch = code[i]
        if ch == '"':
            if code.startswith('""', i):
                text.append('"')
                i += 2
                continue
            i += 1
            break
        if ch == "{":
            if code.startswith("{{", i):
                text.append("{")
                i += 2
                continue
            if text:
                parts.append(("text", "".join(text)))
                text = []
            j = i + 1
            depth = 0
            while True:
                if j >= n:
                    raise CompileError("Незакрытая скобка { в интерполированной строке", *at(i))
                c = code[j]
                if code.startswith('$"', j):
                    # вложенная интерполяция $"...{$"..."}..." — пропускаем её целиком
                    _, j = _scan_interpolated(code, j, src, base)
                    continue
                if c == '"':
                    m = STRING_RE.match(code, j)
                    if not m:
                        raise CompileError("Незакрытая строка", *at(j))
                    j = m.end()
                    continue
                if c == "'":
                    # литерал даты: разделители в нём любые ('2026}01"01') — скобка и кавычка в нём выражение не кончают
                    m = DATE_RE.match(code, j)
                    if not m:
                        raise CompileError("Незакрытый литерал даты", *at(j))
                    j = m.end()
                    continue
                if code.startswith("//", j):
                    # комментарий до конца строки: кавычка или } в нём не закрывают выражение; в тексте вне {}
                    # // остаётся текстом
                    j = code.find("\n", j)
                    if j < 0:
                        j = n
                    continue
                if c == "{":
                    depth += 1
                elif c == "}":
                    if depth == 0:
                        break
                    depth -= 1
                j += 1
            expr_src = code[i + 1 : j]
            if not expr_src.strip():
                raise CompileError("Пустое выражение {} в интерполированной строке", *at(i))
            parts.append(("expr", expr_src, i + 1))
            i = j + 1
            continue
        if ch == "}":
            if code.startswith("}}", i):
                text.append("}")
                i += 2
                continue
            raise CompileError("Одиночная } в интерполированной строке (нужно }})", *at(i))
        text.append(ch)
        i += 1
    if text:
        parts.append(("text", "".join(text)))
    return parts, i


def token_end(text: str, token: Token) -> int:
    """Смещение после токена в нормализованном исходнике, до пробелов и комментариев."""
    if token.type == "ISTRING":
        return _scan_interpolated(text, token.pos)[1]
    raw = MASTER_RE.match(text, token.pos)
    assert raw is not None  # токен уже прочитан тем же лексером
    return raw.end()


def tokenize(
    code: str, base_pos: int = 0, full_code: str | None = None, comments: list | None = None, *, normalized: bool = False
) -> list[Token]:
    """Разбивает текст на токены.

    base_pos и full_code нужны при разборе выражения внутри $"...{}":
    позиции ошибок считаются по исходному файлу целиком. comments — если задан, в него
    складываются комментарии (строка, колонка, текст): по ним анализатор узнаёт
    «// 1cpp-ignore W301». normalized — текст уже без BOM и с переводами строк LF.
    """
    if full_code is None and not normalized:
        code = normalize_source(code)
    return _tokenize(code, base_pos, full_code, comments, line_locator(full_code if full_code is not None else code))


def _tokenize(code, base_pos, full_code, comments, locate):
    src = full_code if full_code is not None else code
    tokens: list[Token] = []
    pos = 0
    n = len(code)
    while pos < n:
        if code.startswith('$"', pos):
            line, col = locate(base_pos + pos)
            try:
                parts, end = _scan_interpolated(code, pos, src, base_pos)
            except RecursionError:
                raise too_deep(line, col) from None
            # У выражения — смещение и полный текст файла: по ним считаются строка и колонка
            # внутри {}, даже если Parser создан без code.
            parts = [(p[0], p[1], base_pos + p[2], src) if p[0] == "expr" else p for p in parts]
            tokens.append(Token("ISTRING", parts, line, col, base_pos + pos))
            pos = end
            continue
        m = MASTER_RE.match(code, pos)
        if not m:
            ch = code[pos]
            line, col = locate(base_pos + pos)
            if ch == '"':
                raise CompileError("Незакрытая строка", line, col)
            if ch == "'":
                raise CompileError("Незакрытый литерал даты", line, col)
            if ch == "\\" and code[pos + 1 : pos + 2] == '"':
                raise CompileError(
                    "Недопустимый символ '\\': экранирования \\\" в 1С нет — кавычку внутри строки пишут двумя "
                    'подряд: "он сказал ""да"""', line, col,
                )
            raise CompileError(f"Недопустимый символ '{ch}'", line, col)
        kind = m.lastgroup
        value = m.group()
        if kind == "COMMENT" and comments is not None:
            comments.append((*locate(base_pos + pos), value))
        if kind not in ("SKIP", "COMMENT"):
            if kind == "IDENT":
                kind = KEYWORDS.get(value.lower(), "IDENT")
            elif kind == "STRING":
                value = decode_string(value)
            line, col = locate(base_pos + pos)
            # Проверка после полного совпадения исключает откат к целой части у «1.5E6».
            if kind == "NUMBER" and NAME_START.match(code, m.end()):
                hint = ("экспоненциальная запись в литералах не поддерживается"
                        if EXPONENT.match(code, m.end()) else "отделите имя от числа пробелом или точкой с запятой")
                raise CompileError(f"Неправильная числовая константа — {hint}", line, col)
            if kind == "DATE":
                value = (value, date_value(value, line, col))
            if kind == "PREPROC":
                start = src.rfind("\n", 0, base_pos + pos) + 1
                if full_code is not None or src[start:base_pos + pos].strip():
                    raise CompileError(
                        "Директива препроцессора — отдельной строкой между операторами или методами", line, col
                    )
                cut = value.find("//")
                if cut >= 0 and comments is not None:
                    # комментарий в конце строки директивы («#Если Сервер Тогда // …») — как любой: в BSL с --comments,
                    # «// 1cpp-ignore» на ней — W001, раз подавлять на этой строке нечего
                    comments.append((line, col + cut, value[cut:].rstrip()))
                try:
                    value = parse_directive(value, line, col)
                except RecursionError:
                    raise too_deep(line, col) from None
            tokens.append(Token(kind, value, line, col, base_pos + pos))
        pos = m.end()
    line, col = locate(base_pos + n)
    tokens.append(Token("EOF", "", line, col, base_pos + n))
    return tokens
