# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Запуск программ 1C++ в OneScript — настоящей среде BSL без платформы 1С.

Программа транспилируется в BSL, к ней добавляется обвязка (сериализатор
результата и вызов точки входа), скрипт выполняется в oscript. Номера строк
в ошибках OneScript переводятся по карте строк транспилятора в строки
исходника 1C++.

oscript ищется в ONECPP_OSCRIPT (путь к oscript.exe или oscript.dll — тогда
через dotnet), затем в PATH, затем в C:\\Program Files\\OneScript\\bin.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from .nodes import Module
from .preproc import OSCRIPT_SYMBOLS, guard_active, guard_text
from .runtime import fixed_decimal_text
from .transpiler import BSLTranspiler, encode_string

DEFAULT = Path(r"C:\Program Files\OneScript\bin\oscript.exe")
RESULT_MARK = "_1cppРЕЗУЛЬТАТ:"

# Шаблон кода 1С — в '''...''': """" внутри """...""" закрыло бы литерал Python.
# Локальные имена — только с префиксом _1cpp: обычное имя разрешилось бы в Перем модуля
# пользователя, и рекурсивный вызов затёр бы её (Перем Части + вложенный массив дали бы
# «[3, [3]]» вместо «[[1, 2], [3]]»). Запись — как у runtime.serialize: коллекция внутри самой себя — «[…]» на месте
# повтора. _1cppПуть хранит текущую цепочку вложенных коллекций для обнаружения циклов.
SERIALIZER = '''
Функция _1cppСериализовать(_1cppЗначение, _1cppПуть = Неопределено)
    Если _1cppПуть = Неопределено Тогда
        _1cppПуть = Новый Массив;
    КонецЕсли;
    _1cppТип = ТипЗнч(_1cppЗначение);
    Если _1cppЗначение = Неопределено Тогда
        Возврат "Неопределено";
    ИначеЕсли _1cppЗначение = NULL Тогда
        Возврат "NULL";
    ИначеЕсли _1cppТип = Тип("Булево") Тогда
        Возврат ?(_1cppЗначение, "Истина", "Ложь");
    ИначеЕсли _1cppТип = Тип("Число") Тогда
        // Незначащие нули дроби убираем сами: в OneScript число помнит масштаб (1.25 * 2 = 2.50).
        _1cppТекст = Формат(_1cppЗначение, "ЧРД=.; ЧН=0; ЧГ=0");
        Если СтрНайти(_1cppТекст, ".") > 0 Тогда
            Пока СтрЗаканчиваетсяНа(_1cppТекст, "0") Цикл
                _1cppТекст = Лев(_1cppТекст, СтрДлина(_1cppТекст) - 1);
            КонецЦикла;
            Если СтрЗаканчиваетсяНа(_1cppТекст, ".") Тогда
                _1cppТекст = Лев(_1cppТекст, СтрДлина(_1cppТекст) - 1);
            КонецЕсли;
        КонецЕсли;
        Возврат _1cppТекст;
    ИначеЕсли _1cppТип = Тип("Строка") Тогда
        Возврат """" + _1cppЗначение + """";
    ИначеЕсли _1cppТип = Тип("Дата") Тогда
        // как литерал, 14 цифр (runtime.serialize); пустую дату Формат без ДП пишет пустой строкой
        Возврат "'" + Формат(_1cppЗначение, "ДФ=yyyyMMddHHmmss; ДП=00010101000000") + "'";
    ИначеЕсли _1cppТип = Тип("Массив") Тогда
        Если _1cppПуть.Найти(_1cppЗначение) <> Неопределено Тогда
            Возврат "[…]";
        КонецЕсли;
        _1cppПуть.Добавить(_1cppЗначение);
        _1cppЧасти = Новый Массив;
        Для Каждого _1cppЭлемент Из _1cppЗначение Цикл
            _1cppЧасти.Добавить(_1cppСериализовать(_1cppЭлемент, _1cppПуть));
        КонецЦикла;
        _1cppПуть.Удалить(_1cppПуть.ВГраница());
        Возврат "[" + СтрСоединить(_1cppЧасти, ", ") + "]";
    ИначеЕсли _1cppТип = Тип("Структура") Тогда
        Если _1cppПуть.Найти(_1cppЗначение) <> Неопределено Тогда
            Возврат "{…}";
        КонецЕсли;
        _1cppПуть.Добавить(_1cppЗначение);
        _1cppЧасти = Новый Массив;
        Для Каждого _1cppПара Из _1cppЗначение Цикл
            _1cppЧасти.Добавить(_1cppПара.Ключ + ": " + _1cppСериализовать(_1cppПара.Значение, _1cppПуть));
        КонецЦикла;
        _1cppПуть.Удалить(_1cppПуть.ВГраница());
        Возврат "{" + СтрСоединить(_1cppЧасти, ", ") + "}";
    ИначеЕсли _1cppТип = Тип("Соответствие") Тогда
        Если _1cppПуть.Найти(_1cppЗначение) <> Неопределено Тогда
            Возврат "Соответствие{…}";
        КонецЕсли;
        _1cppПуть.Добавить(_1cppЗначение);
        _1cppЧасти = Новый Массив;
        Для Каждого _1cppПара Из _1cppЗначение Цикл
            _1cppЧасти.Добавить(_1cppСериализовать(_1cppПара.Ключ, _1cppПуть) + ": "
                + _1cppСериализовать(_1cppПара.Значение, _1cppПуть));
        КонецЦикла;
        _1cppПуть.Удалить(_1cppПуть.ВГраница());
        Возврат "Соответствие{" + СтрСоединить(_1cppЧасти, ", ") + "}";
    КонецЕсли;
    Возврат "<" + Строка(_1cppТип) + ">";
КонецФункции
'''

# «{Модуль путь / Ошибка в строке: 12,5 / текст}» (у ошибок выполнения — без колонки)
ERROR_HEADER = re.compile(
    r"\{(?:Модуль|Module)\s+(?P<path>[^\r\n]*?)\s*/\s*(?:Ошибка в строке|Error in line):\s*"
    r"(?P<line>\d+)(?:,(?P<col>\d+))?\s*/\s*"
)
ERROR_RE = re.compile(ERROR_HEADER.pattern + r"(?P<text>.*)\}(?=[ \t]*\r?$)", re.S | re.M)


@dataclass
class OScriptError:
    message: str
    line: int = 0  # строка исходника 1C++ (0 — не удалось сопоставить)
    bsl_line: int = 0

    def __str__(self) -> str:
        return (f"строка {self.line}: " if self.line else "") + self.message


@dataclass
class RunResult:
    messages: list[str] = field(default_factory=list)
    result: str | None = None  # каноническая запись значения, как runtime.serialize
    error: OScriptError | None = None
    output: str = ""


def find_oscript() -> list[str] | None:
    """Команда запуска oscript (для subprocess) или None, если его нет."""
    env = os.environ.get("ONECPP_OSCRIPT")
    if env:
        return ["dotnet", env] if env.lower().endswith(".dll") else [env]
    found = shutil.which("oscript")
    if found:
        return [found]
    return [str(DEFAULT)] if DEFAULT.exists() else None


class OScriptTimeout(Exception):
    """Время выполнения OneScript превысило значение --timeout."""


def oscript(*args: str, timeout: int = 120, strip: bool = True) -> tuple[int, str]:
    """Запуск oscript: (код, вывод). strip=False — вывод как есть: run() различает пустые
    сообщения в конце (Сообщить("")), strip() их срезал. Дольше timeout секунд — OScriptTimeout."""
    cmd = find_oscript()
    if not cmd:
        raise FileNotFoundError("oscript не найден: установите OneScript или задайте ONECPP_OSCRIPT")
    if cmd[0] == "dotnet" and not shutil.which("dotnet"):
        raise FileNotFoundError(f"для запуска {cmd[1]} требуется dotnet, он не найден в PATH")
    try:
        proc = subprocess.run([*cmd, "-encoding=utf-8", *args], capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise OScriptTimeout(f"OneScript не завершился за {timeout} с") from None
    out = (proc.stdout + proc.stderr).decode("utf-8", errors="replace").replace("\r\n", "\n")
    return proc.returncode, out.strip() if strip else out


def version() -> str:
    cmd = find_oscript()
    if not cmd:
        return ""
    proc = subprocess.run([*cmd, "-version"], capture_output=True, timeout=60)
    return proc.stdout.decode("utf-8", errors="replace").strip()


def write_script(path: Path, bsl: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(bsl.replace("\r\n", "\n").replace("\n", "\r\n"), encoding="utf-8-sig", newline="")
    return path


def last_error_match(output: str) -> re.Match | None:
    """Ошибка OneScript печатается последней; текст программы может сам содержать «{Модуль»."""
    # Сначала отделяем вывод программы, даже если в нём осталась незакрытая имитация ошибки.
    # Внутри сообщения скобка может завершать строку. Берём последнюю после заголовка.
    start = None
    for header in ERROR_HEADER.finditer(output):
        if header.start() == 0 or output[header.start() - 1] == "\n":
            start = header.start()
    return ERROR_RE.match(output, start) if start is not None else None


def parse_error(output: str, transpiler: BSLTranspiler | None = None) -> OScriptError | None:
    m = last_error_match(output)
    if not m:
        return None
    bsl_line = int(m.group("line"))
    line = transpiler.source_line(bsl_line) if transpiler else 0
    return OScriptError(" ".join(m.group("text").split()), line, bsl_line)


def bsl_literal(value) -> str:
    if isinstance(value, bool):
        return "Истина" if value else "Ложь"
    if isinstance(value, (int, float, Decimal)):
        number = Decimal(str(value)) if isinstance(value, float) else Decimal(value)
        if not number.is_finite():
            # «Infinity» / «NaN» в BSL — имя переменной, а не число
            raise ValueError(f"в 1С нет числа {value}: бесконечность и NaN аргументом не передать")
        # Без экспоненты: str(Decimal("1e2")) = "1E+2" — в BSL это не число.
        return fixed_decimal_text(number, "числовой аргумент OneScript")
    if value is None:
        return "Неопределено"
    # Возврат каретки в литерале не выжил бы чтения текста модуля (переводы строк нормализуются):
    # «а\rб» приходил строкой «аб» — передаём его как Символ(13). Не Символы.ВК:
    # OneScript пускает «Перем Символы;», и тогда это переменная модуля
    return " + Символ(13) + ".join(encode_string(part, "") for part in str(value).split("\r"))


def _run_script(bsl: str, *args: str, timeout: int = 120, strip: bool = True) -> tuple[int, str]:
    with tempfile.TemporaryDirectory(prefix="onecpp-") as tmp:
        script = write_script(Path(tmp) / "program.os", bsl)
        return oscript(*args, str(script), timeout=timeout, strip=strip)


def check(module: Module, transpiler: BSLTranspiler | None = None, bsl: str | None = None) -> tuple[OScriptError | None, str]:
    """oscript -check для транспилированного модуля: (ошибка в строках 1C++ или None, вывод).

    OneScript, как и 1С, считает ошибкой компиляции чтение неопределённой
    переменной. Но он не знает глобального контекста 1С (Справочники,
    Метаданные...) — код, обращающийся к нему, -check не пройдёт.

    transpiler и bsl — уже готовый текст и его транслятор (карта строк): проверяется ровно то, что выведено
    (onecpp bsl --comments --tabs --check), без повторной трансляции с настройками по умолчанию.
    """
    t = transpiler or BSLTranspiler()
    if bsl is None:
        bsl = t.transpile(module)
    code, out = _run_script(bsl, "-check")
    if code == 0:
        return None, out
    return parse_error(out, t) or OScriptError(out), out


def run(module: Module, entry: str | None = None, args=(), timeout: int = 120) -> RunResult:
    """Выполнить тело модуля и (если задано) точку входа; результат — в канонической записи."""
    body = extra_methods = ""
    if entry:
        # вариант, который скомпилирует OneScript: символы препроцессора у него все ложны (а не первый по тексту:
        # функция из #Иначе вызывалась бы как процедура из #Если Клиент)
        named = [m for m in module.methods if m.name.lower() == entry.lower()]
        decl = next((m for m in named if guard_active(m.preproc, OSCRIPT_SYMBOLS)), None)
        if decl is None:
            if named:
                raise ValueError(f"Метод {entry} объявлен только под {guard_text(named[0].preproc)}: OneScript считает "
                                 f"ложными все символы препроцессора, в модуле его нет")
            raise ValueError(f"Метод {entry} не найден в модуле")
        call = f"{decl.name}({', '.join(bsl_literal(a) for a in args)})"
        if decl.is_func:
            extra_methods = SERIALIZER
            body = f"_1cppРезультат = {call};\nСообщить({encode_string(RESULT_MARK, '')} + _1cppСериализовать(_1cppРезультат));"
        else:
            body = f"{call};\nСообщить({encode_string(RESULT_MARK, '')} + \"Неопределено\");"
    t = BSLTranspiler()
    bsl = t.transpile(module, extra_methods=extra_methods, extra_body=body)
    code, out = _run_script(bsl, timeout=timeout, strip=False)
    res = RunResult(output=out)
    err = last_error_match(out) if code != 0 else None
    head = out[: err.start()] if err else out
    # Результат печатается последним и может занимать несколько строк: строка с переводом
    # строки выводится как есть. Поэтому всё после метки — результат.
    # Метку обвязка печатает последней — берём последнюю: Сообщить("_1cppРЕЗУЛЬТАТ:…") из программы не
    # подменяет результат и не съедает сообщения. Не различается только
    # результат-строка, в которой сама есть перевод строки и метка.
    mark = ("\n" + head).rfind("\n" + RESULT_MARK) if entry and code == 0 else -1
    if mark >= 0:
        res.result = head[mark + len(RESULT_MARK):].rstrip("\n")
        head = head[:mark]
    # Каждое Сообщить — строка с переводом строки в конце; пустые и пробельные сообщения —
    # тоже сообщения (rstrip/strip потеряли бы Сообщить("")).
    res.messages = (head[:-1] if head.endswith("\n") else head).split("\n") if head else []
    if code != 0:
        res.error = parse_error(out, t) or OScriptError(out)
    return res
