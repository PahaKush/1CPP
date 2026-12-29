# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Даты 1С, календарные функции и арифметика с точностью 0,0001 секунды."""

from __future__ import annotations

import calendar
import datetime as _dt
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

from .numbers import EXACT, to_number
from .runtime_base import WHITESPACE_1C, EmulatorLimit, OneCError

EMPTY_DATE = _dt.datetime(1, 1, 1)
MAX_DATE = _dt.datetime(9999, 12, 31, 23, 59, 59)
_MAX_SECONDS = (MAX_DATE - EMPTY_DATE).days * 86400 + 86399
_DATE_TICKS = 10_000
_TICK_MICROSECONDS = 100
_MAX_DATE_TICKS = (_MAX_SECONDS + 1) * _DATE_TICKS - 1
_MAX_PRECISE_DATE = MAX_DATE.replace(microsecond=999900)
DATE_ARITIES = (1, 3, 6)
DATE_ERR = "Преобразование значения к типу Дата не может быть выполнено"


def date_from_value(digits: str) -> _dt.datetime:
    """14 цифр ГГГГММДДччммсс (lexer.date_value: литерал уже проверен) -> дата; все нули — пустая."""
    if set(digits) == {"0"}:
        return EMPTY_DATE
    y, mo, d, h, mi, s = (int(digits[a:b]) for a, b in ((0, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14)))
    return _dt.datetime(y, mo, d, h, mi, s)


def _date_parts(y, mo, d, h=0, mi=0, s=0) -> _dt.datetime:
    try:
        return _dt.datetime(y, mo, d, h, mi, s)
    except ValueError:
        raise OneCError(DATE_ERR, cause=None) from None


def to_date(v) -> _dt.datetime:
    """Дата из значения (Дата(Х), Год(Х), НачалоДня(Х)…): дата — она сама, строка — только цифры (пробелы по краям
    можно), 8, 12 или 14, существующие дата и время, все нули — пустая дата; иначе (число, Неопределено, «2026.01.15»)
    — «Преобразование значения к типу Дата не может быть выполнено»."""
    if isinstance(v, _dt.datetime):
        return v
    if isinstance(v, str):
        text = v.strip(WHITESPACE_1C)
        if len(text) in (8, 12, 14) and text.isascii() and text.isdigit():
            try:
                return date_from_value(text.ljust(14, "0"))
            except ValueError:
                raise OneCError(DATE_ERR, cause=None) from None
    raise OneCError(DATE_ERR, cause=None)


def add_seconds(d: _dt.datetime, x: Decimal) -> _dt.datetime:
    """Округление смещения до четырёх дробных разрядов, половина от нуля."""
    if x >= _MAX_SECONDS + 1:
        return _MAX_PRECISE_DATE
    if x <= -(_MAX_SECONDS + 1):
        return EMPTY_DATE
    delta = d - EMPTY_DATE
    ticks = (delta.days * 86400 + delta.seconds) * _DATE_TICKS + delta.microseconds // _TICK_MICROSECONDS
    total = ticks + int(x.scaleb(4, EXACT).to_integral_value(rounding=ROUND_HALF_UP))
    total = min(max(total, 0), _MAX_DATE_TICKS)
    return EMPTY_DATE + _dt.timedelta(microseconds=total * _TICK_MICROSECONDS)


def date_diff(a: _dt.datetime, b: _dt.datetime) -> Decimal:
    delta = a - b
    microseconds = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
    return Decimal(microseconds).scaleb(-6, EXACT).normalize(EXACT)


def present_date(d: _dt.datetime) -> str:
    """Строка(Дата): «15.01.2026 12:30:45», час без ведущего нуля — «01.01.0001 0:00:00»."""
    return f"{d.day:02}.{d.month:02}.{d.year:04} {d.hour}:{d.minute:02}:{d.second:02}"


def _date_component(value) -> int:
    number = to_number(value)
    if not -10000 < number < 10000:
        raise OneCError(DATE_ERR, cause=None)
    return int(number)


def _date(*args):
    """Дата(Строка или Дата) и Дата(Год, Месяц, День[, Час, Минута, Секунда]): числа (и строки с числом) — целая часть к
    нулю (Дата(2026.5, 1, 15) — 2026), несуществующие дата и время, год вне 1–9999 — ошибка. Дата(2026, 1) и
    Дата(2026, 1, 15, 12) 1С не компилирует."""
    if len(args) == 1:
        return to_date(args[0])
    if len(args) in DATE_ARITIES:
        return _date_parts(*(_date_component(a) for a in args))
    raise EmulatorLimit(f"Дата с {len(args)} аргументами — 1С компилирует только 1, 3 или 6")


def _add_month(d, n):
    d = to_date(d)
    base = (d.year - 1) * 12 + d.month - 1
    shift = to_number(n).to_integral_value(rounding=ROUND_DOWN)
    if not -base <= shift < 9999 * 12 - base:
        return EMPTY_DATE
    year_index, month = divmod(base + int(shift), 12)
    year = year_index + 1
    return d.replace(year=year, month=month + 1, day=min(d.day, calendar.monthrange(year, month + 1)[1]), microsecond=0)


def _week_start(d: _dt.datetime) -> _dt.datetime:
    return _dt.datetime(d.year, d.month, d.day) - _dt.timedelta(days=d.weekday())


def _quarter_start(d: _dt.datetime) -> _dt.datetime:
    return _dt.datetime(d.year, (d.month - 1) // 3 * 3 + 1, 1)


def _next(d: _dt.datetime, months: int = 0, days: int = 0) -> _dt.datetime:
    """Последняя секунда перед началом следующего периода (Конец…)."""
    try:
        if months:
            y, m = divmod(d.year * 12 + d.month - 1 + months, 12)
            start = _dt.datetime(y, m + 1, 1)
        else:
            start = d + _dt.timedelta(days=days)
    except (ValueError, OverflowError):  # конец 9999 года
        return MAX_DATE
    return start - _dt.timedelta(seconds=1)


def _week_of_year(d: _dt.datetime) -> int:
    """НеделяГода: первая неделя — с 1 января, недели с понедельника ('20260101' — 1, '20251231' — 53)."""
    first = _dt.datetime(d.year, 1, 1)
    return (d.timetuple().tm_yday - 1 + first.weekday()) // 7 + 1


def _date_function(fn):
    return lambda v: fn(to_date(v))


DATE_BUILTINS = {
    "год": _date_function(lambda d: Decimal(d.year)),
    "месяц": _date_function(lambda d: Decimal(d.month)),
    "день": _date_function(lambda d: Decimal(d.day)),
    "час": _date_function(lambda d: Decimal(d.hour)),
    "минута": _date_function(lambda d: Decimal(d.minute)),
    "секунда": _date_function(lambda d: Decimal(d.second)),
    "деньгода": _date_function(lambda d: Decimal(d.timetuple().tm_yday)),
    "деньнедели": _date_function(lambda d: Decimal(d.weekday() + 1)),
    "неделягода": _date_function(lambda d: Decimal(_week_of_year(d))),
    "началогода": _date_function(lambda d: _dt.datetime(d.year, 1, 1)),
    "началоквартала": _date_function(_quarter_start),
    "началомесяца": _date_function(lambda d: _dt.datetime(d.year, d.month, 1)),
    "началонедели": _date_function(_week_start),
    "началодня": _date_function(lambda d: _dt.datetime(d.year, d.month, d.day)),
    "началочаса": _date_function(lambda d: d.replace(minute=0, second=0, microsecond=0)),
    "началоминуты": _date_function(lambda d: d.replace(second=0, microsecond=0)),
    "конецгода": _date_function(lambda d: _next(_dt.datetime(d.year, 1, 1), months=12)),
    "конецквартала": _date_function(lambda d: _next(_quarter_start(d), months=3)),
    "конецмесяца": _date_function(lambda d: _next(_dt.datetime(d.year, d.month, 1), months=1)),
    "конецнедели": _date_function(lambda d: _next(_week_start(d), days=7)),
    "конецдня": _date_function(lambda d: _next(_dt.datetime(d.year, d.month, d.day), days=1)),
    "конецчаса": _date_function(lambda d: d.replace(minute=59, second=59, microsecond=0)),
    "конецминуты": _date_function(lambda d: d.replace(second=59, microsecond=0)),
    "добавитьмесяц": _add_month,
    "дата": _date,
}
