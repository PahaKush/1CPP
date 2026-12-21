# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Формат(Значение, СтрокаФормата) для чисел, дат и логических значений.

Строка формата — «Ключ=значение; …» (format_strings.key_values). Ключи — с учётом регистра (чг=0 не
действует), русские или английские (ЧГ/NG, ДФ/DF…), повтор — действует последний; строку, которую 1С не разбирает
(значение с пробелом без кавычек, пустая запись в начале), — как без формата. Ошибок Формат не даёт: неизвестный ключ,
неверное число (ЧДЦ=а — 0) и формат не того типа (ЧГ у даты) ничего не меняют. Локаль — ru (Л=ru, ru_RU), en (en,
en_US) и uk (uk, uk_UA: числа и даты цифрами — как ru, Булево — «Так», «Ні»). Названия месяцев и дней недели
для uk и другие локали эмулятор не поддерживает.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Iterator
from decimal import ROUND_HALF_UP, Decimal

from .format_strings import key_values
from .runtime import (
    EMPTY_DATE,
    EXACT,
    NBSP,
    NULL,
    EmulatorLimit,
    bounded_decimal,
    check_decimal_digits,
    check_length,
    decimal_fixed_digits,
    join_limited,
    present,
)

KEY_ALIASES = {"ND": "ЧЦ", "NFD": "ЧДЦ", "NS": "ЧС", "NDS": "ЧРД", "NGS": "ЧРГ", "NZ": "ЧН", "NLZ": "ЧВН", "NG": "ЧГ",
               "NN": "ЧО", "NF": "ЧФ", "DF": "ДФ", "DLF": "ДЛФ", "DE": "ДП", "BF": "БЛ", "BT": "БИ", "L": "Л"}
KEYS = frozenset(KEY_ALIASES.values())
KEYS_BY_TYPE = {
    "Число": frozenset(key for key in KEYS if key.startswith("Ч")),
    "Дата": frozenset(key for key in KEYS if key.startswith("Д")),
    "Булево": frozenset(key for key in KEYS if key.startswith("Б")),
    "Строка": frozenset(),
}
UNCLOSED_TAIL = frozenset({"ЧДЦ", "ЧРД", "ЧН"})
UNCLOSED_IGNORED = frozenset({"ДФ", "ДЛФ", "БЛ", "БИ", "Л"})


def parse_format(fmt) -> dict[str, str]:
    """Строка формата -> {ключ (русский): значение}; последний повтор ключа побеждает. Незакрытая кавычка — значение
    до конца строки у UNCLOSED_TAIL, без ключа у UNCLOSED_IGNORED; записи после неё не действуют."""
    if fmt is None:
        return {}
    out: dict[str, str] = {}
    stop: list = []
    for key, value in key_values(present(fmt), stop):
        key = KEY_ALIASES.get(key, key)
        if key in KEYS:
            out[key] = value
    if stop and stop[0].unclosed is not None:
        key = KEY_ALIASES.get(stop[0].code, stop[0].code)
        if key in UNCLOSED_TAIL:
            out[key] = stop[0].unclosed
        elif key in KEYS and key not in UNCLOSED_IGNORED:
            raise EmulatorLimit(f"незакрытая кавычка в значении {stop[0].code} строки Формат — "
                                "закройте кавычку или запустите программу в 1С")
    return out


def _int(text: str) -> int:
    """Число в значении ключа: ведущие цифры со знаком (ЧДЦ=2,5 — 2, ЧДЦ=2=3 — 2), иначе 0."""
    m = re.match(r"\s*([+-]?[0-9]+)", text)
    try:
        return int(m.group(1)) if m else 0
    except ValueError:
        raise EmulatorLimit("Слишком большое число в строке Формат") from None


def _locale(opts: dict[str, str]) -> str:
    loc = opts.get("Л", "ru").strip().lower()
    if loc in ("", "ru", "ru_ru"):
        return "ru"
    if loc in ("en", "en_us"):
        return "en"
    if loc in ("uk", "uk_ua"):
        return "uk"
    raise EmulatorLimit(f"Формат с Л={opts['Л']}: доступны локали ru, en и частично uk (числа, Булево и даты цифрами) "
                        f"— запустите программу в 1С")


BOOLEANS = {"ru": ("Да", "Нет"), "en": ("Yes", "No"), "uk": ("Так", "Ні")}


def format_value(value, fmt=None) -> str:
    opts = parse_format(fmt)
    if value is None or value is NULL:
        return ""
    if isinstance(value, bool):
        key = "БИ" if value else "БЛ"
        if key in opts:
            check_length(len(opts[key]), "результат Формат")
            return opts[key]
        yes, no = BOOLEANS[_locale(opts)]
        return yes if value else no
    if isinstance(value, Decimal):
        return format_number(value, opts)
    if isinstance(value, _dt.datetime):
        return format_date(value, opts)
    return present(value)


# ---------- числа ----------


def _groups(spec: str | None) -> tuple[int, int]:
    """ЧГ -> (первая группа, повтор): ЧГ=3 — одна группа (1234 567), ЧГ=3,0 — 3 и дальше по 3, ЧГ=3,2 — 3, дальше по 2
    (1 23 45 67 89 012), третье и дальше не учитываются (3,1,2 — 3, дальше по 1); 0 первым или пусто — без групп."""
    if spec is None:
        return 3, 3
    sizes = [_int(x) for x in spec.split(",")]
    first = sizes[0] if sizes else 0
    if first <= 0:
        return 0, 0
    if len(sizes) == 1:
        return first, 0
    return first, sizes[1] if sizes[1] > 0 else first


def _group_count(length: int, first: int, repeat: int) -> int:
    if first <= 0 or length <= first:
        return 0
    return (length - first - 1) // repeat + 1 if repeat else 1


def _group(digits: str, first: int, repeat: int, sep: str) -> str:
    if first <= 0 or len(digits) <= first:
        return digits
    end = len(digits) - first
    parts = [digits[-first:]]
    repeat = repeat or end
    for stop in range(end, 0, -repeat):
        parts.append(digits[max(0, stop - repeat):stop])
    return sep.join(reversed(parts))


_NEGATIVE = {0: "({})", 1: "-{}", 2: "- {}", 3: "{}-", 4: "{} -"}


def format_number(value: Decimal, opts: dict[str, str]) -> str:
    """ЧЦ — всего разрядов (с ним ЧДЦ по умолчанию 0; не помещается целая часть — девятки: ЧЦ=5 у 1234567 — 99 999;
    проверка до округления, после него лишние разряды слева отбрасываются: 999,5 при ЧЦ=3 — «000»); ЧДЦ — разрядов
    дроби, округление — половина от нуля, без ЧДЦ — все разряды; ЧС — сдвиг (деление на 10^ЧС); ЧРД, ЧРГ — первый
    символ; ЧН — ноль: без него пусто, пустой — ноль по формату, иначе текст (ноль — и округлённое до целого нуля, а
    0,001 при ЧДЦ=2 — «0,00» без знака); ЧВН — ведущие нули до разрядов ЧЦ; ЧГ — группы (_groups); ЧО — вид
    отрицательного (0 — скобки, 1 — «-», по умолчанию, 2 — «- », 3 — минус после, 4 — « -» после); ЧФ — шаблон, каждое
    «Ч» — число."""
    loc = _locale(opts)
    digits_total = max(0, _int(opts["ЧЦ"])) if "ЧЦ" in opts else 0
    frac = max(0, _int(opts["ЧДЦ"])) if "ЧДЦ" in opts else (0 if "ЧЦ" in opts else None)  # и при ЧЦ=0
    if digits_total and frac is not None and frac > digits_total:
        frac = digits_total
    try:
        x = value.scaleb(-_int(opts["ЧС"]), EXACT) if "ЧС" in opts else value
    except ArithmeticError:
        raise EmulatorLimit("Слишком большой сдвиг ЧС в строке Формат") from None
    negative = x < 0
    x = x.copy_abs().normalize(EXACT)
    int_digits = digits_total - frac if digits_total else None
    # цифр целой части до округления — по порядку числа: int(x) и str() у Python упираются в 4300 цифр
    whole_digits = x.adjusted() + 1 if x >= 1 else 0
    overflow = int_digits is not None and whole_digits > int_digits
    if not overflow and frac is not None and x.as_tuple().exponent < -frac:
        # Если знаков уже достаточно, дополняем текст нулями. Decimal нужен только для собственно округления.
        check_decimal_digits(max(1, x.adjusted() + frac + 1), "Формат")
        x = x.quantize(Decimal(1).scaleb(-frac, EXACT), rounding=ROUND_HALF_UP, context=EXACT).normalize(EXACT)
    if (not x and not frac) or not value:
        zero = opts.get("ЧН")
        if zero != "":
            check_length(len(zero or ""), "результат Формат")
            return zero or ""
    if not x:
        negative = False  # -0,001 при ЧДЦ=2 — «0,00»

    whole, scale = decimal_fixed_digits(x)
    fraction = scale if frac is None else frac
    if int_digits is not None:
        whole = int_digits if overflow or "ЧВН" in opts else min(whole, int_digits)
    group_sep = (opts.get("ЧРГ") or "")[:1] or (NBSP if loc != "en" else ",")  # uk — как ru
    dec_sep = (opts.get("ЧРД") or "")[:1] or ("," if loc != "en" else ".")
    first, repeat = _groups(opts.get("ЧГ"))
    sign = _NEGATIVE.get(_int(opts.get("ЧО", "1")), "-{}") if negative else "{}"
    length = whole + _group_count(whole, first, repeat) * len(group_sep) + len(sign) - 2
    if fraction:
        length += len(dec_sep) + fraction
    template = opts.get("ЧФ", "Ч")
    slots = template.count("Ч")
    check_length(len(template) + slots * (length - 1), "результат Формат")
    if not slots:
        return template
    if overflow:
        int_text, frac_text = "9" * whole, "9" * fraction
    else:
        # При переносе из дроби после округления может появиться один лишний целый разряд.
        bounded_decimal(x, "Формат")
        int_text, _, frac_text = format(x, "f").partition(".")
        int_text = int_text[-whole:].rjust(whole, "0") if whole else ""
        frac_text = frac_text.ljust(fraction, "0")
    digits = _group(int_text, first, repeat, group_sep)
    number = sign.format(digits + (dec_sep + frac_text if frac_text else ""))
    return template.replace("Ч", number)


# ---------- даты ----------

MONTHS = ["Январь", "Февраль", "Март", "Апрель", "Май", "Июнь", "Июль", "Август", "Сентябрь", "Октябрь", "Ноябрь",
          "Декабрь"]
MONTHS_GEN = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября",
              "декабря"]
MONTHS_ABBR = ["янв.", "февр.", "март", "апр.", "май", "июнь", "июль", "авг.", "сент.", "окт.", "нояб.", "дек."]
MONTHS_ABBR_GEN = ["янв.", "февр.", "марта", "апр.", "мая", "июня", "июля", "авг.", "сент.", "окт.", "нояб.", "дек."]
DAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
DAYS_ABBR = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
EN_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]
EN_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# ДЛФ: вид -> формат ДФ (ru, en); DD — «5 января 2026 г.», перед «г.» — неразрывный пробел
LOCAL_FORMATS = {
    "D": ("dd.MM.yyyy", "M/d/yyyy"), "DD": ("d MMMM yyyy'" + NBSP + "г.'", "MMMM d, yyyy"),
    "T": ("H:mm:ss", "h:mm:ss tt"), "TT": ("H:mm:ss", "h:mm:ss tt"), "DT": ("dd.MM.yyyy H:mm:ss", "M/d/yyyy h:mm:ss tt"),
    "DDT": ("d MMMM yyyy'" + NBSP + "г.' H:mm:ss", "MMMM d, yyyy h:mm:ss tt"),
}
LOCAL_ALIASES = {"Д": "D", "ДД": "DD", "В": "T", "ВВ": "TT", "ДВ": "DT", "ДДВ": "DDT"}
# Русские буквы ДФ: д — d, М — M, г — y, Ч — H, ч — h, м — m, с — s, к — q (Д, Г, тт — не буквы формата)
RUSSIAN = {"д": "d", "М": "M", "г": "y", "Ч": "H", "ч": "h", "м": "m", "с": "s", "к": "q"}
MAX_RUN = {"d": 4, "M": 4, "y": 4, "H": 2, "h": 2, "m": 2, "s": 2, "q": 2, "t": 2}


def format_date(d: _dt.datetime, opts: dict[str, str]) -> str:
    """Пустая дата — ДП (без него пусто); ДФ важнее ДЛФ, в каком порядке они ни были (ДФ= — пусто); ДЛФ — D, DD, T, TT,
    DT, DDT и русские Д, ДД, В, ВВ, ДВ, ДДВ; без них и с неизвестным ДЛФ — «05.01.2026 9:05:07»."""
    loc = _locale(opts)
    if d == EMPTY_DATE:
        text = opts.get("ДП", "")
        check_length(len(text), "результат Формат")
        return text
    if "ДФ" in opts:
        return custom_date(d, opts["ДФ"], loc)
    kind = opts.get("ДЛФ", "").upper()  # без учёта регистра: ДЛФ=d — D
    kind = LOCAL_ALIASES.get(kind, kind)
    ru, en = LOCAL_FORMATS.get(kind, LOCAL_FORMATS["DT"])
    return custom_date(d, en if loc == "en" else ru, loc)  # uk цифрами — как ru, DD — с месяцем словом (предел)


def _tokens(fmt: str) -> Iterator[tuple[str, str]]:
    """ДФ -> [(«lit», текст) | (буква, повтор)]: литерал — в одинарных или двойных кавычках ("" — пустой), незакрытая
    кавычка — остаток буквально (а в самом конце — она сама); буква — серия одной буквы не длиннее MAX_RUN (длиннее —
    как есть: yyyyy, MMMMMM, HHH)."""
    i, n = 0, len(fmt)
    while i < n:
        ch = fmt[i]
        if ch in "'\"":
            k = fmt.find(ch, i + 1)
            if k >= 0:
                yield "lit", fmt[i + 1:k]
                i = k + 1
            else:
                yield "lit", fmt[i + 1:] or ch
                i = n
            continue
        letter = RUSSIAN.get(ch, ch)
        if letter in MAX_RUN:
            j = i
            while j < n and fmt[j] == ch:
                j += 1
            run = j - i
            yield (letter, str(run)) if run <= MAX_RUN[letter] else ("lit", fmt[i:j])
            i = j
            continue
        yield "lit", ch
        i += 1


def custom_date(d: _dt.datetime, fmt: str, loc: str = "ru") -> str:
    """ДФ: d, dd, ddd (Пн), dddd (понедельник); M, MM, MMM (янв.), MMMM (Январь; рядом с днём месяца — родительный:
    «5 января», и у сокращения — «5 марта»); y, yy — две цифры года, yyy, yyyy — четыре; H, HH, h, hh (12 часов: 0 —
    12); m, mm, s, ss; q, qq — квартал; t, tt — AM/PM (и в ru); русские — RUSSIAN."""
    genitive = any(t == "d" and int(r) <= 2 for t, r in _tokens(fmt))
    return join_limited(_date_parts(d, fmt, loc, genitive), "", "результат Формат")


def _date_parts(d: _dt.datetime, fmt: str, loc: str, genitive: bool) -> Iterator[str]:
    for t, r in _tokens(fmt):
        if t == "lit":
            yield r
            continue
        n = int(r)
        if loc == "uk" and t in "dM" and n >= 3:
            raise EmulatorLimit("Формат с Л=uk: для этой локали доступны числа, Булево и даты цифрами. "
                                "Для названий месяцев и дней недели запустите программу в 1С")
        if t == "d":
            if n <= 2:
                yield str(d.day).zfill(n)
            elif loc == "en":
                yield EN_DAYS[d.weekday()][:3] if n == 3 else EN_DAYS[d.weekday()]
            else:
                yield DAYS_ABBR[d.weekday()] if n == 3 else DAYS[d.weekday()]
        elif t == "M":
            if n <= 2:
                yield str(d.month).zfill(n)
            elif loc == "en":
                yield EN_MONTHS[d.month - 1][:3] if n == 3 else EN_MONTHS[d.month - 1]
            elif n == 3:
                yield (MONTHS_ABBR_GEN if genitive else MONTHS_ABBR)[d.month - 1]
            else:
                yield (MONTHS_GEN if genitive else MONTHS)[d.month - 1]
        elif t == "y":  # y — без ведущего нуля (2005 — «5»), yy — две цифры, yyy и yyyy — четыре
            yield str(d.year % 100).zfill(n) if n <= 2 else str(d.year).zfill(4)
        elif t == "H":
            yield str(d.hour).zfill(n)
        elif t == "h":
            yield str(d.hour % 12 or 12).zfill(n)
        elif t == "m":
            yield str(d.minute).zfill(n)
        elif t == "s":
            yield str(d.second).zfill(n)
        elif t == "q":
            yield str((d.month - 1) // 3 + 1).zfill(n)
        elif t == "t":
            yield "AM" if d.hour < 12 else "PM"
