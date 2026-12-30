# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Числа 1С, точная арифметика, округление и математические функции."""

from __future__ import annotations

import math
import re
import unicodedata
from decimal import MAX_EMAX, MAX_PREC, MIN_EMIN, ROUND_HALF_UP, Context, Decimal

from .runtime_base import NBSP, EmulatorLimit, OneCError

EXACT = Context(prec=MAX_PREC, rounding=ROUND_HALF_UP, Emax=MAX_EMAX, Emin=MIN_EMIN)


MAX_DECIMAL_DIGITS = 100_000  # мантисса степени, целые делимого и делителя, цифры во входном потоке
MAX_DECIMAL_ORDER = 1_000_000  # десятичный порядок и число знаков после запятой у компактного Decimal


def check_decimal_order(adjusted: int, exp: int, operation: str) -> None:
    if adjusted > MAX_DECIMAL_ORDER or exp < -MAX_DECIMAL_ORDER:
        raise EmulatorLimit(f"{operation}: десятичный порядок или число знаков после запятой больше {MAX_DECIMAL_ORDER}")


def check_decimal_digits(size: int, operation: str) -> None:
    if size > MAX_DECIMAL_DIGITS:
        raise EmulatorLimit(f"{operation}: больше {MAX_DECIMAL_DIGITS} цифр в мантиссе")


def _decimal_shape(value: Decimal, operation: str) -> tuple[int, int]:
    if not value.is_finite():
        raise EmulatorLimit(f"{operation}: число должно быть конечным")
    exponent = value.as_tuple().exponent
    adjusted = value.adjusted()
    check_decimal_order(adjusted, exponent, operation)
    check_decimal_digits(adjusted - exponent + 1 if value else 1, operation)
    return adjusted, exponent


def bounded_decimal(value: Decimal, operation: str) -> Decimal:
    """Проверяет исходную запись до замены любого нуля на 0 без знака и масштаба."""
    _decimal_shape(value, operation)
    return value if value else Decimal(0)


def decimal_fixed_digits(value: Decimal) -> tuple[int, int]:
    """Цифры до и после точки при выводе конечного Decimal без экспоненты."""
    return max(1, value.adjusted() + 1) if value else 1, max(0, -value.as_tuple().exponent)


NUMBER_ERR = "Преобразование значения к типу Число не может быть выполнено"


_NUMBER_RE = re.compile(r"([+-]?)(\d*)(?:([.,])(\d*))?(?:E([+-]?\d+))?")


def _trim_decimal_zeros(digits: str, *, leading: bool) -> str:
    if digits.isascii():
        return digits.lstrip("0") if leading else digits.rstrip("0")
    if leading:
        i = 0
        while i < len(digits) and unicodedata.decimal(digits[i]) == 0:
            i += 1
        return digits[i:]
    i = len(digits)
    while i and unicodedata.decimal(digits[i - 1]) == 0:
        i -= 1
    return digits[:i]


def _decimal_fields(ip: str, fp: str, order: int) -> tuple[str, int]:
    """Значащие цифры без нулей по краям и показатель степени десяти."""
    digits = _trim_decimal_zeros(ip + fp, leading=True)
    significant = _trim_decimal_zeros(digits, leading=False)
    return significant, order - len(fp) + len(digits) - len(significant)


def parse_number(text: str) -> Decimal:
    stripped = text.replace(NBSP, "").strip(" \t\n\r")
    if not stripped:
        if text:
            return Decimal(0)
        raise OneCError(NUMBER_ERR, cause=None)
    m = _NUMBER_RE.fullmatch(stripped)
    if not m or not (m.group(2) or m.group(4)) or (m.group(5) is not None and m.group(3) == "."):
        raise OneCError(NUMBER_ERR, cause=None)
    sign, ip, _, fp, exp = m.groups()
    order = 0
    if exp is not None:
        magnitude = _trim_decimal_zeros(exp.lstrip("+-"), leading=True)
        if len(magnitude) > 19:
            raise OneCError(NUMBER_ERR, cause=None)
        order = int(magnitude or "0") * (-1 if exp.startswith("-") else 1)
        if not MIN_EMIN <= order <= MAX_EMAX:
            raise OneCError(NUMBER_ERR, cause=None)

    digits, exponent = _decimal_fields(ip, fp or "", order)
    if not digits:
        return Decimal(0)
    adjusted = exponent + len(digits) - 1
    if (exp is not None and adjusted > 999) or exponent < -999:
        raise OneCError(NUMBER_ERR, cause=None)
    check_decimal_order(adjusted, exponent, "Число")
    check_decimal_digits(len(digits), "Число")
    return Decimal(f"{sign}{digits}E{exponent}")


def to_number(v) -> Decimal:
    if isinstance(v, Decimal):
        return v
    if isinstance(v, bool):
        return Decimal(1 if v else 0)
    if isinstance(v, str):
        return parse_number(v)
    raise OneCError(NUMBER_ERR, cause=None)


def _number(v) -> Decimal:
    try:
        value = to_number(v)
    except OneCError as error:
        error.cause = None
        raise
    return bounded_decimal(value.normalize(EXACT), "Число")


def numeric_operand(v) -> Decimal:
    if isinstance(v, (Decimal, bool, str)):
        return to_number(v)
    raise OneCError(NUMBER_ERR, cause=None)


def negate(v) -> Decimal:
    return bounded_decimal(EXACT.minus(numeric_operand(v)).normalize(EXACT), "Унарный минус")


def int32(v) -> int:
    r = unsigned_integer(v, 32)
    return r - (1 << 32) if r >= 1 << 31 else r


def unsigned_integer(v, bits: int) -> int:
    """Отбросить дробную часть к нулю и оставить младшие биты без разворачивания больших степеней."""
    modulus = 1 << bits
    d = to_number(v)
    sign, digits, exp = d.as_tuple()
    if not isinstance(exp, int):
        raise OneCError("Преобразование значения к типу Число не может быть выполнено", cause=None)
    if exp >= bits:
        r = 0  # 10**bits кратно 2**bits
    elif exp >= 0:
        r = int("".join(map(str, digits[-bits:]))) * pow(10, exp, modulus) % modulus
    elif -exp >= len(digits):
        r = 0
    else:
        cut = len(digits) + exp
        r = int("".join(map(str, digits[max(0, cut - bits):cut]))) % modulus
    return -r % modulus if sign else r


def _add_numbers(a: Decimal, b: Decimal, operation: str) -> Decimal:
    a, b = a.normalize(EXACT), b.normalize(EXACT)
    if not a or not b:
        return bounded_decimal(a or b, operation)
    a_order, a_exp = _decimal_shape(a, operation)
    b_order, b_exp = _decimal_shape(b, operation)
    # Один лишний разряд может сократиться при вычитании почти равных чисел (1000 - 999 = 1).
    if max(a_order, b_order) - min(a_exp, b_exp) > MAX_DECIMAL_DIGITS:
        raise EmulatorLimit(f"{operation}: больше {MAX_DECIMAL_DIGITS} цифр после выравнивания операндов")
    return bounded_decimal(EXACT.add(a, b).normalize(EXACT), operation)


def _frac_groups(exp: int) -> int:
    """Сколько групп по 9 цифр занимает дробная часть нормализованного Decimal."""
    return (8 - exp) // 9 if exp < 0 else 0


def _digits(d: Decimal, exp: int) -> int:
    """Коэффициент числа (цифры без запятой) целым."""
    return int(d.copy_abs().scaleb(-exp, EXACT))


def divide(a: Decimal, b: Decimal) -> Decimal:
    if not b:
        raise ZeroDivisionError
    if not a:
        return Decimal(0)
    a, b = a.normalize(EXACT), b.normalize(EXACT)
    a_sign, a_digits, a_exp = a.as_tuple()
    b_sign, b_digits, b_exp = b.as_tuple()
    operation = "Деление"
    if b_digits == (1,):
        # При делителе ±10^k формула оставляет все значащие цифры частного.
        check_decimal_order(a.adjusted() - b_exp, a_exp - b_exp, operation)
        check_decimal_digits(len(a_digits), operation)
        result = a.scaleb(-b_exp, EXACT)
        return result.copy_negate() if b_sign else result
    sb = _frac_groups(b_exp)
    mantissa_digits = b.adjusted() + 9 * sb + 1
    places = 9 * (_frac_groups(a_exp) - sb + (mantissa_digits + 8) // 9 + 2)
    shift = a_exp - b_exp + places
    if max(len(a_digits) + max(shift, 0), len(b_digits) + max(-shift, 0)) > MAX_DECIMAL_DIGITS:
        raise EmulatorLimit(f"{operation}: больше {MAX_DECIMAL_DIGITS} цифр после масштабирования операндов")
    num, den = _digits(a, a_exp), _digits(b, b_exp)
    if shift >= 0:
        num *= 10**shift
    else:
        den *= 10**-shift
    q, r = divmod(num, den)
    if 2 * r >= den:
        q += 1
    if not q:
        return Decimal(0)  # не 0E-27: снаружи разницы нет, но так понятнее
    coefficient = Decimal(q).normalize(EXACT)
    check_decimal_order(coefficient.adjusted() - places, coefficient.as_tuple().exponent - places, operation)
    result = coefficient.scaleb(-places, EXACT)
    return result.copy_negate() if a_sign != b_sign else result


def numeric_arith(op: str, a, b) -> Decimal:
    a = numeric_operand(a)
    b = to_number(b)
    if op in ("/", "%") and b == 0:
        raise OneCError("Деление на 0", cause=None)
    if op == "/":
        return divide(a, b)
    if op == "-":
        return _add_numbers(a, b.copy_negate(), "Вычитание")
    a, b = a.normalize(EXACT), b.normalize(EXACT)
    operation = "Умножение" if op == "*" else "Остаток"
    if not a or op == "*" and not b:
        return Decimal(0)
    a_order, a_exp = _decimal_shape(a, operation)
    b_order, b_exp = _decimal_shape(b, operation)
    if op == "*":
        # Порядок может вырасти ещё на единицу. Перенос доказан уже по первым цифрам.
        # При 125 × 8 и 2e-10 × 0.5 нормализация уберёт нули справа, заранее отказывать нельзя.
        ad, bd = a.as_tuple().digits, b.as_tuple().digits
        order = a_order + b_order + int(ad[0] * bd[0] >= 10)
        if ad[-1] * bd[-1] % 10:
            exp = a_exp + b_exp
            check_decimal_digits(order - exp + 1, operation)
            check_decimal_order(order, exp, operation)
        else:
            check_decimal_order(order, 0, operation)
        return bounded_decimal(EXACT.multiply(a, b).normalize(EXACT), operation)
    if a.copy_abs() < b.copy_abs():
        return a
    if b.as_tuple().digits == (1,) and a_exp >= b_exp:
        return Decimal(0)
    if a_order - min(a_exp, b_exp) >= MAX_DECIMAL_DIGITS:
        raise EmulatorLimit(f"{operation}: больше {MAX_DECIMAL_DIGITS} цифр после выравнивания операндов")
    return bounded_decimal(EXACT.remainder(a, b).normalize(EXACT), operation)


def round_number(d: Decimal, places: int, rounding: str) -> Decimal:
    d = bounded_decimal(d.normalize(EXACT), "Окр")
    if not d or d.as_tuple().exponent >= -places:
        return d
    if -places > d.adjusted() + 1:
        return Decimal(0)
    q = Decimal(1).scaleb(-places, EXACT)
    return bounded_decimal(d.quantize(q, rounding=rounding, context=EXACT).normalize(EXACT), "Окр")


_DOUBLE_15 = Context(prec=15, rounding=ROUND_HALF_UP)


def _bad_argument(name: str) -> OneCError:
    return OneCError(f"Неправильное значение аргумента встроенной функции ({name})", cause=None)


def _from_double(name: str, value: float) -> Decimal:
    if math.isinf(value) or math.isnan(value):
        raise _bad_argument(name)
    if value == 0:
        return Decimal(0)  # и -0.0: в 1С минуса у нуля нет
    # Явное преобразование сохраняет точное значение double и не сигнализирует FloatOperation.
    return _DOUBLE_15.plus(Decimal.from_float(value)).normalize(EXACT)


def _double_function(name: str, fn):
    def call(x):
        try:
            value = fn(float(to_number(x)))
        except (ValueError, OverflowError):
            raise _bad_argument(name) from None
        return _from_double(name, value)

    return call


EXACT_POW_LIMIT = 10**9


def _pow(base, exponent):
    x, y = to_number(base), to_number(exponent)
    # граница — до int(y): у показателя 1E+99999999 int() строил бы число в сто миллионов цифр
    if y.copy_abs() < EXACT_POW_LIMIT and y == y.to_integral_value():
        n = int(y)
        if n == 0:
            return Decimal(1)  # и Pow(0, 0) = 1; Decimal считает 0 ** 0 неопределённым
        if not x:
            if n < 0:
                raise _bad_argument("Pow")
            return Decimal(0)
        x = x.normalize(EXACT)
        sign, digits, exp = x.as_tuple()
        if digits == (1,):
            order = exp * n
            check_decimal_order(order, order, "Pow")
            return Decimal((sign if n % 2 else 0, (1,), order))
        count = abs(n)
        if len(digits) * count > MAX_DECIMAL_DIGITS:
            raise EmulatorLimit(f"Pow: оценка размера мантиссы больше {MAX_DECIMAL_DIGITS} цифр")
        check_decimal_order(x.adjusted() * count, exp * count, "Pow")
        power = EXACT.power(x, count).normalize(EXACT)
        check_decimal_order(power.adjusted(), power.as_tuple().exponent, "Pow")
        return power if n > 0 else divide(Decimal(1), power)
    if x < 0:
        # через логарифм: отрицательное основание — ошибка и при целом показателе (Pow(-0.5, 1000000000))
        raise _bad_argument("Pow")
    return _from_double("Pow", _double_pow(float(x), float(y)))


_POW = Context(prec=40, Emax=MAX_EMAX, Emin=MIN_EMIN, traps=[])


def _double_pow(x: float, y: float) -> float:
    return float(_POW.power(Decimal.from_float(x), Decimal.from_float(y)))


MATH_FUNCTIONS = {
    "sqrt": _double_function("Sqrt", math.sqrt),
    "exp": _double_function("Exp", math.exp),
    "log": _double_function("Log", math.log),
    "log10": _double_function("Log10", math.log10),
    "sin": _double_function("Sin", math.sin),
    "cos": _double_function("Cos", math.cos),
    "tan": _double_function("Tan", math.tan),
    "asin": _double_function("ASin", math.asin),
    "acos": _double_function("ACos", math.acos),
    "atan": _double_function("ATan", math.atan),
    "pow": _pow,
}
