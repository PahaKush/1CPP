# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Правила «упадёт при выполнении» до запуска: литералы и вычислимые вызовы (W204, I401), строки (W313, W315),
операции над значениями известного вида и условия-константы (W308: и позиция СтрНайти против отрицательного), тип
против литерала другого вида (W330), строка Формат и НСтр, которую 1С разбирает не до конца (W329) — примесь Analyzer."""

from __future__ import annotations

import itertools
from decimal import Decimal
from functools import lru_cache
from types import SimpleNamespace

from .. import runtime as rt
from ..format_strings import key_values, localized_entries, localized_text
from ..formatting import KEY_ALIASES, KEYS, KEYS_BY_TYPE, UNCLOSED_IGNORED, UNCLOSED_TAIL
from ..nodes import (
    ArrayLit,
    BinOp,
    BoolLit,
    DateLit,
    FuncCall,
    NewDynamic,
    NewObj,
    Node,
    NullLit,
    PropAccess,
    SkippedArg,
    StringLit,
    StructLit,
    ThrowStmt,
    UnaryOp,
    UndefLit,
    VarRef,
)
from .common import (
    BOOL_ERR,
    BSL_CONTINUATION,
    C_ESCAPE,
    COLLECTIONS,
    ORDERABLE,
    UNDEFINED_ARGS,
    Scope,
    conditions,
    date_arithmetic_error,
    diagnostic_number,
    literal_number,
    literal_type,
    not_a_boolean,
    not_a_number,
    platform_method_table,
    reference_type,
)
from .diagnostics import RULES

# W204 на литералах: не вычислять — свои правила (Число, СтрНайти с Неопределено…), побочное действие, контекст выполнения
NOT_CONSTANT = frozenset({"сообщить", "число", "текущаядата", "текущаяуниверсальнаядата", "информацияобошибке",
                          "описаниеошибки", "продолжитьвызов", "вычислить", "стрначинаетсяс", "стрзаканчиваетсяна",
                          "стршаблон"})  # СтрШаблон — прямой разбор шаблона: template_rules
NOT_LITERAL = object()
# встроенная функция -> позиции, литерал в которых сам решает, будет ли ошибка (Макс и Мин — NULL или Неопределено
# в любой позиции): lint.partial_call_rules
PARTIAL_LITERAL = {"лев": {1}, "прав": {1}, "сред": {1, 2}, "окр": {1, 2},
                   "стрполучитьстроку": {1}, "макс": set(), "мин": set()}
# значения на место переменной: всех видов, что бывают в переменной (массив — новый на каждый набор), и значения
# перечислений, которые знает эмулятор (в переменной может быть НаправлениеПоиска.СКонца)
PARTIAL_SAMPLES = ("абв", "", Decimal(1), Decimal("2.5"), Decimal(0), True, None, rt.NULL, lambda: rt.Array([]),
                   rt.SEARCH_FROM_END, rt.ROUND_15_AS_10)
PARTIAL_BLAME_LIMIT = 200  # наборов, среди которых ищется ошибка самого литерала (иначе — первая)
POSITION_FUNCTIONS = frozenset({"стрнайти", "найти"})
TYPE_FUNCTIONS = frozenset({"типзнч", "тип"})
FLIPPED = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "==": "==", "!=": "!="}


def sampled(values: list, at, combo) -> list:
    """Аргументы: values, где на местах at — значения combo (массив — новый)."""
    args = list(values)
    for i, sample in zip(at, combo, strict=True):
        args[i] = sample() if callable(sample) else sample
    return args


def call_error(name: str, fn, args: list) -> str | None:
    """Текст ошибки 1С, если эмулятор не вычисляет встроенную функцию на этих значениях; None — вычисляет или упёрся в
    свой предел (не ошибка 1С)."""
    try:
        args = rt.fill_skipped(name, fn, args)
        rt.check_arity(name, fn, args)
        fn(*args)
    except rt.OneCError as e:
        return e.message
    except Exception:  # noqa: BLE001 — предел эмулятора (EmulatorLimit и др.) — не ошибка 1С
        return None
    return None


@lru_cache(maxsize=1)
def constant_builtins() -> dict:
    """Встроенные функции эмулятора без машины: для литералов им её состояние не нужно."""
    return rt.make_builtins(SimpleNamespace(messages=[], current_error=None))


def constant_value(n: Node, names: set[str]):
    """Значение литерала, как его видит эмулятор; иначе NOT_LITERAL."""
    v = literal_number(n)
    if v is not None:
        return v
    if isinstance(n, StringLit):
        return rt.to_utf16(n.value)
    if isinstance(n, BoolLit):
        return n.value
    if isinstance(n, UndefLit):
        return None
    if isinstance(n, NullLit):
        return rt.NULL
    if isinstance(n, DateLit):
        return rt.date_from_value(n.value)
    if isinstance(n, SkippedArg):
        return rt.SKIPPED
    if isinstance(n, FuncCall) and n.name.lower() in ("тип", "type") and len(n.args) == 1 \
            and isinstance(n.args[0], StringLit):
        # Тип("Число") — значение типа, как в эмуляторе; имя, которого он не знает (ПеречислениеСсылка.Х — предел
        # эмулятора, «Чисо» — ошибка), — не литерал: своё замечание у самого Тип
        try:
            return rt.type_by_name(n.args[0].value)
        except (rt.OneCError, rt.EmulatorLimit):
            return NOT_LITERAL
    if isinstance(n, PropAccess) and isinstance(n.obj, VarRef) and n.obj.name.lower() not in names:
        # Значение перечисления платформы, которое знает эмулятор: НаправлениеПоиска.СКонца.
        # Параметр или объявленная Перем могут перекрыть имя перечисления.
        holder = rt.GLOBAL_OBJECTS.get(n.obj.name.lower())
        value = holder.fields.get(n.prop.lower()) if holder is not None else None
        if isinstance(value, rt.EnumValue):
            return value
    return NOT_LITERAL


# Pow на литералах с точным целым показателем: цифр в результате — около цифр основания на показатель
POW_DIGITS_LIMIT = 10_000


def huge_power(base, exponent=rt.SKIPPED) -> bool:
    try:
        base, exponent = rt.to_number(base), rt.to_number(exponent)
    except rt.OneCError:  # не число — ошибку покажет вычисление (call_error)
        return False
    except rt.EmulatorLimit:
        return True  # уже приведение вышло за бюджет вычисления
    if not base or base.copy_abs() == 1:
        return False
    if exponent != exponent.to_integral_value() or exponent.copy_abs() >= rt.EXACT_POW_LIMIT:
        return False
    return len(base.normalize(rt.EXACT).as_tuple().digits) * abs(int(exponent)) > POW_DIGITS_LIMIT


class RuntimeRules:
    """Значения, вычислимые до запуска, и операции над ними (примесь Analyzer)."""

    # ----- W204, I401: литералы -----

    def literal_rules(self, scope: Scope) -> None:
        names = scope.shadow | scope.visible_module | scope.visible_outer
        # что заменяет СтрЗаменить — текст как есть, не опечатка (для W313)
        decoded = {
            id(c.args[1]) for c in scope.nodes
            if isinstance(c, FuncCall) and not self.user_method(c) and rt.BUILTIN_ALIASES.get(c.name.lower(), c.name.lower()) == "стрзаменить"
            and len(c.args) >= 2
        }
        for n in scope.nodes:
            if isinstance(n, NewObj):
                kind = literal_type(n)
                if kind in ("Структура", "ФиксированнаяСтруктура") and n.args and isinstance(n.args[0], StringLit):
                    self.duplicate_key_rules(n.args[0], kind, len(n.args) - 1)
                if kind == "Массив":
                    for a in n.args:
                        if len(n.args) == 1 and isinstance(a, NewObj) and a.type_name.lower() in (
                                "фиксированныймассив", "fixedarray"):
                            continue  # Новый Массив(ФиксированныйМассив) — копия
                        v = literal_number(a)
                        if v is None and isinstance(a, (StringLit, BoolLit)):
                            try:
                                v = rt.to_number(constant_value(a, names))
                            except (rt.OneCError, rt.EmulatorLimit):
                                pass
                        # пропуск — тоже Неопределено: Новый Массив(,) падает так же
                        if ((v is not None and v < 1) or isinstance(a, (UndefLit, SkippedArg, DateLit))
                                or not_a_number(a)):
                            self.add("W204", a, "Ошибка при вызове конструктора (Массив): размер — целое не меньше 1")
                elif kind == "Структура" and n.args and isinstance(n.args[0], StringLit):
                    keys = [k for k in n.args[0].value.split(",") if k.strip()]
                    bad = [k.strip() for k in keys if not rt.valid_key(k)]
                    if bad:
                        self.add("W204", n.args[0], f"Ошибка при вызове конструктора (Структура): неправильное имя ключа «{bad[0]}»")
                elif kind == "Соответствие" and len(n.args) == 1 and literal_type(n.args[0]) is not None and not (
                        isinstance(n.args[0], NewObj) and n.args[0].type_name.lower() in ("фиксированноесоответствие",
                                                                                           "fixedmap")):
                    self.add("W204", n.args[0], "Ошибка при вызове конструктора (Соответствие): параметр — только "
                                                "ФиксированноеСоответствие")
                elif kind == "ФиксированныйМассив":
                    if len(n.args) != 1:
                        self.add("W204", n, "Конструктор не обнаружен (ФиксированныйМассив): нужен один Массив")
                    elif literal_type(n.args[0]) not in (None, "Массив"):
                        self.add("W204", n.args[0], "Ошибка при вызове конструктора (ФиксированныйМассив)")
                elif kind == "ФиксированнаяСтруктура" and n.args:
                    first = n.args[0]
                    if isinstance(first, StringLit):
                        bad = [k.strip() for k in first.value.split(",") if k.strip() and not rt.valid_key(k.strip())]
                        if bad:
                            self.add("W204", first, f"Ошибка при вызове конструктора (ФиксированнаяСтруктура): "
                                                    f"неправильное имя ключа «{bad[0]}»")
                    elif literal_type(first) not in (None, "Структура"):
                        self.add("W204", first, "Ошибка при вызове конструктора (ФиксированнаяСтруктура)")
                elif n.type_name.lower() in ("уникальныйидентификатор", "uuid") and n.args \
                        and (first := constant_value(n.args[0], names)) is not NOT_LITERAL:
                    # литерал, из которого 1С идентификатор не сделает: «не-uuid», без дефисов, Неопределено, число
                    try:
                        rt.new_object(n.type_name, [first])
                    except rt.OneCError as e:
                        self.add("W204", n.args[0], e.message)
                elif kind == "ФиксированноеСоответствие":
                    if len(n.args) != 1:
                        self.add("W204", n, "Конструктор не обнаружен (ФиксированноеСоответствие): нужно Соответствие")
                    elif literal_type(n.args[0]) not in (None, "Соответствие"):
                        self.add("W204", n.args[0], "Ошибка при вызове конструктора (ФиксированноеСоответствие)")
            elif self.user_method(n):
                continue
            elif isinstance(n, (FuncCall, NewDynamic)) and self.type_name_literal_error(n, scope):
                continue
            elif isinstance(n, FuncCall) and n.name.lower() in ("число", "number") and len(n.args) == 1:
                if isinstance(n.args[0], StringLit) and not_a_number(n.args[0]):
                    self.add("W204", n.args[0], f"{rt.NUMBER_ERR}: «{n.args[0].value}» не число для 1С")
                elif isinstance(n.args[0], (UndefLit, NullLit, DateLit)) or not_a_number(n.args[0]):
                    # Число(Неопределено), Число(NULL), дата и объекты — та же ошибка преобразования
                    self.add("W204", n.args[0], rt.NUMBER_ERR)
            elif isinstance(n, FuncCall):
                self.undefined_arg_rules(n)
                self.constant_call_rules(n, names)
                self.template_rules(n)
            elif isinstance(n, ThrowStmt) and n.args:
                for pos, what in ((1, "категория — КатегорияОшибки"), (4, "причина — ИнформацияОбОшибке")):
                    a = n.args[pos] if len(n.args) > pos else None
                    if a is not None and literal_type(a) not in (None, "Неопределено"):
                        self.add("W204", a, f"Ошибка при вызове метода контекста (rt$raise): {what} или Неопределено — "
                                            f"1С вместо исключения с текстом падает на аргументе")
            elif isinstance(n, UnaryOp) and n.op in "-+" and (not_a_number(n.operand) or isinstance(n.operand, DateLit)):
                self.add("W204", n, rt.NUMBER_ERR)
            elif isinstance(n, UnaryOp) and n.op == "!" and not_a_boolean(n.operand):
                self.add("W204", n, BOOL_ERR)
            elif isinstance(n, StringLit):
                if "\\" in n.value and id(n) not in decoded:
                    self.escape_rules(n)
                if "\n" in n.value:
                    self.continuation_rules(n)

    def duplicate_key_rules(self, keys: StringLit, kind: str, values: int) -> None:
        seen: dict[str, tuple[str, int]] = {}
        names = [k.strip() for k in keys.value.split(",") if k.strip()]
        for i, k in enumerate(names):
            if k.lower() in seen and (seen[k.lower()][1] < values or i < values):
                self.add("W324", keys, f"ключ «{k}» в {kind}(\"…\") повторяется («{seen[k.lower()][0]}» выше), а значения "
                                       f"переданы: 1С не даёт ошибки — значение первого затрёт последнее")
                return
            seen.setdefault(k.lower(), (k, i))

    def continuation_rules(self, n: StringLit) -> None:
        rest = n.value.split("\n")[1:]
        # «|» у всех продолжений с начала строки, без отступа, — текст самой строки: так frombsl переводит BSL-строку,
        # чей текст начинается с «|» (||колонка| -> |колонка|); по-BSL продолжение пишут с отступом
        if rest and all(BSL_CONTINUATION.match(s) for s in rest) and any(s[:1] in (" ", "\t") for s in rest):
            self.add("W315", n, "строка продолжается с «|», как в BSL: в 1C++ отступ и «|» входят в текст строки — "
                                "продолжение пишут с начала строки, без «|» (в BSL транслятор поставит «|» сам)")

    def undefined_arg_rules(self, n: FuncCall) -> None:
        key = rt.BUILTIN_ALIASES.get(n.name.lower(), n.name.lower())
        for (fn, pos), (error, tip) in UNDEFINED_ARGS.items():
            if key == fn and len(n.args) > pos and isinstance(n.args[pos], UndefLit):
                self.add("W204", n.args[pos], f"{error.format(name=n.name)}: Неопределено здесь не пропуск — {tip}")
        if key in ("стрначинаетсяс", "стрзаканчиваетсяна") and len(n.args) > 1:
            a = n.args[1]
            if isinstance(a, SkippedArg) or (isinstance(a, StringLit) and a.value == ""):
                self.add("W204", a, f"Ошибка при вызове метода контекста ({n.name}): пустая подстрока — 1С её не "
                                    f"принимает, а не отвечает Истина")

    def constant_call_rules(self, n: FuncCall, names: set[str]) -> None:
        key = rt.BUILTIN_ALIASES.get(n.name.lower(), n.name.lower())
        if key in NOT_CONSTANT or not n.args or any(
                key == fn and len(n.args) > pos and isinstance(n.args[pos], UndefLit) for fn, pos in UNDEFINED_ARGS):
            return
        fn = constant_builtins().get(key)
        if fn is None:
            return
        values = [constant_value(a, names) for a in n.args]
        if any(v is NOT_LITERAL for v in values):
            self.partial_call_rules(n, key, fn, values)
            return
        if key == "pow" and len(values) == 2 and huge_power(values[0], values[1]):
            return
        error = call_error(n.name, fn, values)
        if error:
            self.add("W204", n, f"{error}: {n.name} на этих значениях 1С не вычислит")

    def partial_call_rules(self, n: FuncCall, key: str, fn, values: list) -> None:
        if key == "стрнайти" and 3 <= len(values) <= 5:
            # Неизвестные опции могут быть корректны. Длина случайного образца строки ничего не доказывает.
            args = rt.fill_skipped(n.name, fn, [rt.SKIPPED if v is NOT_LITERAL else v for v in values])
            try:
                length = None if values[0] is NOT_LITERAL else len(rt.present(args[0]))
                rt.str_find_options(length, *args[2:])
            except rt.EmulatorLimit:
                pass
            except rt.OneCError as error:
                self.add("W204", n, f"{error.message}: {n.name} с такими литералами 1С не вычислит при любых значениях переменных")
            return
        positions = PARTIAL_LITERAL.get(key, frozenset())
        if key in ("макс", "мин"):
            decisive = any(v is rt.NULL or v is None for v in values)  # Неопределено — литерал, пропуск — SKIPPED
        else:
            decisive = any(i < len(values) and values[i] is not NOT_LITERAL for i in positions)
        holes = [i for i, v in enumerate(values) if v is NOT_LITERAL]
        if not decisive or len(holes) > 3:
            return
        failed = []
        for combo in itertools.product(PARTIAL_SAMPLES, repeat=len(holes)):
            args = sampled(values, holes, combo)
            error = call_error(n.name, fn, args)
            if not error:
                return
            failed.append((args, error))
        message = failed[0][1]
        literals = [i for i in sorted(positions) if i < len(values) and values[i] is not NOT_LITERAL]
        for args, error in failed[:PARTIAL_BLAME_LIMIT]:
            if any(not call_error(n.name, fn, sampled(args, (i,), (sample,)))
                   for i in literals for sample in PARTIAL_SAMPLES):
                message = error
                break
        self.add("W204", n, f"{message}: {n.name} с такими литералами 1С не вычислит при любых значениях переменных")

    def escape_rules(self, n: StringLit) -> None:
        m = C_ESCAPE.search(n.value)
        if m:
            symbol = {"n": "Символы.ПС", "t": "Символы.Таб", "r": "Символы.ВК"}[m.group(1)]
            self.add("W313", n, f"\\{m.group(1)} в строке — в 1С это два символа, а не управляющий: нужен {symbol} "
                                f"(\"а\" + {symbol} + \"б\" или $\"а{{{symbol}}}б\")")

    def binop_rules(self, n: BinOp, type_of, text, zero_reads: set[int], fresh=frozenset()) -> None:
        """Арифметика и сравнение; type_of — литеральный тип или выведенный тип переменной, text —
        переменная, в которой всегда строка не с числом (С = "абв"; С - 1 — ошибка)."""
        tl, tr = type_of(n.left), type_of(n.right)
        # ошибка выполнения у операции одна — первая (эмулятор, как 1С): дата не там, затем операнд не число слева
        # направо, затем деление на 0 (Д / 0, "абв" - "где" — одно «Преобразование…»)
        side = date_arithmetic_error(n.op, tl, tr)
        failed = side is not None
        if failed:
            self.add("W204", (n.left, n.right)[side], rt.NUMBER_ERR)
        elif n.op in ("-", "*", "/", "%"):
            for side, t in ((n.left, tl), (n.right, tr)):
                if not_a_number(side) or text(side) or ((t in COLLECTIONS or platform_method_table(t) is not None)
                        and not isinstance(side, (ArrayLit, StructLit, NewObj))):
                    self.add("W204", side, rt.NUMBER_ERR)
                    failed = True
                    break
        if not failed and n.op in ("/", "%") and (literal_number(n.right) == 0 or id(n.right) in zero_reads):
            self.add("W204", n.right, "Деление на 0")
        elif not failed and n.op == "+":
            # слева Неопределено, NULL, коллекция — ошибка при любом правом; слева число или Булево —
            # справа нужно число («1 + "а"», «1 + Неопределено»); строка слева — сцепка с чем угодно
            if tl == "Дата" and (not_a_number(n.right) or text(n.right) or tr in COLLECTIONS
                                 or platform_method_table(tr) is not None):
                self.add("W204", n.right, rt.NUMBER_ERR)
            elif ((not_a_number(n.left) and not isinstance(n.left, StringLit)) or tl in COLLECTIONS
                  or platform_method_table(tl) is not None):
                self.add("W204", n.left, rt.NUMBER_ERR)
            elif tl in ("Число", "Булево") and (not_a_number(n.right) or text(n.right) or tr in COLLECTIONS
                                                  or platform_method_table(tr) is not None):
                self.add("W204", n.right, rt.NUMBER_ERR)
        if n.op in ("<", ">", "<=", ">="):
            if tl and tr and (tl not in ORDERABLE or tr not in ORDERABLE or (tl != tr and {tl, tr} != {"Число", "Булево"})):
                self.add("W204", n, rt.COMPARE_ERR)
        if n.op in ("==", "!="):
            self.reference_compare_rules(n, tl, tr, fresh)
            self.type_compare_rules(n)
        if n.op in FLIPPED:
            self.position_compare_rules(n)
        if n.op == "/" and isinstance(n.left, StringLit):
            self.add("I401", n.left, RULES["I401"])

    def position_compare_rules(self, n: BinOp) -> None:
        def position(side: Node) -> bool:
            return isinstance(side, FuncCall) and not self.user_method(side) and rt.BUILTIN_ALIASES.get(side.name.lower(), side.name.lower()) \
                in POSITION_FUNCTIONS

        if position(n.left) and (c := literal_number(n.right)) is not None:
            call, op = n.left, n.op
        elif position(n.right) and (c := literal_number(n.left)) is not None:
            call, op = n.right, FLIPPED[n.op]
        else:
            return
        always = {">=": c <= 0, ">": c < 0, "!=": c < 0}.get(op) and "Истина" \
            or {"<": c <= 0, "<=": c < 0, "==": c < 0}.get(op) and "Ложь"
        if always:
            self.add("W308", n, f"{call.name}(…) {op} {diagnostic_number(c)} — всегда {always}: позиция в 1С с 1, «не найдено» — "
                                f"0, а не -1; находку проверяют {call.name}(…) > 0")

    def type_compare_rules(self, n: BinOp) -> None:
        for side, other in ((n.left, n.right), (n.right, n.left)):
            if isinstance(side, FuncCall) and not self.user_method(side) and rt.BUILTIN_ALIASES.get(side.name.lower(), side.name.lower()) \
                    in TYPE_FUNCTIONS and literal_type(other) in ("Строка", "Число", "Булево", "Дата"):
                tip = f'Тип("{other.value}")' if isinstance(other, StringLit) else 'Тип("…")'
                self.add("W330", n, f"{side.name}(…) {n.op} {literal_type(other).lower()} — значение типа «Тип» не "
                                    f"равно значению другого типа: всегда {'Ложь' if n.op == '==' else 'Истина'} (1С "
                                    f"ошибки не даёт); тип сравнивают с {tip}")
                return

    def template_rules(self, n: FuncCall) -> None:
        if rt.BUILTIN_ALIASES.get(n.name.lower(), n.name.lower()) != "стршаблон" or not n.args:
            return
        first = n.args[0]
        if isinstance(first, StringLit):
            texts = [first.value]
        elif isinstance(first, FuncCall) and not self.user_method(first) and rt.BUILTIN_ALIASES.get(first.name.lower(), first.name.lower()) == "нстр" \
                and first.args and isinstance(first.args[0], StringLit):
            text = first.args[0].value
            language = first.args[1] if len(first.args) > 1 else None
            texts = ([localized_text(text, language.value)] if isinstance(language, StringLit) and language.value
                     else list(localized_entries(text).values()) or [""])
        else:
            return
        args = list(n.args[1:])
        while args and isinstance(args[-1], SkippedArg):
            args.pop()
        error = f"Ошибка при вызове метода контекста ({n.name})"
        for text in texts:
            parts = rt.template_parts(text)
            shown = text if len(text) <= 40 else text[:40] + "…"
            if parts is None:
                self.add("W204", first, f"{error}: шаблон «{shown}» 1С не разберёт — после % нужен номер от 1 до 10 "
                                        f"(или %(N)), знак процента — %%")
                return
            numbers = {p for p in parts if isinstance(p, int)}
            top = max(numbers, default=0)
            if len(args) > top:
                self.add("W204", n, f"{error}: параметров {len(args)}, а самый большой номер в шаблоне — "
                                    f"{top or 'никакого'}")
                return
            missing = sorted(k for k in numbers if k > len(args))
            if missing:
                self.add("W331", n, f"%{missing[0]} в шаблоне, а параметров {len(args)}: подставится пустая строка")
                return
            unused = [k for k in range(1, len(args) + 1) if k not in numbers and not isinstance(args[k - 1], SkippedArg)]
            if unused:
                self.add("W331", args[unused[0] - 1], f"параметр {unused[0]} шаблону не нужен: %{unused[0]} в шаблоне нет")
                return

    def format_string_rules(self, n: FuncCall, type_of) -> None:
        """W329: строка-литерал Формат (второй аргумент) и НСтр (первый), которую 1С разбирает не до конца: на первой
        записи, которую не разобрать (нет «=», лишнее после значения, пустая запись между «;», незакрытая кавычка),
        разбор кончается. У НСтр ошибка в именованной записи отменяет и прежние переводы, пустая запись
        сохраняет их. У Формат ещё ключ, которого нет (ключи — с учётом регистра:
        «чдц» не действует)."""
        key = rt.BUILTIN_ALIASES.get(n.name.lower(), n.name.lower())
        pos = {"формат": 1, "нстр": 0}.get(key)
        if pos is None or len(n.args) <= pos or not isinstance(n.args[pos], StringLit):
            return
        text, lit = n.args[pos].value, n.args[pos]
        stop: list = []
        entries = key_values(text, stop)
        if key == "формат":
            for code, _ in entries:
                if KEY_ALIASES.get(code, code) not in KEYS:
                    right = KEY_ALIASES.get(code.upper(), code.upper())
                    hint = f" (ключи — с учётом регистра: {code.upper()})" if right in KEYS else ""
                    self.add("W329", lit, f"ключа «{code}» Формат не знает — 1С его молча пропускает{hint}")
                    return
        if not stop:
            if key == "формат":
                kind = type_of(n.args[0])
                allowed = KEYS_BY_TYPE.get(kind)
                if allowed is not None:
                    unused = dict.fromkeys(code for code, _ in entries if KEY_ALIASES.get(code, code) not in allowed | {"Л"})
                    if unused:
                        names = ", ".join(f"«{code}»" for code in unused)
                        self.add("W329", lit, f"Формат игнорирует ключи {names} для значения типа {kind}")
            return
        s = stop[0]
        if key == "нстр" and s.code:
            reason = "незакрытая кавычка" if s.unclosed is not None else "ошибка в записи"
            self.add("W329", lit, f"{n.name}: {reason} «{text[s.start:s.start + 40]}» — "
                                  "1С возвращает пустую строку для любого языка")
            return
        if s.unclosed is not None:
            name = KEY_ALIASES.get(s.code, s.code)
            effect = ("значение — весь остаток строки, записи после него не действуют" if key == "формат"
                      and name in UNCLOSED_TAIL else "запись не действует" if name in UNCLOSED_IGNORED
                      else "1С читает её по-своему")
            self.add("W329", lit, f"незакрытая кавычка в значении {s.code}: {effect}")
            return
        rest = text[s.start:].strip()
        shown = rest if len(rest) <= 40 else rest[:40] + "…"
        self.add("W329", lit, f"{n.name}: 1С разбирает строку до «{shown}» — эта запись и всё дальше молча не "
                              f"действуют (записи — «ключ=значение» через «;», значение с пробелом — в кавычках)")

    def reference_compare_rules(self, n: BinOp, tl: str | None, tr: str | None, fresh) -> None:
        always = "Ложь" if n.op == "==" else "Истина"
        for side in (n.left, n.right):
            if isinstance(side, (ArrayLit, StructLit, NewObj)) and reference_type(literal_type(side)):
                collection = literal_type(side) in COLLECTIONS
                empty = collection and ((isinstance(side, ArrayLit) and not side.elements)
                                        or (isinstance(side, StructLit) and not side.items)
                                        or (isinstance(side, NewObj) and not side.args))
                tip = "; пустоту проверяют Количество() == 0" if empty else "; содержимое сравнивают поэлементно" if collection else ""
                self.add("W311", n, f"{n.op} у объектов сравнивает ссылки, а не содержимое: новый объект не равен "
                                    f"ничему — здесь всегда {always}{tip}")
                return
        if (
            isinstance(n.left, VarRef) and isinstance(n.right, VarRef) and reference_type(tl) and reference_type(tr)
            and n.left.name.lower() != n.right.name.lower()
            and n.left.name.lower() in fresh and n.right.name.lower() in fresh
        ):
            self.add("W311", n, f"{n.left.name} и {n.right.name} — разные объекты (в каждой только свои литералы): "
                                f"{n.op} сравнивает ссылки, а не содержимое — здесь всегда {always}")

    def condition_rules(self, body: list[Node]) -> None:
        """W204 — условие, которое 1С не приведёт к Булево; W308 — условие-константа."""
        for c, kind in conditions(self.nodes(body)):
            if not_a_boolean(c):
                self.add("W204", c, BOOL_ERR)
            elif isinstance(c, BoolLit) and (kind in ("Если", "?") or (not c.value and kind in ("Пока", "Для"))):
                # «Пока (Истина)» — намеренный цикл (выход проверяет W306), остальное — забытая отладка
                self.add("W308", c, f"условие всегда {'истинно' if c.value else 'ложно'}")
