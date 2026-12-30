# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Значения и встроенные функции для эмулятора байт-кода."""

from __future__ import annotations

import datetime as _dt
import inspect
import re
import unicodedata
from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from decimal import (  # noqa: F401 — границы Decimal доступны и через runtime
    MAX_EMAX,
    MAX_PREC,
    MIN_EMIN,
    ROUND_DOWN,
    ROUND_HALF_DOWN,
    ROUND_HALF_UP,
    Context,
    Decimal,
)
from io import StringIO
from itertools import repeat
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import NamedTuple as NamedTuple

from .clock import CLOCK_FUNCTIONS
from .collation import COLLATION_ORDER as COLLATION_ORDER
from .collation import collation_key
from .dates import (  # noqa: F401 — экспорт runtime
    DATE_ARITIES,
    DATE_BUILTINS,
    DATE_ERR,
    EMPTY_DATE,
    MAX_DATE,
    _add_month,
    _date,
    add_seconds,
    date_diff,
    date_from_value,
    present_date,
    to_date,
)
from .format_strings import KeyValuesStop, key_values, localized_entries, localized_text  # noqa: F401 — экспорт runtime
from .lexer import BUILTIN_EXPRESSION_ONLY, EVALUATE_WORDS, EXECUTE_WORDS
from .metadata_types import EXTERNAL_NO_CONSTRUCTOR, invalid_derived_type_name
from .numbers import (  # noqa: F401 — числовые функции остаются доступны из runtime
    EXACT,
    EXACT_POW_LIMIT,
    MATH_FUNCTIONS,
    MAX_DECIMAL_DIGITS,
    MAX_DECIMAL_ORDER,
    NUMBER_ERR,
    _add_numbers,
    _decimal_fields,
    _decimal_shape,
    _number,
    _pow,
    bounded_decimal,
    check_decimal_digits,
    check_decimal_order,
    decimal_fixed_digits,
    divide,
    int32,
    negate,
    numeric_arith,
    numeric_operand,
    parse_number,
    round_number,
    to_number,
)
from .runtime_base import _UNKNOWN_CAUSE, NBSP, WHITESPACE_1C, EmulatorLimit, ErrorInfo, OneCError, from_utf16
from .signatures import platform_signatures


class _Null:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "NULL"


NULL = _Null()
UNDEF = None


class _Skipped:
    """Пропущенный аргумент вызова (операция LdSkip): Ф(1, , 3). Значением не бывает — VM подставляет вместо
    него умолчание параметра своего метода, умолчание встроенной функции (fill_skipped) или Неопределено."""

    def __repr__(self) -> str:
        return "<пропущен>"


SKIPPED = _Skipped()


class Array:
    def __init__(self, items=None):
        self.items = list(items or [])


def structure_keys(text: str) -> list[str]:
    """Пустые части списка не занимают позицию. Повторный ключ занимает свою."""
    return [key for part in text.split(",") if (key := part.strip())]


def valid_key(key: str) -> bool:
    return re.fullmatch(r"[^\W\d]\w*", key.strip()) is not None


class Structure:
    def __init__(self):
        self.data: dict[str, list] = {}  # ключ в нижнем регистре -> [ключ как задан, значение]

    def insert(self, key: str, value) -> None:
        key = key.strip()
        if not valid_key(key):
            raise OneCError(f"Задано неправильное имя атрибута структуры ({key})")
        self.data[key.lower()] = [key, value]


class Map:
    def __init__(self):
        self.data: dict[object, list] = {}  # нормализованный ключ -> [ключ, значение]


class KeyValue:
    def __init__(self, key, value):
        self.key, self.value = key, value


class Iterator:
    def __init__(self, items: list):
        self.items, self.pos = items, 0


_PENDING = object()
_CYCLE = object()


class Promise:
    """Результат асинхронной функции или внешнего события. Повторное ожидание сохраняет значение или ошибку."""

    def __init__(self, *, owner=None, external=False, number=0):
        self._owner = owner
        self._external = external
        self._number = number
        self._value = _PENDING
        self._error: ErrorInfo | None = None

    def _settle(self, value, error: ErrorInfo | None):
        if self._value is not _PENDING:
            raise ValueError("Обещание уже завершено")
        if isinstance(value, Promise) and error is None:
            # Связь всегда ведёт в конец цепочки. Замыкание кольца не удерживает её участников.
            target = value._target()
            value = _CYCLE if target is self else target
        self._value = value if error is None else None
        self._error = error

    @property
    def _cyclic(self) -> bool:
        return self._value is _CYCLE

    @property
    def _finished(self) -> bool:
        return self._value is not _PENDING and not self._cyclic and not isinstance(self._value, Promise)

    def _target(self, *, owner=None) -> Promise:
        """Конец цепочки возвратов, включая ещё не завершённое обещание."""
        current = self
        while isinstance(current._value, Promise):
            current = current._value
        if owner is not None and current._owner is not owner and not current._finished:
            raise EmulatorLimit("Нельзя ждать незавершённое обещание из другого сеанса ВМ")
        if current is not self:
            self._value = current
        return current

    def _pending(self, owner) -> Promise | None:
        target = self._target(owner=owner)
        return None if target._finished else target

    def resolved(self, *, owner=None) -> Promise | None:
        target = self._target(owner=owner)
        return target if target._finished else None

    @property
    def done(self) -> bool:
        return self.resolved() is not None

    @property
    def value(self):
        final = self.resolved()
        return final._value if final is not None else None

    @property
    def error(self) -> ErrorInfo | None:
        return self._target()._error

    def result(self):
        final = self._target()
        if final._cyclic:
            raise EmulatorLimit("Циклическая зависимость обещаний")
        if final._value is _PENDING:
            raise EmulatorLimit("Обещание не завершено")
        if final._error is not None:
            raise final._error.error()
        return final._value


class TypeValue:
    """Значение типа «Тип»: ТипЗнч(Х), Тип("Число"). Одно на тип (TYPES), поэтому «=», Найти и ключ
    Соответствия работают по ссылке, как у остальных объектов. ТипЗнч(5) = Тип("Число") — Истина,
    ТипЗнч(5) = "Число" — Ложь, как в 1С."""

    __slots__ = ("name", "presentation")

    def __init__(self, name: str, presentation: str):
        self.name, self.presentation = name, presentation


class GlobalObject:

    __slots__ = ("name", "fields", "spelling", "type")

    def __init__(self, name: str, fields: dict[str, object], spelling: dict[str, str]):
        self.name, self.fields, self.spelling = name, fields, spelling
        self.type = TypeValue(name, name)


class PlatformObject:
    """Значение типа платформы, которое эмулятор знает сверх массива, структуры и соответствия (onecpp.values:
    фиксированные коллекции, СписокЗначений, ТаблицаЗначений, ОписаниеТипов…). Поведение — в своих методах, runtime
    только направляет: get_prop, set_prop, call_method, get_index, set_index, iterate, ЗаполнитьЗначенияСвойств
    (props). TYPE — имя типа в TYPES."""

    TYPE = ""
    TYPE_VALUE: TypeValue | None = None

    def get_prop(self, name: str):
        raise OneCError(f"Поле объекта не обнаружено ({name})", cause=None)

    def set_prop(self, name: str, value) -> None:
        raise OneCError(f"Поле объекта не обнаружено ({name})", cause=None)

    def props(self) -> list[str]:
        return []

    def call(self, name: str, args: list, as_func: bool):
        raise OneCError(f"Метод объекта не обнаружен ({name})", cause=None)

    def get_index(self, key):
        raise OneCError("Получение элемента по индексу для значения не определено", cause=None)

    def set_index(self, key, value) -> None:
        raise OneCError("Установка элемента по индексу для значения не определена")

    def iterate(self) -> Iterator:
        raise OneCError("Итератор для значения не определен")

    def value_key(self):
        """Ключ значения для «=», Соответствия и Найти: None — объект сравнивается по ссылке (как почти все в 1С)."""
        return None

    def text(self) -> str | None:
        """Строка(Х), если у типа своё представление (УникальныйИдентификатор), а не имя типа."""
        return None

    def check_prop(self, name: str) -> None:
        self.get_prop(name)

    def check_index(self, key) -> None:
        self.get_index(key)

    FILL_ALIASES: dict[str, str] = {}  # имя свойства -> одна ячейка, в порядке выбора при совпадении имён

    def source_props(self) -> list[str]:
        return self.props()

    def fill_prop(self, name: str, value) -> None:
        """Запись через ЗаполнитьЗначенияСвойств. Для части объектов 1С уточняет причину ошибки."""
        self.set_prop(name, value)

    def fill_overrides(self) -> dict[str, object]:
        """Одноимённые колонки поверх собственных свойств при заполнении без явного списка."""
        return {}


class EnumValue:

    __slots__ = ("enum", "name", "presentation")

    def __init__(self, enum: str, name: str, presentation: str):
        self.enum, self.name, self.presentation = enum, name, presentation


_ENUMS = {
    ("ПорядокБайтов", "ByteOrder"): (
        ("LittleEndian", "LittleEndian", "Little-endian"), ("BigEndian", "BigEndian", "Big-endian"),
    ),
    ("ИспользованиеByteOrderMark", "ByteOrderMarkUse"): (
        ("Авто", "Auto", "Авто"), ("Использовать", "Use", "Использовать"),
        ("НеИспользовать", "DontUse", "Не использовать"),
    ),
    ("ПозицияВПотоке", "PositionInStream"): (
        ("Начало", "Begin", "Начало"), ("Текущая", "Current", "Текущая"), ("Конец", "End", "Конец"),
    ),
    ("КодировкаТекста", "TextEncoding"): (
        ("UTF8", "UTF8", "UTF8"), ("UTF16", "UTF16", "UTF16"), ("ANSI", "ANSI", "ANSI"),
        ("OEM", "OEM", "OEM"), ("Системная", "System", "Системная"),
    ),
    ("ТипУзлаXML", "XMLNodeType"): (
        ("Ничего", "None", "Ничего"), ("НачалоЭлемента", "StartElement", "Начало элемента"),
        ("КонецЭлемента", "EndElement", "Конец элемента"), ("Текст", "Text", "Текст"),
        ("Атрибут", "Attribute", "Атрибут"), ("Комментарий", "Comment", "Комментарий"),
        ("СекцияCDATA", "CDATASection", "Секция CDATA"), ("ОбъявлениеXML", "XMLDeclaration", "Объявление XML"),
        ("ПробельныеСимволы", "Whitespace", "Пробельные символы"),
        ("ИнструкцияОбработки", "ProcessingInstruction", "Инструкция обработки"),
    ),
    ("ТипЗначенияJSON", "JSONValueType"): (
        ("Ничего", "None", "Нет"), ("НачалоМассива", "ArrayStart", "Начало массива"),
        ("КонецМассива", "ArrayEnd", "Конец массива "), ("НачалоОбъекта", "ObjectStart", "Начало объекта"),
        ("КонецОбъекта", "КонецОбъекта", "Конец объекта"), ("ИмяСвойства", "PropertyName", "Имя свойства "),
        ("Число", "Number", "Число"), ("Строка", "String", "Строка"), ("Булево", "Boolean", "Булево"),
        ("Null", "Null", "Значение Null"),
    ),
    ("НаправлениеПоиска", "SearchDirection"): (("СНачала", "FromBegin", "С начала"), ("СКонца", "FromEnd", "С конца")),
    ("НаправлениеСортировки", "SortDirection"): (("Возр", "Asc", "По возрастанию"), ("Убыв", "Desc", "По убыванию")),
    ("ДопустимыйЗнак", "AllowedSign"): (("Любой", "Any", "Любой"), ("Неотрицательный", "Nonnegative", "Неотрицательный")),
    ("ДопустимаяДлина", "AllowedLength"): (("Переменная", "Variable", "Переменная"),
                                           ("Фиксированная", "Fixed", "Фиксированная")),
    ("ЧастиДаты", "DateFractions"): (("Дата", "Date", "Дата"), ("Время", "Time", "Время"),
                                     ("ДатаВремя", "DateTime", "Дата и время")),
    ("РежимОкругления", "RoundMode"): (("Окр15как10", "Round15as10", "Округлять 15 как 10"),
                                       ("Окр15как20", "Round15as20", "Округлять 15 как 20")),
    ("СтатусСообщения", "MessageStatus"): (
        ("БезСтатуса", "WithoutStatus", "Без cтатуса"), ("Обычное", "Ordinary", "Обычное"),
        ("Внимание", "Attention", "Внимание"), ("Важное", "Important", "Важное"),
        ("ОченьВажное", "VeryImportant", "Очень важное"), ("Информация", "Information", "Информация"),
    ),
    ("КатегорияОшибки", "ErrorCategory"): (
        ("НеподдерживаемыйФормат", "UnsupportedFormat", "Неподдерживаемый формат"),
        ("ВсеОшибки", "AllErrors", "Все ошибки"),
        ("ОшибкаВнешнегоИсточникаДанных", "ExternalDataSourceError", "Ошибка внешнего источника данных"),
        ("ПринудительноеЗавершениеРаботы", "ForcedShutdown", "Принудительное завершение работы"),
        ("НарушениеПравДоступа", "AccessViolation", "Нарушение прав доступа"),
        ("ИсключениеВызванноеИзВстроенногоЯзыка", "ExceptionRaisedFromScript", "Исключение, вызванное из встроенного языка"),
        ("ПрочаяОшибка", "OtherError", "Прочая ошибка"),
        ("НеправильныйПароль", "InvalidPassword", "Неправильный пароль"),
        ("ОшибкаПолнотекстовогоПоиска", "FullTextSearchError", "Ошибка полнотекстового поиска"),
        ("ОтсутствиеРазрешенияДляИспользованияФункциональности", "NoPermissionToUseFunctionality",
         "Отсутствие разрешения для использования функциональности"),
        ("ОшибкаВоВремяВыполненияВстроенногоЯзыка", "ScriptRuntimeError", "Ошибка во время выполнения встроенного языка"),
        ("ОшибкаДоступаКЛокальномуФайлу", "LocalFileAccessError", "Ошибка доступа к локальному файлу"),
        ("ОшибкаИспользованияВстроенногоЯзыка", "ScriptUseError", "Ошибка использования встроенного языка"),
        ("ОшибкаКомпиляцииВстроенногоЯзыка", "ScriptCompileError", "Ошибка компиляции встроенного языка"),
        ("ОшибкаКонфигурации", "ConfigurationError", "Ошибка конфигурации"),
        ("ОшибкаРаботыСРечью", "SpeechProcessingError", "Ошибка системы работы с речью"),
        ("ОшибкаКопииБазыДанных", "DatabaseCopyError", "Ошибка копии базы данных"),
        ("ОшибкаНастроекКомпоновкиДанных", "DataCompositionSettingsError", "Ошибка настроек компоновки данных"),
        ("ОшибкаСети", "NetworkError", "Ошибка сети"),
        ("ОшибкаПереходаПоНавигационнойСсылке", "GotoURLError", "Ошибка перехода по навигационной ссылке"),
        ("ОшибкаПреобразованияДокумента", "DocumentConversionError", "Ошибка преобразования документа"),
        ("ОшибкаСистемыВзаимодействия", "CollaborationSystemError", "Ошибка системы взаимодействия"),
        ("ОшибкаПроверкиПодписи", "SignatureVerificationError", "Ошибка проверки подписи"),
        ("ОшибкаРаботыСПринтером", "PrinterError", "Ошибка работы с принтером"),
        ("ОшибкаСеанса", "SessionError", "Ошибка сеанса"),
        ("ОшибкаСредствМультимедиа", "MultimediaToolsError", "Ошибка cредств мультимедиа"),
        ("ОшибкаТабличногоПространстваБазыДанных", "DatabaseTablespaceError", "Ошибка табличного пространства базы данных"),
        ("ОшибкаХранимыхДанных", "StoredDataError", "Ошибка хранимых данных"),
    ),
}
ENUM_VALUES = {enum: {name: EnumValue(enum, name, presentation) for name, _, presentation in values}
               for (enum, _), values in _ENUMS.items()}
SEARCH_FROM_END = ENUM_VALUES["НаправлениеПоиска"]["СКонца"]
ROUND_15_AS_10 = ENUM_VALUES["РежимОкругления"]["Окр15как10"]
# категории, которые ВызватьИсключение не принимает: «Ошибка при вызове метода контекста (rt$raise)»
RAISE_REJECTED_CATEGORIES = frozenset({"ВсеОшибки", "ПрочаяОшибка", "ИсключениеВызванноеИзВстроенногоЯзыка",
                                       "ОшибкаВоВремяВыполненияВстроенногоЯзыка", "ОшибкаКомпиляцииВстроенногоЯзыка"})


def _enum_object(enum: str, values) -> GlobalObject:
    """Менеджер перечисления: Строка и ТипЗнч — «ПеречислениеНаправлениеПоиска», поле — по имени на любом языке."""
    fields, spelling = {}, {}
    for name, en, _ in values:
        for alias in (name, en):
            fields[alias.lower()] = ENUM_VALUES[enum][name]
            spelling[alias.lower()] = name
    return GlobalObject("Перечисление" + enum, fields, spelling)


_CHARS = {("ВК", "CR"): "\r", ("ВТаб", "VTab"): "\x0b", ("НПП", "NBSp"): chr(0xA0), ("ПС", "LF"): "\n",
          ("ПФ", "FF"): "\x0c", ("Таб", "Tab"): "\t"}
SYMBOLS = GlobalObject("Символы", {name.lower(): ch for names, ch in _CHARS.items() for name in names},
                       {name.lower(): names[0] for names in _CHARS for name in names})
# Свойства глобального контекста, которые эмулятор знает: имя в нижнем регистре -> значение
GLOBAL_OBJECTS = {"символы": SYMBOLS, "chars": SYMBOLS} | {
    alias.lower(): _enum_object(enum, values) for (enum, en), values in _ENUMS.items() for alias in (enum, en)}


_TYPE_TABLE = {
    "ИнтернетПрокси": ("ИнтернетПрокси", "InternetProxy"),
    "HTTPЗапрос": ("HTTPЗапрос", "HTTPRequest"),
    "HTTPОтвет": ("HTTPОтвет", "HTTPResponse"),
    "HTTPСоединение": ("HTTPСоединение", "HTTPConnection"),
    "Обещание": ("Обещание", "Promise"),
    "Число": ("Число", "Number"), "Строка": ("Строка", "String"), "Булево": ("Булево", "Boolean"),
    "Дата": ("Дата", "Date"), "Неопределено": ("Не определено", "Undefined"), "Null": ("Null", None),
    "Тип": ("Тип", "Type"), "Массив": ("Массив", "Array"), "Структура": ("Структура", "Structure"),
    "ЧтениеJSON": ("Чтение JSON", "JSONReader"),
    "ЧтениеТекста": ("Чтение текста", "TextReader"),
    "ЗаписьТекста": ("Запись текста", "TextWriter"),
    "Файл": ("Файл", "File"),
    "ПотокВПамяти": ("Файловый поток", "MemoryStream"),
    "Поток": ("Поток", "Stream"),
    "БуферДвоичныхДанных": ("Буфер двоичных данных", "BinaryDataBuffer"),
    "ЗаписьJSON": ("Запись JSON", "JSONWriter"),
    "ЧтениеXML": ("Чтение XML", "XMLReader"),
    "ЗаписьXML": ("Запись XML", "XMLWriter"),
    "Соответствие": ("Соответствие", "Map"), "КлючИЗначение": ("Ключ и значение", "KeyAndValue"),
    "ИнформацияОбОшибке": ("Информация об ошибке", "ErrorInfo"),
    "ФиксированныйМассив": ("Фиксированный массив", "FixedArray"), "ТаблицаЗначений": ("Таблица значений", "ValueTable"),
    "СтрокаТаблицыЗначений": ("Строка таблицы значений", "ValueTableRow"),
    "КолонкаТаблицыЗначений": ("Колонка таблицы значений", "ValueTableColumn"),
    "КоллекцияКолонокТаблицыЗначений": ("Коллекция колонок таблицы значений", "ValueTableColumnCollection"),
    "ИндексыКоллекции": ("Коллекция индексов таблицы значений", "CollectionIndexes"),
    "ИндексКоллекции": ("Индекс таблицы значений", "CollectionIndex"),
    "ДеревоЗначений": ("Дерево значений", "ValueTree"),
    "СтрокаДереваЗначений": ("Строка дерева значений", "ValueTreeRow"),
    "КолонкаДереваЗначений": ("Колонка дерева значений", "ValueTreeColumn"),
    "КоллекцияКолонокДереваЗначений": ("Коллекция колонок дерева значений", "ValueTreeColumnCollection"),
    "КоллекцияСтрокДереваЗначений": ("Коллекция строк дерева значений", "ValueTreeRowCollection"),
    "ФиксированнаяСтруктура": ("Фиксированная структура", "FixedStructure"),
    "ФиксированноеСоответствие": ("Фиксированное соответствие", "FixedMap"),
    "СписокЗначений": ("Список значений", "ValueList"),
    "ЭлементСпискаЗначений": ("Элемент списка значений", "ValueListItem"),
    "КвалификаторыЧисла": ("Квалификаторы числа", "NumberQualifiers"),
    "КвалификаторыСтроки": ("Квалификаторы строки", "StringQualifiers"),
    "КвалификаторыДаты": ("Квалификаторы даты", "DateQualifiers"),
    "КвалификаторыДвоичныхДанных": ("Квалификаторы двоичных данных", "BinaryDataQualifiers"),
    "ДвоичныеДанные": ("Двоичные данные", "BinaryData"),
    "УникальныйИдентификатор": ("Уникальный идентификатор", "UUID"),
    "ОписаниеТипов": ("Описание типов", "TypeDescription"), "Запрос": ("Запрос", "Query"),
    "ТипДанныхXML": ("Тип данных XML", "XMLDataType"), "ОтчетОбъект": ("Отчет объект", "ReportObject"),
} | {enum: (enum, en) for enum, en in _ENUMS}
TYPES = {name: TypeValue(name, presentation) for name, (presentation, _) in _TYPE_TABLE.items()}
TYPES_BY_NAME = {name.lower(): TYPES[name] for name in TYPES} | {
    en.lower(): TYPES[name] for name, (_, en) in _TYPE_TABLE.items() if en
}
_TYPE_NAME_RE = re.compile(r"[A-Za-zА-Яа-яЁё_][A-Za-zА-Яа-яЁё0-9_]*(?:\.[A-Za-zА-Яа-яЁё_][A-Za-zА-Яа-яЁё0-9_]*)*")


def map_key(v):
    if isinstance(v, Decimal):
        return ("n", v.normalize(EXACT))
    if isinstance(v, (str, bool, _dt.datetime)) or v is None or v is NULL:
        return (type(v).__name__, v)
    if isinstance(v, PlatformObject) and (key := v.value_key()) is not None:
        return (v.TYPE, key)
    return ("obj", id(v))


# ---------- типы и представления ----------


_VALUE_TYPES = {
    Array: "Массив", Structure: "Структура", Map: "Соответствие", Promise: "Обещание",
    KeyValue: "КлючИЗначение", ErrorInfo: "ИнформацияОбОшибке", TypeValue: "Тип",
}


def type_name(v) -> str:
    if v is None:
        return "Неопределено"
    if v is NULL:
        return "Null"
    if isinstance(v, bool):
        return "Булево"
    if isinstance(v, Decimal):
        return "Число"
    if isinstance(v, str):
        return "Строка"
    if isinstance(v, _dt.datetime):
        return "Дата"
    if isinstance(v, GlobalObject):
        return v.name
    if isinstance(v, EnumValue):
        return v.enum
    if isinstance(v, PlatformObject):
        return v.TYPE
    return _VALUE_TYPES.get(type(v), type(v).__name__)


def type_of(v) -> TypeValue:
    """ТипЗнч(Х)."""
    if isinstance(v, PlatformObject) and v.TYPE_VALUE is not None:
        return v.TYPE_VALUE
    if isinstance(v, GlobalObject):
        return v.type  # один на объект: ТипЗнч(Символы) = ТипЗнч(Символы)
    name = type_name(v)
    return TYPES.get(name) or TypeValue(name, name)


def type_name_like(text: str) -> bool:
    """Похоже ли на имя типа («Вид.Имя» из букв, цифр и «_»): иное Тип() не разбирает — «Тип не определен» и в 1С."""
    return _TYPE_NAME_RE.fullmatch(text) is not None


if TYPE_CHECKING:
    from .external import ExternalType


@dataclass(frozen=True)
class RuntimeEnv:
    """Язык НСтр и имена типов и функций, отсутствие которых подтверждено именно для этой базы.

    Пустой набор не предполагает, что эмулятор знает все типы платформы и конфигурации.
    """

    language: str = "ru"
    absent_types: frozenset[str] = frozenset()
    absent_functions: frozenset[str] = frozenset()
    metadata_types: Mapping[str, frozenset[str]] = field(default_factory=dict, repr=False, hash=False)
    services: tuple[ExternalType, ...] = ()
    service_types: Mapping[str, ExternalType] = field(init=False, repr=False, compare=False)

    @classmethod
    def from_dump(cls, path, *, extensions=(), **options) -> RuntimeEnv:
        """Настройки для базы, описанной полной выгрузкой Конфигуратора."""
        from .configuration import runtime_type_index

        return cls(metadata_types=runtime_type_index(path, extensions=extensions), **options)

    def missing_type(self, key: str) -> bool:
        if key in self.absent_types or invalid_derived_type_name(key):
            return True
        kind, _, name = key.partition(".")
        known = self.metadata_types.get(kind)
        return known is not None and name.isidentifier() and name not in known

    def __post_init__(self):
        merged: dict[str, set[str]] = {}
        for key, names in self.metadata_types.items():
            if isinstance(names, str):
                raise TypeError("metadata_types ожидает набор имён каждого вида")
            merged.setdefault(key.lower(), set()).update(name.lower() for name in names)
        names_by_type = {key: frozenset(names) for key, names in merged.items()}
        object.__setattr__(self, "metadata_types", MappingProxyType(names_by_type))
        if not isinstance(self.language, str) or not self.language.strip():
            raise ValueError("Нужен непустой код языка НСтр")
        for option in ("absent_types", "absent_functions"):
            values = getattr(self, option)
            if isinstance(values, str):
                raise TypeError(f"{option} ожидает набор имён")
            names = set()
            for name in values:
                if not isinstance(name, str) or not type_name_like(name) or option == "absent_functions" and "." in name:
                    raise ValueError(f"{option} содержит недопустимое имя {name!r}")
                names.add(name.lower())
            object.__setattr__(self, option, frozenset(names))
        if conflict := self.absent_types.intersection(TYPES_BY_NAME):
            raise ValueError(f"Эмулятор уже поддерживает тип {min(conflict)}")
        object.__setattr__(self, "services", tuple(self.services))
        index = {}
        if self.services:
            from .external import service_index

            index = service_index(self.services, self.absent_types)
        object.__setattr__(self, "service_types", MappingProxyType(index))
        for name in self.absent_functions:
            if name in BUILTIN_NAMES:
                raise ValueError(f"Встроенная функция {name} не может отсутствовать")


_DEFAULT_ENV = RuntimeEnv()
_environment = ContextVar("onecpp_environment", default=_DEFAULT_ENV)


def type_by_name(name) -> TypeValue:
    """Имена RU и EN нечувствительны к регистру. Для неизвестных типов конфигурации нужен запуск в 1С."""
    text = present(name)
    found = TYPES_BY_NAME.get(text.lower())
    if found is not None:
        return found
    if service := _environment.get().service_types.get(text.lower()):
        return service.type_value
    if not text:
        raise OneCError("Тип не определен")
    if text.lower() in ("да", "нет") or not type_name_like(text) or _environment.get().missing_type(text.lower()):
        raise OneCError(f"Тип не определен ({text})")
    raise EmulatorLimit(f"тип {text} эмулятору неизвестен — в 1С он может быть: запустите программу в 1С или в OneScript")


def format_number(d: Decimal) -> str:
    """Представление числа по умолчанию, как у Строка() в 1С: «-1 234,5»."""
    d = bounded_decimal(d.normalize(EXACT), "Строка")
    if d == 0:
        check_length(1, "результат Строка")
        return "0"
    whole, fraction = decimal_fixed_digits(d)
    check_length(whole + (whole - 1) // 3 + (fraction + 1 if fraction else 0) + int(d.is_signed()),
                 "результат Строка")
    text = format(d.copy_abs(), "f")  # abs() округлил бы до 28 цифр контекста по умолчанию
    ip, _, fp = text.partition(".")
    fp = fp.rstrip("0")
    first = len(ip) % 3 or 3
    groups = [ip[:first], *(ip[i:i + 3] for i in range(first, len(ip), 3))]
    return ("-" if d < 0 else "") + NBSP.join(groups) + ("," + fp if fp else "")


def present(v) -> str:
    if v is None or v is NULL:
        return ""
    if isinstance(v, bool):
        return "Да" if v else "Нет"
    if isinstance(v, Decimal):
        return format_number(v)
    if isinstance(v, str):
        return v
    if isinstance(v, _dt.datetime):
        return present_date(v)
    if isinstance(v, (TypeValue, EnumValue)):
        return v.presentation
    if isinstance(v, PlatformObject) and (text := v.text()) is not None:
        return text
    return type_name(v)


_ASTRAL = re.compile("[\U00010000-\U0010ffff]")


def to_utf16(s: str) -> str:
    def pair(m: re.Match) -> str:
        code = ord(m.group()) - 0x10000
        return chr(0xD800 + (code >> 10)) + chr(0xDC00 + (code & 0x3FF))

    return _ASTRAL.sub(pair, s) if _ASTRAL.search(s) else s


def _python_scalar(v):
    if type(v) is str:
        check_length(utf16_length(v), "Строка Python")
        return to_utf16(v)
    if v is None or v is NULL or type(v) is bool:
        return v
    if type(v) is int:
        # Нижняя граница числа цифр по длине в битах. Отсекаем большие int до перевода в Decimal.
        digits = max(0, v.bit_length() - 1) * 30102 // 100000 + 1
        check_decimal_digits(digits, "Целый аргумент Python")
        return bounded_decimal(Decimal(v), "Целый аргумент Python")
    if type(v) in (float, Decimal):
        number = v if isinstance(v, Decimal) else Decimal(str(v))
        if not number.is_finite():
            raise ValueError(f"в 1С нет числа {v}: бесконечность и NaN аргументом не передать")
        return bounded_decimal(number, "Числовой аргумент Python")
    if type(v) is _dt.datetime:
        if v.tzinfo is not None or v.microsecond:
            raise ValueError("Дата Python должна быть без часового пояса, с точностью до секунды")
        return v
    if type(v) in _VALUE_TYPES or isinstance(v, (PlatformObject, GlobalObject, EnumValue)):
        return v
    raise ValueError(f"Неподдерживаемый тип значения Python: {type(v).__name__}")


def vm_arguments(values):
    """Один набор аргументов разделяет ссылки. Цикл возникает лишь при возврате к предку."""
    converted = Array()
    stack = [(None, iter(values), converted)]
    arrays = {}
    work = 0
    while stack:
        key, items, target = stack[-1]
        for item in items:
            if type(item) not in (list, tuple):
                target.items.append(_python_scalar(item))
                continue
            child = id(item) if type(item) is list else None
            if child in arrays:
                if arrays[child] is None:
                    raise ValueError("В массиве Python обнаружен цикл")
                target.items.append(arrays[child])
                continue
            work += 1 + len(item)
            check_collection_work(work, "Массивы Python")
            if child is not None:
                arrays[child] = None
            array = Array()
            target.items.append(array)
            stack.append((child, iter(item), array))
            break
        else:
            stack.pop()
            if key is not None:
                arrays[key] = target
    return converted.items


def to_vm(v):
    """Значение Python для вызова ВМ или внешнего ответа."""
    return vm_arguments((v,))[0] if type(v) in (list, tuple) else _python_scalar(v)


def serialize(v) -> str:
    return from_utf16(join_limited(_serialized_parts(v), "", "сериализация"))


def _serialized_entries(collection):
    """Пары (готовый текст, значение). Храним по одному итератору на уровень, не копируем коллекцию."""
    array = isinstance(collection, Array)
    entries = enumerate(collection.items) if array else collection.data.values()
    for i, (key, item) in enumerate(entries):
        if i:
            yield True, ", "
        if not array:
            yield isinstance(collection, Structure), key
            yield True, ": "
        yield False, item


def _serialized_parts(value):
    stack = [(None, iter([(False, value)]))]
    inside = set()
    work = 0
    while stack:
        owner, entries = stack[-1]
        entry = next(entries, None)
        if entry is None:
            stack.pop()
            if owner is not None:
                inside.remove(id(owner))
                yield "]" if isinstance(owner, Array) else "}"
            continue
        text, x = entry
        if text:
            yield x
            continue
        work += 1
        check_collection_work(work, "сериализация")
        if isinstance(x, str):
            yield '"'
            yield x
            yield '"'
        elif isinstance(x, (Array, Structure, Map)):
            yield "[" if isinstance(x, Array) else "{" if isinstance(x, Structure) else "Соответствие{"
            if id(x) in inside:
                yield "…]" if isinstance(x, Array) else "…}"
            else:
                inside.add(id(x))
                stack.append((x, _serialized_entries(x)))
        else:
            yield _serialize_scalar(x)


def _serialize_scalar(v) -> str:
    if v is None:
        return "Неопределено"
    if v is NULL:
        return "NULL"
    if isinstance(v, bool):
        return "Истина" if v else "Ложь"
    if isinstance(v, Decimal):
        return fixed_decimal_text(v.normalize(EXACT), "сериализация числа")
    if isinstance(v, str):
        return f'"{from_utf16(v)}"'
    if isinstance(v, _dt.datetime):  # как литерал: '20260115123045' (oscript.SERIALIZER — Формат «ДФ=yyyyMMddHHmmss»)
        return f"'{v.year:04}{v.month:02}{v.day:02}{v.hour:02}{v.minute:02}{v.second:02}'"
    # как сериализатор в 1С: "<" + Строка(ТипЗнч(Х)) + ">" — «<Ключ и значение>», а не «<КлючИЗначение>»
    return f"<{type_of(v).presentation}>"


# ---------- преобразования и операции ----------

BOOL_WORDS = {"истина": True, "да": True, "true": True, "ложь": False, "нет": False, "false": False}


def to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, Decimal):
        return v != 0
    if isinstance(v, str) and v.strip(WHITESPACE_1C).lower() in BOOL_WORDS:
        return BOOL_WORDS[v.strip(WHITESPACE_1C).lower()]
    raise OneCError("Преобразование значения к типу Булево не может быть выполнено", cause=None)


MAX_STRING = 50_000_000


def check_length(n: int | Decimal, what: str) -> None:
    """Строка длины n длиннее MAX_STRING — предел эмулятора (проверка до того, как строка построена)."""
    if n > MAX_STRING:
        raise EmulatorLimit(f"{what} длиннее {MAX_STRING:,} символов — предел эмулятора".replace(",", " "))


def utf16_length(text: str) -> int:
    """Символ вне BMP занимает две единицы UTF-16. В строке ВМ пары уже учтены в len."""
    if text.isascii():
        return len(text)
    return len(text) + sum(1 for _ in _ASTRAL.finditer(text))


def join_limited(parts: Iterable[str], separator: str, what: str) -> str:
    length = 0
    separator_length = utf16_length(separator)
    out = StringIO()
    for i, part in enumerate(parts):
        length += utf16_length(part) + (separator_length if i else 0)
        check_length(length, what)
        if i and separator:
            out.write(separator)
        out.write(part)
    return out.getvalue()


def add(a, b):
    """Сложение по типу левого операнда: строка + что угодно — сцепка, дата + число — дата."""
    if isinstance(a, str):
        b = present(b)
        check_length(len(a) + len(b), "результат сцепки")
        return a + b
    if isinstance(a, _dt.datetime):
        return add_seconds(a, to_number(b))
    return _add_numbers(numeric_operand(a), to_number(b), "Сложение")


def fixed_decimal_text(value: Decimal, operation: str) -> str:
    value = bounded_decimal(value, operation)
    whole, fraction = decimal_fixed_digits(value)
    check_length(whole + (fraction + 1 if fraction else 0) + int(value.is_signed()), operation)
    return format(value, "f")


def arith(op: str, a, b):
    if op == "-" and isinstance(a, _dt.datetime):
        return date_diff(a, b) if isinstance(b, _dt.datetime) else add_seconds(a, to_number(b).copy_negate())
    return numeric_arith(op, a, b)


def _bool_vs_number(a, b) -> bool:
    return (isinstance(a, bool) and isinstance(b, Decimal)) or (isinstance(a, Decimal) and isinstance(b, bool))


def equal(a, b) -> bool:
    if isinstance(a, Decimal) and isinstance(b, Decimal):
        return a == b
    if _bool_vs_number(a, b):
        return to_number(a) == to_number(b)
    if type(a) is not type(b):
        return False
    if isinstance(a, (str, bool, _dt.datetime)):
        return a == b
    if isinstance(a, PlatformObject) and (key := a.value_key()) is not None:
        return key == b.value_key()
    return a is b


COMPARE_ERR = (
    "Операции сравнения на больше-меньше допустимы только для значений совпадающих примитивных типов "
    "(Булево, Число, Строка, Дата)"
)


def compare(op: str, a, b) -> bool:
    if _bool_vs_number(a, b):
        # 1С сравнивает Булево с Числом как 1/0: «0 < Истина» — Да, «Истина < 0.5» — Нет
        a, b = to_number(a), to_number(b)
    same = (
        (isinstance(a, Decimal) and isinstance(b, Decimal))
        or (isinstance(a, str) and isinstance(b, str))
        or (isinstance(a, bool) and isinstance(b, bool))
        or (isinstance(a, _dt.datetime) and isinstance(b, _dt.datetime))
    )
    if not same:
        raise OneCError(COMPARE_ERR, cause=None)
    if isinstance(a, str):
        a, b = collation_key(a), collation_key(b)
    return {"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]


# ---------- объекты ----------


INDEX_ERR = "Индекс находится за границами массива"


def _index(v, size: int) -> int:
    if isinstance(v, bool) or not isinstance(v, Decimal):
        raise OneCError("Получение элемента по индексу для значения не определено", cause=None)
    if v < 0 or v >= size:
        raise OneCError(INDEX_ERR, cause=None)
    return int(v)


MAX_PAD = 10_000_000  # Вставить за концом массива: столько Неопределено эмулятор ещё добавит
MAX_COLLECTION_WORK = 1_000_000  # число элементов, строк или ячеек за один составной обход


def check_collection_work(size: int, operation: str) -> None:
    if size > MAX_COLLECTION_WORK:
        raise EmulatorLimit(f"{operation}: объём обхода больше {MAX_COLLECTION_WORK:,} элементов — предел эмулятора"
                            .replace(",", " "))


def _method_int32(v, name: str, *, parameter=None) -> int:
    """Числовой аргумент метода коллекции. Допустимые границы зависят от операции."""
    try:
        return int32(v)
    except (OneCError, ArithmeticError):
        raise _context_error(name, reason=parameter_reason(parameter) if parameter else None) from None


def _method_index(v, size: int | None, name: str) -> int:
    """Номер у методов массива Получить, Установить, Удалить, Вставить: приводится к числу (Истина — 1, "1" — 1), дробь
    к нулю отбрасывается (-0.5 — 0), вне диапазона (size None — сверху без границы) и не число — «Ошибка при вызове
    метода контекста (Имя)»."""
    i = _method_int32(v, name, parameter=1)
    if i < 0 or size is not None and i >= size:
        raise _context_error(name, reason="Значение индекса выходит за границы диапазона")
    return i


def not_object(name: str) -> OneCError:
    return OneCError(f"Значение не является значением объектного типа ({name})", cause=None)


def _readonly_fields(*fields: tuple[str, str, str]) -> dict[str, tuple[str, str]]:
    # Английское имя идёт последним для выбора в ЗаполнитьЗначенияСвойств.
    return {name.lower(): (ru, attr) for ru, en, attr in fields for name in (ru, en)}


KEY_VALUE_FIELDS = _readonly_fields(("Ключ", "Key", "key"), ("Значение", "Value", "value"))
ERROR_INFO_FIELDS = _readonly_fields(
    ("Описание", "Description", "description"),
    ("НомерСтроки", "LineNumber", "line"),
    ("Код", "Code", "code"),
    ("ДополнительнаяИнформация", "AdditionalInformation", "details"),
    ("Причина", "Cause", "cause"),
    ("ИмяМодуля", "ModuleName", "module_name"),
    ("ИсходнаяСтрока", "SourceLine", "source_line"),
)


def _readonly_field(obj: KeyValue | ErrorInfo, name: str) -> tuple[str, str]:
    fields = KEY_VALUE_FIELDS if isinstance(obj, KeyValue) else ERROR_INFO_FIELDS
    field = fields.get(name.lower())
    if field is None:
        raise OneCError(f"Поле объекта не обнаружено ({name})", cause=None)
    return field


def get_prop(obj, name: str):
    if isinstance(obj, PlatformObject):
        return obj.get_prop(name)
    if isinstance(obj, Structure):
        key = name.lower()
        if key not in obj.data:
            raise OneCError(f"Поле объекта не обнаружено ({name})", cause=None)
        return obj.data[key][1]
    if isinstance(obj, (KeyValue, ErrorInfo)):
        _, field = _readonly_field(obj, name)
        # Для имени модуля и исходной строки нужен модуль 1С. Причины известны лишь для части ошибок.
        value = getattr(obj, field, _UNKNOWN_CAUSE)
        if value is not _UNKNOWN_CAUSE:
            return Decimal(value) if field == "line" else value
        raise EmulatorLimit(f"свойства {name} у ИнформацииОбОшибке эмулятор не знает (в 1С оно есть) — запустите "
                            f"программу в 1С или в OneScript")
    if isinstance(obj, GlobalObject):
        key = name.lower()
        if key not in obj.fields:
            raise OneCError(f"Поле объекта не обнаружено ({name})", cause=None)
        return obj.fields[key]
    if isinstance(obj, (Array, Map)):
        raise OneCError(f"Поле объекта не обнаружено ({name})", cause=None)
    raise not_object(name)


def set_prop(obj, name: str, value) -> None:
    if isinstance(obj, PlatformObject):
        obj.set_prop(name, value)
        return
    if isinstance(obj, Structure):
        if name.lower() not in obj.data:
            raise OneCError(f"Поле объекта не обнаружено ({name})", cause=None)
        obj.data[name.lower()][1] = value
        return
    if isinstance(obj, (KeyValue, ErrorInfo)):
        spelling, _ = _readonly_field(obj, name)
        raise OneCError(f"Поле объекта недоступно для записи ({spelling})", cause=None)
    if isinstance(obj, GlobalObject) and name.lower() in obj.fields:
        raise OneCError(f"Поле объекта недоступно для записи ({obj.spelling[name.lower()]})")
    if isinstance(obj, (Array, Map, GlobalObject)):
        raise OneCError(f"Поле объекта не обнаружено ({name})", cause=None)
    raise not_object(name)


def check_prop(obj, name: str) -> None:
    """Есть ли поле — ошибка обращения сразу, значение берёт get_prop, когда его снимает операция."""
    if isinstance(obj, PlatformObject):
        obj.check_prop(name)
    elif isinstance(obj, (KeyValue, ErrorInfo)):
        _readonly_field(obj, name)
    else:
        get_prop(obj, name)


def _property_index(obj, key) -> bool:
    return isinstance(key, str) and isinstance(obj, (Structure, GlobalObject, KeyValue, ErrorInfo))


def check_index(obj, key) -> None:
    if isinstance(obj, PlatformObject):
        obj.check_index(key)
    elif _property_index(obj, key):
        check_prop(obj, key)
    else:
        get_index(obj, key)


def get_index(obj, key):
    if isinstance(obj, PlatformObject):
        return obj.get_index(key)
    if isinstance(obj, Array):
        if isinstance(key, str):
            raise OneCError(f"Поле объекта не обнаружено ({key})", cause=None)
        return obj.items[_index(key, len(obj.items))]
    if isinstance(obj, Map):
        entry = obj.data.get(map_key(key))
        return entry[1] if entry else None
    if _property_index(obj, key):
        return get_prop(obj, key)
    raise OneCError("Получение элемента по индексу для значения не определено", cause=None)


def set_index(obj, key, value) -> None:
    if isinstance(obj, PlatformObject):
        obj.set_index(key, value)
        return
    if isinstance(obj, Array):
        if isinstance(key, str):
            raise OneCError(f"Поле объекта не обнаружено ({key})", cause=None)
        obj.items[_index(key, len(obj.items))] = value
    elif isinstance(obj, Map):
        obj.data[map_key(key)] = [key, value]
    elif _property_index(obj, key):
        set_prop(obj, key, value)
    else:
        raise OneCError("Установка элемента по индексу для значения не определена")


def iterate(obj) -> Iterator:
    if isinstance(obj, PlatformObject):
        return obj.iterate()
    if isinstance(obj, Array):
        return Iterator(obj.items)
    if isinstance(obj, (Structure, Map)):
        return Iterator([KeyValue(k, v) for k, v in obj.data.values()])
    raise OneCError("Итератор для значения не определен")


def strict_equal(a, b) -> bool:
    if _bool_vs_number(a, b):
        return False
    return equal(a, b)


_ARRAY_METHODS = {
    "добавить": (0, 1, False), "количество": (0, 0, True), "вграница": (0, 0, True),
    "получить": (1, 1, True), "установить": (2, 2, False), "вставить": (1, 2, False),
    "удалить": (1, 1, False), "найти": (1, 1, True), "очистить": (0, 0, False),
}
_STRUCT_METHODS = {
    "вставить": (1, 2, False), "количество": (0, 0, True), "свойство": (1, 2, True),
    "удалить": (1, 1, False), "очистить": (0, 0, False),
}
_MAP_METHODS = {
    "вставить": (1, 2, False), "получить": (1, 1, True), "количество": (0, 0, True),
    "удалить": (1, 1, False), "очистить": (0, 0, False),
}
METHOD_TABLES = {"Массив": None, "Структура": None, "Соответствие": None}  # заполняется ниже

METHOD_ALIASES = {
    "add": "добавить", "count": "количество", "ubound": "вграница", "get": "получить", "set": "установить",
    "size": "размер",
    "insert": "вставить", "delete": "удалить", "find": "найти", "clear": "очистить", "property": "свойство",
    # СписокЗначений и его элемент
    "indexof": "индекс", "findbyvalue": "найтипозначению", "findbyid": "найтипоидентификатору", "move": "сдвинуть",
    "sortbyvalue": "сортироватьпозначению", "sortbypresentation": "сортироватьпопредставлению",
    "loadvalues": "загрузитьзначения", "unloadvalues": "выгрузитьзначения", "fillchecks": "заполнитьпометки",
    "copy": "скопировать", "getid": "получитьидентификатор",
    # ОписаниеТипов
    "adjustvalue": "привестизначение", "containstype": "содержиттип", "types": "типы",
    # ТаблицаЗначений, её колонки, строки и индексы
    "total": "итог", "unloadcolumn": "выгрузитьколонку", "loadcolumn": "загрузитьколонку",
    "fillvalues": "заполнитьзначения", "findrows": "найтистроки", "groupby": "свернуть", "sort": "сортировать",
    "copycolumns": "скопироватьколонки", "owner": "владелец", "level": "уровень",
    # Запрос и РезультатЗапроса (вывод типа анализатором — platform_data.METHOD_RESULT_TYPES)
    "execute": "выполнить", "unload": "выгрузить", "isempty": "пустой",
}


METHOD_TABLES.update({"Массив": _ARRAY_METHODS, "Структура": _STRUCT_METHODS, "Соответствие": _MAP_METHODS})


def emulated_method_tables() -> dict[str, dict]:
    """Сигнатуры реализованных методов для анализа эффектов их аргументов."""
    from .tables import CollectionIndexes, Columns, TableRow, TreeColumns, TreeRow, TreeRows, ValueTable, ValueTree
    from .values import BinaryData, FixedArray, FixedMap, FixedStructure, TypeDescription, ValueList, ValueListItem

    classes = (FixedArray, FixedMap, FixedStructure, ValueList, ValueTable, ValueTree, TypeDescription, BinaryData,
               ValueListItem, Columns, TreeColumns, TableRow, TreeRow, TreeRows, CollectionIndexes)
    return METHOD_TABLES | {cls.TYPE: cls.METHODS for cls in classes}


def structure_key_error(context: str) -> OneCError:
    return OneCError(f"Ошибка при вызове метода контекста ({context})")


def check_method_args(name, args, as_func, low, high, is_func):
    if len(args) < low:
        raise OneCError("Недостаточно фактических параметров")
    if len(args) > high:
        raise OneCError("Слишком много фактических параметров")
    if as_func and not is_func:
        raise OneCError(f"Обращение к процедуре объекта как к функции ({name})")


def call_method(obj, name: str, args: list, as_func: bool = True):
    if isinstance(obj, PlatformObject):
        return obj.call(name, args, as_func)
    key = name.lower()
    key = METHOD_ALIASES.get(key, key)
    if isinstance(obj, Array):
        table = _ARRAY_METHODS
    elif isinstance(obj, Structure):
        table = _STRUCT_METHODS
    elif isinstance(obj, Map):
        table = _MAP_METHODS
    elif isinstance(obj, (KeyValue, ErrorInfo, GlobalObject)):
        raise OneCError(f"Метод объекта не обнаружен ({name})", cause=None)
    else:
        raise not_object(name)
    if key not in table:
        raise OneCError(f"Метод объекта не обнаружен ({name})", cause=None)
    check_method_args(name, args, as_func, *table[key])
    a = args + [None] * 2
    if isinstance(obj, Array):
        items = obj.items
        if key == "добавить":
            items.append(a[0])
        elif key == "количество":
            return Decimal(len(items))
        elif key == "вграница":
            return Decimal(len(items) - 1)
        elif key == "получить":
            return items[_method_index(a[0], len(items), name)]
        elif key == "установить":
            items[_method_index(a[0], len(items), name)] = a[1]
        elif key == "вставить":
            # за концом — массив дополняется Неопределено: Вставить(5, 7) у [10, 20] — [10, 20, , , , 7]
            i = _method_index(a[0], None, name)
            if i - len(items) > MAX_PAD:
                raise EmulatorLimit(f"Вставить({i}, …) дополнил бы массив на {i - len(items)} элементов — эмулятор так "
                                    f"не умеет, запустите программу в 1С")
            items.extend([None] * (i - len(items)))
            items.insert(i, a[1])
        elif key == "удалить":
            del items[_method_index(a[0], len(items), name)]
        elif key == "найти":
            return next((Decimal(i) for i, x in enumerate(items) if strict_equal(x, a[0])), None)
        else:
            items.clear()
        return None
    if isinstance(obj, Structure):
        if key == "вставить":
            if not valid_key(present(a[0])):
                raise structure_key_error(name)
            obj.insert(present(a[0]), a[1])
        elif key == "количество":
            return Decimal(len(obj.data))
        elif key == "свойство":
            if not valid_key(present(a[0])):
                raise structure_key_error(name)
            return present(a[0]).strip().lower() in obj.data
        elif key == "удалить":
            if not valid_key(present(a[0])):
                raise structure_key_error(name)
            obj.data.pop(present(a[0]).strip().lower(), None)
        else:
            obj.data.clear()
        return None
    if key == "вставить":
        obj.data[map_key(a[0])] = [a[0], a[1]]
    elif key == "получить":
        entry = obj.data.get(map_key(a[0]))
        return entry[1] if entry else None
    elif key == "количество":
        return Decimal(len(obj.data))
    elif key == "удалить":
        obj.data.pop(map_key(a[0]), None)
    else:
        obj.data.clear()
    return None


TYPE_ALIASES = {"array": "массив", "structure": "структура", "map": "соответствие"}


def _new_array(dims: list):
    sizes = []
    for pos, dimension in enumerate(dims, 1):
        try:
            size = to_number(dimension)
        except OneCError:
            raise OneCError("Ошибка при вызове конструктора (Массив)", cause=ErrorInfo(parameter_reason(pos))) from None
        if size < 1:
            raise OneCError("Ошибка при вызове конструктора (Массив)", cause=ErrorInfo(parameter_reason(pos, invalid=True)))
        sizes.append(size)
    width, total = 1, 0
    for i, size in enumerate(sizes):
        if size >= (MAX_PAD - total) // width + 1:
            raise EmulatorLimit(f"Новый Массив содержит больше {MAX_PAD} элементов — предел эмулятора")
        sizes[i] = int(size)
        width *= sizes[i]
        total += width

    root = Array(repeat(None, sizes[0]))
    level = [root]
    for depth, size in enumerate(sizes[1:], 2):
        children = []
        for parent in level:
            for i in range(len(parent.items)):
                child = Array(repeat(None, size))
                parent.items[i] = child
                if depth < len(sizes):
                    children.append(child)
        level = children
    return root


_PRIMITIVE_TYPES = {"Число", "Строка", "Булево", "Дата", "Тип", "Неопределено", "Null"}
_NO_CONSTRUCTOR = {
    "КлючИЗначение", "ИнформацияОбОшибке", "ЭлементСпискаЗначений", "ТипДанныхXML", "ОтчетОбъект", "Обещание",
    "СтрокаТаблицыЗначений", "КолонкаТаблицыЗначений", "КоллекцияКолонокТаблицыЗначений",
    "ИндексыКоллекции", "ИндексКоллекции", "СтрокаДереваЗначений", "КолонкаДереваЗначений",
    "КоллекцияКолонокДереваЗначений", "КоллекцияСтрокДереваЗначений",
} | {name for name, _ in _ENUMS}


def new_object(type_name_: str, args: list, *, dynamic: bool = False):
    from .streams import stream_types
    from .tables import CONSTRUCTORS as TABLES
    from .values import CONSTRUCTORS, copy_from_fixed

    key = type_name_.lower()
    if service := _environment.get().service_types.get(key):
        return service.create(args)
    key = TYPE_ALIASES.get(key, key)
    if key in CONSTRUCTORS:
        return CONSTRUCTORS[key](args)
    if key in TABLES:
        return TABLES[key](args)
    if key in ("массив", "структура", "соответствие") and (copy := copy_from_fixed(key, args)) is not None:
        return copy
    if key == "массив":
        return _new_array(args) if args else Array()
    if key == "структура":
        s = Structure()
        if args:
            # Ключи — строковое представление первого аргумента, как в 1С: Структура(Истина, 10) —
            # ключ «Да», Структура(Неопределено) — пустая; неправильное имя ключа — ошибка конструктора.
            keys = structure_keys(present(args[0]))
            if not all(valid_key(k) for k in keys):
                raise OneCError("Ошибка при вызове конструктора (Структура)",
                                cause=ErrorInfo(parameter_reason(1, invalid=True)))
            for i, k in enumerate(keys):
                s.insert(k, args[i + 1] if i + 1 < len(args) else None)
        return s
    if key == "соответствие":
        # При динамическом выборе типа число аргументов известно только при выполнении.
        if len(args) > 1:
            raise OneCError("Конструктор не обнаружен (Соответствие)")
        if args:
            raise OneCError("Ошибка при вызове конструктора (Соответствие)")
        return Map()
    if not dynamic and invalid_derived_type_name(key):
        # Статический Новый 1С отвергает при загрузке модуля, до входа в Попытку.
        raise EmulatorLimit(f"тип {type_name_} не определен при компиляции — эмулятор не выполняет такой конструктор")
    if dynamic and not args:
        # Выборка существует как Тип, но без конструктора. При неполной выгрузке
        # нельзя отличить этот случай от отсутствующего объекта.
        kind, _, name = key.partition(".")
        env = _environment.get()
        if (kind in EXTERNAL_NO_CONSTRUCTOR
                and name in env.metadata_types.get(kind, ()) and key not in env.absent_types):
            raise OneCError(f"Конструктор не обнаружен ({type_name_})")
    # как Тип(): имя, похожее на тип (ТаблицаЗначений, СправочникОбъект.Товары), в 1С может быть — предел эмулятора, а
    # не «Тип не определен», которую перехватила бы Попытка
    known = type_by_name(type_name_)
    if known.name in ("HTTPЗапрос", "HTTPОтвет", "HTTPСоединение"):
        from .http_transport import construct

        return construct(known.name, args)
    if known.name in ("ПотокВПамяти", "БуферДвоичныхДанных", "Поток"):
        from .binary_streams import construct

        return construct(known.name, args)
    if known.name in ("Файл", "ЧтениеТекста", "ЗаписьТекста", "ДвоичныеДанные"):
        from .file_io import construct

        return construct(known.name, args)
    if stream := stream_types().get(known.name):
        if args:
            raise OneCError(f"Конструктор не обнаружен ({type_name_})")
        return stream()
    if dynamic:
        # Новый("Number") сообщает исходное написание, Новый(Тип("Number")) — имя типа на языке платформы.
        if known.name in _PRIMITIVE_TYPES:
            raise OneCError("С помощью встроенной функции Новый (New) не могут создаваться значения "
                            f"примитивных типов ({type_name_})")
        if known.name in _NO_CONSTRUCTOR:
            raise OneCError(f"Конструктор не обнаружен ({type_name_})")
    raise EmulatorLimit(f"тип {type_name_} эмулятор создавать не умеет — запустите программу в 1С или в OneScript")


# ---------- функции глобального контекста ----------


def template_parts(s: str) -> list[str | int] | None:
    out: list[str | int] = []
    i = 0
    while i < len(s):
        if s[i] != "%":
            end = s.find("%", i)
            end = len(s) if end < 0 else end
            out.append(s[i:end])
            i = end
            continue
        if s.startswith("%%", i):
            out.append("%")
            i += 2
            continue
        j = i + 1
        paren = s.startswith("(", j)
        k = j = j + paren
        while k < len(s) and "0" <= s[k] <= "9":
            k += 1
        # номер — без ведущих нулей до int(): у Python предел — 4300 цифр («%(000…01)» — ValueError мимо Попытка)
        digits = s[j:k].lstrip("0")
        if paren and not s.startswith(")", k) or not j < k or not 1 <= len(digits) <= 2 or not 1 <= int(digits) <= 10:
            return None
        out.append(int(digits))
        i = k + paren
    return out


def _template(text, *params):
    parts = template_parts(present(text))
    if parts is None:
        raise _context_error("СтрШаблон")
    numbers = (p for p in parts if isinstance(p, int))
    if len(params) > max(numbers, default=0):
        raise _context_error("СтрШаблон")
    chunks = (p if isinstance(p, str) else present(params[p - 1]) if p <= len(params) else "" for p in parts)
    return join_limited(chunks, "", "СтрШаблон")


_OMIT = object()


def _round(n, digits=_OMIT, mode=_OMIT):
    d = to_number(n)
    places = int32(digits) if digits is not _OMIT else 0  # Окр(1.5, 4294967296) = 2 — разрядность 0
    rounding = ROUND_HALF_UP
    if mode is not _OMIT:
        if isinstance(mode, EnumValue) and mode.enum == "РежимОкругления":
            if mode is ROUND_15_AS_10:
                rounding = ROUND_HALF_DOWN
        elif not isinstance(mode, Decimal):
            raise OneCError("Неправильный тип аргумента встроенной функции (Окр)")
        elif -1 < mode < 1:
            rounding = ROUND_HALF_DOWN
    return round_number(d, places, rounding)


def _char(code):
    c = int32(code)
    return chr(c) if 0 <= c <= 0xFFFF else ""


def _extreme(op: str, first, *rest):
    if not rest:
        compare(op, first, first)
    best = first
    for x in rest:
        if compare(op, x, best):
            best = x
    return best


_SIGNATURES: dict[str, inspect.Signature] = {}


def _signature(name: str, fn) -> inspect.Signature:
    sig = _SIGNATURES.get(name.lower())
    if sig is None:
        sig = _SIGNATURES[name.lower()] = inspect.signature(fn)
    return sig


def fill_skipped(name: str, fn, args: list) -> list:
    if not any(a is SKIPPED for a in args):
        return args
    params = list(_signature(name, fn).parameters.values())
    out = []
    for i, a in enumerate(args):
        if a is not SKIPPED:
            out.append(a)
        elif i < len(params) and params[i].kind is params[i].POSITIONAL_OR_KEYWORD:
            out.append(None if params[i].default is params[i].empty else params[i].default)
        elif params and params[-1].kind is params[-1].VAR_POSITIONAL and i >= len(params) - 1:
            out.append(None)
        else:
            out.append(a)
    if params and params[-1].kind is params[-1].VAR_POSITIONAL:
        while len(out) >= len(params) and args[len(out) - 1] is SKIPPED:
            out.pop()
    return out


def check_arity(name: str, fn, args: list) -> None:
    """Число аргументов встроенной функции — ошибкой 1С, а не TypeError Python.
    В 1С это ошибка компиляции, её ловит semantic.check_calls по BUILTIN_ARITY_1C; сюда доходят
    вызовы, которые 1С принимает, а эмулятор — нет (СтрНайти с направлением поиска и т.п.) — это
    предел эмулятора, а не ошибка программы."""
    sig = _signature(name, fn)
    try:
        sig.bind(*args)
    except TypeError:
        low, high = builtin_arity(name) or (None, None)
        if low is not None and low <= len(args) <= high:
            raise EmulatorLimit(f"эмулятор не поддерживает вызов {name} с {len(args)} аргументами (1С его принимает)") from None
        required = sum(
            1 for p in sig.parameters.values() if p.default is p.empty and p.kind is p.POSITIONAL_OR_KEYWORD
        )
        word = "Недостаточно" if len(args) < required else "Слишком много"
        raise OneCError(f"{word} фактических параметров в вызове {name}") from None


# Измеренные отдельно правила языка (пропуски, имена и влияние на аргументы)
# относятся только к этому набору. Границы берём из общей таблицы 1С.
_MEASURED = """
    сообщить строка число булево стрдлина врег нрег сокрлп лев прав сред стрнайти стрзаменить символ
    кодсимвола стршаблон цел окр макс мин значениезаполнено типзнч информацияобошибке описаниеошибки тип
    sqrt exp log log10 sin cos tan asin acos atan pow сокрл сокрп стрразделить стрсоединить
    стрначинаетсяс стрзаканчиваетсяна стрчисловхождений base64строка base64значение значениевстрокувнутр
    значениеизстрокивнутр прочитатьзначениеjson записатьзначениеjson
""".split()
ASYNC_FILE_NAMES = frozenset("создатькаталог удалитьфайлы копироватьфайл переместитьфайл найтифайлы каталогвременныхфайлов".split())
FILE_NAMES = ASYNC_FILE_NAMES | {name + "асинх" for name in ASYNC_FILE_NAMES} | {"получитьимявременногофайла"}
BINARY_NAMES = frozenset("""
    получитьдвоичныеданныеизстроки получитьбуфердвоичныхданныхизстроки получитьстрокуиздвоичныхданных
    получитьстрокуизбуферадвоичныхданных получитьдвоичныеданныеизбуферадвоичныхданных
    получитьбуфердвоичныхданныхиздвоичныхданных
""".split())
BUILTIN_ARITY_1C = {name: platform_signatures()[name][1:3]
                    for name in (*_MEASURED, *CLOCK_FUNCTIONS, *FILE_NAMES, *BINARY_NAMES)}


def builtin_arity(name: str) -> tuple[int, int] | None:
    key = name.lower()
    return BUILTIN_ARITY_1C.get(BUILTIN_ALIASES.get(key, key))


BUILTINS_SKIP_OK = {"стрнайти", "стршаблон", "стрразделить", "стрсоединить", "стрначинаетсяс", "стрзаканчиваетсяна",
                    "получитьдвоичныеданныеизстроки", "получитьбуфердвоичныхданныхизстроки",
                    "получитьстрокуиздвоичныхданных", "получитьстрокуизбуферадвоичныхданных",
                    "найтифайлы", "найтифайлыасинх"}
BUILTINS_NO_SKIP_EXTRA = {"формат", "дата", "добавитьмесяц", "найти", "стрполучитьстроку"}
BUILTINS_NO_SKIP_FIRST = DATE_BUILTINS.keys() | {"пустаястрока", "трег", "стрчислострок"}
# Для этих функций Ф(,) отклоняется по числу позиций до проверки пропуска (1С 8.3.27).
COUNT_BEFORE_SKIP = {"base64строка", "base64значение", "значениевстрокувнутр", "значениеизстрокивнутр",
                     "прочитатьзначениеjson", "записатьзначениеjson"}


def builtin_rejects_skip(name: str, *, first: bool = False, count: int = 1) -> bool:
    key = name.lower()
    key = BUILTIN_ALIASES.get(key, key)
    arity = BUILTIN_ARITY_1C.get(key)
    if arity == (0, 0) or count > 1 and key in COUNT_BEFORE_SKIP:
        return False
    return key not in BUILTINS_SKIP_OK and (
        key in BUILTINS_NO_SKIP_EXTRA or first and key in BUILTINS_NO_SKIP_FIRST
        or arity is not None and (first or arity != (1, 1))
    )


def _lev(s, n):
    return present(s)[: max(0, int32(n))]


def _prav(s, n):
    s, k = present(s), int32(n)
    return s[max(0, len(s) - k):] if k > 0 else ""


def _sred(s, start, count=_OMIT):
    s = present(s)
    b = max(0, int32(start) - 1)
    if count is _OMIT:
        return s[b:]
    c = int32(count)
    return s[b:] if c < 0 else s[b : b + c]


def _char_code(s, pos=Decimal(1)):
    s, i = present(s), int32(pos) - 1
    return Decimal(ord(s[i])) if 0 <= i < len(s) else Decimal(-1)


_ABSENT = object()  # параметр встроенной функции не передан (и не пропущен явно)


def str_find_options(length: int | None, direction=_ABSENT, start=_ABSENT, occurrence=_ABSENT):
    """Параметры СтрНайти. При неизвестной длине lint проверяет только нижнюю границу позиции."""
    backward = False
    if direction is not _ABSENT:
        if not (isinstance(direction, EnumValue) and direction.enum == "НаправлениеПоиска"):
            raise _context_error("СтрНайти")
        backward = direction is SEARCH_FROM_END

    def whole(v) -> Decimal:
        try:
            return to_number(v).to_integral_value(rounding=ROUND_DOWN)
        except OneCError:
            raise _context_error("СтрНайти") from None

    pos = length if backward else 1
    if start not in (_ABSENT, None):
        start_index = whole(start)
        if start_index < 1 or (length is not None and start_index > max(length, 1)):
            raise _context_error("СтрНайти", reason=parameter_reason(4, invalid=True))
        pos = int(start_index) if length is not None else None
    count = 1 if occurrence in (_ABSENT, None) else whole(occurrence)
    if count == 0:
        raise _context_error("СтрНайти")
    return backward, pos, count


def _str_find(s, sub, direction=_ABSENT, start=_ABSENT, occurrence=_ABSENT):
    s, sub = present(s), present(sub)
    backward, pos, count = str_find_options(len(s), direction, start, occurrence)
    if count < 0:
        return Decimal(0)
    if sub == "":
        if count == 1:
            return Decimal(1)
        raise EmulatorLimit("СтрНайти с пустой подстрокой и номером вхождения больше 1 эмулятор не поддерживает — "
                            "запустите программу в 1С")
    if count > len(s) // len(sub):
        return Decimal(0)
    count = int(count)
    found = -1
    if backward:
        end = pos - 1 + len(sub)  # начало вхождения — не правее позиции
        for _ in range(count):
            found = s.rfind(sub, 0, end)
            if found < 0:
                return Decimal(0)
            end = found
    else:
        begin = pos - 1
        for _ in range(count):
            found = s.find(sub, begin)
            if found < 0:
                return Decimal(0)
            begin = found + len(sub)
    return Decimal(found + 1)


def filled(v) -> bool:
    if v is None or v is NULL:
        return False
    if isinstance(v, bool):
        return True
    if isinstance(v, Decimal):
        return v != 0
    if isinstance(v, _dt.datetime):
        return v != EMPTY_DATE
    if isinstance(v, str):
        return v.strip(WHITESPACE_1C) != ""  # и U+180E: ЗначениеЗаполнено(Символ(6158)) — Ложь
    if isinstance(v, (Array, Structure, Map)):
        return bool(v.items if isinstance(v, Array) else v.data)
    if isinstance(v, PlatformObject) and hasattr(v, "filled"):
        return v.filled()
    return True


def _str_line_count(s):
    lines = re.split(r"\r\n?|\n", present(s))
    if len(lines) > 1 and lines[-1] == "":
        lines.pop()
    return Decimal(len(lines))


_MID_LETTER = frozenset(":·״‧︓﹕：")
_MID_NUM_LET = frozenset(".'‘’․﹒＇．")
_MID_NUM = frozenset(",;;؍٬߸⁄︐︔﹐﹔，；")


def _word_class(c: str) -> str:
    if c.isalpha():
        return "L"
    if c.isdigit():
        return "N"
    category = unicodedata.category(c)
    if category == "Pc":
        return "E"
    if category in ("Mn", "Me", "Mc", "Cf"):
        return "X"
    if c in _MID_LETTER:
        return "ML"
    if c in _MID_NUM_LET:
        return "MNL"
    if c in _MID_NUM:
        return "MN"
    return ""


def _title(s):
    s = present(s)
    out: list[str] = []
    i, n = 0, len(s)
    while i < n:
        if _word_class(s[i]) not in ("L", "N", "E"):
            out.append(s[i])
            i += 1
            continue
        first, last = True, ""
        while i < n:
            c, kind = s[i], _word_class(s[i])
            if kind in ("L", "N", "E"):
                if kind == "L":
                    out.append(c.title() if first else c.lower())
                    first = False
                else:
                    out.append(c)
                last = kind
            elif kind == "X" or i + 1 < n and (
                    kind in ("ML", "MNL") and last == "L" and _word_class(s[i + 1]) == "L"
                    or kind in ("MN", "MNL") and last == "N" and _word_class(s[i + 1]) == "N"):
                out.append(c)
            else:
                break
            i += 1
    return "".join(out)


class XmlDataType(PlatformObject):
    """ТипДанныхXML из XMLТипЗнч и XMLТип: ИмяТипа и URIПространстваИмен, одно значение на пару — «=» по значению
    (XMLТипЗнч(5) = XMLТипЗнч(6) — Да); Строка — «ТипДанныхXML»."""

    TYPE = "ТипДанныхXML"
    __slots__ = ("name", "uri")

    def __init__(self, name: str, uri: str):
        self.name, self.uri = name, uri

    def get_prop(self, name: str):
        key = name.lower()
        if key in ("имятипа", "typename"):
            return self.name
        if key in ("uriпространстваимен", "namespaceuri"):
            return self.uri
        raise OneCError(f"Поле объекта не обнаружено ({name})", cause=None)

    def set_prop(self, name: str, value) -> None:
        if name.lower() in ("имятипа", "typename", "uriпространстваимен", "namespaceuri"):
            raise EmulatorLimit(f"запись свойства {name} у ТипДанныхXML эмулятор не поддерживает")
        raise OneCError(f"Поле объекта не обнаружено ({name})", cause=None)


_XS = "http://www.w3.org/2001/XMLSchema"
XML_TYPES = {name: XmlDataType(xml, uri) for name, xml, uri in (
    ("Число", "decimal", _XS), ("Строка", "string", _XS), ("Булево", "boolean", _XS), ("Дата", "dateTime", _XS),
    ("ДвоичныеДанные", "base64Binary", _XS),
    ("Null", "Null", "http://v8.1c.ru/data"), ("УникальныйИдентификатор", "UUID", "http://v8.1c.ru/data"))}


def _xml_data_type(name: str, function: str):
    if name == "Тип":
        raise EmulatorLimit(f"{function} для значения Тип эмулятор не знает (в 1С ИмяТипа — Type)")
    return XML_TYPES.get(name)


def _xml_type_of(v):
    """XMLТипЗнч: decimal, string, boolean, dateTime (xs), Null (http://v8.1c.ru/data); Неопределено, коллекции,
    Символы — Неопределено."""
    return None if v is None else _xml_data_type(type_name(v), "XMLТипЗнч")


def _xml_type(t):
    """XMLТип(Тип): как XMLТипЗнч у значения этого типа; не Тип — «Ошибка при вызове метода контекста»."""
    if not isinstance(t, TypeValue):
        raise _context_error("XMLТип")
    return None if t.name == "Неопределено" else _xml_data_type(t.name, "XMLТип")


_XML_NUMBER = re.compile(r"([+-]?)([0-9]*)(?:\.([0-9]*))?")
_XML_DATE = re.compile(r"[ \t\r\n]*([0-9]{4})-([0-9]{2})-([0-9]{2})(?:T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.[0-9]+)?)?"
                       r"(Z|[+-][0-9]{2}:[0-9]{2})?(.*)", re.S)


def _xml_value(t, text):
    if not isinstance(t, TypeValue) or not isinstance(text, str):
        raise _context_error("XMLЗначение", reason=parameter_reason(1 if not isinstance(t, TypeValue) else 2))
    name = t.name
    if name == "Строка":
        return text
    if name == "ДвоичныеДанные":
        from .values import base64_value

        result = base64_value(text, xml=True)
        if result is None:
            raise _context_error("XMLЗначение")
        return result
    if name == "УникальныйИдентификатор":
        from .values import UUIDValue

        try:
            return UUIDValue.new([text])
        except OneCError:
            raise _context_error("XMLЗначение") from None
    if name in ("Неопределено", "Null"):
        if text:
            raise _context_error("XMLЗначение")
        return None if name == "Неопределено" else NULL
    if name == "Число":
        body = text.lstrip(" \t\r\n")
        if not text or body and body[0] not in "+-.0123456789":
            raise _context_error("XMLЗначение", reason="Ошибка преобразования данных XML")
        m = _XML_NUMBER.match(body)
        sign, ip, fp = m.groups()
        digits, exponent = _decimal_fields(ip, fp or "", 0)
        if not digits:
            return Decimal(0)
        check_decimal_digits(len(digits), "XMLЗначение")
        check_decimal_order(exponent + len(digits) - 1, exponent, "XMLЗначение")
        return Decimal(f"{sign}{digits}E{exponent}")
    if name == "Булево":
        low = text.lower()
        if low in ("true", "1"):
            return True
        if low in ("false", "0"):
            return False
        raise _context_error("XMLЗначение", reason="Ошибка преобразования данных XML")
    if name == "Дата":
        m = _XML_DATE.fullmatch(text)
        if m is None or m.group(8).strip(" \t\r\n"):
            raise _context_error("XMLЗначение", reason="Ошибка преобразования данных XML")
        if m.group(7):
            raise EmulatorLimit("XMLЗначение даты с часовым поясом эмулятор не считает (1С переводит её в местное время)")
        if m.group(8):
            raise EmulatorLimit("XMLЗначение даты с пробелами в конце эмулятор не поддерживает")
        try:
            return _dt.datetime(*(int(g) if g else 0 for g in m.groups()[:6]))
        except ValueError:
            raise _context_error("XMLЗначение", reason="Ошибка преобразования данных XML") from None
    raise _context_error("XMLЗначение")


def _str_get_line(s, number):
    lines = re.split(r"\r\n?|\n", present(s))
    index = int32(number)
    return lines[index - 1] if 1 <= index <= len(lines) else ""


def _str_replace(s, old, new):
    s, old, new = present(s), present(old), present(new)
    if not old:
        return s
    # длина — до замены: СтрЗаменить(С, "а", "аааа") в цикле растёт вчетверо за шаг (предел — check_length)
    check_length(len(s) + s.count(old) * (len(new) - len(old)), "результат СтрЗаменить")
    return s.replace(old, new)


def parameter_reason(number: int, *, invalid=False) -> str:
    kind = "Недопустимое значение параметра" if invalid else "Несоответствие типов"
    return f"{kind} (параметр номер '{number}')"


def _context_error(name: str, *, reason: str | None = None) -> OneCError:
    cause = ErrorInfo(reason) if reason else _UNKNOWN_CAUSE
    return OneCError(f"Ошибка при вызове метода контекста ({name})", cause=cause)


_U32 = 0xFFFFFFFF


def _bit_args(name: str, *values, limits: tuple = ()) -> list[int]:
    out = []
    for i, v in enumerate(values):
        top = limits[i] if i < len(limits) else _U32
        if isinstance(v, bool) or not isinstance(v, Decimal) or v != v.to_integral_value() or not 0 <= v <= top:
            raise _context_error(name)
        out.append(int(v))
    return out


def _set_bit(value, bit, state) -> Decimal:
    v, n = _bit_args("УстановитьБит", value, bit, limits=(_U32, 31))
    if not isinstance(state, bool):
        raise _context_error("УстановитьБит")
    return Decimal(v | (1 << n) if state else v & ~(1 << n) & _U32)


BITWISE_FUNCTIONS = {
    "побитовоеи": lambda a, b: Decimal(int.__and__(*_bit_args("ПобитовоеИ", a, b))),
    "побитовоеили": lambda a, b: Decimal(int.__or__(*_bit_args("ПобитовоеИли", a, b))),
    "побитовоеине": lambda a, b: (lambda x, y: Decimal(x & ~y & _U32))(*_bit_args("ПобитовоеИНе", a, b)),
    "побитовоеисключительноеили": lambda a, b: Decimal(int.__xor__(*_bit_args("ПобитовоеИсключительноеИли", a, b))),
    "побитовоене": lambda a: Decimal(~_bit_args("ПобитовоеНе", a)[0] & _U32),
    "побитовыйсдвигвлево": lambda a, n: (lambda x, k: Decimal((x << k) & _U32))(
        *_bit_args("ПобитовыйСдвигВлево", a, n, limits=(_U32, 31))),
    "побитовыйсдвигвправо": lambda a, n: (lambda x, k: Decimal(x >> k))(
        *_bit_args("ПобитовыйСдвигВправо", a, n, limits=(_U32, 31))),
    "проверитьбит": lambda a, n: (lambda x, k: bool(x >> k & 1))(*_bit_args("ПроверитьБит", a, n, limits=(_U32, 31))),
    "установитьбит": _set_bit,
    "проверитьпобитовоймаске": lambda a, m: (lambda x, y: x & y == y)(*_bit_args("ПроверитьПоБитовойМаске", a, m)),
}


def raise_args(values: list) -> None:
    category = values[1] if len(values) > 1 else None
    if category is not None and not (isinstance(category, EnumValue) and category.enum == "КатегорияОшибки"
                                     and category.name not in RAISE_REJECTED_CATEGORIES):
        raise _context_error("rt$raise")
    if len(values) > 4 and not (values[4] is None or isinstance(values[4], ErrorInfo)):
        raise _context_error("rt$raise")


def _split(s, separators, include_empty=True):
    """СтрРазделить: разделитель — набор символов, каждый из них делит; пустой набор — строка целиком;
    "" — [""] (без пустых — []); аргументы приводятся к строке (СтрРазделить(123, "2") — ["1", "3"])."""
    s, separators = present(s), present(separators)
    keep = include_empty is not None and to_bool(include_empty)
    # Каждая граница добавляет часть к объёму обхода, даже если пустую часть пропускаем.
    count = 1
    check_collection_work(count, "СтрРазделить")
    if not separators or not s:
        return Array([s] if s or keep else [])
    delimiters = set(separators)
    result = Array()
    start = 0
    for i, unit in enumerate(s):
        if unit in delimiters:
            count += 1
            check_collection_work(count, "СтрРазделить")
            if keep or i > start:
                result.items.append(s[start:i])
            start = i + 1
    if keep or start < len(s):
        result.items.append(s[start:])
    return result


def _concat(items, separator=""):
    """СтрСоединить: элементы — как Строка() (1,5; Да; пусто для Неопределено; 1 000); не массив — ошибка."""
    if not isinstance(items, Array) and not getattr(items, "ARRAY_ITEMS", False):
        raise _context_error("СтрСоединить")
    check_collection_work(len(items.items), "СтрСоединить")
    return join_limited((present(x) for x in items.items), present(separator), "результат СтрСоединить")


def _starts_with(s, prefix):
    prefix = present(prefix)
    if not prefix:
        raise _context_error("СтрНачинаетсяС")  # пустая подстрока — ошибка, а не Истина
    return present(s).startswith(prefix)


def _ends_with(s, suffix):
    suffix = present(suffix)
    if not suffix:
        raise _context_error("СтрЗаканчиваетсяНа")
    return present(s).endswith(suffix)


def _occurrences(s, sub):
    """Без перекрытий: ("ааааа", "аа") = 2; пустая подстрока — 0 (OneScript 1.9 на ней зацикливается)."""
    sub = present(sub)
    return Decimal(present(s).count(sub) if sub else 0)


def _nstr(text, code=None):
    """НСтр(Строка[, КодЯзыка]): значение для кода языка (первое такое) — без учёта регистра, но без обрезки пробелов
    («ru » — не ru); нет кода или ошибка в записи с ключом — пустая строка."""
    lang = (present(code) if code is not None else "") or _environment.get().language
    return localized_text(present(text), lang)


def _str_compare(a, b):
    """СтрСравнить: -1, 0, 1 по правилам сравнения строк 1С без учёта регистра (НРег обеих): «а» и «А» — 0, «ё» больше
    «е», «ß» больше «ss» — разница не в регистре."""
    a, b = present(a).lower(), present(b).lower()
    if a == b:
        return Decimal(0)
    left, right = collation_key(a), collation_key(b)
    return Decimal((left > right) - (left < right))


def _xml_string(v):
    """XMLСтрока: число — без групп и с точкой, полностью (1E20 — двадцать нулей), Булево — true/false, дата —
    2026-01-15T12:30:45, Неопределено и NULL — пусто, строка — как есть (без экранирования «<&>»); коллекции — «Ошибка
    при вызове метода контекста (XMLСтрока)»."""
    if v is None or v is NULL:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, Decimal):
        return _serialize_scalar(v)
    if isinstance(v, str):
        return v
    if isinstance(v, _dt.datetime):
        return f"{v.year:04}-{v.month:02}-{v.day:02}T{v.hour:02}:{v.minute:02}:{v.second:02}"
    if isinstance(v, PlatformObject) and v.TYPE == "УникальныйИдентификатор":
        return present(v)
    if isinstance(v, PlatformObject) and v.TYPE == "ДвоичныеДанные":
        from .values import base64_string

        return base64_string(v)
    raise _context_error("XMLСтрока")


def _brief_error(info=_ABSENT):
    """КраткоеПредставлениеОшибки(Информация): текст ошибки; без аргумента (и в обработчике), строка, Неопределено —
    «Ошибка при вызове метода контекста»."""
    if not isinstance(info, ErrorInfo):
        raise _context_error("КраткоеПредставлениеОшибки")
    return info.description


def _detailed_error(info=_ABSENT):
    """ПодробноеПредставлениеОшибки: в 1С — текст, строки модуля 1С со стеком вызовов ({ВнешняяОбработка.…(221)}:…) и
    категории ошибки; модуля 1С у эмулятора нет — предел. Не ИнформацияОбОшибке — ошибка, как в 1С."""
    if not isinstance(info, ErrorInfo):
        raise _context_error("ПодробноеПредставлениеОшибки")
    raise EmulatorLimit("ПодробноеПредставлениеОшибки в 1С — текст со строками модуля 1С и стеком вызовов, их у "
                        "эмулятора нет: КраткоеПредставлениеОшибки — текст ошибки, а подробное — запустите программу в 1С")


def _format(value, fmt=None):
    from .formatting import format_value

    return format_value(value, fmt)


def object_props(obj) -> list[str] | None:
    if isinstance(obj, Structure):
        return [k for k, _ in obj.data.values()]
    if isinstance(obj, PlatformObject):
        return obj.props()
    if isinstance(obj, (Array, Map, KeyValue, ErrorInfo, TypeValue, GlobalObject)):
        return []
    return None


KEY_VALUE_PROPS = frozenset(KEY_VALUE_FIELDS)
ERROR_INFO_PROPS = frozenset(ERROR_INFO_FIELDS)
ERROR_INFO_ALIASES = {name: attr for name, (_, attr) in ERROR_INFO_FIELDS.items()}


def source_props(obj) -> frozenset[str] | None:
    """Свойства объекта — источника ЗаполнитьЗначенияСвойств (нижний регистр); None — не объект. Свойства только для
    чтения источник отдаёт, и по имени на любом языке: КлючИЗначение — Ключ и Значение (Key, Value), Символы — его поля,
    ИнформацияОбОшибке — поля ERROR_INFO_FIELDS. О неизвестном значении поля сообщает get_prop."""
    if isinstance(obj, KeyValue):
        return KEY_VALUE_PROPS
    if isinstance(obj, ErrorInfo):
        return ERROR_INFO_PROPS
    if isinstance(obj, GlobalObject):
        return frozenset(obj.fields)
    if isinstance(obj, PlatformObject):
        return frozenset(k.lower() for k in obj.source_props())
    props = object_props(obj)
    return None if props is None else frozenset(k.lower() for k in props)


def _fill_fields(names: Iterable[str], aliases: dict[str, str]) -> dict[str, str]:
    fields = {name: aliases.get(name, name) for name in map(str.lower, names)}
    if aliases:
        available = set(fields.values())
        fields.update((name, field) for name, field in aliases.items() if field in available)
    return fields


def fill_field_error(obj, name: str, argument: int, problem: str) -> OneCError:
    type_name = getattr(obj, "FILL_TYPE_NAME", present(type_of(obj)))
    reason = (f"Недопустимое значение параметра (параметр номер '{argument}') "
              f"(Поле '{name}' объекта '{type_name}' {problem})")
    return _context_error("ЗаполнитьЗначенияСвойств", reason=reason)


def _fill_props(dst, src, names=None, exclude=None):
    """ЗаполнитьЗначенияСвойств(Приемник, Источник[, СписокСвойств, ИсключаяСвойства]). Без списка —
    каждое свойство приемника, которое есть в источнике, кроме исключённых (исключаемое должно быть и в приемнике, и в
    источнике); со списком (даже пустым "") — ровно его свойства, исключения не действуют, каждое — и там, и там.
    Имена — через запятую, без учёта регистра и пробелов по краям, пустые пропускаются. Приемник или источник не
    объект, свойства нет — «Ошибка при вызове метода контекста (ЗаполнитьЗначенияСвойств)»."""
    to, from_names = object_props(dst), source_props(src)
    if to is None or from_names is None:
        raise _context_error("ЗаполнитьЗначенияСвойств")
    dst_aliases = dst.FILL_ALIASES if isinstance(dst, PlatformObject) else {}
    src_aliases = ERROR_INFO_ALIASES if isinstance(src, ErrorInfo) else getattr(src, "FILL_ALIASES", {})
    writable = _fill_fields(to, dst_aliases)
    have_to = _fill_fields(source_props(dst), dst_aliases) if names is not None or exclude is not None else writable
    have_from = _fill_fields(from_names, src_aliases)

    def copy_property(name: str) -> None:
        try:
            value = get_prop(src, name)
        except OneCError:
            # При чтении удалённой строки 1С сообщает об ошибке самого вызова.
            raise _context_error("ЗаполнитьЗначенияСвойств") from None
        if isinstance(dst, PlatformObject):
            dst.fill_prop(name, value)
        else:
            set_prop(dst, name, value)

    def listed(text, argument):
        # 1С проверяет следующее имя после записи предыдущего поля.
        for field in present(text).split(","):
            name = field.strip()
            if not name:
                continue
            key = name.lower()
            if key not in have_from:
                raise fill_field_error(src, name, argument, "не обнаружено")
            if key not in have_to:
                raise fill_field_error(dst, name, argument, "не обнаружено")
            yield name

    if names is not None:
        for name in listed(names, 3):
            if name.lower() not in writable:
                raise fill_field_error(dst, name, 3, "недоступно для записи")
            copy_property(name)
        return

    skip = {x.lower() for x in listed(exclude, 4)} if exclude is not None else set()
    if not writable:
        return
    drop_to = {have_to[x] for x in skip}
    drop_from = {have_from[x] for x in skip}
    # У приемника с алиасами выигрывает последний ключ источника. У источника с алиасами — английское имя.
    preferred: Iterable[str] = dst_aliases or src_aliases
    spelling = {name.lower(): name for name in to}
    if dst_aliases and not src_aliases:
        ordered = src.source_props() if isinstance(src, PlatformObject) else object_props(src)
        if ordered:
            preferred = ordered
            spelling.update((name.lower(), name) for name in ordered)
    priority = {name.lower(): i for i, name in enumerate(preferred)}
    selected: dict[str, str] = {}
    for name, target in writable.items():
        origin = have_from.get(name)
        if origin is None or target in drop_to or origin in drop_from:
            continue
        field = target if dst_aliases else origin
        previous = selected.get(field)
        if previous is None or priority.get(name, -1) > priority.get(previous, -1):
            selected[field] = name
    overrides = src.fill_overrides() if isinstance(src, PlatformObject) and src_aliases else {}
    for key in selected.values():
        if key in overrides:
            continue
        copy_property(spelling.get(key, key))
    # Исключение имени колонки не затрагивает другую колонку с английским именем.
    for key, value in overrides.items():
        if key in writable and key not in skip:
            set_prop(dst, spelling.get(key, key), value)


def _proceed_with_call(*_args):
    # Обработчики расширения выполняет только 1С. В обычном модуле ошибка возникает после вычисления аргументов.
    raise _context_error("ПродолжитьВызов", reason='Вызов метода разрешен только в методах с аннотацией "Вместо"')


# ВМ реализует только часть методов платформы. Дата — конструкция языка,
# которой нет в таблице глобального контекста.
_VM_METHODS = BUILTIN_ARITY_1C.keys() | DATE_BUILTINS.keys() | BITWISE_FUNCTIONS.keys() | set("""
    xmlзначение xmlстрока xmlтип xmlтипзнч заполнитьзначениясвойств краткоепредставлениеошибки найти
    нстр подробноепредставлениеошибки пустаястрока стрполучитьстроку стрсравнить стрчислострок трег
    формат продолжитьвызов
""".split())
BUILTIN_ALIASES = {
    alias: name.lower() for alias, (name, _, _, _) in platform_signatures().items()
    if name.lower() in _VM_METHODS and alias != name.lower()
}
BUILTIN_ALIASES["date"] = "дата"
GLOBAL_PROCEDURES = {
    alias for alias, (name, _, _, func) in platform_signatures().items()
    if not func and name.lower() in BUILTIN_ARITY_1C
}

# Перечень имён без создания обработчиков ВМ и импорта модулей значений.
BUILTIN_NAMES = BUILTIN_EXPRESSION_ONLY | EVALUATE_WORDS | EXECUTE_WORDS | _VM_METHODS | BUILTIN_ALIASES.keys()


def make_builtins(vm) -> dict:
    """Функции глобального контекста, доступные программам в эмуляторе."""
    def clock_call(read):
        return lambda: read(vm.clock)

    from .binary_streams import BINARY_FUNCTIONS
    from .file_io import file_builtins

    table = _builtins(vm) | DATE_BUILTINS | file_builtins() | BINARY_FUNCTIONS
    table.update({name: clock_call(read) for name, read in CLOCK_FUNCTIONS.items()})
    table.update({en: table[ru] for en, ru in BUILTIN_ALIASES.items()})
    return table


def _builtins(vm) -> dict:
    from .internal_values import from_internal, to_internal
    from .json_values import read_json_value, write_json_value
    from .values import base64_string, base64_value

    def message(text, status=None):
        if status is not None and (not isinstance(status, EnumValue) or status.enum != "СтатусСообщения"):
            raise OneCError("Ошибка при вызове метода контекста (Сообщить): Несоответствие типов (параметр номер '2')")
        vm.messages.append(from_utf16(present(text)))

    return {
        "сообщить": message,
        "продолжитьвызов": _proceed_with_call,
        "прочитатьзначениеjson": read_json_value,
        "записатьзначениеjson": write_json_value,
        "строка": lambda v: present(v),
        "число": _number,
        "булево": to_bool,
        "стрдлина": lambda s: Decimal(len(present(s))),
        "врег": lambda s: present(s).upper(),
        "нрег": lambda s: present(s).lower(),
        "сокрлп": lambda s: present(s).strip(WHITESPACE_1C),
        "сокрл": lambda s: present(s).lstrip(WHITESPACE_1C),
        "сокрп": lambda s: present(s).rstrip(WHITESPACE_1C),
        "стрразделить": _split,
        "стрсоединить": _concat,
        "стрначинаетсяс": _starts_with,
        "стрзаканчиваетсяна": _ends_with,
        "стрчисловхождений": _occurrences,
        "лев": _lev,
        "прав": _prav,
        "сред": _sred,
        "стрнайти": _str_find,
        "стрзаменить": _str_replace,
        "стрполучитьстроку": _str_get_line,
        "символ": _char,
        "кодсимвола": _char_code,
        "стршаблон": _template,
        "цел": lambda n: to_number(n).to_integral_value(ROUND_DOWN, EXACT).normalize(EXACT) or Decimal(0),
        "окр": _round,
        "макс": lambda first, *rest: _extreme(">", first, *rest),
        "мин": lambda first, *rest: _extreme("<", first, *rest),
        "значениезаполнено": filled,
        "типзнч": type_of,
        "тип": type_by_name,
        "информацияобошибке": lambda: replace(vm.current_error) if vm.current_error else ErrorInfo(""),
        "описаниеошибки": lambda: vm.current_error.description if vm.current_error else "",
        "нстр": _nstr,
        "пустаястрока": lambda s: present(s).strip(WHITESPACE_1C) == "",
        "стрсравнить": _str_compare,
        "найти": lambda s, sub: Decimal(present(s).find(present(sub)) + 1),
        "xmlстрока": _xml_string,
        "xmlзначение": _xml_value,
        "xmlтип": _xml_type,
        "xmlтипзнч": _xml_type_of,
        "base64строка": base64_string,
        "base64значение": base64_value,
        "значениевстрокувнутр": to_internal,
        "значениеизстрокивнутр": from_internal,
        "стрчислострок": _str_line_count,
        "трег": _title,
        "краткоепредставлениеошибки": _brief_error,
        "подробноепредставлениеошибки": _detailed_error,
        "заполнитьзначениясвойств": _fill_props,
        "формат": _format,
        **MATH_FUNCTIONS,
        **BITWISE_FUNCTIONS,
    }
