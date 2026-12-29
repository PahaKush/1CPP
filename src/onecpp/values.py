# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Коллекции, описания типов и квалификаторы значений в эмуляторе."""

from __future__ import annotations

import base64
import binascii
import datetime as _dt
import re
import uuid as uuid_module
from decimal import ROUND_HALF_UP, Decimal

from .collation import collation_key
from .runtime import (
    EMPTY_DATE,
    ENUM_VALUES,
    EXACT,
    NULL,
    SKIPPED,
    TYPES,
    WHITESPACE_1C,
    Array,
    EmulatorLimit,
    EnumValue,
    Iterator,
    KeyValue,
    Map,
    OneCError,
    PlatformObject,
    Structure,
    TypeValue,
    _index,
    _method_index,
    _method_int32,
    check_collection_work,
    check_length,
    int32,
    join_limited,
    map_key,
    present,
    strict_equal,
    to_bool,
    to_date,
    to_number,
    type_by_name,
    type_name,
    type_of,
    utf16_length,
    valid_key,
)


def _method(name: str, table: dict, args: list, as_func: bool) -> str:
    """Имя метода из таблицы (мин., макс. аргументов, функция ли) с проверками, как у коллекций runtime."""
    from .runtime import METHOD_ALIASES

    key = name.lower()
    key = METHOD_ALIASES.get(key, key)
    if key not in table:
        raise OneCError(f"Метод объекта не обнаружен ({name})")
    low, high, is_func = table[key]
    if len(args) < low:
        raise OneCError("Недостаточно фактических параметров")
    if len(args) > high:
        raise OneCError("Слишком много фактических параметров")
    if as_func and not is_func:
        raise OneCError(f"Обращение к процедуре объекта как к функции ({name})")
    return key


_ARRAY_COPY_DEPTH = 128


def _copy_array_items(array, source_type, target_type, operation: str) -> list:
    """Каждое вхождение вложенного массива становится отдельной копией, даже у общей ссылки."""
    work = 1 + len(array.items)
    check_collection_work(work, operation)
    parents = {id(array)}
    stack = [(id(array), iter(array.items), [])]
    while stack:
        key, items, copied = stack[-1]
        for item in items:
            if not isinstance(item, source_type):
                copied.append(item)
                continue
            child = id(item)
            if child in parents:
                raise EmulatorLimit(f"{operation}: циклический массив")
            if len(stack) >= _ARRAY_COPY_DEPTH:
                raise EmulatorLimit(f"{operation}: вложенность массивов больше {_ARRAY_COPY_DEPTH}")
            work += 1 + len(item.items)
            check_collection_work(work, operation)
            parents.add(child)
            stack.append((child, iter(item.items), []))
            break
        else:
            stack.pop()
            parents.remove(key)
            if not stack:
                return copied
            stack[-1][2].append(target_type(copied))
    raise AssertionError("у копируемого массива должен быть корень")


def unfixed(v):
    return Array(_copy_array_items(v, FixedArray, Array, "Новый Массив")) if isinstance(v, FixedArray) else v


def _sequence_index(key, size: int) -> int:
    """У фиксированного массива, списка значений и строк таблицы или дерева строка означает имя поля."""
    if isinstance(key, str):
        raise OneCError(f"Поле объекта не обнаружено ({key})")
    return _index(key, size)


class FixedArray(PlatformObject):
    """Новый ФиксированныйМассив(Массив) — копия (изменение исходного не видно); только Массив: без аргумента —
    «Конструктор не обнаружен», иначе (и ФиксированныйМассив, Структура, Неопределено) — «Ошибка при вызове
    конструктора». Запись М[0] = … — «Индексированное значение доступно только для чтения»; Добавить, Вставить… —
    «Метод объекта не обнаружен»; М["А"] и М.А — «Поле объекта не обнаружено»."""

    TYPE = "ФиксированныйМассив"
    ARRAY_ITEMS = True  # СтрСоединить и Новый(Тип, Параметры) принимают его как массив параметров
    METHODS = {"количество": (0, 0, True), "вграница": (0, 0, True), "получить": (1, 1, True), "найти": (1, 1, True)}

    def __init__(self, items: list):
        self.items = list(items)

    @classmethod
    def new(cls, args: list):
        if len(args) != 1:
            raise OneCError("Конструктор не обнаружен (ФиксированныйМассив)")
        if not isinstance(args[0], Array):
            raise OneCError("Ошибка при вызове конструктора (ФиксированныйМассив)")
        # Фиксируются также вложенные массивы, структура и соответствие остаются обычными.
        return cls(_copy_array_items(args[0], Array, FixedArray, "Новый ФиксированныйМассив"))

    def get_index(self, key):
        return self.items[_sequence_index(key, len(self.items))]

    def set_index(self, key, value) -> None:
        if isinstance(key, str):
            raise OneCError(f"Поле объекта не обнаружено ({key})")
        raise OneCError("Индексированное значение доступно только для чтения")

    def call(self, name: str, args: list, as_func: bool):
        key = _method(name, self.METHODS, args, as_func)
        if key == "количество":
            return Decimal(len(self.items))
        if key == "вграница":
            return Decimal(len(self.items) - 1)
        if key == "получить":
            return self.items[_method_index(args[0], len(self.items), name)]
        return next((Decimal(i) for i, x in enumerate(self.items) if strict_equal(x, args[0])), None)

    def iterate(self) -> Iterator:
        return Iterator(list(self.items))

    def filled(self) -> bool:
        return bool(self.items)


def _copy_entries(source: Structure | FixedStructure | Map | FixedMap) -> dict:
    """У копии свои пары ключ–значение. Вложенные объекты остаются общими."""
    return {key: list(entry) for key, entry in source.data.items()}


class FixedStructure(PlatformObject):
    """Новый ФиксированнаяСтруктура(Структура) — копия, или как Структура: (Ключи, Значения…), без аргументов — пустая;
    ФиксированнаяСтруктура, число, Неопределено, неправильный ключ — «Ошибка при вызове конструктора». Чтение — как у
    структуры, С.Свойство(К, З) — тоже (З по ссылке); запись С.А = … и С["А"] = … — «Поле объекта недоступно для записи
    (А)», С[0] и чтение, и запись — «Получение элемента по индексу для значения не определено»."""

    TYPE = "ФиксированнаяСтруктура"
    METHODS = {"количество": (0, 0, True), "свойство": (1, 2, True)}
    PROPERTY_OUT = True  # Свойство(Ключ, Значение): второй параметр — выходной (vm, CallFunc)
    FILL_READ_ONLY = True  # ЗаполнитьЗначенияСвойств: без списка нечего записать, неизменяемость других объектов не затрагивает

    def __init__(self, data: dict):
        self.data = data  # ключ в нижнем регистре -> [ключ как задан, значение]

    @classmethod
    def new(cls, args: list):
        if not args:
            return cls({})
        first = args[0]
        if isinstance(first, Structure):
            return cls(_copy_entries(first))
        if not isinstance(first, str):
            raise OneCError("Ошибка при вызове конструктора (ФиксированнаяСтруктура)")
        keys = [k.strip() for k in first.split(",") if k.strip()]
        if not all(valid_key(k) for k in keys):
            raise OneCError("Ошибка при вызове конструктора (ФиксированнаяСтруктура)")
        return cls({k.lower(): [k, args[i + 1] if i + 1 < len(args) else None] for i, k in enumerate(keys)})

    def get_prop(self, name: str):
        entry = self.data.get(name.lower())
        if entry is None:
            raise OneCError(f"Поле объекта не обнаружено ({name})")
        return entry[1]

    def set_prop(self, name: str, value) -> None:
        if name.lower() not in self.data:
            raise OneCError(f"Поле объекта не обнаружено ({name})")
        raise OneCError(f"Поле объекта недоступно для записи ({name})")

    def props(self) -> list[str]:
        return [k for k, _ in self.data.values()]

    def get_index(self, key):
        if isinstance(key, str):
            return self.get_prop(key)
        raise OneCError("Получение элемента по индексу для значения не определено")

    def set_index(self, key, value) -> None:
        if isinstance(key, str):
            self.set_prop(key, value)
        raise OneCError("Получение элемента по индексу для значения не определено")

    def call(self, name: str, args: list, as_func: bool):
        key = _method(name, self.METHODS, args, as_func)
        if key == "количество":
            return Decimal(len(self.data))
        k = present(args[0]).strip()
        if not valid_key(k):
            raise OneCError(f"Ошибка при вызове метода контекста ({name})")
        return k.lower() in self.data

    def iterate(self) -> Iterator:
        return Iterator([KeyValue(k, v) for k, v in self.data.values()])

    def filled(self) -> bool:
        return bool(self.data)


class FixedMap(PlatformObject):

    TYPE = "ФиксированноеСоответствие"
    METHODS = {"количество": (0, 0, True), "получить": (1, 1, True)}

    def __init__(self, data: dict):
        self.data = data  # runtime.map_key -> [ключ, значение]

    @classmethod
    def new(cls, args: list):
        if len(args) != 1:
            raise OneCError("Конструктор не обнаружен (ФиксированноеСоответствие)")
        if not isinstance(args[0], Map):
            raise OneCError("Ошибка при вызове конструктора (ФиксированноеСоответствие)")
        return cls(_copy_entries(args[0]))

    def _missing(self, key) -> OneCError:
        if isinstance(key, str):
            return OneCError(f"Поле объекта не обнаружено ({key})")
        return OneCError("Значение, соответствующее ключу, не задано")

    def get_index(self, key):
        entry = self.data.get(map_key(key))
        if entry is None:
            raise self._missing(key)
        return entry[1]

    def set_index(self, key, value) -> None:
        if map_key(key) not in self.data:
            raise self._missing(key)
        raise OneCError("Индексированное значение доступно только для чтения")

    def call(self, name: str, args: list, as_func: bool):
        key = _method(name, self.METHODS, args, as_func)
        if key == "количество":
            return Decimal(len(self.data))
        entry = self.data.get(map_key(args[0]))
        return entry[1] if entry else None

    def iterate(self) -> Iterator:
        return Iterator([KeyValue(k, v) for k, v in self.data.values()])

    def filled(self) -> bool:
        return bool(self.data)


class UUIDValue(PlatformObject):

    TYPE = "УникальныйИдентификатор"
    __slots__ = ("uuid",)

    def __init__(self, text: str):
        self.uuid = text

    @staticmethod
    def new(args: list) -> UUIDValue:
        if not args:
            return UUIDValue(str(uuid_module.uuid4()))
        source = args[0]
        if isinstance(source, UUIDValue):
            return UUIDValue(source.uuid)
        if isinstance(source, str) and (m := UUID_TEXT.match(source)):
            return UUIDValue(m.group(0).lower())
        raise OneCError("Ошибка при вызове конструктора (УникальныйИдентификатор)")

    def value_key(self):
        return self.uuid

    def text(self) -> str:
        return self.uuid

    def filled(self) -> bool:
        return self.uuid != "00000000-0000-0000-0000-000000000000"


UUID_TEXT = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


class BinaryData(PlatformObject):
    """ДвоичныеДанные в памяти. Сравнение и ключ соответствия — по содержимому."""

    TYPE = "ДвоичныеДанные"
    METHODS = {"размер": (0, 0, True)}
    __slots__ = ("data",)

    def __init__(self, data: bytes = b""):
        self.data = data

    def call(self, name: str, args: list, as_func: bool):
        if name.lower() in {"записать", "write", "записатьасинх", "writeasync"}:
            from .file_io import deferred, write_binary
            from .runtime import check_method_args

            asynchronous = name.lower() in {"записатьасинх", "writeasync"}
            check_method_args(name, args, as_func, 0, 1, asynchronous)
            return (deferred(write_binary) if asynchronous else write_binary)(self.data, *args)
        if name.lower() in {"открытьпотокдлячтения", "openstreamforread"}:
            from .binary_streams import MemoryStream
            from .runtime import check_method_args

            check_method_args(name, args, as_func, 0, 0, True)
            return MemoryStream(self.data)
        _method(name, self.METHODS, args, as_func)
        return Decimal(len(self.data))

    def value_key(self):
        return self.data

    def filled(self) -> bool:
        return bool(self.data)

    def text(self) -> str:
        check_length(max(0, len(self.data) * 3 - 1), "представление ДвоичныхДанных")
        return self.data.hex(" ").upper()


def base64_string(value):
    if not isinstance(value, BinaryData):
        return None
    size = (len(value.data) + 2) // 3 * 4
    check_length(size + max(0, (size - 1) // 64) * 2, "результат Base64Строка")
    text = base64.b64encode(value.data).decode("ascii")
    return "\r\n".join(text[i:i + 64] for i in range(0, size, 64))


_BASE64_PREFIX = re.compile(r"[a-zA-Z0-9+/=\r\n]*")


def base64_value(value, *, xml: bool = False):
    if not isinstance(value, str):
        return None
    check_length(utf16_length(value), "строка XMLЗначение" if xml else "строка Base64Значение")
    if xml:
        text = value.translate(str.maketrans("", "", " \t\r\n"))
    else:
        text = _BASE64_PREFIX.match(value.lstrip(" \t")).group().replace("\r", "").replace("\n", "")
    try:
        return BinaryData(base64.b64decode(text, validate=True))
    except (binascii.Error, ValueError):
        return None


def _check(v, error: str) -> bool:
    try:
        return to_bool(v)
    except OneCError:
        raise OneCError(error) from None


def _added_check(v, method: str) -> bool:
    if v is SKIPPED:
        return False
    if isinstance(v, bool):
        return v
    try:
        mark = int32(v) if isinstance(v, (Decimal, str)) else None
    except (OneCError, ArithmeticError):
        mark = None
    if mark not in (0, 1):
        raise OneCError(f"Ошибка при вызове метода контекста ({method})")
    return mark == 1


_PICTURE = ("картинка", "picture")
_PICTURE_LIMIT = "Картинка элемента списка значений — тип Картинка эмулятор не знает: запустите программу в 1С"
_CLIENT_ONLY = {"выбратьэлемент", "chooseitem", "выбратьэлементасинх", "chooseitemasync", "отметитьэлементы",
                "checkitems", "отметитьэлементыасинх", "checkitemsasync", "показатьвыборэлемента", "showchooseitem",
                "показатьотметкуэлементов", "showcheckitems"}


class ValueListItem(PlatformObject):

    TYPE = "ЭлементСпискаЗначений"
    __slots__ = ("value", "presentation", "check", "ident", "owner")
    _FIELDS = {"значение": "value", "value": "value", "представление": "presentation", "presentation": "presentation",
               "пометка": "check", "check": "check"}
    FILL_ALIASES = _FIELDS
    METHODS = {"получитьидентификатор": (0, 0, True)}

    def __init__(self, value, presentation: str, check: bool, ident: int, owner: ValueList | None = None):
        self.value, self.presentation, self.check, self.ident = value, presentation, check, ident
        self.owner = owner  # список: запись Значение — через его ТипЗначения и ДоступныеЗначения

    def get_prop(self, name: str):
        key = name.lower()
        if key in _PICTURE:
            raise EmulatorLimit(_PICTURE_LIMIT)
        if key not in self._FIELDS:
            raise OneCError(f"Поле объекта не обнаружено ({name})")
        return getattr(self, self._FIELDS[key])

    def set_prop(self, name: str, value) -> None:
        key = name.lower()
        if key in _PICTURE:
            raise EmulatorLimit(_PICTURE_LIMIT)
        attr = self._FIELDS.get(key)
        if attr is None:
            raise OneCError(f"Поле объекта не обнаружено ({name})")
        if attr == "presentation":
            value = present(value)
        elif attr == "check":
            value = _check(value, "Ошибка при установке значения атрибута контекста (Пометка)")
        elif self.owner is not None:
            value = self.owner.fit(value)
        setattr(self, attr, value)

    def props(self) -> list[str]:
        return ["Значение", "Представление", "Пометка"]

    def call(self, name: str, args: list, as_func: bool):
        _method(name, self.METHODS, args, as_func)
        return Decimal(self.ident)

    def text(self) -> str:
        if self.presentation:
            return self.presentation
        return "<Пустое значение>" if self.value is None else present(self.value)


_SORT_PRIMITIVES = {cls: i for i, cls in enumerate((type(None), type(NULL), bool, Decimal, str, _dt.datetime))}
_SORT_TYPES = frozenset(TYPES.values()) - {TYPES[name] for name in (
    "Обещание", "HTTPЗапрос", "HTTPОтвет", "HTTPСоединение", "ИспользованиеByteOrderMark", "ИнтернетПрокси", "ПорядокБайтов",
)}
_SORT_OBJECTS = _SORT_TYPES - {TYPES["Запрос"], TYPES["ОтчетОбъект"]}


def _sort_text(value) -> str:
    if type_of(value) not in _SORT_OBJECTS:
        raise EmulatorLimit(f"сортировка по значению: порядок значений типа {type_name(value)} эмулятору неизвестен — "
                            "запустите программу в 1С")
    if isinstance(value, (ValueList, ValueListItem)):
        items = value.items if isinstance(value, ValueList) else (value,)
        if any(not item.presentation and isinstance(item.value, (ValueList, ValueListItem)) for item in items):
            raise EmulatorLimit("сортировка: вложенный список значений без явного представления")
    if isinstance(value, BinaryData):
        check_collection_work(len(value.data) * 3, "Сортировка двоичных данных")
    return present(value)


def _sort_keys(values) -> list[tuple]:
    """Один набор ключей на колонку. Порядок разных Тип известен только для измеренного набора."""
    first_type = None
    keys = []
    texts = {}
    for value in values:
        rank = _SORT_PRIMITIVES.get(type(value))
        if rank is not None and not isinstance(value, str):
            keys.append((rank, value))
            continue
        if isinstance(value, TypeValue):
            if first_type is None:
                first_type = value
            elif value is not first_type and (value not in _SORT_TYPES or first_type not in _SORT_TYPES):
                raise EmulatorLimit("сортировка: порядок двух значений типа Тип эмулятору неизвестен — запустите в 1С")
            rank = len(_SORT_PRIMITIVES) + 1
        elif rank is None:
            rank = len(_SORT_PRIMITIVES)
        text = value if isinstance(value, str) else _sort_text(value)
        if text not in texts:
            texts[text] = collation_key(text, for_sort=True)[:2]
        keys.append((rank, texts[text]))
    return keys


def _sort_direction(v, method: str) -> bool:
    if v is None:
        return False
    if isinstance(v, EnumValue) and v.enum == "НаправлениеСортировки":
        return v.name == "Убыв"
    raise OneCError(f"Ошибка при вызове метода контекста ({method})")


class ValueList(PlatformObject):

    TYPE = "СписокЗначений"
    FILL_ALIASES = {"типзначения": "vtype", "valuetype": "vtype",
                    "доступныезначения": "available", "availablevalues": "available"}
    KEEPS_SKIPPED = True  # пропущенная пометка — Ложь, а явное Неопределено — ошибка: VM отдаёт пропуск как есть
    METHODS = {
        "добавить": (0, 4, True), "вставить": (1, 5, True), "количество": (0, 0, True), "получить": (1, 1, True),
        "индекс": (1, 1, True), "найтипозначению": (1, 1, True), "найтипоидентификатору": (1, 1, True),
        "удалить": (1, 1, False), "очистить": (0, 0, False), "сдвинуть": (2, 2, False),
        "сортироватьпозначению": (0, 1, False), "сортироватьпопредставлению": (0, 1, False),
        "загрузитьзначения": (1, 1, False), "выгрузитьзначения": (0, 0, True), "заполнитьпометки": (1, 1, False),
        "скопировать": (0, 0, True),
    }

    def __init__(self):
        self.items: list[ValueListItem] = []
        self.next_id = 0
        self.vtype: TypeDescription | None = None  # None — пустое описание: значение как есть
        self.available: ValueList | None = None

    def fit(self, value):
        """Значение элемента: по ТипЗначения, затем по ДоступныеЗначения."""
        return self._fit(value, 0)[0]

    def _fit(self, value, work: int):
        """При пакетной загрузке все поиски расходуют общий лимит."""
        if self.vtype is not None:
            value = self.vtype.adjust_value(value)
        if self.available is not None:
            for item in self.available.items:
                work += 1
                check_collection_work(work, "ДоступныеЗначения")
                if strict_equal(item.value, value):
                    break
            else:
                value = None
        return value, work

    def _scan(self, method: str):
        for i, item in enumerate(self.items):
            check_collection_work(i + 1, method)
            yield i, item

    @classmethod
    def new(cls, args: list):
        if args:
            raise OneCError("Конструктор не обнаружен (СписокЗначений)")
        return cls()

    def _item(self, value=None, presentation="", check=SKIPPED, picture=SKIPPED, *, method="Добавить") -> ValueListItem:
        mark = _added_check(check, method)
        if picture is not SKIPPED and picture is not None:
            if isinstance(picture, PlatformObject) and picture.TYPE == "Картинка":
                raise EmulatorLimit(_PICTURE_LIMIT)
            pos = 4 if method == "Добавить" else 5
            raise OneCError(f"Ошибка при вызове метода контекста ({method}): Несоответствие типов (параметр номер '{pos}')")
        value = self.fit(None if value is SKIPPED else value)
        item = ValueListItem(value, "" if presentation is SKIPPED else present(presentation), mark, self.next_id, self)
        self.next_id += 1
        return item

    def _position(self, v, method: str) -> int:
        """Элемент этого списка или его индекс."""
        if isinstance(v, ValueListItem):
            for i, item in self._scan(method):
                if item is v:
                    return i
            raise OneCError(f"Ошибка при вызове метода контекста ({method})")
        return _method_index(v, len(self.items), method)

    def props(self) -> list[str]:
        return ["ТипЗначения", "ДоступныеЗначения"]

    def get_prop(self, name: str):
        attr = self.FILL_ALIASES.get(name.lower())
        if attr == "vtype":
            return self.vtype if self.vtype is not None else TypeDescription([], {})
        if attr == "available":
            return self.available
        raise OneCError(f"Поле объекта не обнаружено ({name})")

    def set_prop(self, name: str, value) -> None:
        attr = self.FILL_ALIASES.get(name.lower())
        if attr == "vtype":
            if not isinstance(value, TypeDescription):
                raise OneCError("Ошибка при установке значения атрибута контекста (ТипЗначения)")
            check_collection_work(len(self.items), "ТипЗначения")
            adjusted = [value.adjust_value(item.value) for item in self.items]
            self.vtype = value
            for item, new in zip(self.items, adjusted, strict=True):
                item.value = new
            return
        if attr == "available":
            if value is not None and not isinstance(value, ValueList):
                raise OneCError("Ошибка при установке значения атрибута контекста (ДоступныеЗначения)")
            self.available = value
            return
        raise OneCError(f"Поле объекта не обнаружено ({name})")

    def get_index(self, key):
        return self.items[_sequence_index(key, len(self.items))]

    def set_index(self, key, value) -> None:
        _sequence_index(key, len(self.items))
        raise OneCError("Индексированное значение доступно только для чтения")

    def call(self, name: str, args: list, as_func: bool):
        if name.lower() in _CLIENT_ONLY:
            raise EmulatorLimit(f"{name} — выбор в форме, только в клиенте 1С: запустите программу в 1С")
        key = _method(name, self.METHODS, args, as_func)
        items = self.items
        if key == "добавить":
            item = self._item(*args)
            items.append(item)
            return item
        if key == "вставить":
            pos = _method_index(None if args[0] is SKIPPED else args[0], len(items) + 1, "Вставить")
            item = self._item(*args[1:], method="Вставить")
            items.insert(pos, item)
            return item
        args = [None if a is SKIPPED else a for a in args]
        if key == "количество":
            return Decimal(len(items))
        if key == "получить":
            return items[_method_index(args[0], len(items), "Получить")]
        if key == "индекс":
            if not isinstance(args[0], ValueListItem):
                raise OneCError("Ошибка при вызове метода контекста (Индекс)")
            return Decimal(next((i for i, item in self._scan(name) if item is args[0]), -1))
        if key == "найтипозначению":
            return next((item for _, item in self._scan(name) if strict_equal(item.value, args[0])), None)
        if key == "найтипоидентификатору":
            ident = _method_int32(args[0], "НайтиПоИдентификатору")
            return next((item for _, item in self._scan(name) if item.ident == ident), None)
        if key == "удалить":
            items.pop(self._position(args[0], "Удалить")).owner = None
            return None
        if key == "очистить":
            check_collection_work(len(items), name)
            for item in items:
                item.owner = None
            items.clear()
            return None
        if key == "сдвинуть":
            pos = self._position(args[0], "Сдвинуть")
            target = pos + _method_int32(args[1], "Сдвинуть")
            if not 0 <= target < len(items):
                raise OneCError("Ошибка при вызове метода контекста (Сдвинуть)")
            items.insert(target, items.pop(pos))
            return None
        if key == "сортироватьпозначению":
            desc = _sort_direction(args[0] if args else None, "СортироватьПоЗначению")
            check_collection_work(len(items), name)
            keys = _sort_keys(item.value for item in items)
            order = sorted(range(len(items)), key=keys.__getitem__, reverse=desc)
            items[:] = [items[i] for i in order]
            return None
        if key == "сортироватьпопредставлению":
            desc = _sort_direction(args[0] if args else None, "СортироватьПоПредставлению")
            check_collection_work(len(items), name)
            items.sort(key=lambda item: collation_key(item.presentation, for_sort=True), reverse=desc)
            return None
        if key == "загрузитьзначения":
            if not isinstance(args[0], Array):
                raise OneCError("Ошибка при вызове метода контекста (ЗагрузитьЗначения)")
            work = len(items) + len(args[0].items)
            check_collection_work(work, name)
            # Подготовить все значения до замены. При отказе остаются и элементы, и их идентификаторы.
            loaded = []
            for i, v in enumerate(args[0].items):
                adjusted, work = self._fit(v, work)
                loaded.append(ValueListItem(adjusted, "", False, self.next_id + i, self))
            for item in items:
                item.owner = None
            items[:] = loaded  # открытый итератор продолжает обход того же списка
            self.next_id += len(loaded)
            return None
        check_collection_work(len(items), name)
        if key == "выгрузитьзначения":
            return Array([item.value for item in items])
        if key == "заполнитьпометки":
            mark = _check(args[0], "Ошибка при вызове метода контекста (ЗаполнитьПометки)")
            for item in items:
                item.check = mark
            return None
        copy = ValueList()
        copy.vtype, copy.available = self.vtype, self.available
        for item in items:
            copy.items.append(ValueListItem(item.value, item.presentation, item.check, copy.next_id, copy))
            copy.next_id += 1
        return copy

    def iterate(self) -> Iterator:
        return Iterator(self.items)  # тот же список: Удалить во время обхода видно, как в 1С

    def text(self) -> str:
        return join_limited((item.text() for item in self.items), "; ", "представление СпискаЗначений")

    def filled(self) -> bool:
        return bool(self.items)


def _qualifier_number(v, kind: str) -> int:
    """Число параметра квалификатора: дробь отбрасывается, «3» — 3; не число — ошибка конструктора."""
    try:
        return int32(v)
    except (OneCError, ArithmeticError):
        raise OneCError(f"Ошибка при вызове конструктора ({kind})") from None


def _qualifier_enum(v, enum: str, default: str, kind: str) -> EnumValue:
    if v is None:
        return ENUM_VALUES[enum][default]
    if isinstance(v, EnumValue) and v.enum == enum:
        return v
    raise OneCError(f"Ошибка при вызове конструктора ({kind})")


class _Qualifiers(PlatformObject):
    """Квалификаторы: свойства только для чтения («Поле объекта недоступно для записи (Разрядность)»), «=» и ключ
    Соответствия — по значению; Строка() — имя типа слитно («КвалификаторыЧисла»), ТипЗнч — «Квалификаторы числа»."""

    SPELLING: dict = {}
    ARITY = 0

    def get_prop(self, name: str):
        attr = self.FILL_ALIASES.get(name.lower())
        if attr is None:
            raise OneCError(f"Поле объекта не обнаружено ({name})")
        return getattr(self, attr)

    def set_prop(self, name: str, value) -> None:
        attr = self.FILL_ALIASES.get(name.lower())
        if attr is None:
            raise OneCError(f"Поле объекта не обнаружено ({name})")
        raise OneCError(f"Поле объекта недоступно для записи ({self.SPELLING[attr]})")

    def source_props(self) -> list[str]:
        return list(self.SPELLING.values())

    def value_key(self):
        return (self.TYPE, *(getattr(self, attr) for attr in self.SPELLING))

    @classmethod
    def _args(cls, args: list) -> list:
        if len(args) > cls.ARITY:  # 1С — ошибка компиляции «Слишком много фактических параметров»
            raise OneCError(f"Ошибка при вызове конструктора ({cls.TYPE})")
        return list(args) + [None] * (cls.ARITY - len(args))


class NumberQualifiers(_Qualifiers):

    TYPE = "КвалификаторыЧисла"
    ARITY = 3
    FILL_ALIASES = {"разрядность": "digits", "digits": "digits", "разрядностьдробнойчасти": "fraction",
                    "fractiondigits": "fraction", "допустимыйзнак": "sign", "allowedsign": "sign"}
    SPELLING = {"digits": "Разрядность", "fraction": "РазрядностьДробнойЧасти", "sign": "ДопустимыйЗнак"}
    __slots__ = ("digits", "fraction", "sign")

    def __init__(self, digits=0, fraction=0, sign=None):
        self.digits = Decimal(int(min(max(Decimal(digits), 0), 64)))
        self.fraction = Decimal(int(min(max(Decimal(fraction), 0), self.digits)))
        self.sign = sign or ENUM_VALUES["ДопустимыйЗнак"]["Любой"]

    @classmethod
    def new(cls, args: list):
        digits, fraction, sign = cls._args(args)
        try:
            d = 0 if digits is None else to_number(digits)
            f = 0 if fraction is None else to_number(fraction)
        except OneCError:
            raise OneCError(f"Ошибка при вызове конструктора ({cls.TYPE})") from None
        return cls(d, f, _qualifier_enum(sign, "ДопустимыйЗнак", "Любой", cls.TYPE))

    def adjust(self, v: Decimal) -> Decimal:
        """Число по квалификатору: округление до РазрядностьДробнойЧасти от нуля (123.455 — 123.46), за разрядностью —
        наибольшее по модулю (999.995 и 1234.5 при (5, 2) — 999.99); Неотрицательный — отрицательное становится 0
        (и без разрядности); разрядность 0 — без ограничения."""
        if self.digits:
            fraction = int(self.fraction)
            step = Decimal(1).scaleb(-fraction, EXACT)
            top = EXACT.subtract(Decimal(1).scaleb(int(self.digits) - fraction, EXACT), step)
            if v.copy_abs() <= top:
                v = v.quantize(step, rounding=ROUND_HALF_UP, context=EXACT)
            v = max(min(v, top), top.copy_negate())
        if self.sign.name == "Неотрицательный" and v < 0:
            v = Decimal(0)
        return Decimal(0) if v == 0 else v.normalize(EXACT)


class StringQualifiers(_Qualifiers):
    """КвалификаторыСтроки(Длина, ДопустимаяДлина): длина — дробь отбрасывается, меньше 0 — 0; по умолчанию Переменная."""

    TYPE = "КвалификаторыСтроки"
    ARITY = 2
    FILL_ALIASES = {"длина": "length", "length": "length", "допустимаядлина": "allowed", "allowedlength": "allowed"}
    SPELLING = {"length": "Длина", "allowed": "ДопустимаяДлина"}
    __slots__ = ("length", "allowed")

    def __init__(self, length=0, allowed=None):
        self.length = Decimal(length)
        self.allowed = allowed or ENUM_VALUES["ДопустимаяДлина"]["Переменная"]

    @classmethod
    def new(cls, args: list):
        length, allowed = cls._args(args)
        n = 0 if length is None else max(_qualifier_number(length, cls.TYPE), 0)
        return cls(n, _qualifier_enum(allowed, "ДопустимаяДлина", "Переменная", cls.TYPE))

    def adjust(self, s: str) -> str:
        """Строка не длиннее Длина; Фиксированная — дополняется пробелами; длина 0 — без ограничения."""
        if not self.length:
            return s
        if self.length <= len(s):
            return s[:int(self.length)]
        if self.allowed.name == "Фиксированная":
            check_length(self.length, "размер строки по квалификатору")
            return s.ljust(int(self.length))
        return s


class DateQualifiers(_Qualifiers):
    """КвалификаторыДаты(ЧастиДаты): по умолчанию ДатаВремя («Дата и время»)."""

    TYPE = "КвалификаторыДаты"
    ARITY = 1
    FILL_ALIASES = {"частидаты": "parts", "datefractions": "parts"}
    SPELLING = {"parts": "ЧастиДаты"}
    __slots__ = ("parts",)

    def __init__(self, parts=None):
        self.parts = parts or ENUM_VALUES["ЧастиДаты"]["ДатаВремя"]

    @classmethod
    def new(cls, args: list):
        (parts,) = cls._args(args)
        return cls(_qualifier_enum(parts, "ЧастиДаты", "ДатаВремя", cls.TYPE))

    def adjust(self, d: _dt.datetime) -> _dt.datetime:
        """Дата — начало дня, Время — время на 01.01.0001, ДатаВремя — как есть."""
        if self.parts.name == "Дата":
            return _dt.datetime(d.year, d.month, d.day)
        if self.parts.name == "Время":
            return _dt.datetime(1, 1, 1, d.hour, d.minute, d.second)
        return d


class BinaryDataQualifiers(StringQualifiers):
    TYPE = "КвалификаторыДвоичныхДанных"

    def adjust(self, value: BinaryData) -> BinaryData:
        if not self.length:
            return value
        if self.length <= len(value.data):
            return BinaryData(value.data[:int(self.length)])
        if self.allowed.name == "Фиксированная":
            check_length(self.length, "размер ДвоичныхДанных")
            return BinaryData(value.data.ljust(int(self.length), b"\x00"))
        return BinaryData(value.data)


_TYPE_ORDER = ("Соответствие", "Структура", "ФиксированныйМассив", "СписокЗначений", "Массив", "Булево", "ДвоичныеДанные",
               "Строка", "Дата", "Null", "Число", "Тип", "УникальныйИдентификатор")
_FAIL = object()


def _description_types(v, kind="ОписаниеТипов") -> list:
    """Типы из строки «Строка, Число» (пробелы по краям срезаются, Неопределено и пустое — без типа, повтор — один раз,
    неизвестное имя — ошибка конструктора) или массива (элементы не Тип пропускаются); Неопределено — без типов."""
    if v is None:
        return []
    if isinstance(v, Array):
        return [t for t in v.items if isinstance(t, TypeValue) and t.name != "Неопределено"]
    if not isinstance(v, str):
        raise OneCError(f"Ошибка при вызове конструктора ({kind})")
    out = []
    for name in v.split(","):
        name = name.strip(WHITESPACE_1C)
        if not name:
            continue
        try:
            t = type_by_name(name)
        except OneCError:
            raise OneCError(f"Ошибка при вызове конструктора ({kind})") from None
        if t.name != "Неопределено":
            out.append(t)
    return out


def _convert(v, t: TypeValue):
    """Значение как значение типа t для ПривестиЗначение или _FAIL: строка — представление (не Неопределено и не NULL);
    число — из Булево, числа и строки с числом («12,5», « 7 », «+5»; runtime.to_number); Булево — из числа и строк
    «да», «true», «ложь»… (to_bool); дата — из строки 8, 12 или 14 цифр (to_date); другой тип — только своё значение."""
    name = t.name
    try:
        if name == "Строка":
            return _FAIL if v is None or v is NULL else present(v)
        if name == "Число":
            if isinstance(v, bool):
                return Decimal(int(v))
            return v if isinstance(v, Decimal) else to_number(v) if isinstance(v, str) else _FAIL
        if name == "Булево":
            return to_bool(v) if isinstance(v, (bool, Decimal, str)) else _FAIL
        if name == "Дата":
            return to_date(v) if isinstance(v, (_dt.datetime, str)) else _FAIL
    except OneCError:
        return _FAIL
    return v if type_name(v) == name else _FAIL


def _default(t: TypeValue):
    simple = {"Строка": "", "Число": Decimal(0), "Булево": False, "Дата": EMPTY_DATE, "Null": NULL,
              "Тип": TYPES["Неопределено"]}
    if t.name in simple:
        return simple[t.name]
    made = {"Массив": Array, "Структура": Structure, "Соответствие": Map, "СписокЗначений": ValueList,
            "ДвоичныеДанные": BinaryData,
            "ФиксированныйМассив": lambda: FixedArray([]),
            "УникальныйИдентификатор": lambda: UUIDValue("00000000-0000-0000-0000-000000000000")}.get(t.name)
    if made is None:
        raise EmulatorLimit(f"значение по умолчанию типа {t.name} в ОписаниеТипов.ПривестиЗначение "
                            "эмулятор не поддерживает")
    return made()


class TypeDescription(PlatformObject):

    TYPE = "ОписаниеТипов"
    METHODS = {"привестизначение": (0, 1, True), "содержиттип": (1, 1, True), "типы": (0, 0, True)}
    QUALIFIERS = {"квалификаторычисла": "nq", "numberqualifiers": "nq", "квалификаторыстроки": "sq",
                  "stringqualifiers": "sq", "квалификаторыдаты": "dq", "datequalifiers": "dq",
                  "квалификаторыдвоичныхданных": "bq", "binarydataqualifiers": "bq"}
    FILL_ALIASES = QUALIFIERS
    FILL_READ_ONLY = True
    _OWNER = {"nq": ("Число", NumberQualifiers), "sq": ("Строка", StringQualifiers), "dq": ("Дата", DateQualifiers),
              "bq": ("ДвоичныеДанные", BinaryDataQualifiers)}
    _BY_CLASS = {qualifier: attr for attr, (_, qualifier) in _OWNER.items()}
    __slots__ = ("types", "nq", "sq", "dq", "bq")

    def __init__(self, types: list, quals: dict):
        types = list(dict.fromkeys(types))
        if len(types) > 1 and any(t.name not in _TYPE_ORDER for t in types):
            raise EmulatorLimit("порядок типов " + ", ".join(t.name for t in types if t.name not in _TYPE_ORDER)
                                + " в ОписаниеТипов эмулятор не поддерживает — запустите программу в 1С")
        self.types = sorted(types, key=lambda t: _TYPE_ORDER.index(t.name) if len(types) > 1 else 0)
        names = {t.name for t in self.types}
        for attr, (owner, cls) in self._OWNER.items():
            q = quals.get(attr)
            setattr(self, attr, q if q is not None and owner in names else cls())

    @classmethod
    def new(cls, args: list):
        args = list(args)
        quals: dict = {}
        if args and isinstance(args[0], TypeDescription):
            source = args[0]
            add = _description_types(args[1] if len(args) > 1 else None)
            sub = {t.name for t in _description_types(args[2] if len(args) > 2 else None)}
            types = [t for t in [*source.types, *add] if t.name not in sub]
            quals = {attr: getattr(source, attr) for attr in cls._OWNER}
            rest = args[3:]
        else:
            types = _description_types(args[0] if args else None)
            rest = args[1:]
        for q in rest:
            if q is None:
                continue
            kind = cls._BY_CLASS.get(type(q))
            if kind is None:
                raise OneCError("Ошибка при вызове конструктора (ОписаниеТипов)")
            quals[kind] = q
        return cls(types, quals)

    def source_props(self) -> list[str]:
        return list(self.QUALIFIERS)

    def get_prop(self, name: str):
        attr = self.QUALIFIERS.get(name.lower())
        if attr is not None:
            return getattr(self, attr)
        raise OneCError(f"Поле объекта не обнаружено ({name})")

    def set_prop(self, name: str, value) -> None:
        if name.lower() in self.QUALIFIERS:
            raise OneCError(f"Поле объекта недоступно для записи ({name})")
        raise OneCError(f"Поле объекта не обнаружено ({name})")

    def _adjust(self, v, t: TypeValue):
        if t.name == "Число":
            return self.nq.adjust(v)
        if t.name == "Строка":
            return self.sq.adjust(v)
        if t.name == "Дата":
            return self.dq.adjust(v)
        if t.name == "ДвоичныеДанные":
            return self.bq.adjust(v)
        return v

    def adjust_value(self, v):
        if not self.types:
            return v
        if len(self.types) == 1:
            t = self.types[0]
            r = _convert(v, t)
            return self._adjust(_default(t) if r is _FAIL else r, t)
        own = type_of(v)
        if own in self.types:
            return self._adjust(v, own)
        if v is None or v is NULL:
            return None
        for t in sorted(self.types, key=lambda t: t.name != "Строка"):
            r = _convert(v, t)
            if r is not _FAIL:
                return self._adjust(r, t)
        return None

    def call(self, name: str, args: list, as_func: bool):
        key = _method(name, self.METHODS, args, as_func)
        if key == "привестизначение":
            return self.adjust_value(args[0] if args else None)
        if key == "содержиттип":
            if not isinstance(args[0], TypeValue):
                raise OneCError("Ошибка при вызове метода контекста (СодержитТип)")
            return args[0] in self.types
        return Array(list(self.types))

    def value_key(self):
        return (self.TYPE, tuple(t.name for t in self.types), *(getattr(self, attr).value_key() for attr in self._OWNER))

    def text(self) -> str:
        return ", ".join(t.presentation for t in self.types)

    def filled(self) -> bool:
        return bool(self.types)


def _no_list_item(args: list):
    raise OneCError("Конструктор не обнаружен (ЭлементСпискаЗначений)")


CONSTRUCTORS = {
    "описаниетипов": TypeDescription.new, "typedescription": TypeDescription.new,
    "квалификаторычисла": NumberQualifiers.new, "numberqualifiers": NumberQualifiers.new,
    "квалификаторыстроки": StringQualifiers.new, "stringqualifiers": StringQualifiers.new,
    "квалификаторыдаты": DateQualifiers.new, "datequalifiers": DateQualifiers.new,
    "квалификаторыдвоичныхданных": BinaryDataQualifiers.new, "binarydataqualifiers": BinaryDataQualifiers.new,
    "списокзначений": ValueList.new, "valuelist": ValueList.new,
    "элементсписказначений": _no_list_item, "valuelistitem": _no_list_item,
    "уникальныйидентификатор": UUIDValue.new, "uuid": UUIDValue.new,
    "фиксированныймассив": FixedArray.new, "fixedarray": FixedArray.new,
    "фиксированнаяструктура": FixedStructure.new, "fixedstructure": FixedStructure.new,
    "фиксированноесоответствие": FixedMap.new, "fixedmap": FixedMap.new,
}


def copy_from_fixed(kind: str, args: list):
    """Копия фиксированной коллекции. Только Структура допускает дополнительные аргументы."""
    if kind == "структура" and args and isinstance(args[0], FixedStructure):
        s = Structure()
        s.data = _copy_entries(args[0])
        return s
    if len(args) != 1:
        return None
    a = args[0]
    if kind == "массив" and isinstance(a, FixedArray):
        return unfixed(a)
    if kind == "соответствие" and isinstance(a, FixedMap):
        m = Map()
        m.data = _copy_entries(a)
        return m
    return None
