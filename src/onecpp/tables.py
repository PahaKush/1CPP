# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Таблицы и деревья значений. Ячейки связаны с объектами колонок и сохраняются при переименовании."""

from __future__ import annotations

import re
from collections.abc import Iterable
from collections.abc import Iterator as RowIterator
from decimal import Decimal

from .runtime import (
    SKIPPED,
    TYPES,
    WHITESPACE_1C,
    Array,
    EmulatorLimit,
    Iterator,
    OneCError,
    PlatformObject,
    Structure,
    _index,
    _method_index,
    _method_int32,
    add,
    check_collection_work,
    int32,
    map_key,
    present,
    strict_equal,
    to_bool,
)
from .values import _FAIL, TypeDescription, _convert, _method, _sequence_index, _sort_keys

# Имя колонки — пустое или как имя переменной, без пробелов по краям (« Ц » — ошибка, в отличие от ключа структуры)
_NAME = re.compile(r"[^\W\d]\w*")


def _call_error(method: str) -> OneCError:
    return OneCError(f"Ошибка при вызове метода контекста ({method})")


def _blank(v) -> bool:
    return v is None or v is SKIPPED


def _names(text, method: str) -> list[str] | None:
    if _blank(text):
        return None
    if not isinstance(text, str):
        raise _call_error(method)
    out = []
    for item in text.split(","):
        if item == "":
            continue
        name = item.strip(WHITESPACE_1C)
        if not name:
            raise _call_error(method)
        out.append(name)
    return out


def _uint32(v, error: OneCError) -> Decimal:
    """Ширина колонки: дробь отбрасывается, «7» — 7, -3 — 4294967293 (как uint32); не число — error."""
    if _blank(v):
        return Decimal(0)
    try:
        return Decimal(int32(v) % (1 << 32))
    except (OneCError, ArithmeticError):
        raise error from None


def _summand(v, column: Column):
    names = [t.name for t in column.vtype.types]
    if not names or "Число" in names:
        return v if isinstance(v, Decimal) else None
    if len(names) == 1:
        r = _convert(v, TYPES["Число"])
        return Decimal(0) if r is _FAIL else r
    return None


def _sum(values: Iterable, column: Column) -> Decimal:
    total = Decimal(0)
    for work, v in enumerate(values, 1):
        check_collection_work(work, "Итог")
        s = _summand(v, column)
        if s is not None:
            total = add(total, s)
    return total


class Column(PlatformObject):
    """КолонкаТаблицыЗначений: Имя — пустое или имя переменной, не повтор другой колонки без учёта регистра (пустых
    может быть несколько), иначе «Ошибка при установке значения атрибута контекста (Имя)»; Заголовок — строкой (5 —
    «5»), по умолчанию пустой; Ширина — как uint32; ТипЗначения — ОписаниеТипов, только для чтения. Значение колонки
    в строке — через ТипЗначения.ПривестиЗначение; по умолчанию — ПривестиЗначение(Неопределено): 0, "", пустая дата,
    Ложь, новый массив…, у нескольких типов и без типа — Неопределено. ЗначениеЗаполнено(Колонка) — ошибка вызова."""

    TYPE = "КолонкаТаблицыЗначений"
    __slots__ = ("owner", "name", "title", "width", "vtype")
    _FIELDS = {"имя": "name", "name": "name", "заголовок": "title", "title": "title", "ширина": "width",
               "width": "width", "типзначения": "vtype", "valuetype": "vtype"}
    FILL_ALIASES = _FIELDS

    def __init__(self, owner: Columns, name: str, vtype: TypeDescription, title: str, width: Decimal):
        self.owner, self.name, self.vtype, self.title, self.width = owner, name, vtype, title, width

    def default(self):
        return self.adjust(None)

    def adjust(self, v):
        return self.vtype.adjust_value(v)

    def fill_value(self, value, shared: dict):
        """На одно заполнение колонки достаточно одной копии строки с дополнением до фиксированной длины.
        Значения изменяемых типов по умолчанию создаются заново для каждой строки."""
        if self in shared:
            return shared[self]
        result = self.adjust(value)
        if isinstance(result, (str, Decimal)):
            shared[self] = result
        return result

    def get_prop(self, name: str):
        attr = self._FIELDS.get(name.lower())
        if attr is None:
            raise OneCError(f"Поле объекта не обнаружено ({name})")
        return getattr(self, attr)

    def set_prop(self, name: str, value) -> None:
        attr = self._FIELDS.get(name.lower())
        if attr is None:
            raise OneCError(f"Поле объекта не обнаружено ({name})")
        if attr == "vtype":
            raise OneCError(f"Поле объекта недоступно для записи ({name})")
        if attr == "name":
            error = OneCError("Ошибка при установке значения атрибута контекста (Имя)")
            self.name = self.owner.checked_name(value, error, self)
        elif attr == "title":
            self.title = present(value)
        else:
            self.width = _uint32(value, OneCError("Ошибка при установке значения атрибута контекста (Ширина)"))

    def props(self) -> list[str]:
        return ["Имя", "Заголовок", "Ширина"]

    def source_props(self) -> list[str]:
        return [*self.props(), "ТипЗначения"]

    def filled(self) -> bool:
        raise _call_error("ЗначениеЗаполнено")


class TreeColumn(Column):

    TYPE = "КолонкаДереваЗначений"


class Columns(PlatformObject):
    """КоллекцияКолонокТаблицыЗначений: Добавить(Имя, Тип, Заголовок, Ширина) и Вставить(Индекс, …) возвращают
    колонку (имя — пустое или имя переменной без повтора, тип — ОписаниеТипов или Неопределено, иначе ошибка вызова);
    Вставить вне границ — в конец, не число — ошибка; К[И] и К["Имя"], К.Имя — колонка (нет — «Индекс находится за
    границами массива», «Поле объекта не обнаружено»), запись — только для чтения; Найти(Имя) — колонка или
    Неопределено (пустое имя и не строка — Неопределено). Индекс(Колонка) — номер, у чужой -1, у удалённой 4294967295.
    Удалить и Сдвинуть принимают колонку, имя или номер. Удаление последней колонки очищает строки.
    Новая колонка получает значение по умолчанию своего типа в каждой строке."""

    TYPE = "КоллекцияКолонокТаблицыЗначений"
    METHODS = {"добавить": (0, 4, True), "вставить": (1, 5, True), "количество": (0, 0, True), "найти": (1, 1, True),
               "индекс": (1, 1, True), "получить": (1, 1, True), "сдвинуть": (2, 2, False), "удалить": (1, 1, False),
               "очистить": (0, 0, False)}

    COLUMN = Column

    def __init__(self, owner: ValueTable | ValueTree):
        self.owner = owner  # таблица или дерево: all_rows() — все строки, clear_rows() — удалить все
        self.cols: list[Column] = []

    def find(self, name) -> Column | None:
        if not isinstance(name, str) or not name:
            return None
        key = name.lower()
        return next((c for c in self.cols if c.name.lower() == key), None)

    def checked_name(self, name, error: OneCError, column: Column | None = None) -> str:
        if _blank(name):
            return ""
        if not isinstance(name, str) or name and not _NAME.fullmatch(name):
            raise error
        if name and any(c is not column and c.name.lower() == name.lower() for c in self.cols):
            raise error
        return name

    def make(self, args: list, method: str) -> Column:
        name, vtype, title, width = (list(args) + [None] * 4)[:4]
        error = _call_error(method)
        name = self.checked_name(name, error)
        if _blank(vtype):
            vtype = TypeDescription([], {})
        elif not isinstance(vtype, TypeDescription):
            raise error
        return self.COLUMN(self, name, vtype, "" if _blank(title) else present(title), _uint32(width, error))

    def attach(self, column: Column, pos: int) -> Column:
        if isinstance(self.owner, ValueTree):
            rows = _walk_tree_rows(self.owner.rows.rows)
        else:
            rows = self.owner.rows
            check_collection_work(len(rows), "Добавление колонки")
        cells = []
        shared = {}
        for row in rows:
            check_collection_work(len(cells) + 1, "Добавление колонки")
            cells.append((row, column.fill_value(None, shared)))
        self.cols.insert(pos, column)
        for row, default in cells:
            row.values[column] = default
        return column

    def remove(self, column: Column | None) -> None:
        """Удалить указанную колонку или все при Очистить. Проверить лимит до изменения строк."""
        if not self.cols:
            return
        indexes: Iterable[CollectionIndex] = ()
        if isinstance(self.owner, ValueTable):
            indexes = self.owner.indexes.items
            operation = "Очистить колонки" if column is None else "Удалить колонку"
            work = len(self.owner.rows) + (len(self.cols) if column is None else 0)
            check_collection_work(work, operation)
            for index in indexes:
                work += 1 + len(index.cols)
                check_collection_work(work, operation)
        if column is None or len(self.cols) == 1:
            self.owner.clear_rows()
            self.cols.clear()
            for index in indexes:
                index.cols.clear()
            return
        rows = self.owner.all_rows()
        self.cols.remove(column)
        for row in rows:
            row.values.pop(column, None)
        for index in indexes:
            index.cols[:] = [c for c in index.cols if c is not column]

    def position(self, v, method: str) -> int:
        """Колонка этой коллекции, её имя или номер."""
        if isinstance(v, Column):
            for i, c in enumerate(self.cols):
                if c is v:
                    return i
            raise _call_error(method)
        if isinstance(v, str):
            c = self.find(v)
            if c is None:
                raise _call_error(method)
            return self.cols.index(c)
        return _method_index(v, len(self.cols), method)

    def get_prop(self, name: str):
        c = self.find(name)
        if c is None:
            raise OneCError(f"Поле объекта не обнаружено ({name})")
        return c

    def set_prop(self, name: str, value) -> None:
        if self.find(name) is None:
            raise OneCError(f"Поле объекта не обнаружено ({name})")
        raise OneCError(f"Поле объекта недоступно для записи ({name})")

    def get_index(self, key):
        if isinstance(key, str):
            return self.get_prop(key)
        return self.cols[_index(key, len(self.cols))]

    def set_index(self, key, value) -> None:
        if isinstance(key, str):
            self.set_prop(key, value)
        _index(key, len(self.cols))
        raise OneCError("Индексированное значение доступно только для чтения")

    def call(self, name: str, args: list, as_func: bool):
        key = _method(name, self.METHODS, args, as_func)
        cols = self.cols
        if key == "добавить":
            return self.attach(self.make(args, "Добавить"), len(cols))
        if key == "вставить":
            pos = _method_int32(args[0], "Вставить")
            column = self.make(args[1:], "Вставить")
            return self.attach(column, pos if 0 <= pos <= len(cols) else len(cols))
        if key == "количество":
            return Decimal(len(cols))
        if key == "найти":
            return self.find(args[0])
        if key == "индекс":
            column = args[0]
            if not isinstance(column, Column):
                raise _call_error("Индекс")
            if column.owner is not self:
                return Decimal(-1)
            return Decimal(next((i for i, c in enumerate(cols) if c is column), 0xFFFFFFFF))
        if key == "получить":
            return cols[_method_index(args[0], len(cols), "Получить")]
        if key == "сдвинуть":
            pos = self.position(args[0], "Сдвинуть")
            target = pos + _method_int32(args[1], "Сдвинуть")
            if target == len(cols):  # Только у колонок сдвиг на правую границу ничего не меняет.
                return None
            if not 0 <= target < len(cols):
                raise _call_error("Сдвинуть")
            cols.insert(target, cols.pop(pos))
            return None
        self.remove(cols[self.position(args[0], "Удалить")] if key == "удалить" else None)
        return None

    def iterate(self) -> Iterator:
        return Iterator(self.cols)

    def filled(self) -> bool:
        return bool(self.cols)


class TreeColumns(Columns):
    """КоллекцияКолонокДереваЗначений — как у таблицы; новая и удалённая колонка — в строках всех уровней."""

    TYPE = "КоллекцияКолонокДереваЗначений"
    COLUMN = TreeColumn


class _Row(PlatformObject):
    """Строка таблицы или дерева: С.Имя, С["Имя"] (без учёта регистра), С[Номер] (дробь отбрасывается); запись — через
    ТипЗначения колонки. Нет колонки — «Поле объекта не обнаружено», номер вне колонок — «Индекс находится за
    границами массива», другое значение индексом (и колонка) — «Получение элемента по индексу для значения не
    определено». Получить(Номер), Установить(Номер, Значение) — вне колонок и не число — ошибка вызова; Владелец().
    Строка удалённая или после Очистить: чтение и запись колонки — «Ошибка при получении (установке) значения
    атрибута контекста (Имя)», С[Номер] — Неопределено, Владелец() — ошибка вызова, Индекс — -1. «=» — по ссылке."""

    __slots__ = ("owner", "values", "alive")
    METHODS = {"владелец": (0, 0, True), "получить": (1, 1, True), "установить": (2, 2, False)}

    def __init__(self, owner: ValueTable | ValueTree, values: dict | None = None):
        self.owner, self.alive = owner, True  # таблица или дерево
        self.values = values if values is not None else {c: c.default() for c in owner.columns.cols}

    def _column(self, name: str) -> Column:
        c = self.owner.columns.find(name)
        if c is None:
            raise OneCError(f"Поле объекта не обнаружено ({name})")
        return c

    def check_prop(self, name: str) -> None:
        self._column(name)  # у удалённой строки колонка есть: ошибка — при чтении значения, позже

    def check_index(self, key) -> None:
        if isinstance(key, str):
            self._column(key)
        else:
            _index(key, len(self.owner.columns.cols))

    def get_prop(self, name: str):
        c = self._column(name)
        if not self.alive:
            raise OneCError(f"Ошибка при получении значения атрибута контекста ({c.name})")
        return self.values.get(c)

    def set_prop(self, name: str, value) -> None:
        c = self._column(name)
        if not self.alive:
            raise OneCError(f"Ошибка при установке значения атрибута контекста ({c.name})")
        self.values[c] = c.adjust(value)

    def get_index(self, key):
        if isinstance(key, str):
            return self.get_prop(key)
        cols = self.owner.columns.cols
        c = cols[_index(key, len(cols))]
        return self.values.get(c) if self.alive else None

    def set_index(self, key, value) -> None:
        if isinstance(key, str):
            self.set_prop(key, value)
            return
        cols = self.owner.columns.cols
        c = cols[_index(key, len(cols))]
        if not self.alive:
            raise EmulatorLimit("запись по номеру колонки в удалённую строку эмулятор не поддерживает")
        self.values[c] = c.adjust(value)

    def props(self) -> list[str]:
        return [c.name for c in self.owner.columns.cols if c.name]

    def call(self, name: str, args: list, as_func: bool):
        return self.method(_method(name, self.METHODS, args, as_func), args)

    def method(self, key: str, args: list):
        if key == "владелец":
            if not self.alive:
                raise _call_error("Владелец")
            return self.owner
        cols = self.owner.columns.cols
        method = "Получить" if key == "получить" else "Установить"
        c = cols[_method_index(args[0], len(cols), method)]
        if not self.alive:
            raise EmulatorLimit(f"{method} у удалённой строки эмулятор не поддерживает")
        if key == "получить":
            return self.values.get(c)
        self.values[c] = c.adjust(args[1])
        return None

    def filled(self) -> bool:
        return True

    def detach(self) -> None:
        self.alive = False


class TableRow(_Row):

    TYPE = "СтрокаТаблицыЗначений"


class TreeRow(_Row):
    """У строки дерева свойства Родитель и Строки имеют приоритет над одноимёнными колонками."""

    TYPE = "СтрокаДереваЗначений"
    __slots__ = ("parent", "_children")
    METHODS = {**_Row.METHODS, "уровень": (0, 0, True)}
    _OWN = {"родитель": "Родитель", "parent": "Родитель", "строки": "Строки", "rows": "Строки"}
    FILL_ALIASES = _OWN

    def __init__(self, tree: ValueTree, parent: TreeRow | None, values: dict | None = None):
        super().__init__(tree, values)
        self.parent = parent
        self._children: list[TreeRow] = []

    @property
    def rows(self) -> TreeRows:
        return TreeRows(self.owner, self)

    def _own(self, name: str):
        spelled = self._OWN[name.lower()]
        if not self.alive:
            raise OneCError(f"Ошибка при получении значения атрибута контекста ({spelled})")
        return self.parent if spelled == "Родитель" else self.rows

    def check_prop(self, name: str) -> None:
        if name.lower() not in self._OWN:
            super().check_prop(name)

    def check_index(self, key) -> None:
        if not (isinstance(key, str) and key.lower() in self._OWN):
            super().check_index(key)

    def get_prop(self, name: str):
        return self._own(name) if name.lower() in self._OWN else super().get_prop(name)

    def set_prop(self, name: str, value) -> None:
        if name.lower() in self._OWN:
            raise OneCError(f"Поле объекта недоступно для записи ({self._OWN[name.lower()]})")
        super().set_prop(name, value)

    def get_index(self, key):
        if isinstance(key, str) and key.lower() in self._OWN:
            return self._own(key)
        return super().get_index(key)

    def set_index(self, key, value) -> None:
        if isinstance(key, str) and key.lower() in self._OWN:
            self.set_prop(key, value)
            return
        super().set_index(key, value)

    def props(self) -> list[str]:
        return [name for name in super().props() if name.lower() not in self._OWN]

    def source_props(self) -> list[str]:
        return [*self.props(), *self._OWN]

    def fill_overrides(self) -> dict[str, object]:
        if not self.alive:
            # Обычное чтение даст ошибку только для действительно запрошенного поля.
            return {}
        return {c.name.lower(): self.values.get(c) for c in self.owner.columns.cols if c.name.lower() in self._OWN}

    def method(self, key: str, args: list):
        if key != "уровень":
            return super().method(key, args)
        if not self.alive:
            raise _call_error("Уровень")
        level, row = 0, self.parent
        while row is not None:
            level, row = level + 1, row.parent
        return Decimal(level)

    def detach(self) -> None:
        _detach_tree_rows([self], "Удалить строку дерева")


def _walk_tree_rows(roots: list[TreeRow]) -> RowIterator[TreeRow]:
    stack = [iter(roots)]
    while stack:
        row = next(stack[-1], None)
        if row is None:
            stack.pop()
        else:
            yield row
            if row._children:
                stack.append(iter(row._children))


def _detach_tree_rows(roots: list[TreeRow], operation: str) -> None:
    detached = []
    for row in _walk_tree_rows(roots):
        check_collection_work(len(detached) + 1, operation)
        detached.append(row)
    for row in detached:
        row.alive = False
        row._children.clear()


class CollectionIndex(PlatformObject):
    """Индекс таблицы значений: Строка() — имена его колонок через «, », как у колонок («б,  а» — «Б, А»)."""

    TYPE = "ИндексКоллекции"
    __slots__ = ("cols", "invalid")

    def __init__(self, cols: list[Column]):
        self.cols = cols
        self.invalid = False

    def text(self) -> str:
        if self.invalid:
            raise OneCError("Преобразование значения к типу Строка не может быть выполнено")
        return ", ".join(c.name for c in self.cols)


class CollectionIndexes(PlatformObject):
    """Индексы таблицы: Добавить(«А, Б») — индекс (колонки — как у списков методов, повтор можно, пустой список —
    пустой индекс, нет колонки — ошибка вызова), Количество, Удалить, Очистить, И[Номер], обход. На результат поиска
    индекс не влияет."""

    TYPE = "ИндексыКоллекции"
    METHODS = {"добавить": (1, 1, True), "количество": (0, 0, True), "удалить": (1, 1, False), "очистить": (0, 0, False)}

    def __init__(self, table: ValueTable):
        self.table = table
        self.items: list[CollectionIndex] = []

    def get_index(self, key):
        return self.items[_index(key, len(self.items))]

    def clear(self) -> None:
        # Очистить и Свернуть инвалидируют даже сохранённую ссылку. Удалить один индекс — нет.
        for index in self.items:
            index.invalid = True
        self.items.clear()

    def call(self, name: str, args: list, as_func: bool):
        key = _method(name, self.METHODS, args, as_func)
        if key == "добавить":
            index = CollectionIndex(self.table.columns_of(args[0], "Добавить", allow_repeat=True) or [])
            self.items.append(index)
            return index
        if key == "количество":
            return Decimal(len(self.items))
        if key == "удалить":
            v = args[0]
            if isinstance(v, CollectionIndex):
                try:
                    self.items.remove(v)  # Итератор продолжает обход того же списка.
                except ValueError:
                    raise _call_error("Удалить") from None
            else:
                del self.items[_method_index(v, len(self.items), "Удалить")]
            return None
        self.clear()
        return None

    def iterate(self) -> Iterator:
        return Iterator(self.items)

    def filled(self) -> bool:
        return bool(self.items)


def _sort_spec(text, columns: Columns) -> list[tuple[Column, bool]]:
    items = _names(text, "Сортировать")
    if not items:
        raise _call_error("Сортировать")
    out = []
    for item in items:
        words = item.split()
        if len(words) > 2:
            raise _call_error("Сортировать")
        c = columns.find(words[0])
        if c is None:
            raise _call_error("Сортировать")
        out.append((c, len(words) == 2 and words[1].lower() in ("убыв", "desc")))
    return out


def _deep(args: list, pos: int, method: str) -> bool:
    if len(args) <= pos or args[pos] is SKIPPED:
        return False
    try:
        return to_bool(args[pos])
    except OneCError:
        raise _call_error(method) from None


class _ReadOnlyProperties(PlatformObject):
    """Имена свойств при обращении через точку и при заполнении из коллекции совпадают."""

    def get_prop(self, name: str):
        attr = self.FILL_ALIASES.get(name.lower())
        if attr is None:
            return super().get_prop(name)
        return getattr(self, attr)

    def set_prop(self, name: str, value) -> None:
        if name.lower() in self.FILL_ALIASES:
            raise OneCError(f"Поле объекта недоступно для записи ({name})")
        super().set_prop(name, value)

    def source_props(self) -> list[str]:
        return list(self.FILL_ALIASES)


class _Rows(_ReadOnlyProperties):

    DEEP = False
    METHODS = {
        "добавить": (0, 0, True), "вставить": (1, 1, True), "количество": (0, 0, True), "получить": (1, 1, True),
        "индекс": (1, 1, True), "удалить": (1, 1, False), "очистить": (0, 0, False), "сдвинуть": (2, 2, False),
        "итог": (1, 1, True), "выгрузитьколонку": (1, 1, True), "загрузитьколонку": (2, 2, False),
        "найти": (1, 2, True), "найтистроки": (1, 1, True), "сортировать": (1, 2, False),
    }
    owner: ValueTable | ValueTree
    rows: list

    @property
    def columns(self) -> Columns:
        return self.owner.columns

    def new_row(self) -> _Row:
        raise NotImplementedError

    def scope(self, deep: bool) -> list:
        """Для операций, которым нужны все строки до первого изменения."""
        rows = []
        for row in _walk_tree_rows(self.rows) if deep else self.rows:
            check_collection_work(len(rows) + 1, "Обход строк")
            rows.append(row)
        return rows

    def columns_of(self, text, method: str, allow_repeat: bool = False) -> list[Column] | None:
        """Колонки списка; None — список не задан или пуст; нет колонки, повтор (если нельзя) — ошибка вызова."""
        names = _names(text, method)
        if not names:
            return None
        out: list[Column] = []
        for name in names:
            c = self.columns.find(name)
            if c is None or not allow_repeat and c in out:
                raise _call_error(method)
            out.append(c)
        return out

    def column_ref(self, v, method: str) -> Column:
        """Колонка у Итог, ВыгрузитьКолонку, ЗагрузитьКолонку: имя, номер или сама колонка."""
        cols = self.columns.cols
        if isinstance(v, Column):
            if any(c is v for c in cols):
                return v
        elif isinstance(v, str):
            if (c := self.columns.find(v)) is not None:
                return c
        elif isinstance(v, Decimal):
            i = int32(v)
            if 0 <= i < len(cols):
                return cols[i]
        raise _call_error(method)

    def row_position(self, v, method: str) -> int:
        if isinstance(v, _Row):
            for i, row in enumerate(self.rows):
                if row is v:
                    return i
            raise _call_error(method)
        return _method_index(v, len(self.rows), method)

    def matching(self, selection, method: str, deep: bool = False) -> list:
        if type(selection) is not Structure:
            raise _call_error(method)
        if not selection.data:
            return []
        terms = []
        for key, value in selection.data.values():
            c = self.columns.find(key)
            if c is None:
                raise _call_error(method)
            terms.append((c, value))
        result = []
        work = 0
        for row in _walk_tree_rows(self.rows) if deep else self.rows:
            for c, value in terms:
                work += 1
                check_collection_work(work, method)
                if not strict_equal(row.values.get(c), value):
                    break
            else:
                result.append(row)
        return result

    def sorted_rows(self, spec: list[tuple[Column, bool]]) -> list:
        rows = list(self.rows)
        for c, desc in reversed(spec):
            keys = _sort_keys(row.values.get(c) for row in rows)
            rows = [rows[i] for i in sorted(range(len(rows)), key=keys.__getitem__, reverse=desc)]
        return rows

    def sort(self, spec: list[tuple[Column, bool]], deep: bool = False) -> None:
        self.rows[:] = self.sorted_rows(spec)

    def clear_rows(self) -> None:
        check_collection_work(len(self.rows), "Очистить строки")
        for row in self.rows:
            row.detach()
        self.rows.clear()

    # ---------- индекс и обход ----------

    def get_index(self, key):
        return self.rows[_sequence_index(key, len(self.rows))]

    def set_index(self, key, value) -> None:
        _sequence_index(key, len(self.rows))
        raise OneCError("Индексированное значение доступно только для чтения")

    def iterate(self) -> Iterator:
        return Iterator(self.rows)  # тот же список: Удалить и Добавить в обходе видно, как в 1С

    def filled(self) -> bool:
        return bool(self.rows)

    # ---------- методы ----------

    def call(self, name: str, args: list, as_func: bool):
        if name.lower() in ("выбратьстроку", "chooserow"):
            raise EmulatorLimit(f"{name} — выбор строки в форме, только в клиенте 1С: запустите программу в 1С")
        key = _method(name, self.METHODS, args, as_func)
        flags = {"итог": 1, "найти": 2, "найтистроки": 1, "сортировать": 1}
        deep = self.DEEP and key in flags and _deep(args, flags[key], name)
        args = [None if a is SKIPPED else a for a in args]
        return self.method(key, args, deep)

    def method(self, key: str, args: list, deep: bool):
        rows = self.rows
        if key == "добавить":
            row = self.new_row()
            rows.append(row)
            return row
        if key == "вставить":
            pos = _method_int32(args[0], "Вставить")
            row = self.new_row()
            rows.insert(pos if 0 <= pos <= len(rows) else len(rows), row)
            return row
        if key == "количество":
            return Decimal(len(rows))
        if key == "получить":
            return rows[_method_index(args[0], len(rows), "Получить")]
        if key == "индекс":
            # Таблица принимает и строку дерева (индекс −1), дерево требует именно строку дерева.
            if not isinstance(args[0], TreeRow if self.DEEP else _Row):
                raise _call_error("Индекс")
            return Decimal(next((i for i, row in enumerate(rows) if row is args[0]), -1))
        if key == "удалить":
            pos = self.row_position(args[0], "Удалить")
            rows[pos].detach()
            rows.pop(pos)
            return None
        if key == "очистить":
            self.clear_rows()
            return None
        if key == "сдвинуть":
            pos = self.row_position(args[0], "Сдвинуть")
            target = pos + _method_int32(args[1], "Сдвинуть")
            if not 0 <= target < len(rows):
                raise _call_error("Сдвинуть")
            rows.insert(target, rows.pop(pos))
            return None
        if key == "итог":
            c = self.column_ref(args[0], "Итог")
            names = [t.name for t in c.vtype.types]
            if len(names) > 1 and "Число" not in names:
                return None
            source = _walk_tree_rows(rows) if deep else rows
            return _sum((row.values.get(c) for row in source), c)
        if key == "выгрузитьколонку":
            c = self.column_ref(args[0], "ВыгрузитьКолонку")
            check_collection_work(len(rows), "ВыгрузитьКолонку")
            return Array([row.values.get(c) for row in rows])
        if key == "загрузитьколонку":
            if type(args[0]) is not Array:
                raise _call_error("ЗагрузитьКолонку")
            c = self.column_ref(args[1], "ЗагрузитьКолонку")
            check_collection_work(min(len(rows), len(args[0].items)), "ЗагрузитьКолонку")
            updates = [c.adjust(v) for _, v in zip(rows, args[0].items, strict=False)]
            for row, value in zip(rows, updates, strict=False):
                row.values[c] = value
            return None
        if key == "найти":
            cols = self.columns_of(args[1] if len(args) > 1 else None, "Найти", allow_repeat=True)
            cols = cols or self.columns.cols
            work = 0
            for row in _walk_tree_rows(rows) if deep else rows:
                if not cols:
                    work += 1
                    check_collection_work(work, "Найти")
                for c in cols:
                    work += 1
                    check_collection_work(work, "Найти")
                    if strict_equal(row.values.get(c), args[0]):
                        return row
            return None
        if key == "найтистроки":
            return Array(self.matching(args[0], "НайтиСтроки", deep))
        if key == "сортировать":
            comparer = args[2 if self.DEEP else 1] if len(args) > (2 if self.DEEP else 1) else None
            if not _blank(comparer):
                raise EmulatorLimit("Сортировать с объектом сравнения (СравнениеЗначений) эмулятор не знает — запустите "
                                    "программу в 1С")
            self.sort(_sort_spec(args[0], self.columns), deep)
            return None
        raise _call_error(key)  # недостижимо: METHODS


class ValueTable(_Rows):

    TYPE = "ТаблицаЗначений"
    METHODS = {**_Rows.METHODS, "заполнитьзначения": (1, 2, False), "свернуть": (1, 2, False),
               "скопировать": (0, 2, True), "скопироватьколонки": (0, 1, True)}
    FILL_ALIASES = {"колонки": "columns", "columns": "columns", "индексы": "indexes", "indexes": "indexes"}
    FILL_READ_ONLY = True

    def __init__(self):
        self.owner = self
        self.table_columns = Columns(self)
        self.indexes = CollectionIndexes(self)
        self.rows: list[TableRow] = []

    @property
    def columns(self) -> Columns:
        return self.table_columns

    @classmethod
    def new(cls, args: list):
        if args:
            raise OneCError("Конструктор не обнаружен (ТаблицаЗначений)")
        return cls()

    def all_rows(self) -> list:
        return self.rows

    def new_row(self) -> TableRow:
        return TableRow(self)

    def copy_columns(self, cols: list[Column]) -> ValueTable:
        check_collection_work(len(cols), "СкопироватьКолонки")
        table = ValueTable()
        for c in cols:
            table.columns.cols.append(Column(table.columns, c.name, c.vtype, c.title, c.width))
        return table

    def method(self, key: str, args: list, deep: bool):
        if key == "заполнитьзначения":
            cols = self.columns_of(args[1] if len(args) > 1 else None, "ЗаполнитьЗначения", allow_repeat=True)
            cols = cols or self.columns.cols
            check_collection_work(len(self.rows) * (1 + len(cols)), "ЗаполнитьЗначения")
            # Приведение может выйти за лимит. Изменяем строки только после последнего приведения.
            shared = {}
            updates = [[c.fill_value(args[0], shared) for c in cols] for _ in self.rows]
            for row, values in zip(self.rows, updates, strict=True):
                row.values.update(zip(cols, values, strict=True))
            return None
        if key == "свернуть":
            self._group(args[0], args[1] if len(args) > 1 else None)
            return None
        if key == "скопировать":
            return self._copy(args[0] if args else None, args[1] if len(args) > 1 else None)
        if key == "скопироватьколонки":
            cols = self.columns_of(args[0] if args else None, "СкопироватьКолонки")
            return self.copy_columns(cols or self.columns.cols)
        return super().method(key, args, deep)

    def _group(self, groups_text, sums_text) -> None:
        groups = self.columns_of(groups_text, "Свернуть", allow_repeat=True) or []
        sums = self.columns_of(sums_text, "Свернуть", allow_repeat=True) or []
        group_set, sum_set = set(groups), set(sums)
        if group_set & sum_set:
            raise _call_error("Свернуть")
        keep = [c for c in self.columns.cols if c in group_set or c in sum_set]
        sums = [c for c in keep if c in sum_set]
        # Удаляемые колонки также обходятся для каждой исходной строки.
        width = len(self.columns.cols) + len(groups) - len(group_set)
        check_collection_work(len(self.rows) * (1 + width), "Свернуть")
        # Удаление последней колонки очищает строки. Если колонок изначально нет, остаётся одна группа.
        source = () if self.columns.cols and not keep else self.rows
        found = {}
        for row in source:
            key = tuple(map_key(row.values.get(c)) for c in groups)
            if key not in found:
                found[key] = row, [[] for _ in sums]
            for bucket, c in zip(found[key][1], sums, strict=True):
                bucket.append(row.values.get(c))
        # 1С сохраняет первую строку каждой группы. Меняем её только после приведения всех сумм.
        result = {}
        for first, buckets in found.values():
            values = {c: first.values.get(c) for c in groups}
            for c, bucket in zip(sums, buckets, strict=True):
                values[c] = c.adjust(_sum(bucket, c))
            result[first] = values
        self.indexes.clear()
        self.columns.cols[:] = keep
        for row in self.rows:
            if row in result:
                row.values = result[row]
            else:
                row.detach()
        self.rows[:] = result.keys()

    def _copy(self, selection, cols_text) -> ValueTable:
        cols = self.columns_of(cols_text, "Скопировать") or self.columns.cols
        work = len(cols)
        if _blank(selection):
            source = self.rows
        elif type(selection) is Array:
            source = selection.items
        elif type(selection) is Structure:
            if selection.data:
                work += len(self.rows) * (1 + len(selection.data))
                check_collection_work(work, "Скопировать")
            source = self.matching(selection, "Скопировать")
        else:
            raise _call_error("Скопировать")
        check_collection_work(work + len(source) * (1 + len(cols)), "Скопировать")
        if type(selection) is Array and not all(isinstance(row, TableRow) for row in source):
            raise _call_error("Скопировать")
        table = self.copy_columns(cols)
        for row in source:
            # Все ячейки будут заполнены ниже. Не строим для них ещё и временные значения по умолчанию.
            copy = TableRow(table, {})
            for new, old in zip(table.columns.cols, cols, strict=True):
                if row.owner is self:
                    v = row.values.get(old) if row.alive else None
                else:
                    c = row.owner.columns.find(new.name)
                    v = row.values.get(c) if c is not None and row.alive else None
                copy.values[new] = new.adjust(v)
            table.rows.append(copy)
        return table


class _TreeIterator(Iterator):
    """Позиция сохраняется, даже когда при удалении владельца меняется сам список."""

    def __init__(self, level: TreeRows):
        self.level, self.pos = level, 0

    @property
    def items(self) -> list[TreeRow]:
        return self.level.rows


class TreeRows(_Rows):
    """Строки одного уровня. Удаление строки удаляет и все её подчинённые строки."""

    TYPE = "КоллекцияСтрокДереваЗначений"
    DEEP = True
    KEEPS_SKIPPED = True  # ВключатьПодчиненные: пропуск — Ложь, явное Неопределено — ошибка
    METHODS = {**_Rows.METHODS, "итог": (1, 2, True), "найти": (1, 3, True), "найтистроки": (1, 2, True),
               "сортировать": (1, 3, False)}
    FILL_ALIASES = dict.fromkeys(("родитель", "parent"), "parent")

    def source_props(self) -> list[str]:
        return ["Родитель"]

    def __init__(self, tree: ValueTree, parent: TreeRow | None):
        self.owner, self.parent = tree, parent

    @property
    def rows(self) -> list[TreeRow]:
        if self.parent is not None and self.parent.alive:
            return self.parent._children
        return self.owner._children

    def iterate(self) -> Iterator:
        return _TreeIterator(self)

    def row_position(self, v, method: str) -> int:
        if isinstance(v, TreeRow) and v.parent is not self.parent:
            raise _call_error(method)
        return super().row_position(v, method)

    def method(self, key: str, args: list, deep: bool):
        if key == "индекс" and isinstance(args[0], TreeRow) and args[0].parent is not self.parent:
            return Decimal(-1)
        return super().method(key, args, deep)

    def new_row(self, values: dict | None = None) -> TreeRow:
        parent = self.parent if self.parent is not None and self.parent.alive else None
        return TreeRow(self.owner, parent, values)

    def clear_rows(self) -> None:
        _detach_tree_rows(self.rows, "Очистить строки дерева")
        self.rows.clear()

    def sort(self, spec: list[tuple[Column, bool]], deep: bool = False) -> None:
        changes = []
        todo = [self]
        work = 0
        while todo:
            level = todo.pop()
            work += len(level.rows) * len(spec)
            check_collection_work(work, "Сортировать дерево")
            ordered = level.sorted_rows(spec)
            changes.append((level.rows, ordered))
            if deep:
                todo.extend(row.rows for row in reversed(ordered) if row._children)
        # При отказе на подчинённом уровне порядок остальных строк остаётся прежним.
        for rows, ordered in changes:
            rows[:] = ordered


class ValueTree(_ReadOnlyProperties):

    TYPE = "ДеревоЗначений"
    METHODS = {"скопировать": (0, 0, True)}
    FILL_ALIASES = {"колонки": "columns", "columns": "columns", "строки": "rows", "rows": "rows"}
    FILL_READ_ONLY = True

    def __init__(self):
        self.columns = TreeColumns(self)
        self._children: list[TreeRow] = []

    @property
    def rows(self) -> TreeRows:
        return TreeRows(self, None)

    @classmethod
    def new(cls, args: list):
        if args:
            raise OneCError("Конструктор не обнаружен (ДеревоЗначений)")
        return cls()

    def all_rows(self) -> list:
        return self.rows.scope(True)

    def clear_rows(self) -> None:
        self.rows.clear_rows()

    def call(self, name: str, args: list, as_func: bool):
        if name.lower() in ("выбратьстроку", "chooserow"):
            raise EmulatorLimit(f"{name} — выбор строки в форме, только в клиенте 1С: запустите программу в 1С")
        _method(name, self.METHODS, args, as_func)
        work = len(self.columns.cols)
        check_collection_work(work, "Скопировать дерево")
        tree = ValueTree()
        new = {}
        for c in self.columns.cols:
            new[c] = TreeColumn(tree.columns, c.name, c.vtype, c.title, c.width)
            tree.columns.cols.append(new[c])

        todo = [(self.rows, tree.rows)]
        while todo:
            source, target = todo.pop()
            work += len(source.rows) * (1 + len(new))
            check_collection_work(work, "Скопировать дерево")
            for row in source.rows:
                twin = target.new_row({new[c]: v for c, v in row.values.items() if c in new})
                target.rows.append(twin)
                if row._children:
                    todo.append((row.rows, twin.rows))
        return tree

    def filled(self) -> bool:
        return True


CONSTRUCTORS = {"таблицазначений": ValueTable.new, "valuetable": ValueTable.new,
                "деревозначений": ValueTree.new, "valuetree": ValueTree.new}
