# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Имена типов метаданных. Доступность и конструкторы подтверждаются отдельно от имён."""

from dataclasses import dataclass

_SUFFIX = {
    "Ref": "Ссылка", "Object": "Объект", "Manager": "Менеджер", "Selection": "Выборка", "List": "Список",
    "RecordSet": "НаборЗаписей", "RecordManager": "МенеджерЗаписи", "RecordKey": "КлючЗаписи",
    "Record": "Запись", "ExtDimensions": "Субконто", "ValueManager": "МенеджерЗначения",
}
_OBJECT = ("Ref", "Object", "Manager", "Selection", "List")
_RECORD = ("RecordSet", "RecordKey", "Record", "Selection", "Manager", "List")
_ENUM = ("Ref", "Manager", "List")


@dataclass(frozen=True)
class Family:
    collection: str
    ru: str
    en: str
    suffixes: tuple[str, ...]

    def names(self, suffix: str) -> tuple[str, str]:
        return (self.ru + _SUFFIX[suffix]).lower(), (self.en + suffix).lower()


# Имя папки выгрузки совпадает с английским именем коллекции менеджеров.
FAMILIES = {
    "Catalogs": Family("Справочники", "Справочник", "Catalog", _OBJECT),
    "Documents": Family("Документы", "Документ", "Document", _OBJECT),
    "Enums": Family("Перечисления", "Перечисление", "Enum", _ENUM),
    "InformationRegisters": Family("РегистрыСведений", "РегистрСведений", "InformationRegister",
                                   (*_RECORD, "RecordManager")),
    "AccumulationRegisters": Family("РегистрыНакопления", "РегистрНакопления", "AccumulationRegister", _RECORD),
    "AccountingRegisters": Family("РегистрыБухгалтерии", "РегистрБухгалтерии", "AccountingRegister",
                                  (*_RECORD, "ExtDimensions")),
    "ChartsOfCharacteristicTypes": Family("ПланыВидовХарактеристик", "ПланВидовХарактеристик",
                                          "ChartOfCharacteristicTypes", _OBJECT),
    "ChartsOfAccounts": Family("ПланыСчетов", "ПланСчетов", "ChartOfAccounts", _OBJECT),
    "ChartsOfCalculationTypes": Family("ПланыВидовРасчета", "ПланВидовРасчета", "ChartOfCalculationTypes", _OBJECT),
    "ExchangePlans": Family("ПланыОбмена", "ПланОбмена", "ExchangePlan", _OBJECT),
    "BusinessProcesses": Family("БизнесПроцессы", "БизнесПроцесс", "BusinessProcess", _OBJECT),
    "Tasks": Family("Задачи", "Задача", "Task", _OBJECT),
    "Reports": Family("Отчеты", "Отчет", "Report", ("Object", "Manager")),
    "DataProcessors": Family("Обработки", "Обработка", "DataProcessor", ("Object", "Manager")),
    "Constants": Family("Константы", "Константа", "Constant", ("ValueManager", "Manager")),
    "DocumentJournals": Family("ЖурналыДокументов", "ЖурналДокументов", "DocumentJournal",
                               ("Manager", "Selection", "List")),
}
METADATA_FOLDERS = {(f.collection.lower(), folder.lower()): folder for folder, f in FAMILIES.items()}
# У регистра расчёта проверено имя коллекции. Производные типы пока не включены.
METADATA_FOLDERS["регистрырасчета", "calculationregisters"] = "CalculationRegisters"
METADATA_ROOTS = {name: folder for names, folder in METADATA_FOLDERS.items() for name in names}
PREDEFINED_FOLDERS = frozenset({"Catalogs", "ChartsOfCharacteristicTypes", "ChartsOfAccounts", "ChartsOfCalculationTypes"})
DERIVED_TYPES = {name: folder for folder, f in FAMILIES.items() for suffix in f.suffixes for name in f.names(suffix)}
ACCOUNTING_EXT_DIMENSIONS = frozenset(FAMILIES["AccountingRegisters"].names("ExtDimensions"))

REPORT_OBJECT = frozenset(FAMILIES["Reports"].names("Object"))


def invalid_derived_type_name(key: str) -> bool:
    """Для известного вида после точки нужно ровно одно имя объекта. Ключ в нижнем регистре."""
    kind, _, name = key.partition(".")
    return kind in DERIVED_TYPES and key not in REPORT_OBJECT and not name.isidentifier()


_THIN_ABSENT = {
    "Catalogs": ("Object", "Manager", "Selection", "List"),
    "Documents": ("Object", "Manager", "Selection", "List"),
    "Enums": ("Manager", "List"),
    "InformationRegisters": ("Record", "Manager", "Selection", "List", "RecordSet", "RecordManager"),
}
THIN_UNAVAILABLE_METADATA = frozenset(
    name for folder, suffixes in _THIN_ABSENT.items() for suffix in suffixes for name in FAMILIES[folder].names(suffix)
)
_EXTERNAL_OBJECT = ("Ref", "Object", "Manager", "Selection", "List")
EXTERNAL_TYPES = {
    folder: tuple(name for suffix in suffixes for name in FAMILIES[folder].names(suffix))
    for folder, suffixes in (("Catalogs", _EXTERNAL_OBJECT), ("Documents", _EXTERNAL_OBJECT),
                             ("Enums", ("Ref", "Manager", "List")),
                             ("InformationRegisters", ("RecordSet", "RecordKey", "Record", "Selection",
                                                       "Manager", "List", "RecordManager")))
}
# В S, X, K и U тип есть, но без параметров конструктор не найден.
EXTERNAL_NO_CONSTRUCTOR = frozenset(
    name for folder in ("Catalogs", "Documents") for name in FAMILIES[folder].names("Selection")
)


def _fields(ru, en):
    pairs = zip(ru.split(), en.split(), strict=True)
    return {name: pair for pair in pairs for name in pair}


# Одни и те же имена нужны при проверке XML и для колонок без КАК.
QUERY_STANDARD = {
    "Catalogs": _fields(
        "ссылка код наименование пометкаудаления родитель этогруппа владелец предопределенный "
        "имяпредопределенныхданных версияданных",
        "ref code description deletionmark parent isfolder owner predefined predefineddataname dataversion",
    ),
    "Documents": _fields("ссылка номер дата проведен пометкаудаления версияданных моментвремени",
                         "ref number date posted deletionmark dataversion pointintime"),
    "InformationRegisters": _fields("период регистратор номерстроки активность", "period recorder linenumber active"),
    "AccumulationRegisters": _fields("период регистратор номерстроки активность виддвижения моментвремени",
                                     "period recorder linenumber active recordtype pointintime"),
    "TabularSection": _fields("ссылка номерстроки", "ref linenumber"),
}
QUERY_FOLDERS = {name.lower(): folder for folder, family in FAMILIES.items()
                 if folder in QUERY_STANDARD for name in (family.ru, family.en)}
QUERY_SLICES = frozenset({"срезпоследних", "slicelast", "срезпервых", "slicefirst"})
