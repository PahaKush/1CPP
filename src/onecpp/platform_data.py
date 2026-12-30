# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Данные платформы 1С 8.3.27 — нижний слой, общий для компилятора, анализатора, bslcheck и разбора выгрузки."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from . import runtime as rt
from .runtime import structure_keys as structure_keys
from .signatures import CALLBACK_RUNNERS, DATA, MANY_ARGS
from .signatures import platform_signature as platform_signature
from .signatures import platform_signatures as platform_signatures

QUERY_EXECUTE_METHODS = frozenset({
    "выполнить", "execute", "выполнитьпакет", "executebatch",
    "выполнитьпакетспромежуточнымиданными", "executebatchwithintermediatedata",
})

# Аннотации расширений, распознаваемые при проверке модулей в 8.3.27.
BEFORE_AFTER_ANNOTATIONS = frozenset({"перед", "после", "before", "after"})
EDIT_ANNOTATIONS = frozenset({"изменениеиконтроль", "changeandvalidate"})
EXTENSION_ANNOTATIONS = BEFORE_AFTER_ANNOTATIONS | EDIT_ANNOTATIONS | {"вместо", "around"}


def function_annotation_error(name: str) -> str | None:
    if name.lower() in BEFORE_AFTER_ANNOTATIONS:
        return f"Аннотацию &{name} нельзя применять к функциям"
    return None


# ---------- таблицы API платформы (data/*.txt) ----------


@dataclass(frozen=True)
class TypeMembers:
    """Методы и свойства одного типа из data/bsl_members.txt."""
    name: str
    aliases: frozenset
    methods: dict  # ru/en, нижний регистр -> (Имя, наименьшее, наибольшее, функция ли)
    properties: dict  # ru/en, нижний регистр -> Имя
    methods_complete: bool = True
    properties_complete: bool = True

    def missing_property(self, name: str) -> bool:
        return self.properties_complete and name.lower() not in self.properties


@dataclass(frozen=True)
class Context:
    """Global context of the platform, from data/bsl_context.txt."""
    methods: dict      # имя (ru/en, нижний регистр) -> (Имя, контексты)
    values: dict       # свойства и системные перечисления -> (Имя, вид, контексты)
    types: dict        # типы с конструктором -> (Имя, контексты)
    own: dict          # семейство F/O/M/R/V -> имена методов, которые модуль вызывает без точки
    method_names: tuple  # для подсказки при опечатке
    type_names: tuple


CALLBACK_TYPES = frozenset({"описаниеоповещения", "callbackdescription", "notifydescription"})

# В модуле менеджера справочника 1С принимает 0–2 аргумента, у глобальной функции обязательны два.
CATALOG_MANAGER_SIGNATURES = dict.fromkeys(("получитьданныевыбора", "getchoicedata"),
                                          ("ПолучитьДанныеВыбора", 0, 2, True))


ABSENT_METHODS = frozenset({"поддерживаетсяотображениекарты", "текущийсеанстестируется",
                            "удалитьнедопустимыесимволыxml"})
# ChoiceMode существует как свойство формы, но общий модуль отклоняет оба имени перечисления.
ABSENT_VALUES = frozenset({"способвыбора", "choicemode"})
FORM_CHOICE_MODE = frozenset({"режимвыбора", "choicemode"})
THIS_OBJECT = frozenset({"этотобъект", "thisobject"})
FORM_CONTEXT_VALUES = THIS_OBJECT | FORM_CHOICE_MODE
WEB_UNAVAILABLE_MEASURED = frozenset({
    "имякомпьютера", "computername", "получитьимявременногофайла", "gettempfilename",
    "объединитьфайлы", "mergefiles", "найтинедопустимыесимволыxml", "finddisallowedxmlcharacters",
    "методсжатияzip", "zipcompressionmethod",
})
MEASURED_METHOD_CONTEXT = {"получитьобщуюформу": "SKX"}

# /CheckConfig 8.3.27.2342, конфликты объявлений в дополнительных проекциях.
# Обе стороны U видят также серверные имена. Не расширяет доступность при чтении.
_EXTRA_DECLARATIONS = {
    "сообщить": "UMAB", "стрдлина": "UMAB", "символы": "UMAB",
    "справочники": "UB", "документы": "UB", "данныеформывзначение": "UB",
    "метаданные": "UB", "обходрезультатазапроса": "UB",
    "кодвозвратадиалога": "UMA", "режимдиалогавопрос": "UMA", "параметрзапуска": "UMA", "показатьвопрос": "UMA",
}


def extra_declaration_conflict(ru: str, mode: str) -> bool:
    return ("U" if mode in ("c", "s") else mode) in _EXTRA_DECLARATIONS.get(ru.lower(), "")


@lru_cache(maxsize=1)
def platform_members() -> dict[str, TypeMembers]:
    """Типы, у которых известные переменные проверяются после точки (W201/W202 и B018), и их имена ru/en."""
    out: dict[str, TypeMembers] = {}
    for line in (DATA / "bsl_members.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        kind, type_ru, type_en, name_ru, name_en = fields[:5]
        if type_ru not in out:
            dynamic = type_en in ("Structure", "FixedStructure", "QueryResultSelection")
            out[type_ru] = TypeMembers(type_ru, frozenset({type_ru.lower(), type_en.lower()}), {}, {},
                                       properties_complete=not dynamic)
        info = out[type_ru]
        if kind == "m":
            lo, hi, func = int(fields[5]), MANY_ARGS if fields[6] == "*" else int(fields[6]), fields[7] == "f"
            if type_en in ("Stream", "MemoryStream") and name_en == "Seek":
                lo = 2  # 8.3.27.2342 требует начальную позицию, в справке минимум 1
            for name in (name_ru.lower(), name_en.lower()):
                info.methods[name] = (name_ru, lo, hi, func)
        else:
            for name in (name_ru.lower(), name_en.lower()):
                info.properties[name] = name_ru
    return out


@lru_cache(maxsize=1)
def platform_type_names() -> dict[str, str]:
    """Имя типа ru/en в любом регистре -> русское имя, ключ platform_members."""
    return {alias: name for name, info in platform_members().items() for alias in info.aliases}


@lru_cache(maxsize=1)
def platform_context() -> Context:
    methods, values, types, own, extra = {}, {}, {}, {}, {}
    for line in (DATA / "bsl_context.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        kind, ru, en, ctx = line.split("\t")
        if kind == "o":
            own.setdefault(ctx, set()).update((ru.lower(), en.lower()))
            continue
        if kind == "a":  # поправка по коду, который компилируется: «a, Имя, вид, где ещё доступно»
            extra.setdefault((en, ru.lower()), set()).update(ctx)
            continue
        for name in (ru.lower(), en.lower()):
            if kind == "m":
                methods[name] = (ru, ctx)
            elif kind in "pe":
                values[name] = (ru, kind, ctx)
            elif kind == "t":
                types[name] = (ru, ctx)
    for (kind, low), ctx in extra.items():
        table = methods if kind == "m" else types if kind == "t" else values
        for name, info in list(table.items()):
            if info[0].lower() == low and (kind not in "pe" or info[1] == kind):
                table[name] = info[:-1] + (widen_context(info[-1], ctx),)
    methods = {name: (ru, MEASURED_METHOD_CONTEXT.get(ru.lower(), ctx)) for name, (ru, ctx) in methods.items()
               if ru.lower() not in ABSENT_METHODS}
    methods.update(dict.fromkeys(CALLBACK_RUNNERS, methods["выполнитьобработкуоповещения"]))
    types.update(dict.fromkeys(CALLBACK_TYPES, types["описаниеоповещения"]))
    return Context(methods, values, types, {k: frozenset(v) for k, v in own.items()},
                   tuple(sorted(methods)), tuple(sorted(types)))


def widen_context(available: str, extra) -> str:
    """Расширяет доступность TWSKX по строкам «a». Пустое поле и «*» уже разрешают все режимы."""
    if not available or "*" in available:
        return available
    return "".join(c for c in "TWSKX" if c in available or c in extra)


@lru_cache(maxsize=1)
def platform_values() -> frozenset[str]:
    return frozenset(platform_context().values)


@lru_cache(maxsize=1)
def readable_globals() -> frozenset[str]:
    """Допустимые чтения без выгрузки. ЭтотОбъект добавляется по контексту модуля."""
    return (platform_values() | GLOBAL_CONTEXT_1C | CLIENT_CONTEXT_1C) - ABSENT_VALUES - THIS_OBJECT


@lru_cache(maxsize=1)
def common_value_modes() -> dict[str, str]:
    out = {}
    for line in (DATA / "common_values.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            modes, names = line.split("\t")
            out.update(dict.fromkeys(names.split(), "" if modes == "-" else modes))
    return out


@lru_cache(maxsize=1)
def dynamic_absent_values() -> frozenset[str]:
    """Недоступные во внешнем соединении имена. RU и EN измерены отдельно."""
    lines = (DATA / "dynamic_absent.txt").read_text(encoding="utf-8").splitlines()
    return frozenset(line for line in lines if line and not line.startswith("#"))


def listed_in(available: str, mode: str) -> bool:
    """По /CheckModules серверная отметка достаточна и для внешнего соединения."""
    return available == "*" or mode in available or mode == "X" and "S" in available


def declaration_conflict(available: str, mode: str) -> bool:
    """Допуск вызова тонкого клиента в веб-клиенте не запрещает объявление своего метода."""
    return mode == "K" or listed_in(available, mode) or not available and mode in "TSX"


def available_in(available: str, mode: str) -> bool:
    """Проверяет режим компиляции по bsl_context.txt. «*» и пустое поле разрешают все режимы.
    Во внешнем соединении (X) достаточно серверной доступности. В обычном толстом клиенте (K)
    ограничение не применяем. Для веб-клиента (W) учитываем и тонкий клиент (T), например для Вопрос."""
    if not available or mode == "K":
        return True
    return listed_in(available, mode) or mode == "W" and "T" in available


@lru_cache(maxsize=1)
def own_properties() -> dict[str, frozenset[str]]:
    out: dict[str, set[str]] = {}
    for line in (DATA / "own_properties.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            fam, ru, en = line.split("\t")
            names = (ru.lower(), en.lower())
            out.setdefault(fam, set()).update(names)
            if ":" in fam:
                out.setdefault(fam.partition(":")[0], set()).update(names)
    out.setdefault("F", set()).update(("этаформа", "thisform", "режимоткрытияокна", "windowopeningmode"))
    return {k: frozenset(v) for k, v in out.items()}


def platform_value_available(key: str, available: str, mode: str, *, measured: bool = False) -> bool:
    if measured and mode in "TWSXK" and (modes := common_value_modes().get(key)) is not None:
        return mode in modes
    return (key not in ABSENT_VALUES and not (mode == "W" and key in WEB_UNAVAILABLE_MEASURED)
            and available_in(available, mode))


def module_var_conflict(name: str, modes: str | None, attrs: frozenset[str], form: bool,
                        object_properties_known: bool = False, *, object_module: bool = False) -> str | None:
    """Запрет Перем модуля в активной проекции. Локальные имена могут перекрывать свойства."""
    key = name.lower()
    if key in THIS_OBJECT:
        return "собственное имя модуля" if modes and (form or object_module or key in attrs) else None
    if modes is None:
        return "свойство глобального контекста 1С" if key in GLOBAL_CONTEXT_1C else None
    if not modes:
        return None
    info = platform_context().values.get(key)
    if (info and any(platform_value_available(key, info[-1], mode, measured=form)
                     or extra_declaration_conflict(info[0], mode) for mode in modes)
            or not info and key in GLOBAL_CONTEXT_1C):
        return "свойство глобального контекста 1С"
    # O объединяет разные виды объектов. Например, у внешней обработки нет Ссылка.
    own = own_properties()
    if (form and (key in attrs or key in own["F"])
            or key in attrs and (object_properties_known or key not in own["O"])):
        return "собственное имя модуля"
    return None


@lru_cache(maxsize=1)
def module_events() -> dict[str, frozenset[str]]:
    out: dict[str, set[str]] = {}
    for line in (DATA / "bsl_events.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            owner, ru, en = line.split("\t")
            out.setdefault(owner, set()).update((ru.lower(), en.lower()))
    return {k: frozenset(v) for k, v in out.items()}


GLOBAL_FUNCTION_NAMES_1C = frozenset(
    """
    acos addmonth asin atan base64string base64value base64значение base64строка begintransaction begofday begofhour
    begofminute begofmonth begofquarter begofweek begofyear brieferrordescription committransaction computername cos
    createdirectory currentdate currentuniversaldate date day dayofyear deletefiles detailerrordescription endofday
    endofhour endofminute endofmonth endofquarter endofweek endofyear eval exp filecopy fillpropertyvalues find
    findfiles format getcomobject getform getfromtempstorage gettempfilename hour isblankstring istempstorageurl log
    log10 minute month nstr numberinwords pow predefinedvalue puttotempstorage readjson rollbacktransaction second
    sin sqrt strcompare strconcat strendswith strgetline strlinecount stroccurrencecount strsplit strstartswith tan
    tempfilesdir title transactionactive triml trimr type userfullname username valuefromstringinternal
    valuetostringinternal weekday weekofyear writejson writelogevent xmlstring xmltype xmltypeof xmlvalue
    xmlзначение xmlстрока xmlтип xmlтипзнч year вычислить год дата день деньгода деньнедели добавитьмесяц
    записатьjson записьжурналарегистрации заполнитьзначениясвойств зафиксироватьтранзакцию значениевстрокувнутр
    значениеизстрокивнутр имякомпьютера имяпользователя каталогвременныхфайлов конецгода конецдня конецквартала
    конецмесяца конецминуты конецнедели конецчаса копироватьфайл краткоепредставлениеошибки месяц минута найти
    найтифайлы началогода началодня началоквартала началомесяца началоминуты началонедели началочаса
    начатьтранзакцию неделягода нстр отменитьтранзакцию подробноепредставлениеошибки полноеимяпользователя
    получитьcomобъект получитьизвременногохранилища получитьимявременногофайла получитьформу
    поместитьвовременноехранилище предопределенноезначение прочитатьjson пустаястрока секунда создатькаталог сокрл
    сокрп стрзаканчиваетсяна стрначинаетсяс стрполучитьстроку стрразделить стрсоединить стрсравнить
    стрчисловхождений стрчислострок текущаядата текущаяуниверсальнаядата тип транзакцияактивна трег удалитьфайлы
    формат час числопрописью этоадресвременногохранилища
    побитовоеи побитовоеили побитовоеине побитовоеисключительноеили побитовоене побитовыйсдвигвлево
    побитовыйсдвигвправо проверитьбит установитьбит проверитьпобитовоймаске bitwiseand bitwiseor bitwiseandnot
    bitwisexor bitwisenot bitwiseshiftleft bitwiseshiftright checkbit setbit checkbybitmask
    продолжитьвызов proceedwithcall
    """.split()
)

_GLOBAL_CONTEXT_NAMES = (
        "ИспользованиеByteOrderMark Символы Метаданные Справочники Документы Перечисления РегистрыСведений РегистрыНакопления "
        "РегистрыБухгалтерии РегистрыРасчета ПланыВидовХарактеристик ПланыСчетов ПланыВидовРасчета ПланыОбмена "
        "БизнесПроцессы Задачи Константы ПараметрыСеанса ЖурналыДокументов Отчеты Обработки ВнешниеОбработки "
        "ВнешниеОтчеты КритерииОтбора ХранилищаНастроек ХранилищеОбщихНастроек ХранилищеСистемныхНастроек "
        "ХранилищеВариантовОтчетов ХранилищеНастроекДанныхФорм ПользователиИнформационнойБазы ФоновыеЗадания "
        "РегламентныеЗадания БиблиотекаКартинок БиблиотекаСтилей ЦветаСтиля ШрифтыСтиля РамкиСтиля ГлавныйСтиль "
        "ВнешниеИсточникиДанных WSСсылки ПолнотекстовыйПоиск ИсторияРаботыПользователя СредстваКриптографии "
        "РасширенияКонфигурации ФабрикаXDTO СериализаторXDTO НаправлениеПоиска СтатусСообщения РежимОкругления "
        "ВидСравнения ТипЗначенияJSON КодировкаТекста ПозицияВПотоке ПорядокБайтов ВидДвиженияНакопления "
        "ВидДвиженияБухгалтерии ДопустимыйЗнак "
        "ДопустимаяДлина ЧастиДаты РежимЗаписиДокумента РежимПроведенияДокумента Chars Metadata Catalogs "
        "Documents Enums InformationRegisters Constants SessionParameters SearchDirection MessageStatus "
        "ЭтотОбъект ThisObject "
        "ВидЧисловогоЗначения НаправлениеСортировки ВидГраницы РежимБлокировкиДанных ГоризонтальноеПоложение "
        "ВертикальноеПоложение ФорматДатыJSON ВариантЗаписиДатыJSON ТипУзлаXML КодировкаИменФайловВZipФайле "
        "МетодСжатияZIP УровеньСжатияZIP РежимОбработкиПодкаталоговZIP РежимВосстановленияПутейФайловZIP "
        "РежимУправленияБлокировкойДанных УровеньЖурналаРегистрации ВидСчета ВидСравненияКомпоновкиДанных "
        "ТипПроверкиXML РежимИзмененияРазмера ТипРазмещенияТекстаТабличногоДокумента "
        "КлиентскоеПриложение ОбработкаОшибок КатегорияОшибки РежимОтправкиИнформацииОбОшибке "
        "СтатусОповещенияПользователя ТипПлатформы ОтображениеТаблицы"
).split()
_GLOBAL_CONTEXT_EN = {
    "ByteOrder": "ПорядокБайтов",
    "PositionInStream": "ПозицияВПотоке",
    "Chars": "Символы", "Metadata": "Метаданные", "Catalogs": "Справочники", "Documents": "Документы",
    "Enums": "Перечисления", "InformationRegisters": "РегистрыСведений", "Constants": "Константы",
    "SessionParameters": "ПараметрыСеанса", "SearchDirection": "НаправлениеПоиска", "MessageStatus": "СтатусСообщения",
    "ThisObject": "ЭтотОбъект",
    "AccountType": "ВидСчета", "AccountingRecordType": "ВидДвиженияБухгалтерии",
    "AccountingRegisters": "РегистрыБухгалтерии", "AccumulationRecordType": "ВидДвиженияНакопления",
    "AccumulationRegisters": "РегистрыНакопления", "AllowedLength": "ДопустимаяДлина", "AllowedSign": "ДопустимыйЗнак",
    "BackgroundJobs": "ФоновыеЗадания", "BoundaryType": "ВидГраницы", "BusinessProcesses": "БизнесПроцессы",
    "CalculationRegisters": "РегистрыРасчета", "ChartsOfAccounts": "ПланыСчетов",
    "ChartsOfCalculationTypes": "ПланыВидовРасчета", "ChartsOfCharacteristicTypes": "ПланыВидовХарактеристик",
    "ClientApplication": "КлиентскоеПриложение", "CommonSettingsStorage": "ХранилищеОбщихНастроек",
    "ComparisonType": "ВидСравнения", "ConfigurationExtensions": "РасширенияКонфигурации",
    "CryptoTools": "СредстваКриптографии", "DataCompositionComparisonType": "ВидСравненияКомпоновкиДанных",
    "DataLockControlMode": "РежимУправленияБлокировкойДанных", "DataLockMode": "РежимБлокировкиДанных",
    "DataProcessors": "Обработки", "DateFractions": "ЧастиДаты", "DocumentJournals": "ЖурналыДокументов",
    "DocumentPostingMode": "РежимПроведенияДокумента", "DocumentWriteMode": "РежимЗаписиДокумента",
    "ErrorCategory": "КатегорияОшибки", "ErrorProcessing": "ОбработкаОшибок",
    "ErrorReportingMode": "РежимОтправкиИнформацииОбОшибке", "EventLogLevel": "УровеньЖурналаРегистрации",
    "ExchangePlans": "ПланыОбмена", "ExternalDataProcessors": "ВнешниеОбработки",
    "ExternalDataSources": "ВнешниеИсточникиДанных", "ExternalReports": "ВнешниеОтчеты",
    "FileNamesEncodingInZipFile": "КодировкаИменФайловВZipФайле", "FilterCriteria": "КритерииОтбора",
    "FormDataSettingsStorage": "ХранилищеНастроекДанныхФорм", "FullTextSearch": "ПолнотекстовыйПоиск",
    "HorizontalAlign": "ГоризонтальноеПоложение", "InfoBaseUsers": "ПользователиИнформационнойБазы",
    "JSONDateFormat": "ФорматДатыJSON", "JSONDateWritingVariant": "ВариантЗаписиДатыJSON",
    "JSONValueType": "ТипЗначенияJSON", "MainStyle": "ГлавныйСтиль", "NumericValueType": "ВидЧисловогоЗначения",
    "PictureLib": "БиблиотекаКартинок", "PlatformType": "ТипПлатформы", "Reports": "Отчеты",
    "ReportsVariantsStorage": "ХранилищеВариантовОтчетов", "RoundMode": "РежимОкругления",
    "ScheduledJobs": "РегламентныеЗадания", "SettingsStorages": "ХранилищаНастроек",
    "SizeChangeMode": "РежимИзмененияРазмера", "SortDirection": "НаправлениеСортировки",
    "SpreadsheetDocumentTextPlacementType": "ТипРазмещенияТекстаТабличногоДокумента", "StyleBorders": "РамкиСтиля",
    "StyleColors": "ЦветаСтиля", "StyleFonts": "ШрифтыСтиля", "StyleLib": "БиблиотекаСтилей",
    "SystemSettingsStorage": "ХранилищеСистемныхНастроек", "TableRepresentation": "ОтображениеТаблицы",
    "ByteOrderMarkUse": "ИспользованиеByteOrderMark",
    "Tasks": "Задачи", "TextEncoding": "КодировкаТекста", "UserNotificationStatus": "СтатусОповещенияПользователя",
    "UserWorkHistory": "ИсторияРаботыПользователя", "VerticalAlign": "ВертикальноеПоложение",
    "WSReferences": "WSСсылки", "XDTOFactory": "ФабрикаXDTO", "XDTOSerializer": "СериализаторXDTO",
    "XMLNodeType": "ТипУзлаXML", "XMLValidationType": "ТипПроверкиXML", "ZIPCompressionLevel": "УровеньСжатияZIP",
    "ZIPCompressionMethod": "МетодСжатияZIP", "ZIPRestoreFilePathsMode": "РежимВосстановленияПутейФайловZIP",
    "ZIPSubDirProcessingMode": "РежимОбработкиПодкаталоговZIP",
}
GLOBAL_CONTEXT_SPELLING = {n.lower(): _GLOBAL_CONTEXT_EN.get(n, n) for n in _GLOBAL_CONTEXT_NAMES} | {
    en.lower(): ru for en, ru in _GLOBAL_CONTEXT_EN.items()}
GLOBAL_CONTEXT_1C = frozenset(GLOBAL_CONTEXT_SPELLING)


def global_write_error(name: str) -> str:
    spelled = GLOBAL_CONTEXT_SPELLING.get(name.lower(), name)
    if spelled == "ГлавныйСтиль":
        return f"Ошибка при установке значения атрибута контекста ({spelled})"
    return f"Поле объекта недоступно для записи ({spelled})"


CLIENT_CONTEXT_1C = frozenset({"кодвозвратадиалога", "режимдиалогавопрос", "параметрзапуска"})

UNUSED_RESULT_FUNCTIONS = frozenset("""
стрнайти стрразделить стрсоединить стрначинаетсяс стрзаканчиваетсяна стршаблон стрсравнить нстр значениезаполнено
числопрописью текущаяуниверсальнаядата текущаядатасеанса текущаяуниверсальнаядатавмиллисекундах
имяпользователя полноеимяпользователя имякомпьютера каталогвременныхфайлов
транзакцияактивна краткоепредставлениеошибки подробноепредставлениеошибки этоадресвременногохранилища xmlстрока xmlтип
xmlтипзнч base64строка значениевстрокувнутр получитьизвременногохранилища получитьимявременногофайла
strfind strsplit strconcat strstartswith strendswith strtemplate valueisfilled
base64string brieferrordescription computername currentuniversaldate currentsessiondate currentuniversaldateinmilliseconds
detailerrordescription getfromtempstorage
gettempfilename istempstorageurl nstr numberinwords strcompare tempfilesdir transactionactive userfullname username
valuetostringinternal xmlstring xmltype xmltypeof
""".split())
PURE_DATE_FUNCTIONS = frozenset("""
год месяц день час минута секунда деньгода деньнедели неделягода началогода началоквартала началомесяца началонедели
началодня началочаса началоминуты конецгода конецквартала конецмесяца конецнедели конецдня конецчаса конецминуты
добавитьмесяц дата
""".split())
PURE_GLOBAL_FUNCTIONS = UNUSED_RESULT_FUNCTIONS | PURE_DATE_FUNCTIONS | frozenset({
    "формат", "пустаястрока", "найти", "стрполучитьстроку", "xmlзначение",
})


# Тип результата функции платформы, когда он один при любых аргументах (ошибка выполнения — не результат): вывод типа
# переменной анализатором (lint.types.infer_types). Макс, Мин, Вычислить, ?(…) — тип зависит от значений: их нет.
_RESULT_TYPES = {
    "ДвоичныеДанные": "получитьдвоичныеданныеизстроки получитьдвоичныеданныеизбуферадвоичныхданных",
    "БуферДвоичныхДанных": "получитьбуфердвоичныхданныхизстроки получитьбуфердвоичныхданныхиздвоичныхданных",
    "Строка": """стрзаменить лев прав сред сокрлп сокрл сокрп врег нрег трег символ строка стршаблон стрсоединить формат
                 нстр xmlстрока стрполучитьстроку описаниеошибки краткоепредставлениеошибки подробноепредставлениеошибки
                 значениевстрокувнутр получитьстрокуиздвоичныхданных получитьстрокуизбуферадвоичныхданных""",
    "Число": """текущаяуниверсальнаядатавмиллисекундах
                стрдлина стрнайти найти стрчислострок стрчисловхождений кодсимвола цел окр число pow sqrt log log10 exp sin
                cos tan asin acos atan стрсравнить год месяц день час минута секунда деньгода деньнедели неделягода""",
    "Дата": """текущаядата текущаядатасеанса текущаяуниверсальнаядата
               началогода началоквартала началомесяца началонедели началодня началочаса началоминуты
               конецгода конецквартала конецмесяца конецнедели конецдня конецчаса конецминуты добавитьмесяц дата""",
    "Булево": "стрначинаетсяс стрзаканчиваетсяна значениезаполнено булево пустаястрока",
    "Массив": "стрразделить",
}
FUNCTION_RESULT_TYPES = {name: t for t, names in _RESULT_TYPES.items() for name in names.split()}
FUNCTION_RESULT_TYPES.update({name: "Булево" if name in {"проверитьбит", "проверитьпобитовоймаске"} else "Число"
                              for name in rt.BITWISE_FUNCTIONS})
FUNCTION_RESULT_TYPES.update({en: FUNCTION_RESULT_TYPES[ru] for en, ru in rt.BUILTIN_ALIASES.items()
                              if ru in FUNCTION_RESULT_TYPES})
# Метод значения известного типа -> тип результата (у РезультатЗапроса.Выгрузить() — только без аргумента: с обходом по
# группировкам это дерево значений, lint.types)
QUERY_RESULT_TYPES = {
    ("Запрос", "выполнить"): "РезультатЗапроса", ("Запрос", "execute"): "РезультатЗапроса",
    **{(kind, name): "ВыборкаИзРезультатаЗапроса"
       for kind in ("РезультатЗапроса", "ВыборкаИзРезультатаЗапроса") for name in ("выбрать", "select")},
}
QUERY_TYPES = frozenset(kind for kind, _ in QUERY_RESULT_TYPES)
QUERY_CHAIN_METHODS = frozenset(name for _, name in QUERY_RESULT_TYPES)
_HTTP_MEMORY = "HTTPОтвет (тело в памяти)"
_HTTP_RESULTS = {
    (kind, method): result
    for kind, methods, result in (
        ("HTTPСоединение", "получить записать put отправитьдляобработки post изменить patch", "HTTPОтвет"),
        ("HTTPСоединение", "получитьзаголовки head удалить вызватьhttpметод callhttpmethod", "HTTPОтвет"),
        ("HTTPЗапрос", "получитьтелокакпоток getbodyasstream", "Поток"),
        ("HTTPОтвет", "получитьтелокакпоток getbodyasstream", "Поток"),
        ("HTTPОтвет", "получитьтелокакстроку getbodyasstring", "Строка"),
        ("HTTPОтвет", "получитьтелокакдвоичныеданные getbodyasbinarydata", "ДвоичныеДанные"),
    )
    for method in methods.split()
}
CHAIN_RESULTS = QUERY_RESULT_TYPES | _HTTP_RESULTS
CHAIN_METHODS = {name: name for _, name in CHAIN_RESULTS}
CHAIN_METHODS.update({alias: key for alias, key in rt.METHOD_ALIASES.items() if key in CHAIN_METHODS})


_BASIC_TYPES = {v.lower(): v for v in ("Число", "Строка", "Дата", "Булево", "Неопределено", "NULL")}
_BASIC_TYPES.update(number="Число", string="Строка", date="Дата", boolean="Булево", undefined="Неопределено")


def guard_type(label: str) -> str | None:
    key = label.strip().lower()
    return _BASIC_TYPES.get(key) or platform_type_names().get(key)


def receiver_type(kind: str | None) -> str | None:
    return "HTTPОтвет" if kind == _HTTP_MEMORY else kind


def method_result_type(kind: str | None, method: str, argc: int, *, results=CHAIN_RESULTS) -> str | None:
    """Ключ уже приведён к синониму ВМ. При выводе в файл строка и байты ответа не определены."""
    result = results.get((receiver_type(kind), method))
    if kind == "HTTPСоединение" and result == "HTTPОтвет":
        required = platform_members()[kind].methods[method][1]
        if argc == required:
            return _HTTP_MEMORY
    if kind == "HTTPОтвет" and result in ("Строка", "ДвоичныеДанные"):
        return None
    return result


METHOD_RESULT_TYPES = CHAIN_RESULTS | {
    (kind, method): result
    for kind, methods, result in (
        ("РезультатЗапроса", "пустой", "Булево"),
        ("ВыборкаИзРезультатаЗапроса", "следующий next найтиследующий findnext", "Булево"),
        ("ВыборкаИзРезультатаЗапроса", "количество", "Число"),
        ("ДвоичныеДанные", "размер", "Число"),
        ("ДвоичныеДанные", "открытьпотокдлячтения openstreamforread", "Поток"),
        ("ПотокВПамяти", "закрытьиполучитьдвоичныеданные closeandgetbinarydata", "ДвоичныеДанные"),
        ("ПотокВПамяти", "размер size текущаяпозиция currentposition прочитать read перейти seek", "Число"),
        ("Поток", "размер size текущаяпозиция currentposition прочитать read перейти seek", "Число"),
        ("БуферДвоичныхДанных", "получить get", "Число"),
        ("Массив", "количество вграница", "Число"),
        ("ФиксированныйМассив", "количество вграница", "Число"),
        ("Структура", "количество", "Число"),
        ("Структура", "свойство", "Булево"),
        ("ФиксированнаяСтруктура", "количество", "Число"),
        ("ФиксированнаяСтруктура", "свойство", "Булево"),
        ("Соответствие", "количество", "Число"),
        ("ФиксированноеСоответствие", "количество", "Число"),
        ("СписокЗначений", "количество индекс", "Число"),
        ("СписокЗначений", "выгрузитьзначения", "Массив"),
        ("СписокЗначений", "скопировать", "СписокЗначений"),
        ("СписокЗначений", "добавить вставить получить", "ЭлементСпискаЗначений"),
        ("ЭлементСпискаЗначений", "получитьидентификатор", "Число"),
        ("ТаблицаЗначений", "количество индекс", "Число"),
        ("ТаблицаЗначений", "выгрузитьколонку найтистроки", "Массив"),
        ("ТаблицаЗначений", "скопировать скопироватьколонки", "ТаблицаЗначений"),
        ("ТаблицаЗначений", "добавить вставить получить", "СтрокаТаблицыЗначений"),
        ("СтрокаТаблицыЗначений", "владелец", "ТаблицаЗначений"),
        ("КоллекцияКолонокТаблицыЗначений", "количество индекс", "Число"),
        ("ИндексыКоллекции", "количество", "Число"),
        ("ДеревоЗначений", "скопировать", "ДеревоЗначений"),
        ("КоллекцияСтрокДереваЗначений", "количество индекс", "Число"),
        ("КоллекцияСтрокДереваЗначений", "найтистроки", "Массив"),
        ("КоллекцияСтрокДереваЗначений", "добавить вставить получить", "СтрокаДереваЗначений"),
        ("СтрокаДереваЗначений", "владелец", "ДеревоЗначений"),
        ("СтрокаДереваЗначений", "уровень", "Число"),
        ("КоллекцияКолонокДереваЗначений", "количество индекс", "Число"),
    )
    for method in methods.split()
}

PROPERTY_RESULT_TYPES = {
    (kind, name): result
    for kind, names, result in (
        ("HTTPОтвет", "кодсостояния statuscode", "Число"),
        ("HTTPОтвет", "заголовки headers", "Соответствие"),
        ("HTTPЗапрос", "заголовки headers", "Соответствие"),
        ("ТаблицаЗначений", "колонки columns", "КоллекцияКолонокТаблицыЗначений"),
        ("ТаблицаЗначений", "индексы indexes", "ИндексыКоллекции"),
        ("ДеревоЗначений", "колонки columns", "КоллекцияКолонокДереваЗначений"),
        ("ДеревоЗначений", "строки rows", "КоллекцияСтрокДереваЗначений"),
        ("СтрокаДереваЗначений", "строки rows", "КоллекцияСтрокДереваЗначений"),
    )
    for name in names.split()
}


_INTENTIONAL_CHECKS = frozenset({
    "xmlзначение", "предопределенноезначение", "base64значение", "значениеизстрокивнутр",
})
_EXTERNAL_RESULTS = frozenset({
    *rt.CLOCK_FUNCTIONS,
    "получитьизвременногохранилища", "получитьимявременногофайла", "getfromtempstorage", "gettempfilename",
})


def _function_key(name: str) -> str:
    low = name.lower()
    alias = rt.BUILTIN_ALIASES.get(low)
    if alias is not None:
        return alias
    signature = platform_signature(low)
    return signature[0].lower() if signature is not None else low


@dataclass(frozen=True)
class ArgumentEffects:
    """Позиции с нуля. None допускает изменение любого аргумента."""

    writes: tuple[int, ...] | None
    mutations: tuple[int, ...] | None
    keeps_keys: bool = False

    @property
    def preserves(self):
        return self.writes == self.mutations == ()

    @staticmethod
    def _select(args, positions):
        if positions is None:
            return args
        return tuple(args[i] for i in positions if i < len(args)) if positions else ()

    def written(self, args):
        return self._select(args, self.writes)

    def mutated(self, args):
        return self._select(args, self.mutations)

    def affected(self, args):
        if self.writes is None or self.mutations is None:
            return args
        return tuple(arg for i, arg in enumerate(args) if i in self.writes or i in self.mutations)


_UNKNOWN_ARGS = ArgumentEffects(None, None)
_READ_ONLY_ARGS = ArgumentEffects((), ())
_GLOBAL_EFFECTS = {
    "заполнитьзначениясвойств": ArgumentEffects((), (0,), keeps_keys=True),
    "запуститьприложение": ArgumentEffects((3,), ()),
}


def global_argument_effects(name: str) -> ArgumentEffects:
    """Возможная запись в ячейку и изменение содержимого объекта независимы."""
    key = _function_key(name)
    if key in _GLOBAL_EFFECTS:
        return _GLOBAL_EFFECTS[key]
    if (rt.builtin_arity(key) is not None or key in rt.BUILTIN_EXPRESSION_ONLY or key in PURE_GLOBAL_FUNCTIONS
            or key in rt.BITWISE_FUNCTIONS or key in _INTENTIONAL_CHECKS):
        return _READ_ONLY_ARGS
    return _UNKNOWN_ARGS


def preserves_args(name: str) -> bool:
    """Вызов не переписывает аргументы и не меняет их объекты."""
    return global_argument_effects(name).preserves


pure_global_call = preserves_args  # совместимость со старым импортом


def discardable_result(name: str) -> bool:
    """Вызов, результат которого можно считать лишним вне проверки исключений."""
    low = name.lower()
    key = _function_key(low)
    return key not in _INTENTIONAL_CHECKS and (key in UNUSED_RESULT_FUNCTIONS or key in rt.BITWISE_FUNCTIONS
                                               or low in rt.BUILTIN_EXPRESSION_ONLY)


def stable_global_result(name: str) -> bool:
    """Подтверждённый повторяемый вызов для сравнения условий."""
    key = _function_key(name)
    return key not in _EXTERNAL_RESULTS and discardable_result(name)


# Для остальных типов справочник даёт сигнатуру, сведений об эффектах аргументов в нём нет.
_QUERY_METHODS = {
    "Запрос": frozenset({"установитьпараметр"}),
    "РезультатЗапроса": frozenset({"выгрузить", "выбрать"}),
    "ВыборкаИзРезультатаЗапроса": frozenset({"выбрать", "найтиследующий"}),
}
_PROPERTY_OUT = frozenset({1})


@lru_cache(maxsize=1)
def _emulated_methods() -> dict[str, dict]:
    return rt.emulated_method_tables()


def method_argument_outputs(kind: str | None, name: str) -> frozenset[int] | None:
    """Позиции выходных аргументов. None означает, что возможна запись в любой аргумент."""
    key = rt.METHOD_ALIASES.get(name.lower(), name.lower())
    members = platform_members().get(kind or "")
    if members is not None and (method := members.methods.get(key)):
        key = method[0].lower()
    if kind in ("Структура", "ФиксированнаяСтруктура") and key == "свойство":
        return _PROPERTY_OUT
    if key in _emulated_methods().get(kind, ()) or key in _QUERY_METHODS.get(kind, ()):
        return frozenset()
    return None


def method_write_args(kind: str | None, name: str, args) -> tuple:
    """Аргументы метода, в которые возможна запись по ссылке."""
    positions = method_argument_outputs(kind, name)
    return tuple(args) if positions is None else tuple(a for i, a in enumerate(args) if i in positions)
