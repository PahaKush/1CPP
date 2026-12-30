# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Конфигурация 1С из выгрузки (Конфигуратор → «Выгрузить конфигурацию в файлы»): какие имена и вызовы у модуля
есть в каждом виде компиляции — чтобы чтение до присваивания (W100) и вызов несуществующей функции стали ошибками
компиляции E100/E101, как в 1С (onecpp check --config)."""

from __future__ import annotations

import errno
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from functools import cache, cached_property, lru_cache, partial
from heapq import merge
from itertools import groupby
from operator import itemgetter
from pathlib import Path

from .ast_utils import COMPILE_DIRECTIVES, compile_side, directive_key, directive_name
from .bsl_lexer import Tok, tokenize
from .bsl_views import PreprocLine, TokenSlice, live_tokens, mark_tokens, module_projections, project_views
from .context import (
    ALL_MODES,
    ALL_VIEWS,
    CONTEXT_MODES,
    CONTEXT_OPTIONS,
    DIRECTED_KINDS,
    EXTRA_VIEWS,
    ROOT_MODULES,
    UNKNOWN,
    UNVERIFIED_COMMON_VIEWS,
    ModuleContext,
    ModuleKind,
    extra_common_views,
    method_views,
    syntax_modes,
    this_object_modes,
)
from .lexer import EXECUTE_WORDS, encoding_error, normalize_newlines, read_utf8
from .metadata_types import (
    ACCOUNTING_EXT_DIMENSIONS,
    DERIVED_TYPES,
    EXTERNAL_TYPES,
    FAMILIES,
    METADATA_FOLDERS,
    METADATA_ROOTS,
    PREDEFINED_FOLDERS,
    QUERY_FOLDERS,
    QUERY_SLICES,
    QUERY_STANDARD,
    invalid_derived_type_name,
)
from .metadata_types import THIN_UNAVAILABLE_METADATA as THIN_UNAVAILABLE_METADATA
from .platform_data import (
    BEFORE_AFTER_ANNOTATIONS,
    EXTENSION_ANNOTATIONS,
    FORM_CHOICE_MODE,
    THIS_OBJECT,
    WEB_UNAVAILABLE_MEASURED,
    available_in,
    module_events,
    own_properties,
    platform_context,
    platform_value_available,
)

FLAG_MODES = {
    "Server": "SXK", "ExternalConnection": "X", "ClientOrdinaryApplication": "K", "ClientManagedApplication": "TW",
}


def _common_properties(xml_text: str) -> set[str]:
    try:
        root = ET.fromstring(xml_text)
    except (ET.ParseError, ValueError):
        # common_flags принимает также фрагмент с несколькими соседними свойствами.
        try:
            root = ET.fromstring(f"<Properties>{xml_text}</Properties>")
        except (ET.ParseError, ValueError):
            return set()
    return _enabled_properties(root)


def _enabled_properties(root) -> set[str]:
    props = root.find(".//{*}Properties")
    elements = props if props is not None else root.iter()
    return {_local(node) for node in elements if (node.text or "").strip() == "true"}


def common_flags(xml_text: str) -> set[str]:
    """Флаги общего модуля из его XML: те, что решают виды (FLAG_MODES), и «Вызов сервера»."""
    return _common_properties(xml_text).intersection((*FLAG_MODES, "ServerCall"))


def compiled_modes(flags: set[str]) -> str:
    return "".join(k for k in ALL_MODES if any(k in FLAG_MODES[f] for f in flags if f in FLAG_MODES))


def visible_modes(flags: set[str]) -> str:
    extra = "TW" if "ServerCall" in flags else ""
    return "".join(k for k in ALL_MODES if k in compiled_modes(flags) or k in extra)


KIND_MODES = {"ObjectModule": "SXK", "ManagerModule": "SXK", "RecordSetModule": "SXK", "ValueManagerModule": "SXK",
              "Form": CONTEXT_MODES["form"], "CommandModule": CONTEXT_MODES["command"],
              "SessionModule": "S", "ManagedApplicationModule": "TW",
              "OrdinaryApplicationModule": "K", "ExternalConnectionModule": "X", "ServiceModule": "S"}
SERVICE_GROUPS = frozenset({"WebServices", "HTTPServices", "WebSocketClients"})
KIND_FAMILY = {"ObjectModule": "O", "ManagerModule": "M", "RecordSetModule": "R", "ValueManagerModule": "V", "Form": "F"}
# Методы, доступные в /CheckModules, которые пропускает разбор справки. У расширений формы
# английское имя типа с пробелами (own_family его не узнаёт), ПолучитьИмяПредопределенного в справке менеджера нет.
MEASURED_OWN_FUNCTIONS = {
    "F": frozenset({"создатьэлементыформыпользовательскихнастроек", "createusersettingsformitems"}),
    "M": frozenset({"получитьимяпредопределенного", "getpredefinedname"}),
}


@lru_cache(maxsize=1)
def platform_functions() -> dict[str, frozenset[str]]:
    """Методы глобального контекста из справки и встроенные функции языка -> имена по видам компиляции."""
    # Выполнить — оператор языка. Для встроенных методов доступность задаёт справочник,
    # в том числе когда ВМ знает их арность (ЗначениеВСтрокуВнутр недоступна в TW).
    out = {k: set(EXECUTE_WORDS) for k in ALL_MODES}
    for name, (_, available) in platform_context().methods.items():
        for k in ALL_MODES:
            if k == "W" and name in WEB_UNAVAILABLE_MEASURED:
                continue
            if available_in(available, k):
                out[k].add(name)
    return {k: frozenset(v) for k, v in out.items()}


@lru_cache(maxsize=2)
def platform_value_names(common: bool = False) -> dict[str, frozenset[str]]:
    """Свойства и системные перечисления платформы по видам компиляции — для E100 с --config.
    У общих модулей, форм и команд приоритет у /CheckModules. Для прочих имён X наследует серверную доступность,
    K не ограничивается справкой, W требует клиентской доступности.
    """
    out: dict[str, set[str]] = {k: set() for k in ALL_MODES}
    for name, (_, _, available) in platform_context().values.items():
        for k in ALL_MODES:
            if platform_value_available(name, available, k, measured=common):
                out[k].add(name)
    return {k: frozenset(v) for k, v in out.items()}


class _DumpReadError(OSError):
    def __str__(self):
        return f"{self.filename}: {self.strerror}"


def _read(path: Path) -> str:
    """Необязательный файл выгрузки. Смещение ошибки считаем от начала файла, включая BOM."""
    try:
        return read_utf8(path)
    except FileNotFoundError:
        return ""
    except UnicodeDecodeError as e:
        raise _DumpReadError(errno.EILSEQ, encoding_error(e), str(path)) from None


def _xml_names(root, tags=("Name",)) -> frozenset[str]:
    if root is None:
        return frozenset()
    return frozenset(name.lower() for node in root.iter() if _local(node) in tags
                     and (name := (node.text or "").strip()) and not any(c.isspace() for c in name))


class ConfigurationError(ValueError):
    def __init__(self, path: Path, message: str, line=0, col=0):
        self.filename, self.message = str(path), message
        self.line, self.col = line, col
        super().__init__(f"{path}: {message}")


def _xml_root(path: Path, *, required=False):
    text = _read(path)
    try:
        # Большие выгрузки иначе требуют ещё одной полной копии текста в буфере XML-парсера.
        chunk = 64 * 1024
        if len(text) > chunk:
            return ET.fromstringlist(text[i:i + chunk] for i in range(0, len(text), chunk))
        return ET.fromstring(text)
    except (ET.ParseError, ValueError) as error:
        if required:
            line, offset = getattr(error, "position", (0, -1))
            raise ConfigurationError(path, f"Некорректный XML ({error})", line, offset + 1) from None
        return None


def _local(node) -> str:
    return node.tag.rsplit("}", 1)[-1]


def _child(node, name: str):
    return next((child for child in node if _local(child) == name), None)


def _child_names(path: Path, tags: tuple[str, ...], owner: str | None = None) -> Iterator[str]:
    """Имена непосредственных дочерних объектов с исходным написанием в выгрузке."""
    root = _xml_root(path)
    if root is None or not len(root) or owner and _local(root[0]) != owner:
        return
    children = _child(root[0], "ChildObjects")
    for item in (children if children is not None else []):
        if _local(item) not in tags:
            continue
        properties = _child(item, "Properties")
        name = _child(properties, "Name") if properties is not None else None
        if name is not None and name.text and name.text.strip():
            yield name.text.strip()


def _object_names(path: Path) -> frozenset[str]:
    tags = ("Attribute", "TabularSection", "AddressingAttribute", "AccountingFlag")
    return frozenset(name.lower() for name in _child_names(path, tags))


_XML_SCALARS = {"xs:string": "Строка", "xs:decimal": "Число", "xs:boolean": "Булево", "xs:datetime": "Дата"}


def _attribute_types(obj: ET.Element) -> dict[str, str]:
    """Только однозначный тип собственного реквизита. Не колонки табличных частей."""
    out = {}
    for props in obj.findall("./{*}ChildObjects/{*}Attribute/{*}Properties"):
        name = props.findtext("./{*}Name", "").strip().lower()
        kinds = props.findall("./{*}Type/{*}Type")
        if not name or len(kinds) != 1 or props.find("./{*}Type/{*}TypeSet") is not None:
            continue
        key = (kinds[0].text or "").strip().lower()
        if key in _XML_SCALARS:
            out[name] = _XML_SCALARS[key]
        elif key.startswith(("cfg:catalogref.", "cfg:documentref.")):
            out[name] = key[4:]
    return out


@dataclass(frozen=True)
class _ObjectTypes:
    attributes: dict[str, str] = field(default_factory=dict)
    ref_standard: dict[str, str] | None = None
    folders: bool = False

    def reference_field(self, folder: str, key: str) -> str | None:
        if self.ref_standard is None:
            return None
        if pair := QUERY_STANDARD[folder].get(key):
            return self.ref_standard.get(pair[0])
        return self.attributes.get(key)


@lru_cache(maxsize=1024)
def _object_types(folder: Path) -> _ObjectTypes:
    obj = _owner_xml(folder)
    if obj is None:
        return _ObjectTypes()
    attrs = _attribute_types(obj)
    props = _child(obj, "Properties")
    if props is None:
        return _ObjectTypes(attrs)

    def value(key: str) -> str:
        return props.findtext(f"./{{*}}{key}", "").strip()

    def enabled(key: str) -> bool:
        return bool(re.fullmatch(r"[1-9][0-9]*", value(key + "Length")))

    if not value("Name"):
        return _ObjectTypes(attrs)
    if value("Name").lower() != folder.name.lower():
        return _ObjectTypes()
    standard = {"пометкаудаления": "Булево"}
    folders = False
    if _local(obj) == "Catalog":
        folders = value("HierarchyType") == "HierarchyFoldersAndItems"
        standard["этогруппа"] = "Булево"
        if enabled("Description"):
            standard["наименование"] = "Строка"
        key, name = "Code", "код"
    elif _local(obj) == "Document":
        standard.update(дата="Дата", проведен="Булево")
        key, name = "Number", "номер"
    else:
        return _ObjectTypes(attrs)
    if enabled(key) and (kind := {"Number": "Число", "String": "Строка"}.get(value(key + "Type"))):
        standard[name] = kind
    return _ObjectTypes(attrs, standard, folders)


def _form_data(root) -> tuple[frozenset[str], frozenset[str]]:
    """Имена реквизитов и типы основного реквизита формы из Form.xml."""
    attributes = _child(root, "Attributes") if root is not None else None
    names, main_types = set(), set()
    for attr in attributes if attributes is not None else ():
        if _local(attr) != "Attribute":
            continue
        if "name" in attr.attrib:
            names.add(attr.attrib["name"].lower())
        main = _child(attr, "MainAttribute")
        if main is not None and (main.text or "").strip() == "true":
            main_types.update(t.text.strip().rsplit(":", 1)[-1].lower() for t in attr.iter()
                              if _local(t) == "Type" and t.text and t.text.strip())
    return frozenset(names), frozenset(main_types)


def _form_handlers(root) -> frozenset[str]:
    """Обработчики из Form.xml: событий формы и элементов (<Event name="…">Имя</Event>) и команд (<Action>Имя</Action>)
    — их сигнатуру задаёт платформа, а имя — форма."""
    if root is None:
        return frozenset()
    # BaseForm хранит прежний снимок, актуальные назначения основы читаем из её Form.xml.
    return frozenset().union(*(_xml_names(child, ("Event", "Action"))
                               for child in root if _local(child) != "BaseForm"))


@dataclass(frozen=True)
class Configuration:
    path: Path
    common: dict  # имя общего модуля (нижний регистр) -> (виды, где компилируется, виды, где виден)
    app_vars: frozenset[str]  # Перем … Экспорт модулей приложения и внешнего соединения
    global_functions: dict  # экспортный метод глобального общего модуля (нижний регистр) -> виды, где он виден
    app_functions: dict  # экспортный метод модуля приложения (нижний регистр) -> виды его модуля
    common_names: dict = field(default_factory=dict)  # имя общего модуля (нижний регистр) -> как в выгрузке
    app_var_modes: dict = field(default_factory=dict)  # Перем … Экспорт модуля приложения -> виды его модуля
    extensions: tuple[Path, ...] = ()
    global_modules: frozenset[str] = frozenset()

    @cached_property
    def script_variant(self) -> str | None:
        node = _configuration_node(self.path)
        return node.findtext("./{*}Properties/{*}ScriptVariant", "").strip() or None

    @cached_property
    def type_inventory(self) -> dict[str, frozenset[str]]:
        """Только виды с полным перечнем объектов во всех подключённых выгрузках."""
        if not self.extensions:
            return _dump_inventory(self.path, extension=False)
        base = _read_configuration(self.path, ())
        return _with_extensions(base.type_inventory, self.extensions)

    def query_sources(self, prefix):
        """Для вида объектов возвращаем полный перечень, для объекта — имена его табличных частей."""
        folder = QUERY_FOLDERS[prefix[0]]
        if len(prefix) == 2:
            if folder not in ("Catalogs", "Documents"):
                return None
            paths = _metadata_paths((self.path, *self.extensions), folder, prefix[1])
            return {name.lower() for path in paths
                    for name in _child_names(path.with_suffix(".xml"), ("TabularSection",), FAMILIES[folder].en)}
        names = self.type_inventory.get(folder)
        if (names is None and not self.extensions and not (self.path / "ConfigDumpInfo.xml").is_file()
                and not _is_extension(_configuration_node(self.path))):
            # В исходниках без ведомости явный перечень даёт имена таблиц даже без XML их полей.
            names = _query_index(self.path, FAMILIES[folder].en) or None
        return names

    def query_fields(self, table):
        if len(table) not in (2, 3) or not (folder := QUERY_FOLDERS.get(table[0])):
            return None
        if self.extensions or table[1] not in _metadata_objects(self.path, folder)[1]:
            names = self.query_sources(table[:1])
            if names is None:
                return None
            if table[1] not in names:
                return False
        return _query_fields(self.path, table, self.extensions)

    @cached_property
    def server_calls(self):
        """Серверные общие модули, видимые клиенту только за счёт ВызовСервера."""
        return frozenset(k for k, (compiled, visible) in self.common.items()
                         if "S" in compiled and "T" not in compiled and "T" in visible)

    @cached_property
    def app_names_by_mode(self) -> tuple[tuple[str, frozenset[str]], ...]:
        """Экспортные переменные приложения входят и в ключ кэша результатов BSL."""
        return tuple((k, frozenset(n for n in self.app_vars if k in self.app_var_modes.get(n, ALL_MODES)))
                     for k in ALL_MODES)

    def names_by_mode(self, *, common: bool = False) -> dict[str, frozenset[str]]:
        values = platform_value_names(common)
        return {k: frozenset(n for n, (_, vis) in self.common.items() if k in vis) | values[k] | app
                for k, app in self.app_names_by_mode}

    def functions_by_mode(self) -> dict[str, frozenset[str]]:
        platform = platform_functions()
        return {k: platform[k] | frozenset(n for n, modes in self.global_functions.items() if k in modes)
                | frozenset(n for n, modes in self.app_functions.items() if k in modes) for k in ALL_MODES}


_DECLARATION_WORDS = {"перем", "var", "процедура", "функция", "procedure", "function"}


def _declaration_tokens(toks: list[Tok], dead: list[bool], available: list[str]):
    """Директивы и ключевые слова объявлений вне имён полей и меток."""
    after_prefix: set[str] = set()
    for i, t in enumerate(toks):
        if dead[i]:
            continue
        views = available[i]
        if t.kind == "directive" or t.low in _DECLARATION_WORDS:
            yield i, t, "".join(k for k in views if k not in after_prefix)
        if t.text == ".":
            after_prefix.update(views)
        elif after_prefix:
            after_prefix.difference_update(views)


def _slice_declarations(sl: TokenSlice) -> Iterator[tuple[int, str, Iterator[Tok]]]:
    tokens = sl.toks
    for i, t in enumerate(tokens):
        if (t.kind == "directive" or t.low in _DECLARATION_WORDS) and (not i or tokens[i - 1].text != "."):
            yield sl.orig_indices[i], sl.modes, (tokens[j] for j in range(i + 1, len(tokens)))


def _declaration_projections(toks: list[Tok], pre: list[PreprocLine], modes: str
                             ) -> Iterator[tuple[int, str, Iterator[Tok]]]:
    slices = project_views(toks, pre, modes)
    if slices is not None:
        yield from merge(*(_slice_declarations(sl) for sl in slices), key=itemgetter(0))
        return
    marks = mark_tokens(len(toks), pre, modes)
    for i, _, views in _declaration_tokens(toks, marks.dead, marks.possible):
        for mode in views:
            yield i, mode, live_tokens(toks, marks, i + 1, mode)


def _exported_variables(tokens: Iterator[Tok]) -> Iterator[str]:
    for name in tokens:
        if name.kind != "ident":
            break
        after = next(tokens, None)
        if after is not None and after.low in ("экспорт", "export"):
            yield name.low
            after = next(tokens, None)
        if after is None or after.text != ",":
            break


def _export_header(tokens: Iterator[Tok]) -> tuple[Tok, int, int] | None:
    name, opening = next(tokens, None), next(tokens, None)
    if name is None or name.kind != "ident" or opening is None or opening.text != "(":
        return None
    closers: list[str] = []
    low, count = 0, 0
    current = default = False
    for t in tokens:
        if t.text == ";" or t.low in ("конецфункции", "конецпроцедуры", "endfunction", "endprocedure"):
            return None
        if not closers and t.text in (",", ")"):
            if current:
                count += 1
                if not default:
                    low = count
            if t.text == ")":
                after = next(tokens, None)
                return (name, low, count) if after is not None and after.low in ("экспорт", "export") else None
            current = default = False
        elif t.text in ("(", "["):
            closers.append(")" if t.text == "(" else "]")
            current = True
        elif t.text in (")", "]"):
            if not closers or closers.pop() != t.text:
                return None
        elif not closers:
            current = True
            default |= t.text == "="
    return None


def _exports(text: str, modes: str) -> tuple[dict[str, str], list[tuple[Tok, Tok, int, int, str]]]:
    """Перем и заголовки методов за один проход по общим проекциям модуля."""
    if not text or not modes:
        return {}, []
    toks, pre = tokenize(text)
    directives: dict[str, str] = {}
    variables: dict[str, str] = {}
    headers = []
    for i, projections in groupby(_declaration_projections(toks, pre, modes), key=itemgetter(0)):
        t = toks[i]
        if t.kind == "directive":
            name = directive_name(t.text)
            if name in COMPILE_DIRECTIVES:
                for _, views, _ in projections:
                    directives.update(dict.fromkeys(views, directive_key(name)))
            continue
        variants: dict[tuple[Tok, int, int], str] = {}
        for _, views, tokens in projections:
            compiled = "".join(mode for mode in views if method_views(directives.pop(mode, None), mode, split=False))
            if not compiled:
                continue
            if t.low in ("перем", "var"):
                for var in _exported_variables(tokens):
                    variables[var] = "".join(k for k in modes if k in compiled or k in variables.get(var, ""))
            else:
                header = _export_header(tokens)
                if header is not None:
                    variants[header] = variants.get(header, "") + compiled
        if variants:
            ordered = [(header, "".join(k for k in ALL_VIEWS if k in available))
                       for header, available in variants.items()]
            ordered.sort(key=lambda variant: ALL_VIEWS.index(variant[1][0]))
            for (name, low, high), available in ordered:
                headers.append((t, name, low, high, available))
    return variables, headers


def _export_names(text: str, modes: str) -> tuple[dict[str, str], dict[str, str]]:
    variables, headers = _exports(text, modes)
    methods: dict[str, str] = {}
    for _, name, _, _, available in headers:
        methods[name.low] = "".join(k for k in modes if k in available or k in methods.get(name.low, ""))
    return variables, methods


def _export_methods(text: str, modes: str) -> dict[str, str]:
    """Экспортные методы модуля BSL и виды, где они доступны."""
    return _export_names(text, modes)[1]


def _export_vars(text: str) -> set[str]:
    """Имена экспортных Перем приложения, без удалённого расширением."""
    return set(_exports(text, ALL_MODES)[0])


@dataclass(frozen=True)
class MethodSignature:
    """Вариант экспортного метода общего модуля: функция ли, минимум аргументов (позиция последнего параметра
    без умолчания) и всего параметров; устарел ли — первая строка описания «// Устарела. …» (как в БСП:
    аннотации &Устарела в BSL нет, пометку понимают EDT и BSL Language Server): её текст или None."""

    name: str
    func: bool
    low: int
    high: int
    deprecated: str | None = None
    modes: str | None = field(default=None, compare=False)


DEPRECATED_LINE_RE = re.compile(r"^\s*(?://+)?\s*(?:устарела|deprecated)\b\.?\s*(.*)$", re.I)


def deprecation_text(doc: list[str]) -> str | None:
    """Пометка «Устарела» по описанию метода (строки комментария над ним, сверху вниз): текст после «Устарела.» —
    с продолжением, если первая строка обрывается на «использовать» (БСП: «Устарела. Следует использовать» и имя
    ниже); не устарел — None."""
    m = DEPRECATED_LINE_RE.match(doc[0]) if doc else None
    if m is None:
        return None
    text = m.group(1).strip()
    if (not text or text.lower().endswith(("использовать", "use"))) and len(doc) > 1:
        text = f"{text} {doc[1].lstrip('/').strip()}".strip()
    return text


def _doc_above(lines: list[str], line: int) -> list[str]:
    """Описание через директивы компиляции и Асинх. Пустая строка и препроцессор отделяют описание."""
    doc = []
    for k in range(line - 2, -1, -1):
        text = lines[k].strip()
        if text.startswith("//"):
            doc.append(text)
        elif text.startswith("&"):
            # На той же строке с директивой может целиком находиться предыдущий метод.
            tokens, _ = tokenize(text)
            if not all(t.kind == "directive" and t.closed or t.low in ("асинх", "async") for t in tokens):
                break
        elif text.partition("//")[0].rstrip().lower() not in ("асинх", "async"):
            break
    return doc[::-1]


def module_signatures(text: str, modes: str, visible: str | None = None, *,
                      additional_views: str = EXTRA_VIEWS) -> dict[str, list[MethodSignature]]:
    lines = normalize_newlines(text).split("\n")
    out: dict[str, list[MethodSignature]] = {}
    _, headers = _exports(text, ALL_VIEWS)
    for keyword, name, low, high, available in headers:
        compiled = "".join(k for k in modes if k in available)
        remote = "".join(k for k in (visible or "") if k not in modes) if "S" in compiled else ""
        if not (compiled or remote):
            if any(k in additional_views for k in available):
                out.setdefault(name.low, [])
            continue
        variants = out.setdefault(name.low, [])
        sig = MethodSignature(name.text, keyword.low in ("функция", "function"), low, high,
                              deprecation_text(_doc_above(lines, keyword.line)), compiled + remote)
        if sig in variants:
            i = variants.index(sig)
            variants[i] = replace(sig, modes="".join(k for k in ALL_VIEWS if k in sig.modes or k in variants[i].modes))
        else:
            variants.append(sig)
    return out


@lru_cache(maxsize=256)
def _common_signatures(root: Path, name: str, modes: str, visible: str) -> dict[str, list[MethodSignature]]:
    additional = extra_common_views(modes) + UNVERIFIED_COMMON_VIEWS
    return module_signatures(_read(root / "CommonModules" / name / "Ext" / "Module.bsl"), modes, visible,
                             additional_views=additional)


def common_signatures(cfg: Configuration, name: str) -> dict[str, list[MethodSignature]] | None:
    """Экспортные методы общего модуля конфигурации (имя — без учёта регистра), лениво; None — такого модуля нет."""
    key = name.lower()
    if key not in cfg.common:
        return None
    folder = cfg.common_names.get(key, name)
    if not (cfg.path / "CommonModules" / folder / "Ext" / "Module.bsl").exists():
        return None  # текста модуля в выгрузке нет (свой модуль каталога на 1C++) — методов не знаем
    return _common_signatures(cfg.path, folder, *cfg.common[key])


@lru_cache(maxsize=512)
def _export_results(path: Path, compiled: str, app_names):
    """Без повторного разбора для каждого вызова. Храним только результаты, без деревьев BSL."""
    from . import bsl_parser
    from .bsl_results import method_index, returned_types

    toks, pre = tokenize(_read(path))
    out = {}
    for view in project_views(toks, pre, compiled) or ():
        try:
            items = bsl_parser.parse_projected(view.toks)
        except bsl_parser.BslError:
            continue
        kind = ModuleKind(compiled, common=True)
        results = returned_types(items, kind, method_index(items, kind, view.modes), exports=True, app_names=app_names)
        for key, (t, active, low, high) in results.items():
            for mode in active:
                out[mode, key] = t, low, high
    return out


@lru_cache(maxsize=256)
def _replaced_exports(path: Path, compiled: str) -> frozenset[tuple[str, str]]:
    """Аннотации замены по видам компиляции. Тело метода расширения может быть неполным."""
    from .bsl_parser import extension_target

    toks, pre = tokenize(_read(path))
    annotations = EXTENSION_ANNOTATIONS - BEFORE_AFTER_ANNOTATIONS
    pending = {k: [] for k in compiled}
    replaced = set()
    for i, modes, _ in _declaration_projections(toks, pre, compiled):
        token = toks[i]
        for mode in modes:
            directives = pending[mode]
            if token.kind == "directive":
                directives.append((token.text, token.line))
                continue
            if directives and method_views(compile_side(directives), mode, split=False):
                for text, _ in directives:
                    if directive_name(text) in annotations and (target := extension_target(text)):
                        replaced.add((mode, target.lower()))
            directives.clear()
    return frozenset(replaced)


def common_result(cfg: Configuration, module: str, method: str, count: int, active: str) -> str | None:
    """У клиента со своей копией приоритет местной функции, иначе возможен вызов сервера."""
    if not active or module not in cfg.common:
        return None
    compiled, visible = cfg.common[module]
    if not set(active) <= set(visible):
        return None
    path = cfg.path / "CommonModules" / cfg.common_names.get(module, module) / "Ext" / "Module.bsl"
    results = _export_results(path, compiled, cfg.app_names_by_mode)
    modes = "".join(k if k in compiled else "S" for k in active)
    result = _result_in_views(results, method, count, modes)
    if result and cfg.extensions:
        for obj in _metadata_paths(cfg.extensions, "CommonModules", module, directories=True):
            replaced = _replaced_exports(obj / "Ext" / "Module.bsl", compiled)
            if any((k, method) in replaced for k in modes):
                return None
    return result


def _result_in_views(results, method, count, active):
    found = set()
    for mode in active:
        sig = results.get((mode, method))
        if not sig or not sig[1] <= count <= sig[2]:
            return None
        found.add(sig[0])
    return found.pop() if len(found) == 1 else None


def metadata_member(cfg: Configuration, base: str, key: str, count: int | None, active: str) -> str | None:
    """Результат обращения по известной цепочке менеджер → объект или ссылка → реквизит."""
    if base in ("Catalogs", "Documents") and count is None:
        if key in _metadata_objects(cfg.path, base)[0]:
            return FAMILIES[base].en.lower() + "manager." + key
        return None
    kind, _, name = base.partition(".")
    folder = DERIVED_TYPES.get(kind)
    if folder not in ("Catalogs", "Documents") or not name:
        return None
    stem = _metadata_objects(cfg.path, folder)[0].get(name)
    if not stem or any(_metadata_paths(cfg.extensions, folder, name, directories=True)):
        return None
    prefix = FAMILIES[folder].en.lower()
    if kind == prefix + "ref" and count == 0 and key in ("пустая", "isempty"):
        return "Булево"
    if kind == prefix + "manager" and count == 0 and key in ("пустаяссылка", "emptyref"):
        return prefix + "ref." + name
    if not set(active) <= set(KIND_MODES["ObjectModule"]):
        return None
    path = cfg.path / folder / stem
    if kind == prefix + "manager" and count is not None:
        create = ("создатьэлемент", "createitem") if folder == "Catalogs" else ("создатьдокумент", "createdocument")
        group = folder == "Catalogs" and key in ("создатьгруппу", "createfolder")
        if count == 0 and (key in create or group and _object_types(path).folders):
            return prefix + "object." + name
        results = _export_results(path / "Ext" / "ManagerModule.bsl",
                                  KIND_MODES["ManagerModule"], cfg.app_names_by_mode)
        return _result_in_views(results, key, count, active)
    if kind == prefix + "ref" and count is None:
        return _object_types(path).reference_field(folder, key)
    if kind == prefix + "object" and count is None:
        if key in ("ссылка", "ref"):
            return prefix + "ref." + name
        return _object_types(path).attributes.get(key)
    return None


MANAGER_PROPERTIES = {"BusinessProcesses": frozenset({"точкимаршрута", "routepoints"}),
                      "CalculationRegisters": frozenset({"перерасчеты", "recalculations"})}


def _configuration_node(root: Path):
    path = root / "Configuration.xml"
    if not path.is_file():
        raise ConfigurationError(path, "нет Configuration.xml — это не выгрузка конфигурации")
    xml = _xml_root(path, required=True)
    node = xml if _local(xml) == "Configuration" else _child(xml, "Configuration")
    if node is None:
        raise ConfigurationError(path, "В XML отсутствует элемент Configuration")
    return node


def _adopted(obj) -> bool:
    return obj.findtext("./{*}Properties/{*}ObjectBelonging", "").strip() == "Adopted"


def _is_extension(cfg) -> bool:
    return (cfg.find("./{*}Properties/{*}ObjectBelonging") is not None
            or cfg.find("./{*}Properties/{*}ConfigurationExtensionPurpose") is not None)


def _validate_extensions(extensions: tuple[Path, ...]) -> None:
    for root in extensions:
        if not _is_extension(_configuration_node(root)):
            raise ConfigurationError(root / "Configuration.xml", "ожидалась выгрузка расширения")


def _declared_objects(root: Path, extension: bool, kinds):
    """Дерево Configuration.xml нужно только до открытия ведомости."""
    cfg = _configuration_node(root)
    children = cfg.find("./{*}ChildObjects")
    if children is None or not cfg.get("uuid") or _is_extension(cfg) != extension:
        return None
    declared = {kind: set() for kind in kinds}
    for node in children:
        if (kind := _local(node)) in kinds:
            declared[kind].add((node.text or "").strip().lower())
    return cfg.get("uuid"), declared


def _dump_inventory(root: Path, *, extension: bool) -> dict[str, frozenset[str]]:
    """Сверяем по каждому виду списки конфигурации, ведомости Конфигуратора и каталога."""
    kinds = {family.en: folder for folder, family in FAMILIES.items()}
    config = _declared_objects(root, extension, kinds)
    if config is None or not (root / "ConfigDumpInfo.xml").is_file():
        return {}
    uuid, declared = config
    listed = {kind: set() for kind in kinds}
    config_ids = []
    try:
        # У больших конфигураций в ведомости сотни тысяч записей, включая колонки и формы.
        with (root / "ConfigDumpInfo.xml").open("rb") as stream:
            stack = []
            for event, item in ET.iterparse(stream, events=("start", "end")):
                if event == "start":
                    stack.append(item)
                    continue
                stack.pop()
                if (len(stack) == 2 and _local(item) == "Metadata"
                        and _local(stack[1]) == "ConfigVersions" and _local(stack[0]) == "ConfigDumpInfo"):
                    kind, _, name = item.get("name", "").partition(".")
                    if kind == "Configuration" and name and "." not in name:
                        config_ids.append(item.get("id"))
                    if kind in kinds and name and "." not in name:
                        listed[kind].add(name.lower())
                if stack:
                    # clear() оставляет в родителе пустой узел для каждой записи ведомости.
                    stack[-1].remove(item)
    except ET.ParseError:
        return {}
    if config_ids != [uuid]:
        return {}
    result = {}
    for kind, folder in kinds.items():
        files = frozenset(p.stem.lower() for p in (root / folder).glob("*.xml"))
        if declared[kind] == listed[kind] == files:
            result[folder] = files
    return result


def _with_extensions(complete: dict[str, frozenset[str]], extensions: tuple[Path, ...]) -> dict[str, frozenset[str]]:
    for path in extensions:
        addon = _dump_inventory(path, extension=True)
        # Отсутствие доказано только на пересечении полных видов, имена складываются.
        complete = {folder: names | addon[folder] for folder, names in complete.items() if folder in addon}
    return complete


def runtime_type_index(path: str | Path, *, extensions: Iterable[str | Path] = ()) -> dict[str, frozenset[str]]:
    """Проверенные во внешнем соединении типы из согласованных выгрузок."""
    roots = tuple(Path(p).resolve() for p in extensions)
    _validate_extensions(roots)
    inventory = _with_extensions(_dump_inventory(Path(path), extension=False), roots)
    return {prefix: inventory[folder] for folder, prefixes in EXTERNAL_TYPES.items() if folder in inventory
            for prefix in prefixes}


def metadata_type_error(cfg: Configuration, text: str) -> str | None:
    """Отсутствие файла в неполной выгрузке не доказывает отсутствие типа."""
    key = text.lower()
    error = f"Тип не определен ({text})"
    if invalid_derived_type_name(key):
        return error
    kind, sep, rest = key.partition(".")
    folder = DERIVED_TYPES.get(kind)
    if not sep or folder is None:
        return None
    roots = (cfg.path, *cfg.extensions)
    if any(rest in _metadata_objects(root, folder)[1] for root in roots):
        if kind in ACCOUNTING_EXT_DIMENSIONS and _accounting_without_dimensions(roots, rest):
            return error
        return None
    names = cfg.type_inventory.get(folder)
    return error if names is not None and rest not in names else None


_BALANCE = {"остатки", "balance"}
_TURNOVERS = {"обороты", "turnovers"}
_BALANCE_AND_TURNOVERS = {"остаткииобороты", "balanceandturnovers"}
_ACCUMULATION = _BALANCE | _TURNOVERS | _BALANCE_AND_TURNOVERS


@lru_cache(maxsize=32)
def _query_index(root, family):
    if not (root / "Configuration.xml").is_file():
        return set()
    cfg = _configuration_node(root)
    return {(node.text or "").strip().lower() for node in cfg.findall(f"./{{*}}ChildObjects/{{*}}{family}")}


@lru_cache(maxsize=4)
def _query_common_attributes(root):
    """Общий реквизит может быть включён для отдельных объектов или исключён из автоприменения."""
    # Если файл не выгружен, применение общего реквизита исключить нельзя.
    rules = {key: (True, {}) for key in _query_index(root, "CommonAttribute")}
    for path in (root / "CommonAttributes").glob("*.xml"):
        xml = _xml_root(path)
        props = xml.find("./{*}CommonAttribute/{*}Properties") if xml is not None else None
        if props is None:
            continue
        default = props.findtext("./{*}AutoUse", "").strip() == "Use"
        content = {}
        for item in props.findall("./{*}Content/{*}Item"):
            use = item.findtext("./{*}Use", "").strip()
            if use in ("Use", "DontUse"):
                content[item.findtext("./{*}Metadata", "").strip().lower()] = use == "Use"
        rules[path.stem.lower()] = default, content
    return rules


@lru_cache(maxsize=4)
def _exchange_objects(root):
    """Неполный состав плана не доказывает отсутствие таблицы изменений."""
    plans, _ = _metadata_objects(root, "ExchangePlans")
    if not (root / "Configuration.xml").is_file() or _query_index(root, "ExchangePlan") - plans.keys():
        return None
    objects = set()
    for name in plans.values():
        xml = _xml_root(root / "ExchangePlans" / name / "Ext" / "Content.xml")
        if xml is None:
            return None
        objects.update((node.text or "").strip().lower() for node in xml.findall("./{*}Item/{*}Metadata"))
    return objects


def _resource_suffixes(part, register_type):
    """В виртуальной таблице вместо самого ресурса доступны только производные поля."""
    if part in _BALANCE:
        return ("остаток", "balance")
    suffixes = ("оборот", "turnover")
    if register_type == "Balance":
        suffixes += ("приход", "расход", "receipt", "expense")
    if part in _BALANCE_AND_TURNOVERS:
        suffixes += ("начальныйостаток", "конечныйостаток", "openingbalance", "closingbalance")
    return suffixes


@lru_cache(maxsize=2048)
def _query_fields(root, table, extensions=()):
    """False — отсутствие доказано, None — неизвестная схема или неполная выгрузка."""
    folder = QUERY_FOLDERS.get(table[0])
    if not folder or len(table) not in (2, 3):
        return None
    roots = (root, *extensions)
    objects = _metadata_nodes(roots, folder, table[1])
    if not objects or all(_adopted(obj) for obj in objects):
        return None
    children = []
    for obj in objects:
        items = _child(obj, "ChildObjects")
        if items is None:
            return None
        children.extend(items)
    qualified = f"{FAMILIES[folder].en}.{table[1]}".lower()
    part = table[2] if len(table) == 3 else None
    suffixes = ()
    if part and folder == "AccumulationRegisters":
        if part not in _ACCUMULATION:
            return False if part in QUERY_SLICES else None
        register_type = _metadata_property(objects, "RegisterType")
        if register_type not in ("Balance", "Turnovers"):
            return None
        if part not in _TURNOVERS and register_type == "Turnovers":
            return False
        suffixes = _resource_suffixes(part, register_type)
    elif part and folder == "InformationRegisters":
        if part not in QUERY_SLICES:
            return False if part in _ACCUMULATION else None
        period = _metadata_property(objects, "InformationRegisterPeriodicity")
        if not period:
            return None
        if period == "Nonperiodical":
            return False
    if part and folder in ("Catalogs", "Documents"):
        sections = [el for el in children if _local(el) == "TabularSection"
                    and el.findtext("./{*}Properties/{*}Name", "").strip().lower() == part]
        if not sections:
            if part in ("изменения", "changes"):
                for path in roots:
                    exchanged = _exchange_objects(path)
                    if exchanged is None or qualified in exchanged:
                        return None
            return False
        children = []
        for section in sections:
            columns = _child(section, "ChildObjects")
            if columns is None:
                return None
            children.extend(columns)
        fields = set(QUERY_STANDARD["TabularSection"])
    else:
        fields = set() if suffixes else set(QUERY_STANDARD[folder])
        fields.update(key for path in roots for key, (default, content) in _query_common_attributes(path).items()
                      if content.get(qualified, default))
        fields.update({"представление", "presentation"})
    dims = set()
    balances = set()
    for item in children:
        key = item.findtext("./{*}Properties/{*}Name", "").strip().lower()
        if not key:
            continue
        tag = _local(item)
        if tag == "Attribute" and suffixes:
            # Собственные реквизиты регистра накопления доступны только в записях.
            continue
        if tag == "Resource" and suffixes:
            derived = {key + suffix for suffix in suffixes}
            fields.update(derived)
            if part in _BALANCE:
                balances.update(derived)
        elif tag in ("Attribute", "Dimension", "Resource", "TabularSection"):
            fields.add(key)
            if tag == "Dimension":
                dims.add(key)
    return fields, dims, balances


@lru_cache(maxsize=64)
def _metadata_objects(root: Path, folder: str) -> tuple[dict[str, str], frozenset[str]]:
    objects = {p.stem.lower(): p.stem for p in (root / folder).glob("*.xml")}
    return objects, frozenset(objects)


@lru_cache(maxsize=128)
def _subfolders(parent: Path) -> dict[str, str]:
    return {p.name.lower(): p.name for p in parent.glob("*") if p.is_dir()}


def _metadata_paths(roots: tuple[Path, ...], folder: str, name: str, *, directories=False) -> Iterator[Path]:
    """Пути объектов без суффикса в порядке выгрузок. Каталог без XML годится только для поиска модулей."""
    key = name.lower()
    for root in roots:
        stem = _metadata_objects(root, folder)[0].get(key)
        if stem is None and directories:
            stem = _subfolders(root / folder).get(key)
        if stem:
            yield root / folder / stem


def _metadata_nodes(roots, folder, name):
    """Если хотя бы один XML не читается, состав объекта неизвестен."""
    objects = []
    for path in _metadata_paths(roots, folder, name):
        xml = _xml_root(path.with_suffix(".xml"))
        if xml is None or not len(xml) or _local(xml[0]) != FAMILIES[folder].en:
            return []
        objects.append(xml[0])
    return objects


def _metadata_property(objects, key, *, reference=False):
    # Заимствованный объект может не повторять свойства основы.
    values = {obj.findtext(f"./{{*}}Properties/{{*}}{key}", "").strip() for obj in objects}
    values.discard("")
    if reference:
        values = {value.lower() for value in values}
    return values.pop() if len(values) == 1 else None


@lru_cache(maxsize=256)
def _accounting_without_dimensions(roots: tuple[Path, ...], name: str) -> bool:
    """Тип Субконто недоступен при нулевом максимуме субконто у связанного плана счетов."""
    registers = _metadata_nodes(roots, "AccountingRegisters", name)
    ref = _metadata_property(registers, "ChartOfAccounts", reference=True)
    family, _, plan = (ref or "").partition(".")
    if family != "chartofaccounts" or not plan:
        return False
    charts = _metadata_nodes(roots, "ChartsOfAccounts", plan)
    return _metadata_property(charts, "MaxExtDimensionCount") == "0"


@lru_cache(maxsize=4096)
def _manager_members(path: Path) -> frozenset[str]:
    folder = _GROUPS_BY_NAME.get(path.parent.name.lower(), path.parent.name)
    if folder == "Enums":
        return frozenset(n.lower() for n in _child_names(path.with_suffix(".xml"), ("EnumValue",)))
    if folder in PREDEFINED_FOLDERS:
        return _xml_names(_xml_root(path / "Ext" / "Predefined.xml"))
    return MANAGER_PROPERTIES.get(folder, frozenset())


def metadata_names(cfg: Configuration, root: str, obj: str | None = None) -> frozenset[str] | None:
    """Имена метаданных для Справочники.Имя и Справочники.Имя.Свойство: без obj — объекты коллекции root (ru или en,
    без учёта регистра), с obj — что у его менеджера после точки (предопределённые, значения перечисления, точки
    маршрута, перерасчёты; у остальных — ничего); None — root не коллекция метаданных или объекта нет."""
    folder = METADATA_ROOTS.get(root.lower())
    if folder is None:
        return None
    roots = (cfg.path, *cfg.extensions)
    if obj is None:
        return frozenset.union(*(_metadata_objects(path, folder)[1] for path in roots))
    members = [_manager_members(path) for path in _metadata_paths(roots, folder, obj)]
    return frozenset.union(*members) if members else None


def read_configuration(path: str | Path, *, extensions: Iterable[str | Path] = ()) -> Configuration:
    """Индекс выгрузки. После обновления файлов вызовите read_configuration.cache_clear() и прочитайте заново."""
    return _read_configuration(Path(path).resolve(), tuple(Path(p).resolve() for p in extensions))


@lru_cache(maxsize=4)
def _read_configuration(root: Path, extensions: tuple[Path, ...]) -> Configuration:
    if extensions:
        base = _read_configuration(root, ())
        _validate_extensions(extensions)
        return replace(base, extensions=extensions)
    _configuration_node(root)
    common = {}
    common_names: dict[str, str] = {}
    global_modules = set()
    global_functions: dict[str, str] = {}
    for xml in (root / "CommonModules").glob("*.xml"):
        text = _read(xml)
        flags = _common_properties(text)
        compiled = compiled_modes(flags)
        visible = visible_modes(flags)
        is_global = "Global" in flags
        common[xml.stem.lower()] = (compiled, "" if is_global else visible)
        common_names[xml.stem.lower()] = xml.stem
        if is_global:
            global_modules.add(xml.stem.lower())
            # Вызов через ServerCall доступен по имени неглобального модуля.
            # Глобальный экспорт доступен только в собственной копии модуля в этом виде.
            possible = compiled + extra_common_views(compiled) + UNVERIFIED_COMMON_VIEWS
            for name, modes in _export_methods(_read(root / "CommonModules" / xml.stem / "Ext" / "Module.bsl"),
                                               possible).items():
                global_functions[name] = "".join(k for k in ALL_VIEWS if k in modes or k in global_functions.get(name, ""))
    app = set()
    app_functions: dict[str, str] = {}
    app_var_modes: dict[str, str] = {}
    # Условные экспорты мобильных клиентов проверяем с их собственными символами.
    for f, modes in (("ManagedApplicationModule.bsl", "TWUMA"), ("OrdinaryApplicationModule.bsl", "K"),
                     ("ExternalConnectionModule.bsl", "X")):
        variables, methods = _export_names(_read(root / "Ext" / f), modes)
        for name, available in variables.items():
            app.add(name)
            app_var_modes[name] = "".join(k for k in ALL_VIEWS if k in available or k in app_var_modes.get(name, ""))
        for name, available in methods.items():
            app_functions[name] = "".join(k for k in ALL_VIEWS if k in available or k in app_functions.get(name, ""))
    return Configuration(root, common, frozenset(app), global_functions, app_functions, common_names, app_var_modes,
                         global_modules=frozenset(global_modules))


def clear_configuration_cache() -> None:
    """Сброс всех индексов, зависящих от содержимого выгрузок, включая BSL и метаданные."""
    for cached in (_read_configuration, _common_signatures, _export_results, _metadata_objects, _extension_headers,
                   _subfolders, _replaced_exports,
                   _accounting_without_dimensions, _object_types, _manager_members, _query_fields, _query_index,
                   _query_common_attributes, _exchange_objects):
        cached.cache_clear()


read_configuration.cache_clear = clear_configuration_cache
read_configuration.cache_info = _read_configuration.cache_info
read_configuration.cache_parameters = _read_configuration.cache_parameters


_KINDS_BY_NAME = {kind.lower(): kind for kind in KIND_MODES}
_DIRECT_MODULES = KIND_MODES.keys() - ROOT_MODULES - {"Form", "ServiceModule"}
_FORM_GROUPS = {"Forms", "CommonForms"}
_GROUPS_BY_NAME = {g.lower(): g for g in (*METADATA_FOLDERS.values(), *SERVICE_GROUPS, *_FORM_GROUPS,
                                          "Commands", "CommonCommands", "CommonModules", "SettingsStorages", "Sequences")}


def module_place(stem: str) -> tuple[str, Path] | None:
    """Определяет по имени вид модуля и каталог объекта в выгрузке конфигурации."""
    parts = stem.split(".")
    kind = _KINDS_BY_NAME.get(parts[-1].lower())
    if len(parts) == 1 and kind in ROOT_MODULES:
        return kind, Path(".")
    if len(parts) == 1:
        return "Common", Path("CommonModules") / parts[0]
    # У служебных каталогов восстанавливаем написание выгрузки. Имена объектов оставляем как в исходнике.
    group = _GROUPS_BY_NAME.get(parts[0].lower(), parts[0])
    folder = Path(group) / parts[1]
    if len(parts) == 5 and parts[2].lower() == "forms" and parts[4].lower() == "module":
        return "Form", folder / "Forms" / parts[3]
    if len(parts) == 5 and parts[2].lower() == "commands" and kind == "CommandModule":
        return kind, folder / "Commands" / parts[3]
    if len(parts) == 3 and parts[2].lower() == "module":
        if group in _FORM_GROUPS:
            return "Form", folder
        if group in SERVICE_GROUPS:
            return "ServiceModule", folder
    if len(parts) == 3 and kind in _DIRECT_MODULES:
        return kind, folder
    return None


def module_file_place(path: str | Path) -> tuple[str, Path] | None:
    """Файл модуля выгрузки (Конфигуратор или внешняя обработка, «Выгрузить в файлы») -> (вид, каталог объекта без
    Ext): то же, что module_place по имени модуля, но по пути файла — корень выгрузки не нужен. Каталоги — без учёта
    регистра; None — не модуль выгрузки."""
    p = Path(path)
    parts = [x.lower() for x in p.parts]
    if len(parts) >= 5 and parts[-3:] == ["ext", "form", "module.bsl"]:
        return ("Form", p.parents[2]) if _GROUPS_BY_NAME.get(parts[-5]) in _FORM_GROUPS else None
    if len(parts) < 2 or parts[-2] != "ext":
        return None
    kind = _KINDS_BY_NAME.get(p.stem.lower()) if p.suffix.lower() == ".bsl" else None
    folder = p.parent.parent
    if kind in _DIRECT_MODULES and (len(parts) < 4 or folder.name == ".."):
        folder = folder.resolve()
    group = _GROUPS_BY_NAME.get(folder.parent.name.lower())
    if parts[-1] == "module.bsl":
        if group == "CommonModules":
            return "Common", folder
        return ("ServiceModule", folder) if group in SERVICE_GROUPS else None
    if kind in ROOT_MODULES and group is None:
        return kind, folder
    if kind in _DIRECT_MODULES and group:
        return kind, folder
    if kind == "ObjectModule" and folder.name:
        xml = _xml_root(folder.with_suffix(".xml"))
        if xml is not None and len(xml) and _local(xml[0]) in ("ExternalDataProcessor", "ExternalReport"):
            return kind, folder
    return None


def own_names(family: str) -> frozenset[str]:
    return own_properties().get(family, frozenset())


@lru_cache(maxsize=64)
def family_functions(families: tuple[str, ...]) -> frozenset[str]:
    return frozenset().union(*(platform_context().own.get(f, frozenset()) | MEASURED_OWN_FUNCTIONS.get(f, frozenset())
                               for f in families))


def _manager_methods_only(kind: str, folder: Path) -> bool:
    return kind == "ManagerModule" and folder.parent.name.lower() in {"catalogs", "documents", "informationregisters"}


def _catalog_manager(kind: str, folder: Path) -> bool:
    return kind == "ManagerModule" and folder.parent.name.lower() == "catalogs"


# В справке имя вида дано в единственном числе, в выгрузке — папка из FAMILIES.
_PROPERTY_TYPES = {folder.lower(): family.en for folder, family in FAMILIES.items()}
_PROPERTY_TYPES.update(calculationregisters="CalculationRegister", sequences="Sequence")


def _owner_xml(folder: Path) -> ET.Element | None:
    xml = _xml_root(folder.with_suffix(".xml"))
    if (xml is not None and len(xml) > 0 and _local(xml[0]) == _PROPERTY_TYPES.get(folder.parent.name.lower())
            and not _adopted(xml[0])):
        return xml[0]
    return None


def _owner_names_complete(kind: str, folder: Path) -> bool:
    return kind in ("ObjectModule", "ManagerModule") and _owner_xml(folder) is not None


def module_own(
    kind: str, folder: Path, *, extension: Path | None = None,
) -> tuple[tuple[str, ...], frozenset[str], frozenset[str]]:
    """Собственное модуля выгрузки вида kind (каталог объекта folder) -> (семейства собственных методов справки, имена
    без точки, обработчики платформы). Имена — реквизиты и табличные части объекта, только реквизиты формы (элементы и
    команды — не имена модуля), предопределённые элементы и значения перечисления у менеджера, свойства из справки; у
    набора записей реквизитов нет. Один ответ для module_context (--config) и вида модуля bslcheck по пути выгрузки
    (dump_module_kind)."""
    form = kind == "Form"
    family = KIND_FAMILY.get(kind, "")
    group = folder.parent.name.lower()
    # Например, InformationRegisterRecordManager не является менеджером регистра.
    type_name = _PROPERTY_TYPES.get(group)
    if type_name and family and not form:
        own = own_names(f"{family}:{type_name}{kind.removesuffix('Module')}")
    else:
        own = frozenset() if family == "O" else own_names(family)
    families = (family,) if family else ()
    events = module_events()
    handlers = events.get("G" if kind in ROOT_MODULES else "C" if kind == "CommandModule" else family, frozenset())
    if form:
        form_xml = _xml_root(folder / "Ext" / "Form.xml")
        attributes, main_types = _form_data(form_xml)
        handlers = _form_handlers(form_xml)
        if extension is not None:
            extra = _xml_root(extension / "Ext" / "Form.xml")
            added, extra_types = _form_data(extra)
            attributes |= added
            handlers |= _form_handlers(extra)
            main_types = main_types or extra_types
        own |= attributes
        owner = folder.parent.parent
        catalog = group == "forms" and owner.parent.name.lower() == "catalogs"
        # У формы списка справочника с главным реквизитом DynamicList нет методов объекта.
        # Если тип главного реквизита неизвестен, допускаем вызовы этих методов.
        if group != "commonforms" and not (catalog and main_types == {"dynamiclist"}):
            families += ("O",)
        if any("reportobject" in t for t in main_types):
            families += ("FR",)
            own |= own_names("FR")
        if catalog and f"catalogobject.{owner.name.lower()}" in main_types:
            own |= FORM_CHOICE_MODE
    elif kind == "ObjectModule":
        # Общий справочник O объединяет разные объекты. Для записи нужны подтверждённые имена.
        own |= _object_names(folder.with_suffix(".xml"))
        if extension is not None:
            own |= _object_names(extension.with_suffix(".xml"))
    elif kind == "ManagerModule":
        own |= _manager_members(folder)
        if extension is not None:
            own |= _manager_members(extension)
    elif kind == "ServiceModule":
        # операции веб-сервиса, методы HTTP-сервиса — их вызывает платформа со своими параметрами; у WebSocket-клиента
        # — события его модуля
        handlers = _xml_names(_xml_root(folder.parent / f"{folder.name}.xml"), ("Handler", "ProcedureName"))
        if group == "websocketclients":
            handlers |= events.get("WS", frozenset())
    return families, own, handlers


def _context_names(base, own, modes, this_object):
    return {k: base.get(k, frozenset()) | own | (THIS_OBJECT if this_object is None or k in this_object else frozenset())
            for k in modes}


def dump_module_kind(path: str | Path | None) -> ModuleKind:
    """Контекст bslcheck по пути файла в выгрузке — из того же описателя, что module_context: виды — KIND_MODES (общий
    модуль — по флагам его XML, compiled_modes), директивы делят клиент и сервер в форме и команде (метод без директивы
    — сервер, тело — во всех видах модуля), собственные методы и имена — module_own."""
    place = module_file_place(path) if path is not None else None
    if place is None:
        return UNKNOWN
    kind, folder = place
    if kind == "Common":
        text = _read(folder.parent / f"{folder.name}.xml")
        if not text:
            return UNKNOWN
        flags = _common_properties(text)
        modes = compiled_modes(flags)
        return ModuleKind.for_module(modes, kind, (), frozenset(), split=False, global_common="Global" in flags)
    families, own, _ = module_own(kind, folder)
    manager = _catalog_manager(kind, folder)
    return ModuleKind.for_module(KIND_MODES[kind], kind, families, own, split=kind in DIRECTED_KINDS,
                                 manager_methods_only=_manager_methods_only(kind, folder),
                                 catalog_manager=manager, object_properties_known=kind in KIND_FAMILY,
                                 owner_names_complete=_owner_names_complete(kind, folder))


@cache
def context_kind(name: str) -> ModuleKind:
    """Контекст bslcheck по --context без выгрузки (context.CONTEXT_OPTIONS): у формы и объекта — и собственные имена
    их семейств справки, как у модуля выгрузки (dump_module_kind; реквизитов из XML без выгрузки нет). Иначе
    B018 считал бы свойство формы (Заголовок) локальной переменной."""
    base = CONTEXT_OPTIONS[name]
    return replace(base, attrs=frozenset().union(*(own_names(f) for f in base.own)))


@cache
def standalone_context(name: str, *, common: bool = False) -> ModuleContext:
    """Явный --context без --config. Ограничиваем виды, сохраняя открытый набор имён конфигурации."""
    kind = context_kind(name)
    modes = CONTEXT_MODES[name]
    module_type = "CommandModule" if kind.command else ""
    if common and name in ("server", "client", "extconn"):
        module_type = "Common"
    event_family = {"object": "O", "command": "C"}.get(name)
    shared = platform_functions() if name == "form" else {}
    functions = {k: shared[k] | family_functions(kind.own) for k in modes} if shared else {}
    readable = kind.attrs | FORM_CHOICE_MODE if name == "form" else kind.attrs
    return ModuleContext(modes, names=_context_names({}, readable, modes, kind.this_object_modes), form=name == "form",
                         functions=functions, shared_functions=shared,
                         directed=kind.directives, kind=module_type,
                         event_handlers=module_events()[event_family] if event_family else frozenset(),
                         own_vars=kind.attrs, own_families=kind.own, config_names=kind.attrs,
                         shared_names={}, complete=False)


@dataclass(frozen=True)
class _BaseMethod:
    is_func: bool
    by_value: tuple[bool, ...]
    body: tuple[str, ...] | None


@lru_cache(maxsize=64)
def _extension_headers(path: Path, modes: str, kind: str) -> dict:
    """Сигнатуры базового модуля, включая закрытые методы. Неизвестную проекцию пропускаем."""
    from . import bsl_parser

    if not path.is_file():
        return {}
    text = normalize_newlines(_read(path))
    lines = text.split("\n")
    toks, pre = tokenize(text)
    result = {}
    module = ModuleKind.for_module(modes, kind, (), frozenset(), split=kind in DIRECTED_KINDS)
    for view in module_projections(toks, pre, modes, module) or ():
        try:
            items = bsl_parser.parse_projected(view.toks)
        except bsl_parser.BslError:
            continue
        for mode in view.modes:
            result[mode] = {}
        for m in items:
            if not isinstance(m, bsl_parser.MethodDecl):
                continue
            side = compile_side(m.directives)
            # 1С исключает обе граничные строки целиком, даже когда на них есть операторы.
            body = None
            if m.header_end < m.end:
                body = tuple(s.strip() for s in lines[m.header_end:m.end - 1] if s.strip())
            base = _BaseMethod(m.is_func, tuple(p.by_val for p in m.params), body)
            for mode in method_views(side, view.modes, kind in DIRECTED_KINDS, command=kind == "CommandModule"):
                result[mode][m.name.lower()] = base
    return result


def bsl_module_context(cfg: Configuration, path: Path, *, default_context: str | None = None) -> ModuleContext:
    """Сопоставить BSL расширения с основной выгрузкой по структуре каталогов или плоскому имени."""
    place = module_file_place(path)
    stem = path.stem
    if place:
        kind, folder = place
        if kind == "Common":
            stem = folder.name
        elif kind not in ROOT_MODULES:
            count = 4 if folder.parent.name.lower() in ("forms", "commands") else 2
            stem = ".".join((*folder.parts[-count:], path.stem))
    return module_context(cfg, stem, bsl_path=path, default_context=default_context)


def _module_folders(roots: tuple[Path, ...], kind: str, rel: Path) -> Iterator[Path]:
    """Места модуля в выгрузках. Для первого модуля допустим XML самого владельца без каталога."""
    if not rel.parts:
        yield from roots
        return
    group, name, *child = rel.parts
    paths = _metadata_paths(roots, group, name, directories=True)
    if child:
        for parent in paths:
            found = next(_module_folders((parent,), kind, Path(*child)), None)
            if found is not None:
                yield found
            elif kind == "CommandModule" and child[0] == "Commands" and (owner := _PROPERTY_TYPES.get(group.lower())):
                # У первой команды может быть только запись в ChildObjects владельца.
                names = _child_names(parent.with_suffix(".xml"), ("Command",), owner)
                for actual in names:
                    if actual.lower() == child[1].lower():
                        yield parent / "Commands" / actual
                        break
        return
    family = FAMILIES.get(group)
    if family and kind.removesuffix("Module") in family.suffixes:
        tag = family.en
    elif kind == "CommandModule" and group in ("Commands", "CommonCommands"):
        tag = group[:-1]
    elif kind == "ServiceModule" and group in SERVICE_GROUPS:
        tag = group[:-1]
    elif group == "CalculationRegisters" and kind in ("RecordSetModule", "ManagerModule"):
        tag = "CalculationRegister"
    else:
        tag = None
    for path in paths:
        if path.is_dir():
            yield path
        elif tag:
            xml = _xml_root(path.with_suffix(".xml"))
            if xml is not None and _child(xml, tag) is not None:
                yield path


def _extension_folder(path: Path, kind: str, rel: Path, cfg: Configuration) -> Path | None:
    """Путь BSL указывает на свою выгрузку. Для отдельного файла нужен единственный кандидат."""
    if place := module_file_place(path):
        return place[1].resolve()
    parent = path.resolve().parent
    for root in (parent, *parent.parents):
        if root == cfg.path or root in cfg.extensions:
            return next(_module_folders((root,), kind, rel), root / rel)
    matches = list(_module_folders(cfg.extensions, kind, rel))
    return matches[0] if len(matches) == 1 else None


def _common_owner(cfg: Configuration, stem: str, path: Path | None) -> tuple[Path, str, bool] | None:
    """Флаги проверяемого модуля. Модуль расширения не пополняет глобальные имена основы."""
    key = stem.lower()
    if key in cfg.common:
        folder = cfg.path / "CommonModules" / cfg.common_names.get(key, stem)
        return folder, cfg.common[key][0], key in cfg.global_modules
    owners = list(_metadata_paths(cfg.extensions, "CommonModules", stem))
    if path and len(owners) > 1:
        source = path.resolve()
        owners = [folder for folder in owners if source.is_relative_to(folder.parent.parent)]
    if len(owners) != 1:
        return None
    folder = owners[0]
    xml = _xml_root(folder.with_suffix(".xml"))
    module = _child(xml, "CommonModule") if xml is not None else None
    if module is None or _adopted(module):
        return None
    flags = _enabled_properties(module)
    return folder, compiled_modes(flags), "Global" in flags


def module_context(cfg: Configuration, stem: str, modes: str | None = None, form: bool = False,
                   obj: bool = False, *, default_context: str | None = None, common: bool = False,
                   bsl_path: Path | None = None) -> ModuleContext:
    """Модуль конфигурации по имени файла: виды, в которых 1С его компилирует, и имена в каждом. Модуля в выгрузке
    нет (новый) — default_context задаёт вид как у отдельного файла с --context. Для прежних вызовов Python
    form и obj задают форму и объект, modes ограничивает виды компиляции. Описатель существующего модуля
    всегда берётся из выгрузки. bsl_path указывает на собственный или заимствованный модуль
    расширения. Для первого модуля 1CPP достаточно XML подходящего владельца."""
    functions = cfg.functions_by_mode()
    place = module_place(stem)
    own: frozenset[str] = frozenset()
    own_functions: frozenset[str] = frozenset()
    families: tuple[str, ...] = ()
    handlers: frozenset[str] = frozenset()
    catalog_manager = manager_methods_only = False
    owner_names_complete = False
    is_global = None
    attributes = {}
    assumed = frozenset()
    title = stem
    owner = None
    if place and place[0] == "Common":
        owner = _common_owner(cfg, stem, bsl_path)
        if owner is None:
            place = None
    elif place:
        kind, rel = place
        folder = next(_module_folders((cfg.path,), kind, rel), None)
        # У нового модуля расширения путь только подсказывает вид. При совпадении
        # с явным контекстом сохраняем реквизиты и обработчики его владельца.
        if folder is None and bsl_path is not None and default_context and (
                KIND_MODES[kind] != CONTEXT_MODES[default_context] or (kind == "Form") != (default_context == "form")):
            place = None
    if place is None:
        found_in_dump = False
        default = default_context or ("form" if form else "object" if obj else None)
        fallback = (standalone_context(default, common=common) if default
                    else ModuleContext(ALL_MODES, kind="Common" if common else ""))
        # Прежний obj=True без modes добавляет имена объекта во всех видах.
        kind_modes = modes or (fallback.modes if default_context or form else ALL_MODES)
        form, directed, kind = fallback.form, fallback.directives_split, fallback.kind
        own, families, handlers = fallback.own_vars, fallback.own_families, fallback.event_handlers
        if form:
            assumed = FORM_CHOICE_MODE
        if families:
            own_functions = family_functions(families)
    elif owner is not None:
        found_in_dump = True
        folder, kind_modes, is_global = owner
        form = False
        directed = False
        kind = "Common"
        title = f"общий модуль {stem}"
    else:
        found_in_dump = folder is not None
        extension = None
        if not found_in_dump:
            if bsl_path is None:
                raise ValueError(f"{stem}: в выгрузке {cfg.path} нет {rel.as_posix()}")
            folder = _extension_folder(bsl_path, kind, rel, cfg) or cfg.path / rel
        elif bsl_path is not None and kind in ("ObjectModule", "Form", "ManagerModule"):
            source = _extension_folder(bsl_path, kind, rel, cfg)
            if source is not None and source != folder and (
                    kind != "ObjectModule" or source.with_suffix(".xml").is_file()):
                extension = source
        kind_modes = KIND_MODES[kind]
        form = kind == "Form"
        directed = kind in DIRECTED_KINDS
        if kind == "ObjectModule" and not cfg.extensions and extension is None:
            attributes = _object_types(folder).attributes
        families, own, handlers = module_own(kind, folder, extension=extension)
        owner_names_complete = _owner_names_complete(kind, folder)
        if families and families[0] in ("O", "M", "R", "V") and not (
                kind == "ObjectModule" and folder.parent.name.lower() in ("catalogs", "documents")):
            assumed = own_names(families[0])
        own_functions = family_functions(families)
        manager_methods_only = _manager_methods_only(kind, folder)
        catalog_manager = _catalog_manager(kind, folder)
        title = f"{kind} {rel.as_posix()}"
    # Предполагаемые свойства допускаем при чтении, но не запрещаем из-за них Перем.
    base = cfg.names_by_mode(common=kind == "Common" or directed)
    this_object = this_object_modes(kind, kind_modes, is_global=is_global, catalog_manager=catalog_manager)
    names = _context_names(base, own | assumed, kind_modes, this_object)
    # B018 проверяет также дополнительные проекции. Для записи имён в 1C++
    # сохраняем базовые виды модуля, как у names_by_mode.
    syntax = syntax_modes(kind_modes, kind, directed)
    app_modes = {n: available for n in cfg.app_vars
                 if (available := "".join(k for k in syntax if k in cfg.app_var_modes.get(n, ALL_MODES)))}
    app_vars = frozenset(n for n, available in app_modes.items() if any(k in kind_modes for k in available))
    extension_headers = None
    if found_in_dump and (kind != "Common" or stem.lower() in cfg.common):
        file = {"Common": "Module", "Form": "Form/Module", "ServiceModule": "Module"}.get(kind, kind)
        base_file = folder / "Ext" / (file + ".bsl")
        if kind == "Common" or base_file.is_file():
            extension_headers = partial(_extension_headers, base_file, kind_modes, kind)
    callable_names = {k: functions[k] | own_functions for k in kind_modes}
    config_names = (frozenset(n for n, (_, visible) in cfg.common.items() if visible)
                    | frozenset(n for n in cfg.app_vars if cfg.app_var_modes.get(n, ALL_MODES))
                    | frozenset(n for n, visible in cfg.global_functions.items() if visible)
                    | frozenset(n for n, visible in cfg.app_functions.items() if visible) | own | own_functions)
    return ModuleContext(kind_modes, names, form, title, callable_names, base, functions, config_names, directed, kind,
                         own, app_vars, handlers, app_var_modes=app_modes,
                         script_variant=cfg.script_variant,
                         query_fields=cfg.query_fields,
                         query_sources=cfg.query_sources,
                         server_calls=cfg.server_calls,
                         attribute_types=attributes, metadata_member=partial(metadata_member, cfg),
                         common_result=partial(common_result, cfg),
                         common_methods=partial(common_signatures, cfg),
                         manager_methods_only=manager_methods_only,
                         catalog_manager=catalog_manager, own_families=families, object_properties_known=kind in KIND_FAMILY,
                         owner_names_complete=owner_names_complete,
                         metadata=partial(metadata_names, cfg), type_error=partial(metadata_type_error, cfg),
                         extension_headers=extension_headers, found_in_dump=found_in_dump, global_common=is_global)
