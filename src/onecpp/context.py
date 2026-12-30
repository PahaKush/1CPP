# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Вид модуля 1С — один описатель для компилятора, анализатора, транслятора и bslcheck."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from .ast_utils import compile_side, directive_key
from .preproc import CONTEXTS, guard_active

# Виды компиляции -> имена в таблице истинности препроцессора.
COMPILATION_VIEWS = {
    "T": "ТонкийКлиент", "W": "ВебКлиент", "S": "Сервер", "X": "ВнешнееСоединение",
    "K": "ТолстыйКлиентОбычноеПриложение", "U": "ТолстыйКлиентУправляемоеПриложение",
    "M": "МобильныйКлиент", "A": "МобильноеПриложениеКлиент",
    "B": "МобильноеПриложениеСервер", "J": "МобильныйАвтономныйСервер",
}
VIEW_SYMBOLS = {mode: CONTEXTS[name] for mode, name in COMPILATION_VIEWS.items()}
# Только в синтаксических проекциях формы и команды U делится на клиент (c) и сервер (s).
U_SIDES = "cs"
FORM_VIEW_SYMBOLS = {
    **VIEW_SYMBOLS, "K": VIEW_SYMBOLS["K"] - {"Клиент", "НаКлиенте"},
    "c": VIEW_SYMBOLS["U"] - {"Сервер", "НаСервере"},
    "s": VIEW_SYMBOLS["U"] - {"Клиент", "НаКлиенте"},
}
COMMAND_VIEW_SYMBOLS = {
    **VIEW_SYMBOLS, "K": VIEW_SYMBOLS["K"] - {"НаКлиенте"},
    "c": VIEW_SYMBOLS["U"] - {"НаСервере"}, "s": VIEW_SYMBOLS["U"] - {"НаКлиенте"},
}
# В бесконтекстном методе сохраняется вид приложения, но нет стороны контекста формы.
SHARED_VIEW_SYMBOLS = {k: s - {"НаКлиенте", "НаСервере"} if k in "TWKSUMAB" else s
                       for k, s in VIEW_SYMBOLS.items()}
SHARED_VIEW_SYMBOLS.update(dict.fromkeys(U_SIDES, SHARED_VIEW_SYMBOLS["U"]))
ALL_VIEWS = "".join(COMPILATION_VIEWS)
CLIENT_VIEWS = frozenset(k for k, symbols in VIEW_SYMBOLS.items() if "НаКлиенте" in symbols)
SERVER_VIEWS = frozenset(k for k, symbols in VIEW_SYMBOLS.items() if "НаСервере" in symbols)
FORM_SERVER_VIEWS = SERVER_VIEWS - CLIENT_VIEWS - {"X"}
FORM_CLIENT_SIDES = (CLIENT_VIEWS - {"K"}) | {"c"}
FORM_SERVER_SIDES = FORM_SERVER_VIEWS | {"K", "U", "s"}
_CHECK_NAMES = {
    "T": "тонкий клиент", "W": "веб-клиент", "S": "сервер", "X": "внешнее соединение",
    "K": "толстый клиент (обычное приложение)",
}
CHECK_MODES = {k: (COMPILATION_VIEWS[k], name) for k, name in _CHECK_NAMES.items()}
ALL_MODES = "".join(CHECK_MODES)  # TWSXK
EXTRA_VIEWS = "".join(k for k in ALL_VIEWS if k not in ALL_MODES)
BSL_CONTEXTS = ALL_MODES.replace("W", "")  # доступность имён справки, без веб-клиента
DIRECTED_KINDS = frozenset({"Form", "CommandModule"})  # виды модуля выгрузки, где директивы делят клиент и сервер
ROOT_MODULES = frozenset({"SessionModule", "ManagedApplicationModule", "OrdinaryApplicationModule",
                          "ExternalConnectionModule"})
_COMMON_EXTRA_SOURCES = {"U": "STW", "M": "TW", "A": "TW", "B": "S"}
UNVERIFIED_COMMON_VIEWS = "".join(k for k in EXTRA_VIEWS if k not in _COMMON_EXTRA_SOURCES)


def missing_exports(caller, exported) -> str:
    """Виды вызывающего модуля, в которых заведомо нет экспорта."""
    return ", ".join(label for k, (_, label) in CHECK_MODES.items() if k in caller and k not in exported)


def this_object_modes(kind: str, modes: str, *, is_global: bool | None = None,
                      catalog_manager: bool = False) -> str | None:
    if kind == "Common" and is_global is not None:
        return "TWK" if not is_global and "T" in modes else ""
    if kind in ROOT_MODULES or catalog_manager:
        return ""
    if kind == "CommandModule":
        return "TW"
    return None


def extra_common_views(modes: str) -> str:
    """Дополнительная локальная компиляция общего модуля по подтверждённым флагам.

    В исходной маске S означает флаг «Сервер», TW — «Клиент (управляемое приложение)».
    Матрица 1С 8.3.27 проверена на глобальных и неглобальных модулях, включая «Вызов сервера».
    """
    return "".join(k for k, required in _COMMON_EXTRA_SOURCES.items() if any(c in modes for c in required))


def directed_syntax_modes(modes: str) -> str:
    """Виды разбора формы или команды поверх видов проверки имён."""
    extra = ("UMA" if "T" in modes or "W" in modes else "") + ("B" if "S" in modes else "")
    return modes + "".join(k for k in extra if k not in modes)


def syntax_modes(modes: str, kind: str, split: bool) -> str:
    """Виды разбора до разделения управляемого толстого клиента на стороны."""
    if split:
        return directed_syntax_modes(modes)
    if kind == "Common":
        return modes + "".join(k for k in extra_common_views(modes) if k not in modes)
    return modes


def bsl_contexts(modes: str) -> str:
    """Виды компиляции (буквы CHECK_MODES) -> контексты bslcheck (без веб-клиента)."""
    return "".join(c for c in BSL_CONTEXTS if c in modes)


@dataclass(frozen=True)
class ModuleKind:
    """Контекст модуля для bslcheck."""
    contexts: str | None       # где компилируется код модуля вне методов с директивой; None — неизвестно
    directives: bool = False    # действуют ли &НаКлиенте/&НаСервере
    default_method: str | None = None  # контекст метода без директивы (форма — сервер)
    own: tuple[str, ...] = ()  # семейства собственных методов справки (вызов без точки): F, O, FR…
    attrs: frozenset = frozenset()  # собственные имена модуля из выгрузки (configuration.module_own): имя без точки —
                                    # они, а не глобальный контекст (реквизит ТипШтрихкода справочника)
    common: bool = False       # общий модуль: только методы, без Перем и тела (B015)
    modes: str | None = None   # виды синтаксической проверки, включая дополнительные виды
    command: bool = False      # модуль команды: директивы как у формы, только методы как у общего модуля
    catalog_manager: bool = False
    object_module: bool = False
    object_properties_known: bool = False  # свойства в списке подтверждены для данного объекта
    manager_methods_only: bool = False
    this_object_modes: str | None = None  # доступность ЭтотОбъект вне собственных свойств, None — неизвестна
    owner_names_complete: bool = False  # XML владельца подтверждает отсутствие реквизита

    @property
    def methods_only(self) -> bool:
        return self.common or self.command or self.manager_methods_only

    @property
    def measured_values(self) -> bool:
        """Для общих модулей, форм и команд доступность чтения сверена с /CheckModules."""
        return self.common or self.directives

    @property
    def checks_absent_values(self) -> bool:
        return self.measured_values or self.owner_names_complete

    def forbids_async(self, mode: str, side: str | None) -> bool:
        """Проверка заголовка Асинх в одном активном виде (W319 и B007)."""
        if not self.directives:
            return (mode in ("S", "X") or self.common and mode == "B") and side in (None, "насервере")
        if mode not in FORM_SERVER_VIEWS:
            return False
        if self.command:
            return side in (None, "насервере", "наклиентенасервере")
        return side not in ("наклиенте", "наклиентенасервере")

    def view_symbols(self, annotations=()):
        return view_symbols(self.directives, self.command, compile_side(annotations))

    def projection_modes(self, modes: str) -> str:
        return modes.replace("U", U_SIDES) if self.directives else modes

    def variable_views(self, side: str | None, modes: str) -> str:
        """Активные виды Перем модуля. Вне формы объявление подчиняется тем же директивам, что и метод."""
        if not self.directives and (self.modes is not None or self.contexts is not None):
            return method_views(side, modes, False)
        return module_var_views(side, modes, form_declaration=self.directives and not self.command)

    @property
    def methods_location(self) -> str:
        if self.manager_methods_only:
            return "модуле менеджера"
        return "модуле команды" if self.command else "общем модуле"

    @classmethod
    def for_module(cls, modes: str, kind: str, own: tuple[str, ...], attrs: frozenset[str], *,
                   split: bool, catalog_manager: bool = False, object_properties_known: bool = False,
                   manager_methods_only: bool = False, global_common: bool | None = None,
                   owner_names_complete: bool = False) -> ModuleKind:
        """Из описания модуля выгрузки или явного контекста в режимы синтаксической проверки BSL."""
        syntax = syntax_modes(modes, kind, split)
        return cls(bsl_contexts(modes) or None, split, "S" if split else None, own, attrs,
                   common=kind == "Common", modes=syntax, command=kind == "CommandModule",
                   catalog_manager=catalog_manager, object_module=kind == "ObjectModule",
                   object_properties_known=object_properties_known, owner_names_complete=owner_names_complete,
                   manager_methods_only=manager_methods_only,
                   this_object_modes=this_object_modes(kind, modes, is_global=global_common, catalog_manager=catalog_manager))


UNKNOWN = ModuleKind(None)
# --context у bslcheck и onecpp check: вид модуля без выгрузки; у E100/E101 с --config — виды компиляции модуля,
# которого в выгрузке нет (новый модуль). Виды формы, объекта и команды — как в configuration.KIND_MODES.
CONTEXT_MODES = {"server": "S", "client": "TW", "extconn": "X", "form": "TWKS", "object": "SXK", "command": "TWKS"}
CONTEXT_OPTIONS = {
    name: ModuleKind.for_module(modes, "CommandModule" if name == "command" else "",
                                {"form": ("F",), "object": ("O",)}.get(name, ()),
                                frozenset(), split=name in ("form", "command"))
    for name, modes in CONTEXT_MODES.items()
}


@dataclass(frozen=True)
class ModuleContext:
    """Что о модуле известно из конфигурации (onecpp.configuration): виды, в которых 1С его компилирует (буквы
    CHECK_MODES), имена конфигурации в каждом виде (общие модули — по флагам, Перем … Экспорт модулей приложения,
    реквизиты и собственные свойства объекта или формы, предопределённые элементы менеджера) и модуль ли это формы.
    С ним чтение до присваивания и вызов несуществующей функции — ошибки компиляции, как в 1С: имён, которых
    анализатор не знает, не остаётся. functions — имена вызовов без точки по видам: платформа, экспорт глобальных
    общих модулей и приложения, собственные методы формы или объекта."""
    modes: str
    names: dict = field(default_factory=dict)  # буква вида -> frozenset имён (нижний регистр)
    form: bool = False
    title: str = ""  # модуль в конфигурации — для сообщений
    functions: dict = field(default_factory=dict)  # буква вида -> frozenset имён вызовов (нижний регистр)
    shared_names: dict | None = None  # общие имена без собственных свойств формы/объекта; None — names
    shared_functions: dict | None = None  # общие вызовы без собственных методов формы/объекта; None — functions
    config_names: frozenset[str] = frozenset()  # имена конфигурации и собственные — для B005/B006, без платформы
    directed: bool | None = None  # директивы делят клиент/сервер: форма и команда; None — как form
    kind: str = ""  # вид модуля из выгрузки или явно заданный при проверке
    # Реквизит ТипШтрихкода может совпадать с именем системного перечисления и входить
    # одновременно в names и shared_names. Записываемые внешние имена учитываем отдельно.
    own_vars: frozenset[str] = frozenset()  # реквизиты, табличные части, собственные свойства формы или объекта
    app_vars: frozenset[str] = frozenset()  # Перем … Экспорт модулей приложения и внешнего соединения
    # Свои методы, которые вызывает платформа, с её сигнатурой (W305 о параметрах молчит): события вида модуля из
    # справки (ПередЗаписью, ОбработкаКоманды) и обработчики из Form.xml формы — событий формы и элементов, команд
    event_handlers: frozenset[str] = frozenset()
    # Модуль.Метод(…) с выгрузкой: имя общего модуля -> {метод: варианты сигнатуры} (configuration.common_signatures);
    # None — модуля нет или выгрузки нет
    common_methods: Callable[[str], dict | None] | None = field(default=None, compare=False)
    # Справочники.Имя и Справочники.Имя.Свойство с выгрузкой: (коллекция, объект или None) -> имена (configuration.metadata_names)
    metadata: Callable[..., frozenset | None] | None = field(default=None, compare=False)
    # Тип("СправочникСсылка.Имя") и Новый("Вид.Имя") с выгрузкой: текст ошибки 1С или None.
    type_error: Callable[[str], str | None] | None = field(default=None, compare=False)
    catalog_manager: bool = False
    own_families: tuple[str, ...] = ()  # семейства собственных методов с учётом главного реквизита формы
    complete: bool = True  # без выгрузки известны виды, но отсутствие внешнего имени не доказано
    object_properties_known: bool = False  # свойства в списке подтверждены для данного объекта
    extension_headers: Callable[[], dict] | None = field(default=None, compare=False, repr=False)

    app_var_modes: dict[str, str] = field(default_factory=dict)
    script_variant: str | None = None
    query_fields: Callable | None = field(default=None, compare=False, repr=False)
    query_sources: Callable | None = field(default=None, compare=False, repr=False)
    server_calls: frozenset[str] = frozenset()  # виды доступности в пределах этого модуля

    manager_methods_only: bool = False

    attribute_types: dict[str, str] = field(default_factory=dict, compare=False, repr=False)
    metadata_member: Callable[[str, str, int | None, str], str | None] | None = field(default=None, compare=False, repr=False)
    common_result: Callable[[str, str, int, str], str | None] | None = field(default=None, compare=False, repr=False)
    found_in_dump: bool = False
    inferred_form: bool = False  # у нового файла директивы есть и в форме, и в команде
    global_common: bool | None = None
    owner_names_complete: bool = False

    @property
    def directives_split(self) -> bool:
        """Делят ли директивы клиент и сервер: форма и модуль команды — да, общий модуль — нет."""
        return self.directed if self.directed is not None else self.form

    @property
    def is_command(self) -> bool:
        return self.kind == "CommandModule"

    @property
    def confirmed_form(self) -> bool:
        return self.form and not self.inferred_form

    def view_symbols(self, method=None):
        side = directive_key(method.directive) if method and method.directive else None
        return view_symbols(self.directives_split, self.is_command, side)

    def active_views(self, method=None):
        """Препроцессор заголовка и тела видит один набор символов для каждой директивы."""
        symbols = self.view_symbols(method)
        return [(k, symbols[k]) for k in self.modes
                if method is None or not method.preproc or guard_active(method.preproc, symbols[k])]

    @property
    def outer_names(self) -> frozenset[str]:
        """Записываемые имена снаружи модуля: собственные (own_vars) и Перем … Экспорт приложения (app_vars) — запись в
        них не создаёт свою переменную (onecpp.symbols). Не они: общие модули и свойства платформы (запись — ошибка
        выполнения, а не общая переменная) и перечисления платформы — локальная переменная с таким именем (HTTPМетод,
        ИспользованиеПолнотекстовогоПоиска) своя, и W302/W304 на ней настоящие."""
        return self.own_vars | self.app_vars

    def own_for(self, m) -> frozenset[str]:
        """Собственные имена, доступные в методе без префикса, без экспортов приложения."""
        if self.form and m and m.directive and directive_key(m.directive) in NO_CONTEXT_DIRECTIVES:
            return frozenset()
        return self.own_vars

    def outer_for(self, m) -> frozenset[str]:
        """Собственные реквизиты и экспортные переменные приложения в активных видах метода."""
        if m is None:
            return self.outer_names
        own = self.own_for(m)
        if not self.app_vars and not self.app_var_modes:
            return own
        views = method_views(m.directive, self.modes, self.directives_split, command=self.is_command)
        active = {k for k, _ in self.active_views(m) if k in views}
        return own | self.app_vars_for(active)

    def app_vars_for(self, active: set[str]) -> frozenset[str]:
        """Экспортные переменные приложения, доступные хотя бы в одном из видов тела."""
        if not self.app_var_modes:
            return self.app_vars
        # Обе стороны формы и команды используют один модуль приложения в U.
        if not active.isdisjoint(U_SIDES):
            active = active | {"U"}
        return frozenset(n for n, modes in self.app_var_modes.items() if not active.isdisjoint(modes))

    @property
    def known_names(self) -> frozenset[str]:
        """Все имена конфигурации во всех видах — транслятор не перекрывает их своей Перем (BSLTranspiler.outer_names)."""
        return frozenset().union(*self.names.values())

    def module_kind(self) -> ModuleKind:
        return ModuleKind.for_module(self.modes, self.kind, self.own_families, self.own_vars,
                                     split=self.directives_split, catalog_manager=self.catalog_manager,
                                     object_properties_known=self.object_properties_known,
                                     owner_names_complete=self.owner_names_complete,
                                     manager_methods_only=self.manager_methods_only, global_common=self.global_common)

    def syntax_context(self) -> ModuleContext:
        """Проекции для объявлений и сигнатур. Имена конфигурации проверяются в исходных видах."""
        kind = self.module_kind()
        modes = kind.projection_modes(kind.modes)
        return self if modes == self.modes else replace(self, modes=modes)


FORM_ONLY_DIRECTIVES = frozenset({"насерверебезконтекста", "наклиентенасерверебезконтекста", "наклиентенасервере"})
NO_CONTEXT_DIRECTIVES = FORM_ONLY_DIRECTIVES - {"наклиентенасервере"}
DEFAULT_METHOD_DIRECTIVES = {"T": "наклиенте", "S": "насервере", "TS": "наклиентенасервере"}


def view_symbols(split: bool, command: bool, side: str | None) -> dict[str, frozenset[str]]:
    if command:
        return COMMAND_VIEW_SYMBOLS
    if not split:
        return VIEW_SYMBOLS
    return SHARED_VIEW_SYMBOLS if side in NO_CONTEXT_DIRECTIVES else FORM_VIEW_SYMBOLS


def inferred_directed_views(method, *, command=False):
    """Без выгрузки сохраняем полные имена видов и разделяем стороны U в форме и команде."""
    kind = CONTEXT_OPTIONS["command" if command else "form"]
    modes = kind.projection_modes(ALL_VIEWS.replace("X", ""))
    side = directive_key(method.directive) if method and method.directive else None
    if method is not None:
        modes = method_views(side, modes, True, command=command)
    symbols = view_symbols(True, command, side)
    for k in modes:
        if method and method.preproc and not guard_active(method.preproc, symbols[k]):
            continue
        if k in U_SIDES:
            name = COMPILATION_VIEWS["U"] + (" (клиент)" if k == "c" else " (сервер)")
        else:
            name = COMPILATION_VIEWS[k]
        yield name, symbols[k]


def directive_compiled(directive: str | None, client: bool, server: bool, split: bool) -> bool:
    side = directive_key(directive) if directive else ("насервере" if split else None)
    if side is None:
        return True
    if not split and side in FORM_ONLY_DIRECTIVES:
        return False
    if side == "наклиентенасервере":
        return True
    on_client = side in ("наклиенте", "наклиентенасерверебезконтекста")
    on_server = side != "наклиенте"
    return on_client and client or on_server and server


def header_scopes(sides: dict[str, str | None], kind: ModuleKind) -> set[tuple[str, bool]]:
    """Имя занимает место в активных видах метода. Параметры проверяются и в остальных."""
    if not (kind.directives or kind.common):
        return {(k, False) for k in sides}
    return {(k, (k in FORM_CLIENT_SIDES or k in "Ks") and side in NO_CONTEXT_DIRECTIVES)
            for k, side in sides.items()
            if not (kind.directives and not kind.command and side == "наклиентенасервере")
            and method_views(side, k, kind.directives, command=kind.command)}


# Клиенты серверного заголовка при вызове из формы с контекстом и без него.
# В мобильном приложении только вызов с контекстом использует МобильноеПриложениеСервер.
FORM_REMOTE_CLIENTS = {"S": ("TWcM", "TWcMA"), "B": ("A", "")}
COMMAND_REMOTE_CLIENTS = {"S": ("TWcMA", "")}


def remote_clients(command: bool) -> dict[str, tuple[str, str]]:
    """У команды все клиенты видят один и тот же заголовок без символов сервера."""
    return COMMAND_REMOTE_CLIENTS if command else FORM_REMOTE_CLIENTS


def remote_symbols(command: bool, server: str = "S") -> frozenset[str]:
    """При поиске заголовка с клиента 1С задаёт только вид сервера, у команды и он отсутствует."""
    return frozenset() if command else frozenset({COMPILATION_VIEWS[server]})


def server_header_visible(side: str | None, *, command: bool) -> bool:
    return side == "насервере" or not command and side == "насерверебезконтекста"


SHARED_HEADER_SYMBOLS = frozenset({"Клиент"})
SHARED_HEADER = "наклиентенасерверебезконтекста"


def header_conflicts(headers, *, command: bool, shared):
    """Клиент видит заголовки сервера и отдельную проекцию с одним символом Клиент."""
    server = {}
    if not command:
        for name, node in shared:
            server.setdefault(name, []).append((SHARED_HEADER, node))
    for name, mode, side, node in headers:
        if mode == "S" and server_header_visible(side, command=command):
            server.setdefault(name, []).append((side, node))
    for name, mode, side, node in headers:
        if mode in "TW":
            for other_side, other in server.get(name, ()):
                if side == "наклиенте" or side == SHARED_HEADER and other_side == "насерверебезконтекста":
                    yield node, mode, other


def form_directive(previous: str | None, side: str, mode: str) -> str:
    """Если после препроцессора соседствуют клиентская и серверная директивы, 1С видит оба заголовка."""
    if mode in "TWS" and {previous, side} == {"наклиенте", "насервере"}:
        return "насервере" if mode == "S" else "наклиенте"
    return side


def method_views(directive: str | None, modes: str, split: bool, *, command: bool = False) -> str:
    """Виды компиляции тела. Параметры заголовка формы и команды проверяются во всех видах модуля."""
    if directive is None and not split:
        return modes
    server = FORM_SERVER_SIDES if split else SERVER_VIEWS
    clients = FORM_CLIENT_SIDES if split else CLIENT_VIEWS
    side = directive_key(directive) if directive else None
    if command and side in NO_CONTEXT_DIRECTIVES:
        return ""
    if split:
        if not command and side == "наклиентенасервере":
            modes = "".join(k for k in modes if k not in U_SIDES)
        modes = "".join(k for k in modes if k in clients or k in server)
    return "".join(k for k in modes if directive_compiled(side, k in clients, k in server, split))


def module_var_views(side: str | None, modes: str, *, form_declaration: bool = False) -> str:
    """Виды объявления Перем формы/команды по стороне, указанной в директиве или по умолчанию."""
    # 1С принимает такое объявление в форме, но не включает имя в контекст ни одной стороны.
    if form_declaration and side == "наклиентенасервере":
        return ""
    # В K при проверке объявлений формы доступна серверная Перем.
    if side in ("T", "наклиенте"):
        allowed = FORM_CLIENT_SIDES if form_declaration else CLIENT_VIEWS
    elif side in ("S", "насервере", "насерверебезконтекста"):
        allowed = FORM_SERVER_SIDES if form_declaration else FORM_SERVER_VIEWS
    else:
        return modes
    return "".join(k for k in modes if k in allowed)


def form_module(module) -> bool:
    """Вид модуля неизвестен: у методов или Перем есть директивы компиляции (&НаКлиенте…) — признак формы."""
    return any(m.directive for m in module.methods) or any(v.directive for v in module.variables)


def helper_directive(module, context: ModuleContext | None, form: bool | None) -> str | None:
    """Помощники исполняются на стороне вызова. Без описателя сохраняем выбор формы при подготовке."""
    if context is not None and context.is_command:
        return "&НаКлиентеНаСервере"
    if form is None:
        form = context.form if context is not None else form_module(module)
    return "&НаКлиентеНаСервереБезКонтекста" if form else None


def directives_split(module, context: ModuleContext | None) -> bool:
    """Разделяют ли директивы клиент и сервер: с конфигурацией — по её описателю, без неё — по директивам модуля."""
    return context.directives_split if context is not None else form_module(module)
