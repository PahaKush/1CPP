# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Явный интерфейс внешних объектов ВМ. Имена в модуле не открывают атрибуты Python."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from . import runtime as rt
from .platform_data import TypeMembers, platform_context


def _names(name, alias):
    for spelling in (name, alias) if alias else (name,):
        if not isinstance(spelling, str) or not rt.type_name_like(spelling) or "." in spelling:
            raise ValueError(f"Недопустимое имя внешнего интерфейса {spelling!r}")
        yield spelling.lower()


def _arity(handler, *, method=False):
    if (not callable(handler) or inspect.iscoroutinefunction(handler)
            or inspect.iscoroutinefunction(handler.__call__)):
        raise TypeError("Нужен синхронный обработчик. Для ожидания верните обещание ВМ")
    params = list(inspect.signature(handler).parameters.values())
    if any(p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params):
        raise TypeError("Внешний интерфейс допускает только позиционные параметры")
    if method:
        if not params:
            raise TypeError("Первый параметр метода принимает объект")
        params = params[1:]
    return sum(p.default is p.empty for p in params), len(params)


@dataclass(frozen=True)
class Method:
    """Обработчик получает объект и аргументы BSL по значению."""

    handler: Callable
    alias: str = ""
    procedure: bool = False
    arity: tuple[int, int] = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "arity", _arity(self.handler, method=True))


@dataclass(frozen=True, eq=False)
class ExternalType:
    """Неизменяемое описание доступных методов для экземпляров одного типа."""

    name: str
    methods: Mapping[str, Method]
    alias: str = ""
    factory: Callable | None = None
    names: frozenset[str] = field(init=False)
    type_value: rt.TypeValue = field(init=False, repr=False)
    members: TypeMembers = field(init=False, repr=False)
    constructor_arity: tuple[int, int] | None = field(init=False)

    def __post_init__(self):
        names = frozenset(_names(self.name, self.alias))
        methods = {}
        signatures = {}
        for name, method in self.methods.items():
            if not isinstance(method, Method):
                raise TypeError(f"{name}: ожидалось описание Method")
            for key in _names(name, method.alias):
                if key in methods:
                    raise ValueError(f"Повторное имя метода {key}")
                methods[key] = method
                signatures[key] = (name, *method.arity, not method.procedure)
        members = TypeMembers(self.name, names, MappingProxyType(signatures), MappingProxyType({}))
        object.__setattr__(self, "members", members)
        object.__setattr__(self, "type_value", rt.TypeValue(self.name, self.name))
        object.__setattr__(self, "constructor_arity", _arity(self.factory) if self.factory is not None else None)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "methods", MappingProxyType(methods))

    def wrap(self, instance) -> rt.PlatformObject:
        return ExternalObject(self, instance)

    def constructor_error(self, count: int | None) -> str | None:
        if self.constructor_arity is None:
            return f"Конструктор не обнаружен ({self.name})"
        low, high = self.constructor_arity
        if count is not None and not low <= count <= high:
            reason = "Недостаточно" if count < low else "Слишком много"
            return f"{reason} фактических параметров конструктора ({self.name})"
        return None

    def create(self, args):
        if message := self.constructor_error(len(args)):
            raise rt.OneCError(message)
        return self.wrap(self.factory(*_arguments(args)))


def service_index(services, absent):
    index = {}
    types = platform_context().types
    for service in services:
        if not isinstance(service, ExternalType):
            raise TypeError("В services ожидаются описания ExternalType")
        for key in sorted(service.names):
            if key in index or key in rt.TYPES_BY_NAME or key in absent:
                raise ValueError(f"Конфликт имён внешнего типа {key}")
            if key in types and types[key][0].lower() != service.name.lower():
                raise ValueError(f"Имя {key} принадлежит типу {types[key][0]}")
            index[key] = service
    return index


def _arguments(args):
    return [rt.from_utf16(v) if isinstance(v, str) else v for v in args]


class ExternalObject(rt.PlatformObject):
    def __init__(self, spec, instance):
        self.TYPE = spec.name
        self.TYPE_VALUE = spec.type_value
        self.spec = spec
        self.instance = instance

    def call(self, name, args, as_func):
        method = self.spec.methods.get(name.lower())
        if method is None:
            return super().call(name, args, as_func)
        rt.check_method_args(name, args, as_func, *method.arity, not method.procedure)
        result = method.handler(self.instance, *_arguments(args))
        if not method.procedure:
            return rt.to_vm(result)
