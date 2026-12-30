# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Объекты HTTP в памяти ВМ. Сетевых соединений не открывают."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal

from . import runtime as rt
from .binary_streams import MemoryStream
from .clock import timeout_ms
from .file_io import codec, decode, encode
from .storage import DEFAULT_LIMITS, active_vm, current_files
from .streams import PlatformMethods
from .values import BinaryData


class HTTPMismatch(rt.EmulatorLimit):
    """Расхождение со сценарием нельзя перехватить обработчиком прикладной ошибки."""


@dataclass(frozen=True)
class _Step:
    method: str
    host: str
    port: int
    path: str
    headers: tuple[tuple[str, str], ...]
    body: bytes | None
    status: int
    response_headers: tuple[tuple[str, str], ...]
    response_body: bytes
    delay_ms: int

    def deliver(self, timed_out):
        if timed_out:
            raise rt.OneCError("Истекло время ожидания HTTP")
        return Response(self.status, self.response_headers, self.response_body)


def _fields(data, required, optional):
    if not isinstance(data, dict):
        raise ValueError("ожидается объект")
    for key in required:
        if key not in data:
            raise ValueError(f"нет поля {key}")
    for key in data:
        if key not in required and key not in optional:
            raise ValueError(f"неизвестное поле {key}")


def _headers(data):
    headers = data.get("headers", {})
    if not isinstance(headers, dict):
        raise ValueError("headers должен быть объектом")
    names = set()
    for key, value in headers.items():
        if not isinstance(key, str) or not key or not isinstance(value, str) or any(c in key + value for c in "\r\n"):
            raise ValueError("ожидаются строковые имена и значения заголовков без переносов")
        if key.lower() in names:
            raise ValueError("повторное имя заголовка")
        names.add(key.lower())
    return tuple(headers.items())


def _body(data):
    if "body" not in data:
        return None
    value = data["body"]
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, bytes):
        return value
    raise ValueError("body должен быть строкой или последовательностью байтов")


def _step(data):
    _fields(data, ("method", "host", "path", "response"), ("headers", "body", "port", "delay_ms"))
    reply = data["response"]
    _fields(reply, ("status",), ("headers", "body"))
    for name in ("method", "host", "path"):
        if not isinstance(data[name], str) or not data[name].strip():
            raise ValueError(f"{name} должен быть непустой строкой")
    port, status = data.get("port", 80), reply["status"]
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("ожидается port от 1 до 65535")
    if type(status) is not int or not 100 <= status <= 599:
        raise ValueError("ожидается status от 100 до 599")
    delay = data.get("delay_ms", 0)
    if type(delay) is not int or delay < 0:
        raise ValueError("delay_ms должен быть целым неотрицательным числом")
    return _Step(data["method"].upper(), data["host"].lower(), port, data["path"], _headers(data), _body(data),
                 status, _headers(reply), _body(reply) or b"", delay)


class HTTPScenario:
    """Описание последовательности обменов. У каждой ВМ своя позиция."""

    def __init__(self, steps):
        if not isinstance(steps, (list, tuple)):
            raise ValueError("Сценарий HTTP должен быть массивом")
        prepared = []
        for number, item in enumerate(steps, 1):
            try:
                prepared.append(_step(item))
            except ValueError as exc:
                raise ValueError(f"Сценарий HTTP, шаг {number}: {exc}") from None
        self._steps = tuple(prepared)

    @classmethod
    def load(cls, path):
        def unique(pairs):
            fields = dict(pairs)
            if len(fields) != len(pairs):
                raise ValueError("Повторное поле в сценарии HTTP")
            return fields

        with open(path, "rb") as stream:
            data = stream.read(DEFAULT_LIMITS.file_bytes + 1)
        if len(data) > DEFAULT_LIMITS.file_bytes:
            raise ValueError("Превышен размер файла сценария HTTP")
        try:
            return cls(json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique))
        except RecursionError:
            raise ValueError("Слишком глубокая вложенность сценария HTTP") from None

    def start(self):
        return _Session(self._steps)


class _Session:
    def __init__(self, steps):
        self.steps = steps
        self.position = 0

    def verify(self):
        if self.position < len(self.steps):
            raise HTTPMismatch(f"Не выполнен шаг HTTP {self.position + 1} из {len(self.steps)}")

    def take(self, connection, method, request):
        label = f"HTTP, шаг {self.position + 1}"
        if self.position >= len(self.steps):
            raise HTTPMismatch(f"{label}: неожиданный запрос")
        step = self.steps[self.position]
        for field, expected, actual in (
            ("метод", step.method, rt.from_utf16(method).upper()),
            ("сервер", step.host, rt.from_utf16(connection.host).lower()),
            ("порт", step.port, connection.port),
            ("адрес ресурса", step.path, rt.from_utf16(request.address)),
        ):
            if actual != expected:
                raise HTTPMismatch(f"{label}: не совпадает {field}")
        headers = {}
        for key, value in request.headers.data.values():
            if not isinstance(key, str) or not isinstance(value, str):
                raise HTTPMismatch(f"{label}: ожидаются строковые имена и значения заголовков")
            name = rt.from_utf16(key).lower()
            if name in headers:
                raise HTTPMismatch(f"{label}: повторное имя заголовка")
            headers[name] = rt.from_utf16(value)
        for key, value in step.headers:
            if headers.get(key.lower()) != value:
                raise HTTPMismatch(f"{label}: не совпадает заголовок {key}")
        if step.body is not None and step.body != request.body:
            raise HTTPMismatch(f"{label}: не совпадает тело запроса")
        self.position += 1
        return step


def _size(data):
    if len(data) > current_files().limits.file_bytes:
        raise rt.EmulatorLimit("Превышен размер тела HTTP")
    return data


class _Message(PlatformMethods):
    def __init__(self, headers):
        self.headers = headers
        self.charset = None

    def property_value(self, key):
        if key == "Заголовки":
            return self.headers
        return super().property_value(key)

    def invoke(self, key, args):
        if key == "ПолучитьИмяФайлаТела":
            return None
        if key == "ПолучитьТелоКакДвоичныеДанные":
            return BinaryData(bytes(self.body)) if self.body is not None else None
        if key == "ПолучитьТелоКакСтроку":
            if self.body is None:
                return None
            charset = args[0] if args and args[0] not in (None, "") else self.charset
            if charset == "":
                raise rt._context_error(key, reason="Ошибка преобразования символов")
            return decode(self.body, codec(charset), errors="replace")
        return super().invoke(key, args)


@dataclass
class _RequestBody:
    data: bytes | bytearray
    offset: int = 0


class _RequestStream(MemoryStream):
    """Потоки одного тела делят место чтения и записи, но ведут свои счётчики позиции."""

    TYPE = "Поток"

    def __init__(self, content):
        super().__init__()
        self.content = content
        self.data = content.data
        content.offset = 0

    def _offset(self):
        return self.content.offset

    def _advance(self, count):
        self.content.offset += count
        super()._advance(count)

    def write(self, data):
        if isinstance(self.data, bytes):
            self.check()
            raise rt._context_error("Записать")
        super().write(data)

    def invoke(self, key, args):
        if key == "УстановитьРазмер" and isinstance(self.data, bytes):
            self.check()
            raise rt._context_error(key)
        result = super().invoke(key, args)
        if key in ("Перейти", "УстановитьРазмер"):
            self.content.offset = self.pos
        elif key == "Закрыть":
            self.content = None
        return result


class Request(_Message):
    TYPE = "HTTPЗапрос"
    WRITABLE = ("АдресРесурса", "Заголовки")

    def __init__(self, address="", headers=None):
        if not isinstance(address, str) or headers is not None and not isinstance(headers, rt.Map):
            raise rt.OneCError("Ошибка при вызове конструктора (HTTPЗапрос)")
        super().__init__(headers if headers is not None else rt.Map())
        self.address = address
        self.content = None

    @property
    def body(self):
        return self.content.data if self.content is not None else None

    def property_value(self, key):
        if key == "АдресРесурса":
            return self.address
        return super().property_value(key)

    def write_property(self, key, value):
        if key == "АдресРесурса":
            self.address = rt.present(value)
        elif key == "Заголовки" and isinstance(value, rt.Map):
            self.headers = value
        else:
            super().write_property(key, value)

    def invoke(self, key, args):
        if key == "УстановитьТелоИзСтроки":
            text, encoding, mark = (args + [None, None])[:3]
            if mark is not None and (not isinstance(mark, rt.EnumValue) or mark.enum != "ИспользованиеByteOrderMark"):
                raise rt._context_error(key, reason=rt.parameter_reason(3))
            # В режиме Авто только строка «UTF-16» требует BOM, даже «UTF16» означает UTF-16LE.
            if mark is None or mark.name == "Авто":
                bom = isinstance(encoding, str) and encoding.lower() == "utf-16"
            else:
                bom = mark.name == "Использовать"
            data = encode(text, codec(None if encoding == "" else encoding), bom=bom)
            self.content = _RequestBody(bytearray(data))
        elif key == "УстановитьТелоИзДвоичныхДанных":
            if not isinstance(args[0], BinaryData):
                raise rt._context_error(key, reason=rt.parameter_reason(1))
            self.content = _RequestBody(_size(args[0].data))
        elif key == "ПолучитьТелоКакПоток":
            content = self.content or _RequestBody(bytearray())
            stream = _RequestStream(content)
            self.content = content
            return stream
        else:
            if self.content and key in ("ПолучитьТелоКакСтроку", "ПолучитьТелоКакДвоичныеДанные"):
                self.content.offset = len(self.content.data)
            return super().invoke(key, args)


class Response(_Message):
    TYPE = "HTTPОтвет"
    FILL_TYPE_NAME = ""  # В причине ошибки ЗаполнитьЗначенияСвойств 1С оставляет имя пустым.
    READ_ONLY = ("КодСостояния", "Заголовки")

    def __init__(self, status, headers, body):
        super().__init__(rt.Map())
        self.body = _size(body)
        self.status = Decimal(status)
        for key, value in headers:
            k = rt.to_utf16(key)
            self.headers.data[rt.map_key(k)] = [k, rt.to_utf16(value)]
            if key.lower() == "content-type":
                # 1С различает отсутствующее значение charset= и явно пустое charset="".
                for option in value.rstrip().split(";")[1:]:
                    field, sep, charset = option.partition("=")
                    if sep and field.lstrip() == "charset" and charset:
                        self.charset = charset.strip().strip('"').strip()

    def invoke(self, key, args):
        if key == "ПолучитьТелоКакПоток":
            return MemoryStream(self.body)
        return super().invoke(key, args)

    def property_value(self, key):
        if key == "КодСостояния":
            return self.status
        return super().property_value(key)


_METHODS = {"Получить": "GET", "Записать": "PUT", "ОтправитьДляОбработки": "POST", "Изменить": "PATCH",
            "ПолучитьЗаголовки": "HEAD", "Удалить": "DELETE"}


class _Proxy(PlatformMethods):
    """Объект по умолчанию у соединения. Настройка прокси в ВМ недоступна."""

    TYPE = "ИнтернетПрокси"
    FILL_TYPE_NAME = ""
    _DEFAULTS = {"Пользователь": "", "Пароль": "", "НеИспользоватьПроксиДляЛокальныхАдресов": False}
    WRITABLE = tuple(_DEFAULTS)
    READ_ONLY = ("НеИспользоватьПроксиДляАдресов",)
    FILL_ALIASES = {
        alias.lower(): name
        for name, en in (("Пользователь", "User"), ("Пароль", "Password"),
                         ("НеИспользоватьПроксиДляЛокальныхАдресов", "BypassProxyOnLocal"),
                         ("НеИспользоватьПроксиДляАдресов", "BypassProxyOnAddresses"))
        for alias in (name, en)
    }

    def property_value(self, key):
        if key in self._DEFAULTS:
            return self._DEFAULTS[key]
        return super().property_value(key)

    def write_property(self, key, value):
        raise rt.EmulatorLimit("Настройка прокси в ВМ не поддерживается")

    def call(self, name, args, as_func):
        raise rt.EmulatorLimit("Прокси в ВМ не поддерживается")


class Connection(PlatformMethods):
    TYPE = "HTTPСоединение"
    READ_ONLY = ("Сервер", "Порт", "Пользователь", "Пароль", "Таймаут", "Защищенное",
                 "ИспользоватьАутентификациюОС", "Прокси", "ЗащищенноеСоединение")
    _PARAMETERS = (
        ("Строка",), ("Число",), ("Строка",), ("Строка",), ("ИнтернетПрокси",), ("Число",),
        ("Булево", "ЗащищенноеСоединениеOpenSSL", "ЗащищенноеСоединениеКриптоПро"), ("Булево",),
    )

    def __init__(self, host, port=None, user=None, password=None, proxy=None, timeout=None, secure=None, os_auth=None):
        for i, value in enumerate((host, port, user, password, proxy, timeout, secure, os_auth)):
            if i and value is None:
                continue
            if rt.type_name(value) not in self._PARAMETERS[i]:
                raise rt.OneCError("Ошибка при вызове конструктора (HTTPСоединение)",
                                   cause=rt.ErrorInfo(rt.parameter_reason(i + 1)))
        if proxy is not None or (secure is not None and secure is not False) or os_auth is True:
            raise rt.EmulatorLimit("Прокси, защищённое соединение и аутентификация ОС в ВМ не поддерживаются")
        self.host = host
        self.port = 80 if port is None else rt.int32(port)
        self.timeout = Decimal(0) if timeout is None else timeout
        self.user = user or ""
        self.password = password or ""
        self.proxy = _Proxy()

    def property_value(self, key):
        return {"Сервер": self.host, "Порт": Decimal(self.port), "Пользователь": self.user,
                "Пароль": self.password, "Таймаут": self.timeout, "Защищенное": False,
                "ИспользоватьАутентификациюОС": False, "Прокси": self.proxy, "ЗащищенноеСоединение": None}[key]

    def invoke(self, key, args):
        sync = key.removesuffix("Асинх")
        if sync == "ВызватьHTTPМетод":
            method, request, *target = args
            if not isinstance(method, str):
                raise rt._context_error(key, reason=rt.parameter_reason(1))
            if not method.strip():
                raise rt._context_error(key, reason=rt.parameter_reason(1, invalid=True))
        else:
            if sync not in _METHODS:
                return super().invoke(key, args)
            method = _METHODS[sync]
            request, *target = args
        if not isinstance(request, Request):
            raise rt._context_error(key, reason=rt.parameter_reason(2 if sync == "ВызватьHTTPМетод" else 1))
        if target and target[0] is not None:
            raise rt.EmulatorLimit("Запись ответа HTTP в файл не поддерживается")
        vm = active_vm.get()
        if vm.http is None:
            raise rt.EmulatorLimit("Для отправки запроса нужен сценарий HTTP. Сеть в ВМ отключена")
        step = vm.http.take(self, method, request)
        deadline = timeout_ms(self.timeout)
        timed_out = 0 < deadline < step.delay_ms
        delay = int(deadline) if timed_out else step.delay_ms
        if sync != key:
            return vm._queue.defer(key, lambda: step.deliver(timed_out), delay_ms=delay)
        if delay:
            vm._queue.advance(delay)
        return step.deliver(timed_out)


def construct(name, args):
    if name == Request.TYPE and len(args) <= 2:
        return Request(*args)
    if name == Connection.TYPE and 1 <= len(args) <= 8:
        if len(args) == 6 and isinstance(args[5], bool):
            # В короткой форме шестой аргумент Булево задаёт защищённое соединение.
            return Connection(*args[:5], secure=args[5])
        return Connection(*args)
    raise rt.OneCError(f"Конструктор не обнаружен ({name})")
