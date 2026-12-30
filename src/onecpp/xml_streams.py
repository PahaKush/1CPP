# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Потоковые объекты XML для строк в памяти."""

import codecs
import re
from dataclasses import dataclass, field
from decimal import Decimal
from io import StringIO
from os.path import commonprefix
from xml.parsers import expat

from . import runtime as rt
from .streams import TextStream, TextWriter

_START = "НачалоЭлемента"
_END = "КонецЭлемента"
_PI = "ИнструкцияОбработки"
_CHUNK = 4096
_ENCODING = re.compile(br"""<\?xml(?=\s)[^?>]*?\sencoding\s*=\s*['"]([a-zA-Z0-9._-]+)['"]""")


def _check_depth(depth):
    if depth > 128:
        raise rt.EmulatorLimit("XML: глубина больше 128 — предел эмулятора")


@dataclass(frozen=True)
class _Node:
    kind: str = "Ничего"
    name: str = ""
    value: str = ""
    attrs: dict | None = None


_OPEN_TAG = re.compile(br"""(?:[^"'>]+|"[^"]*"|'[^']*')*""")
_CLOSE_TAG = re.compile(br"</((?:[A-Za-z_:\x80-\xff][^\s<>]*)?)\s*")


def _position(data, offset):
    line = data.count(b"\n", 0, offset) + 1
    column = len(data[data.rfind(b"\n", 0, offset) + 1:offset].decode()) + 1
    return line, column


def _closing_error(source, opening, index):
    # Expat сообщает байт ошибки в UTF-8. 1С указывает символ после закрывающего тега.
    data = source.encode("utf-8", errors="replace")
    begin = data.rfind(b"</", 0, index + 2)
    if begin < 0 or data.find(b">", begin, index) >= 0:
        return None
    tag = _CLOSE_TAG.match(data, begin)
    end = tag.end()
    name, start = opening
    # 8.3.27 повторно учитывает общий префикс имён в байтах до следующего LF.
    expected = name.encode()
    extra = 0
    if data.find(b"\n", begin, end) < 0 and (tag[1] != expected or tag.end(1) == len(data)):
        extra = len(commonprefix((expected, tag[1])))
    if data.startswith(b">", end):
        end += 1
        line = data.count(b"\n", 0, _OPEN_TAG.match(data, start).end()) + 1
        closing = tag[1].decode() or "unparseable"
        reason = f"Opening and ending tag mismatch: {name} line {line} and {closing}"
    else:
        reason = "expected '>'"
    line, column = _position(data, end)
    return line, column + extra, reason


def _parse_error(error, source, stack, index):
    line, column = error.lineno, error.offset + 1
    reason = "Extra content at the end of the document"
    if not source.lstrip().startswith("<") and source:
        reason = "Document is empty"
    elif error.code not in (expat.errors.codes[expat.errors.XML_ERROR_NO_ELEMENTS],
                            expat.errors.codes[expat.errors.XML_ERROR_JUNK_AFTER_DOC_ELEMENT]) and stack:
        reason = expat.ErrorString(error.code)
        if closing := _closing_error(source, stack[-1], index):
            line, column, reason = closing
    return _diagnostic(line, column, reason)


def _diagnostic(line, column, reason):
    return rt.to_utf16(f"Ошибка разбора XML:  - [{line},{column}]\nФатальная ошибка: \n{reason}\n")


def _utf8_source(data):
    # Без BOM и объявления 1С не угадывает UTF-16 по нулевым байтам, в отличие от Expat.
    if data[1:2] == b"\0":
        reason = "Char 0x0 out of allowed range" if data.startswith(b"<") else "Document is empty"
        raise ValueError(_diagnostic(1, 2, reason))
    try:
        source = data.decode("utf-8")
    except UnicodeDecodeError as error:
        sample = " ".join(f"0x{b:02X}" for b in data[error.start:error.start + 4])
        reason = f"Input is not proper UTF-8, indicate encoding !\nBytes: {sample}"
        raise ValueError(_diagnostic(*_position(data, error.start), reason)) from None
    rt.check_length(rt.utf16_length(source), "ЧтениеXML")
    return source


def _events(source):
    if isinstance(source, bytes):
        source = _utf8_source(source)
    parser = expat.ParserCreate()
    stack = []
    pending = []
    text = StringIO()
    count = 0

    def emit(node):
        nonlocal count
        count += 1
        rt.check_collection_work(count, "ЧтениеXML")
        pending.append(node)

    def characters(value):
        # Expat сводит CR и CRLF к LF, а 1С сохраняет их в тексте и CDATA.
        if value == "\n":
            raw = parser.GetInputContext()
            if raw and raw.startswith(b"\r"):
                value = "\r\n" if raw.startswith(b"\r\n") else "\r"
        text.write(value)

    def flush():
        if text.tell():
            value = text.getvalue()
            text.seek(0)
            text.truncate()
            if value.strip(" \t\r\n"):
                emit(_Node("Текст", "#text", rt.to_utf16(value)))

    def start(name, attrs):
        nonlocal count
        flush()
        _check_depth(len(stack) + 1)
        count += len(attrs)
        rt.check_collection_work(count, "ЧтениеXML")
        if ":" in name or "xmlns" in attrs or any(":" in key for key in attrs):
            raise rt.EmulatorLimit("ЧтениеXML: пространства имён не поддерживаются")
        stack.append((name, parser.CurrentByteIndex))
        emit(_Node(_START, rt.to_utf16(name), attrs={rt.to_utf16(k): rt.to_utf16(v) for k, v in attrs.items()}))

    def end(name):
        flush()
        stack.pop()
        emit(_Node(_END, rt.to_utf16(name)))

    def instruction(name, value):
        flush()
        emit(_Node(_PI, rt.to_utf16(name), rt.to_utf16(value)))

    def reject_dtd(*args):
        raise rt.EmulatorLimit("ЧтениеXML: DTD и внешние сущности не поддерживаются")

    parser.StartDoctypeDeclHandler = parser.ExternalEntityRefHandler = reject_dtd
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = characters
    parser.CommentHandler = lambda _: flush()
    parser.ProcessingInstructionHandler = instruction
    try:
        # В очереди только события текущей порции. Текст может пересекать её границу.
        for pos in range(0, len(source), _CHUNK):
            parser.Parse(source[pos:pos + _CHUNK], False)
            yield from pending
            pending.clear()
        parser.Parse("", True)
        # Expat может отложить разбор длинного тега до конца ввода.
        yield from pending
    except expat.ExpatError as exc:
        raise ValueError(_parse_error(exc, source, stack, parser.ErrorByteIndex)) from None
    except UnicodeError:
        raise ValueError("Недопустимый символ XML") from None
    finally:
        parser.StartElementHandler = None
        parser.CharacterDataHandler = None


class XMLReader(TextStream):
    TYPE = "ЧтениеXML"
    READ_ONLY = ("Имя", "ЛокальноеИмя", "Значение", "ИмеетИмя", "ИмеетЗначение", "ТипУзла")

    @staticmethod
    def _check_settings(key, settings):
        for index, value in enumerate(settings, 2):
            if value is not None:
                raise rt._context_error(key, reason=rt.parameter_reason(index))

    def open_options(self, key, args):
        from .file_io import codec

        self._check_settings(key, args[1:3])
        value = args[3] if len(args) > 3 else None
        if value is not None and not isinstance(value, str):
            # У потока 8.3.27 указывает параметр 2 при передаче перечисления кодировки.
            enum = isinstance(value, rt.EnumValue) and value.enum == "КодировкаТекста"
            index = 2 if key == "ОткрытьПоток" and enum else 4
            raise rt._context_error(key, reason=rt.parameter_reason(index))
        return (codec(value) if value else None), False

    def load_source(self, key, data, encoding):
        from .file_io import codec

        if not encoding and data.startswith((codecs.BOM_UTF16_LE, b"<\x00?\x00")):
            encoding = "utf-16-le"
        data = data.removeprefix(codecs.BOM_UTF8)
        # У однобайтной разметки 1С учитывает объявление и после BOM UTF-8.
        if not encoding and (match := _ENCODING.match(data)):
            encoding = codec(match[1].decode("ascii"))
            if encoding == "utf-16-le":
                encoding = "utf-8"
        if encoding and encoding != "utf-8":
            super().load_source(key, data, encoding)
        else:
            self._reset(_events(data))

    def __init__(self):
        self._reset(None)

    def _reset(self, events):
        self.events = events
        self.node = _Node()
        self.names = ()

    def property_value(self, key):
        node = self.node
        if key == "ТипУзла":
            return rt.ENUM_VALUES["ТипУзлаXML"][node.kind]
        if key in ("Имя", "ЛокальноеИмя"):
            return node.name
        if key == "Значение":
            return node.value
        if key == "ИмеетИмя":
            return node.kind in (_START, _END, _PI)
        if key == "ИмеетЗначение":
            return node.kind in ("Текст", _PI)
        return super().property_value(key)

    def set_text(self, key, value, *settings):
        self._check_settings(key, settings)
        self._reset(_events(rt.from_utf16(self.source(key, value))))

    def process(self, key, args):
        if key == "Закрыть":
            self._reset(None)
        elif key == "Прочитать":
            return self._read(key)
        elif key == "Пропустить":
            self._skip(key)
        elif key == "КоличествоАтрибутов":
            # 1С возвращает максимальное беззнаковое 32-битное число до открытия.
            return Decimal(len(self.names) if self.events is not None else 0xFFFFFFFF)
        elif key in ("ИмяАтрибута", "ПолучитьАтрибут", "ЗначениеАтрибута") and len(args) == 1:
            name = args[0]
            if key == "ИмяАтрибута" or not isinstance(name, str):
                index = rt._method_int32(name, key, parameter=1)
                if not 0 <= index < len(self.names):
                    return None
                name = self.names[index]
            return name if key == "ИмяАтрибута" else (self.node.attrs or {}).get(name)
        else:
            return super().process(key, args)

    def _skip(self, key):
        if self.node.kind == "Ничего":
            while self._read(key):
                pass
        elif self.node.kind == _END:
            while self._read(key) and self.node.kind not in (_START, _END):
                pass
        else:
            depth = 1
            while depth and self._read(key):
                depth += (self.node.kind == _START) - (self.node.kind == _END)

    def _read(self, key):
        if self.events is None:
            return False
        try:
            node = next(self.events, None)
        except ValueError as exc:
            self.names = ()
            self.node = _Node(name="#document" if self.node.kind == _START else "")
            raise rt._context_error(key, reason=str(exc)) from None
        if node is None and self.node.kind == "Ничего":
            return False
        self.node = node or _Node()
        self.names = tuple(self.node.attrs or ())
        return node is not None


_DECLARATION = '<?xml version="1.0"?>'
_TEXT_ESCAPE = {"&": "&amp;", "<": "&lt;", ">": "&gt;"}
_ATTR_ESCAPE = {**_TEXT_ESCAPE, '"': "&quot;"}
_INVALID = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _escape(value, table):
    size = rt.utf16_length(value) + sum(value.count(ch) * (len(s) - 1) for ch, s in table.items())
    rt.check_length(size, "ЗаписьXML")
    for ch, s in table.items():
        value = value.replace(ch, s)
    return value


@dataclass
class _Element:
    name: str
    attrs: set | None = field(default_factory=set)  # None после закрытия открывающего тега
    indent_end: bool = False


class XMLWriter(TextWriter):
    TYPE = "ЗаписьXML"
    unopened = "Не установлен приемник XML"

    def open(self, key, args):
        super().open(key, args)
        label = args[1] if len(args) > 1 else None
        self.label = label if isinstance(label, str) else {
            "utf-8": "UTF-8", "utf-16-le": "UTF-16LE", "cp1251": "cp-1251", "cp866": "cp-866",
        }[self.encoding]

    def before_open(self, key, label=None):
        if label is not None and not isinstance(label, str):
            raise rt._context_error(key, reason=rt.parameter_reason(1))
        if self.parts is not None:
            raise rt._context_error(key, reason="Операция не может быть выполнена в процессе записи")

    def start(self, label=None):
        self.label = label
        super().start()
        self.root_started = self.duplicate = False

    def finish(self):
        if self.stack and self.stack[-1].attrs is not None:
            self.append(">")

    @staticmethod
    def _validate(key, args):
        for i, value in enumerate(args, 1):
            if not isinstance(value, str):
                raise rt._context_error(key, reason=rt.parameter_reason(i))
            rt.check_length(rt.utf16_length(value), key)
            if _INVALID.search(rt.from_utf16(value)):
                raise rt.EmulatorLimit("ЗаписьXML: недопустимый символ XML")
        if key in ("ЗаписатьНачалоЭлемента", "ЗаписатьАтрибут"):
            name = args[0]
            if ":" in name or (key == "ЗаписатьАтрибут" and name == "xmlns"):
                raise rt.EmulatorLimit("ЗаписьXML: пространства имён не поддерживаются")
            if not re.fullmatch(r"[^\W\d][\w.-]*", name):
                raise rt._context_error(key, reason="Недопустимое имя XML")

    def write(self, key, args):
        if key == "ЗаписатьОбъявлениеXML" and not self.parts:
            if self.label:
                self.append(f'<?xml version="1.0" encoding="{self.label}"?>')
            else:
                self.append(_DECLARATION)
            return
        if key not in ("ЗаписатьОбъявлениеXML", "ЗаписатьНачалоЭлемента", "ЗаписатьКонецЭлемента",
                       "ЗаписатьАтрибут", "ЗаписатьТекст", "ЗаписатьСекциюCDATA", "ЗаписатьКомментарий"):
            return super().write(key, args)
        if len(args) > (2 if key == "ЗаписатьАтрибут" else 1):
            return super().write(key, args)
        self._validate(key, args)
        if self.duplicate:
            if key == "ЗаписатьТекст":
                return
            raise rt._context_error(key, reason="Ошибочный порядок записи XML")
        top = self.stack[-1] if self.stack else None
        pending = top is not None and top.attrs is not None
        prefix = ">" if pending else ""
        newline = "\r\n" if self.encoding else "\n"
        indent = newline + "\t" * len(self.stack) if self.parts else ""
        if key == "ЗаписатьНачалоЭлемента" and (top or not self.root_started):
            _check_depth(len(self.stack) + 1)
            self.append(prefix + indent + "<" + args[0])
            self.stack.append(_Element(args[0]))
            self.root_started = True
        elif key == "ЗаписатьАтрибут" and pending:
            name = args[0]
            if name in top.attrs:
                self.duplicate = True
                raise rt._context_error(key, reason="Дублирование атрибута")
            self.append(f' {name}="{_escape(args[1], _ATTR_ESCAPE)}"')
            top.attrs.add(name)
            return
        elif key == "ЗаписатьКонецЭлемента" and top:
            pad = indent[:-1] if top.indent_end else ""
            self.append("/>" if pending else f"{pad}</{top.name}>")
            self.stack.pop()
            return
        elif key == "ЗаписатьТекст" and top:
            if not args[0]:
                return
            self.append(prefix + _escape(args[0], _TEXT_ESCAPE))
        elif key == "ЗаписатьСекциюCDATA" and top:
            if "]]>" in args[0]:
                raise rt.EmulatorLimit("ЗаписьXML: разделитель внутри CDATA")
            self.append(prefix + (indent if pending or top.indent_end else "") + f"<![CDATA[{args[0]}]]>")
        elif key == "ЗаписатьКомментарий":
            if "--" in args[0] or args[0].endswith("-"):
                raise rt.EmulatorLimit("ЗаписьXML: недопустимый комментарий")
            self.append(prefix + indent + f"<!--{args[0]}-->")
        else:
            raise rt._context_error(key, reason="Ошибочный порядок записи XML")
        if top:
            top.attrs = None
            top.indent_end = key in ("ЗаписатьНачалоЭлемента", "ЗаписатьКомментарий")
