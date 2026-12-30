# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Файлы одной ВМ. Имена в пространстве ВМ всегда относительные."""

from __future__ import annotations

import re
from contextvars import ContextVar
from dataclasses import dataclass
from fnmatch import fnmatchcase

from .runtime_base import EmulatorLimit, OneCError

TEMP = "Temp"
_DEVICE = re.compile(r"(?:con|prn|aux|nul|conin\$|conout\$|(?:com|lpt)[0-9¹²³])", re.I)


def path_name(path: str) -> str:
    if not isinstance(path, str) or not path or path.startswith(("/", "\\")) or len(path) > 1024:
        raise EmulatorLimit("Ожидается относительный путь ВМ длиной до 1024 символов")
    parts = []
    for part in path.replace("/", "\\").split("\\"):
        if part in ("", "."):
            continue
        if (len(part) > 255 or part.endswith((" ", ".")) or _DEVICE.fullmatch(part.split(".")[0].rstrip())
                or re.search(r'[\x00-\x1f<>:"|?*\ud800-\udfff]', part)):
            raise EmulatorLimit("Недопустимый компонент пути ВМ")
        parts.append(part)
    if len(parts) > 64:
        raise EmulatorLimit("Слишком глубокий путь ВМ")
    return "\\".join(parts)


@dataclass(frozen=True)
class Limits:
    entries: int = 1024
    file_bytes: int = 8 * 1024 * 1024
    total_bytes: int = 32 * 1024 * 1024
    handles: int = 64

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.entries, self.file_bytes, self.total_bytes, self.handles)):
            raise ValueError("Ожидаются положительные целые пределы хранилища")


DEFAULT_LIMITS = Limits()


class Lease:
    """Регистрация ресурса до закрытия или прерывания сеанса."""

    def __init__(self, store, name, writing):
        self.store = store
        self.name = name
        self.writing = writing

    @property
    def closed(self):
        return self not in self.store._open

    def close(self):
        self.store._open.pop(self, None)


class MemoryFiles:
    """Каталог представлен None, файл — неизменяемым снимком байтов."""

    def __init__(self, *, limits: Limits = DEFAULT_LIMITS):
        self.limits = limits
        self._entries = {"": ("", None), TEMP.lower(): (TEMP, None)}
        self._open: dict[Lease, tuple[int, int]] = {}
        self._number = 0

    @property
    def open_count(self):
        return len(self._open)

    def close_all(self):
        """Прервать работу с открытыми ресурсами, сохранив уже записанные файлы."""
        self._open.clear()

    def abort(self):
        self.close_all()

    def check_closed(self):
        if self._open:
            line, col = next(iter(self._open.values()))
            raise OneCError(f"Остались открытые ресурсы ВМ: {self.open_count}", line, col=col)

    def finish(self):
        try:
            self.check_closed()
        finally:
            self.close_all()

    def _check_write(self, name):
        if any(r.name == name.lower() for r in self._open):
            raise OneCError(f"Файл занят: {name}")

    def _apply(self, changes, *, remove=None):
        result = self._entries.copy()
        if remove:
            self._check_write(remove)
            del result[remove.lower()]
        for name, data in changes.items():
            self._check_write(name)
            if data is not None and len(data) > self.limits.file_bytes:
                raise EmulatorLimit("Превышен размер файла ВМ")
            result[name.lower()] = (name, data)
        if len(result) - 2 > self.limits.entries:
            raise EmulatorLimit("Слишком много файлов и каталогов ВМ")
        if sum(len(data) for _, data in result.values() if data) > self.limits.total_bytes:
            raise EmulatorLimit("Превышен общий объём файлов ВМ")
        self._entries = result

    def kind(self, path):
        item = self._entries.get(path_name(path).lower())
        return None if item is None else "dir" if item[1] is None else "file"

    def mkdir(self, path):
        name = path_name(path)
        changes = {}
        parent = ""
        for part in name.split("\\"):
            parent = (parent + "\\" if parent else "") + part
            found = self._entries.get(parent.lower())
            if found is None:
                changes[parent] = None
            elif found[1] is not None:
                raise OneCError(f"Ожидался каталог: {parent}")
            else:
                parent = found[0]
        self._apply(changes)

    def _target(self, path):
        name = path_name(path)
        parent, _, base = name.rpartition("\\")
        folder, data = self._entries.get(parent.lower(), (None, None))
        if folder is None or data is not None:
            raise OneCError(f"Каталог не найден: {parent}")
        if name.lower() in self._entries:
            name, data = self._entries[name.lower()]
            if data is None:
                raise OneCError(f"Ожидался файл: {name}")
            return name
        return (folder + "\\" if folder else "") + base

    def read(self, path):
        name = path_name(path)
        item = self._entries.get(name.lower())
        if item is None or item[1] is None:
            raise OneCError(f"Файл не найден: {name}")
        if any(r.name == name.lower() and r.writing for r in self._open):
            raise OneCError(f"Файл занят: {name}")
        return item[1]

    def write(self, path, data: bytes):
        if not isinstance(data, bytes):
            raise TypeError("Ожидаются байты")
        self._apply({self._target(path): data})

    def copy(self, source, target, *, move=False):
        data = self.read(source)
        name = path_name(source)
        self._apply({self._target(target): data}, remove=name if move else None)

    def acquire(self, path=None, *, writing=False):
        if self.open_count >= self.limits.handles:
            raise EmulatorLimit("Слишком много открытых ресурсов ВМ")
        name = None
        if path is not None:
            if writing:
                name = self._target(path)
                self._check_write(name)
            else:
                self.read(path)
                name = path_name(path)
        lease = Lease(self, name.lower() if name else None, writing)
        vm = active_vm.get(None)
        frame = vm.frames[-1] if vm and vm.files is self and vm.frames else None
        self._open[lease] = (frame.line, frame.col) if frame else (0, 0)
        return lease

    def _reserved(self):
        return {r.name for r in self._open if r.name is not None}

    @staticmethod
    def _matching(keys, path, mask, recursive):
        root = path_name(path).lower()
        if not isinstance(mask, str) or len(mask) > 255 or any(c in mask for c in "/\\:[]"):
            raise EmulatorLimit("Ожидается маска имени файла ВМ с * и ?")
        prefix = root + "\\" if root else ""
        pattern = "*" if mask == "*.*" else mask.lower()
        return {key for key in keys
                if key.startswith(prefix) and key != root and (recursive or "\\" not in key[len(prefix):])
                and fnmatchcase(key.rpartition("\\")[2], pattern)}

    def find(self, path, mask="*", recursive=False):
        if mask is None:
            entry = self._entries.get(path_name(path).lower())
            return [entry[0]] if entry else []
        keys = self._matching(self._entries, path, mask, recursive)
        return [self._entries[key][0] for key in sorted(keys)]

    def remove(self, path, mask=None):
        # Открытый писатель уже занимает путь, хотя файла до закрытия может не быть.
        paths = self._entries.keys() | self._reserved()
        names = {path_name(path).lower()} if mask is None else self._matching(paths, path, mask, False)
        if names.intersection(("", TEMP.lower())):
            raise EmulatorLimit("Удаление служебного каталога ВМ запрещено")
        prefixes = tuple(name + "\\" for name in names)
        keys = {key for key in paths if key in names or key.startswith(prefixes)}
        for key in keys:
            self._check_write(key)
        for key in keys:
            del self._entries[key]

    def temporary(self, extension=""):
        reserved = self._reserved()
        while True:
            self._number += 1
            name = f"{TEMP}\\tmp{self._number:08d}" + ("." + extension if extension else "")
            if "\\" in extension or "/" in extension:
                raise EmulatorLimit("Ожидается расширение файла")
            if not self.kind(name) and name.lower() not in reserved:
                return name


active_vm = ContextVar("onecpp_vm")


def current_files() -> MemoryFiles:
    try:
        return active_vm.get().files
    except LookupError:
        raise EmulatorLimit("Для файлов требуется окружение ВМ") from None
