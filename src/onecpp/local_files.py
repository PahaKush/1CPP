# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Явный обмен со снимком одного локального каталога."""

from __future__ import annotations

import os
import stat
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4

from .runtime_base import EmulatorLimit
from .storage import DEFAULT_LIMITS, TEMP, MemoryFiles, path_name


def _incomplete_restore(error, failures):
    detail = "\n".join(failures)
    message = f"{error}\nНе удалось полностью восстановить каталог ВМ:\n{detail}"
    return EmulatorLimit(message) if isinstance(error, EmulatorLimit) else OSError(message)


def _windows_handle(path, directory):
    import ctypes
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    create = api.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    info = api.GetFileInformationByHandleEx
    info.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    close = api.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    # OPEN_REPARSE_POINT, для каталога также BACKUP_SEMANTICS. Без FILE_SHARE_DELETE
    # открытые компоненты пути нельзя переименовать до окончания работы.
    handle = create(str(path), 0x80 if directory else 0x80000000, 3 if directory else 1,
                    None, 3, 0x00200000 | (0x02000000 if directory else 0), None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        attrs = (wintypes.DWORD * 2)()
        if not info(handle, 9, attrs, ctypes.sizeof(attrs)):  # FileAttributeTagInfo
            raise ctypes.WinError(ctypes.get_last_error())
        if attrs[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT or bool(attrs[0] & stat.FILE_ATTRIBUTE_DIRECTORY) != directory:
            raise EmulatorLimit("Ссылка, точка повторного анализа или неверный тип объекта")
        return handle, close
    except BaseException:
        close(handle)
        raise


class _Directory:
    def __init__(self, path, fd):
        self.path, self.fd = path, fd

    def identity(self):
        return self.path.stat() if self.fd is None else os.fstat(self.fd)

    def child(self, name):
        return self.path / name if self.fd is None else name

    def read(self, name, limit):
        if self.fd is None:
            import msvcrt

            handle, close = _windows_handle(self.child(name), False)
            try:
                fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
            except BaseException:
                close(handle)
                raise
        else:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd)
        with os.fdopen(fd, "rb") as file:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                raise EmulatorLimit("Допускаются только обычные файлы без жёстких ссылок")
            if st.st_size > limit:
                raise EmulatorLimit("Превышен размер файла или общий объём каталога ВМ")
            data = file.read(limit + 1)
            if len(data) > limit or len(data) != st.st_size:
                raise EmulatorLimit("Размер файла изменился во время чтения")
            return data

    def write(self, name, data, *, replace):
        target = self.child(name)
        temp = self.child(".onecpp-" + uuid4().hex) if replace else target
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600, dir_fd=self.fd)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(data)
            if replace:
                os.replace(temp, target, src_dir_fd=self.fd, dst_dir_fd=self.fd)
        except BaseException as error:
            try:
                os.unlink(temp, dir_fd=self.fd)
            except OSError as cleanup:
                raise _incomplete_restore(error, [f"{self.path / temp}: {cleanup}"]) from error
            raise


@contextmanager
def _directory(path, parent=None):
    """На POSIX каждый шаг привязан к уже открытому родителю."""
    with ExitStack() as stack:
        folder = parent
        for part in path.parts:
            full = folder.path / part if folder else Path(part)
            if os.name == "nt":
                handle, close = _windows_handle(full, True)
                stack.callback(close, handle)
                folder = _Directory(full, None)
            else:
                fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                             dir_fd=folder.fd if folder else None)
                stack.callback(os.close, fd)
                folder = _Directory(full, fd)
        yield folder


def _snapshot(root, limits):
    entries = {}
    remaining = limits.total_bytes

    def visit(folder, prefix):
        nonlocal remaining
        with os.scandir(folder.fd if folder.fd is not None else folder.path) as items:
            for item in items:
                name = prefix + item.name
                if "\\" in item.name or path_name(name) != name or name.lower() in entries:
                    raise EmulatorLimit("Недопустимое или неоднозначное имя в локальном каталоге")
                if len(entries) >= limits.entries:
                    raise EmulatorLimit("Слишком много файлов и каталогов ВМ")
                st = item.stat(follow_symlinks=False)
                if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & 0x400:
                    raise EmulatorLimit("Ссылки и точки повторного анализа запрещены")
                if name.lower() == TEMP.lower():
                    raise EmulatorLimit(f"Имя {TEMP} зарезервировано для временных файлов ВМ")
                if stat.S_ISDIR(st.st_mode):
                    entries[name.lower()] = (name, None)
                    with _directory(Path(item.name), folder) as child:
                        visit(child, name + "\\")
                elif stat.S_ISREG(st.st_mode):  # число ссылок проверяется на открытом файле
                    data = folder.read(item.name, min(remaining, limits.file_bytes))
                    entries[name.lower()] = (name, data)
                    remaining -= len(data)
                else:
                    raise EmulatorLimit("Допускаются только каталоги и обычные файлы без ссылок")

    visit(root, "")
    return entries


def _update(root, name, old, new):
    parts = name.split("\\")
    with _directory(Path(*parts[:-1]), root) as folder:
        leaf = parts[-1]
        path = folder.child(leaf)
        if old is not None:
            st = os.stat(path, dir_fd=folder.fd, follow_symlinks=False)
            if (stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & 0x400
                    or (old[1] is None and not stat.S_ISDIR(st.st_mode))
                    or (old[1] is not None and (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1))):
                raise EmulatorLimit("Тип объекта изменился перед записью")
            data = old[1]
            if data is not None and (st.st_size != len(data) or folder.read(leaf, len(data)) != data):
                raise EmulatorLimit("Файл изменился перед записью")
        if new is None:
            delete = os.rmdir if old[1] is None else os.unlink
            delete(path, dir_fd=folder.fd)
        elif new[1] is None:
            os.mkdir(path, mode=0o700, dir_fd=folder.fd)
        else:
            folder.write(leaf, new[1], replace=old is not None)


def _rollback(root, done):
    failures = []
    blocked = set()
    for name, current, previous in reversed(done):
        # Если удалённый каталог заняли, нельзя восстанавливать в нём дочерние файлы.
        if name.rpartition("\\")[0] in blocked:
            failures.append(f"{name}: родительский каталог не восстановлен")
        else:
            try:
                _update(root, name, current, previous)
                continue
            except (OSError, EmulatorLimit) as error:
                failures.append(f"{name}: {error}")
        if previous is not None and previous[1] is None:
            blocked.add(name)
    return failures


def _publish(root, before, after):
    changes = []
    for key in before.keys() | after.keys():
        old, new = before.get(key), after.get(key)
        if old == new:
            continue
        if old and new and (old[0] != new[0] or (old[1] is None) != (new[1] is None)):
            raise EmulatorLimit("Изменение регистра или вида объекта в локальном каталоге не поддерживается")
        name, data = new or old
        # Создать родителей до файлов, удалить опустевшие каталоги в обратном порядке.
        order = (0 if data is None else 1) if new else (3 if data is None else 2)
        depth = name.count("\\")
        changes.append((order, -depth if order == 3 else depth, name, old, new))
    done = []
    try:
        for _, _, name, old, new in sorted(changes):
            _update(root, name, old, new)
            done.append((name, new, old))
    except BaseException as error:
        if failures := _rollback(root, done):
            raise _incomplete_restore(error, failures) from error
        raise


class LocalFiles(MemoryFiles):
    """Снимок каталога. Только явный finish после успеха передаёт изменения на диск."""

    def __init__(self, root, *, writable=False, limits=DEFAULT_LIMITS):
        super().__init__(limits=limits)
        if type(writable) is not bool:
            raise TypeError("Для разрешения записи требуется Булево")
        if not os.fspath(root) or ".." in Path(root).parts:
            raise ValueError("Укажите отдельный каталог без переходов вверх")
        self.root = Path(root).absolute()
        if self.root.parent == self.root or self.root.drive.startswith("\\\\"):
            raise ValueError("Укажите отдельный локальный каталог")
        self.writable = writable
        with _directory(self.root) as directory:
            self._original = _snapshot(directory, self.limits)
            self._identity = directory.identity()
        self._entries.update(self._original)

    def fork(self):
        """Изолированная копия исходных данных без доступа к диску."""
        store = MemoryFiles(limits=self.limits)
        store._entries.update(self._original)
        return store

    def _check_write(self, name):
        if not self.writable and not name.lower().startswith(TEMP.lower() + "\\"):
            raise EmulatorLimit("Каталог ВМ открыт только для чтения")
        super()._check_write(name)

    def abort(self):
        super().abort()
        self._entries = self.fork()._entries

    def finish(self):
        super().finish()
        if not self.writable:
            return
        after = {key: entry for key, entry in self._entries.items()
                 if key and key.split("\\", 1)[0] != TEMP.lower()}
        if after == self._original:
            return
        with _directory(self.root) as directory:
            if not os.path.samestat(self._identity, directory.identity()) or _snapshot(directory, self.limits) != self._original:
                raise EmulatorLimit("Локальный каталог изменился после загрузки")
            _publish(directory, self._original, after)
        self._original = after
