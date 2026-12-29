# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Очередь продолжений, подписки на обещания и диагностика зависимостей ВМ."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from itertools import count
from typing import TYPE_CHECKING, Literal

from . import runtime as rt

if TYPE_CHECKING:
    from .vm import Continuation

MAX_PENDING = 1000


@dataclass(frozen=True, slots=True)
class PendingTask:
    """Запись очереди без ссылки на исполняемый кадр и пользовательские значения."""
    number: int
    method: str
    line: int
    state: Literal["ready", "notification", "external", "waiting", "cycle"]
    waits_for: int | None = None
    col: int = 0


@dataclass
class Notification:
    number: int
    method: str
    error: rt.ErrorInfo


@dataclass
class Operation:
    promise: rt.Promise
    name: str
    execute: Callable


class Scheduler:
    def __init__(self):
        self._ready: deque[Continuation | Notification | Operation] = deque()
        self._numbers = count(1)
        self._waiting: dict[rt.Promise, list[tuple[int, Continuation]]] = {}
        self._waiting_count = 0
        self._subscriptions = count()
        self._session = object()

    def reset(self):
        self._session = object()
        self._ready.clear()
        self._waiting.clear()
        self._waiting_count = 0

    @property
    def ready_count(self) -> int:
        return len(self._ready)

    @property
    def waiting(self) -> bool:
        return bool(self._waiting)

    def turn(self):
        """Добавленные во время исполнения записи остаются до следующего оборота."""
        for _ in range(len(self._ready)):
            task = self._ready.popleft()
            if isinstance(task, Operation):
                try:
                    value = task.execute()
                except rt.OneCError as error:
                    self.complete(task.promise, None, error.info())
                else:
                    self.complete(task.promise, value, None)
            else:
                yield task

    def defer(self, name, execute):
        self._check_queue_limit()
        promise = self.promise()
        self._ready.append(Operation(promise, name, execute))
        return promise

    def _check_queue_limit(self):
        if len(self._ready) + self._waiting_count >= MAX_PENDING:
            raise rt.EmulatorLimit(f"Число ожидающих продолжений больше {MAX_PENDING}")

    def notify(self, promise: rt.Promise, method: str, error: rt.ErrorInfo):
        self._check_queue_limit()
        self._ready.append(Notification(promise._number, method, error))

    def suspend(self, task: Continuation):
        self._check_queue_limit()
        value = task.awaited
        target = value._pending(self._session) if isinstance(value, rt.Promise) else None
        if target is not None:
            self._waiting.setdefault(target, []).append((next(self._subscriptions), task))
            self._waiting_count += 1
        else:
            self._ready.append(task)

    def promise(self, *, external=False) -> rt.Promise:
        return rt.Promise(owner=self._session, external=external, number=next(self._numbers))

    def complete_external(self, promise: rt.Promise, value, error: rt.ErrorInfo | None):
        if not isinstance(promise, rt.Promise) or not promise._external or promise._owner is not self._session:
            raise ValueError("Ожидалось внешнее обещание этой ВМ")
        self.complete(promise, value, error)

    def complete(self, promise: rt.Promise, value, error: rt.ErrorInfo | None):
        promise._settle(value, error)
        subscribers = self._waiting.pop(promise, None)
        if not subscribers:
            return
        target = promise._pending(self._session)
        if target is not None:
            # Возврат другого обещания. До ответа его подписчики могут пополниться ещё раз.
            if target in self._waiting:
                self._waiting[target].extend(subscribers)
            else:
                self._waiting[target] = subscribers
            return
        # После слияния цепочек важен исходный порядок подписки.
        self._waiting_count -= len(subscribers)
        subscribers.sort()
        self._ready.extend(task for _, task in subscribers)

    def _cycles(self) -> list[tuple[rt.Promise, ...]]:
        """На каждую остановленную функцию приходится одна зависимость. Обход без рекурсии."""
        links = {task.frame.promise: target for target, group in self._waiting.items() for _, task in group}
        cycles = [(target,) for target in self._waiting if target._cyclic]
        for node in list(links):
            if node not in links:
                continue
            path = {}
            while node in links:
                path[node] = len(path)
                node = links.pop(node)
            if node in path:
                cycles.append(tuple(path)[path[node]:])
        return cycles

    def _blocked_tasks(self, cycles):
        members = {p for cycle in cycles for p in cycle}
        entries = ((order, task.frame, target) for target, group in self._waiting.items() for order, task in group)
        for _, frame, target in sorted(entries):
            state = "external" if target._external else "waiting"
            if frame.promise in members or target._cyclic:
                state = "cycle"
            yield PendingTask(frame.promise._number, frame.method.name, frame.line, state, target._number, frame.col)

    def pending_tasks(self) -> tuple[PendingTask, ...]:
        """Снимок готовых записей в порядке очереди и ожидающих в порядке подписки."""
        tasks = []
        for item in self._ready:
            if isinstance(item, Operation):
                tasks.append(PendingTask(item.promise._number, item.name, 0, "ready"))
            elif isinstance(item, Notification):
                tasks.append(PendingTask(item.number, item.method, item.error.line, "notification", col=item.error.col))
            else:
                frame = item.frame
                tasks.append(PendingTask(frame.promise._number, frame.method.name, frame.line, "ready", col=frame.col))
        tasks.extend(self._blocked_tasks(self._cycles()))
        return tuple(tasks)

    def stalled(self) -> rt.EmulatorLimit:
        cycles = self._cycles()
        tasks = {item.number: item for item in self._blocked_tasks(cycles)}
        if cycles:
            sizes = ", ".join("возврат" if c[0]._cyclic else str(len(c)) for c in cycles[:5])
            if len(cycles) > 5:
                sizes += ", …"
            summary = f"Циклическое ожидание обещаний (циклы: {sizes})"
            first = next(t for t in tasks.values() if t.state == "cycle")
        else:
            summary = "Нет готовых продолжений для ожидающих обещаний"
            targets = {t.waits_for for t in tasks.values()}
            first = next(t for t in tasks.values() if t.number not in targets)
        task = first
        chain = []
        while len(chain) < 8:
            chain.append(f"№{task.number} {task.method}, строка {task.line}")
            if task.waits_for not in tasks or task.waits_for == first.number:
                reason = "внешний ответ " if task.state == "external" else ""
                chain.append(f"{reason}№{task.waits_for}")
                break
            task = tasks[task.waits_for]
        else:
            chain.append("…")
        return rt.EmulatorLimit(summary + ". " + " → ".join(chain), first.line, col=first.col)
