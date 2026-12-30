# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Очередь продолжений, подписки на обещания и диагностика зависимостей ВМ."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from typing import TYPE_CHECKING, Literal

from . import runtime as rt
from .clock import VirtualClock

if TYPE_CHECKING:
    from .vm import Continuation

MAX_PENDING = 1000


@dataclass(frozen=True, slots=True)
class PendingTask:
    """Запись очереди без ссылки на исполняемый кадр и пользовательские значения."""
    number: int
    method: str
    line: int
    state: Literal["ready", "delayed", "notification", "external", "waiting", "cycle"]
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
    def __init__(self, clock):
        self._ready: deque[Continuation | Notification | Operation] = deque()
        self._clock = clock if isinstance(clock, VirtualClock) else None
        self._elapsed = 0
        self._delayed: list[tuple[int, int, Operation]] = []
        self._numbers = count(1)
        self._waiting: dict[rt.Promise, list[tuple[int, Continuation]]] = {}
        self._waiting_count = 0
        self._subscriptions = count()
        self._session = object()

    def reset(self):
        self._session = object()
        self._ready.clear()
        self._delayed.clear()
        self._waiting.clear()
        self._waiting_count = 0

    @property
    def has_work(self) -> bool:
        return bool(self._ready or self._delayed)

    def _now(self):
        return int(self._clock.milliseconds()) if self._clock else self._elapsed

    def advance(self, milliseconds):
        if self._clock is None:
            self._elapsed += milliseconds
        else:
            try:
                self._clock.advance(milliseconds)
            except OverflowError:
                raise rt.EmulatorLimit("Задержка выходит за границы дат 1С") from None

    def _promote_due(self):
        if self._delayed:
            now = self._now()
            while self._delayed and self._delayed[0][0] <= now:
                self._ready.append(heappop(self._delayed)[2])

    def _enqueue(self, *tasks):
        # Между двумя добавлениями в очередь приложение могло сдвинуть часы.
        self._promote_due()
        self._ready.extend(tasks)

    def next_delay(self, *, timers=False) -> int | None:
        """Ноль для готовой работы, None при отсутствии запланированных событий."""
        if self._ready:
            return 0
        delay = max(0, self._delayed[0][0] - self._now()) if self._delayed else None
        if timers and self._clock:
            timeout = self._clock._next_timeout()
            if timeout is not None:
                return timeout if delay is None else min(delay, timeout)
        return delay

    def prepare_turn(self) -> int:
        """При пустой очереди готовых задач переходим к ближайшему сроку."""
        if delay := self.next_delay():
            self.advance(delay)
        self._promote_due()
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

    def defer(self, name, execute, *, delay_ms=0):
        self._check_queue_limit()
        promise = self.promise()
        task = Operation(promise, name, execute)
        if delay_ms:
            heappush(self._delayed, (self._now() + delay_ms, promise._number, task))
        else:
            self._enqueue(task)
        return promise

    def _check_queue_limit(self):
        if len(self._ready) + len(self._delayed) + self._waiting_count >= MAX_PENDING:
            raise rt.EmulatorLimit(f"Число ожидающих продолжений больше {MAX_PENDING}")

    def notify(self, promise: rt.Promise, method: str, error: rt.ErrorInfo):
        self._check_queue_limit()
        self._enqueue(Notification(promise._number, method, error))

    def suspend(self, task: Continuation):
        self._check_queue_limit()
        value = task.awaited
        target = value._pending(self._session) if isinstance(value, rt.Promise) else None
        if target is not None:
            self._waiting.setdefault(target, []).append((next(self._subscriptions), task))
            self._waiting_count += 1
        else:
            self._enqueue(task)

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
        self._enqueue(*(task for _, task in subscribers))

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
        for _, number, operation in sorted(self._delayed):
            tasks.append(PendingTask(number, operation.name, 0, "delayed"))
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
