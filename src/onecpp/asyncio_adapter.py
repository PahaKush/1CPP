# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Доставка внешних ответов в ВМ из одного работающего цикла asyncio."""

from __future__ import annotations

import asyncio
import math
from collections import deque
from contextvars import copy_context
from decimal import Decimal
from functools import partial

from . import runtime as rt
from .clock import VirtualClock, timeout_ms
from .scheduler import MAX_PENDING
from .vm import VM


def _timeout_seconds(value) -> Decimal:
    if type(value) in (int, float, Decimal):
        seconds = Decimal(str(value)) if type(value) is float else Decimal(value)
        if seconds.is_finite() and seconds >= 0 and math.isfinite(float(seconds)):
            return seconds
    raise ValueError("Таймаут должен быть конечным неотрицательным числом секунд")


class AsyncAdapter:
    """Один владелец очереди ВМ на время async with. Только drain продолжает исполнение."""

    def __init__(self, vm: VM):
        self.vm = vm
        self._loop = None
        self._driver = None
        self._pending = {}
        self._tasks = set()

    async def __aenter__(self):
        if self.vm._adapter_wakeup or self.vm._running:
            raise RuntimeError("ВМ уже занята")
        self.vm._require_idle()
        self._loop = asyncio.get_running_loop()
        self._context = copy_context()
        self._answers = deque()
        self._wake = asyncio.Event()
        self.vm._adapter_wakeup = self._wake.set
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self._loop = None
        try:
            if self._driver is not None:
                self._wake.set()
                await self._driver
            if self._pending or self._answers or self.vm.pending_tasks():
                self.vm.cancel_pending()
            for promise in tuple(self._pending):
                self._take(promise)
            self._answers = self._context = None
            tasks = tuple(self._tasks)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._tasks.clear()
        finally:
            self.vm._adapter_wakeup = None

    def _check_loop(self):
        if self._loop is None or asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("Адаптер требует свой активный цикл asyncio")

    def _check_driver(self):
        self._check_loop()
        if self._driver is not None:
            raise RuntimeError("Очередь уже обрабатывается")

    def submit(self, operation, *args, timeout: int | float | Decimal | None = None) -> rt.Promise:
        """Запланировать асинхронную функцию и сразу вернуть обещание ВМ."""
        self._check_loop()
        clock = self.vm.clock
        deadline = None
        if timeout is not None:
            timeout = _timeout_seconds(timeout)
            if timeout and isinstance(clock, VirtualClock):
                deadline = clock._deadline(timeout_ms(timeout))
        if len(self._tasks) >= MAX_PENDING:
            raise rt.EmulatorLimit(f"Число внешних операций больше {MAX_PENDING}")

        async def execute():
            return await operation(*args)

        promise = self.vm.promise()
        # Не наследуем временный контекст исполняемого метода ВМ.
        context = self._context.copy()
        task = context.run(self._loop.create_task, execute())
        self._tasks.add(task)
        cancel_timer = None
        if timeout is not None:
            expire = partial(self._stop, promise, "Истекло время ожидания")
            if deadline is not None:
                cancel_timer = clock._schedule(deadline, expire)
                self._wake.set()
            elif isinstance(clock, VirtualClock):
                cancel_timer = self._loop.call_soon(expire, context=context).cancel
            else:
                cancel_timer = self._loop.call_later(float(timeout), expire, context=context).cancel
        self._pending[promise] = task, cancel_timer
        task.add_done_callback(partial(self._completed, promise), context=context)
        return promise

    def _take(self, promise):
        request = self._pending.pop(promise, None)
        if request is None:
            return None
        task, cancel_timer = request
        if cancel_timer is not None:
            cancel_timer()
        return task

    def _completed(self, promise, task):
        if not task.cancelled():
            task.exception()  # забрать также позднюю ошибку после отмены
        if self._take(promise) is not None:
            self._answers.append((promise, task, None))
            self._wake.set()
        elif promise.done:  # отказ уже доставлен, задача завершилась позже
            self._tasks.discard(task)

    def _stop(self, promise, message):
        task = self._take(promise)
        if task is None:
            return False
        task.cancel()
        self._answers.append((promise, task, rt.OneCError(message)))
        self._wake.set()
        return True

    def cancel(self, promise: rt.Promise) -> bool:
        """Отменить одну операцию. В точке Ждать можно обработать отказ."""
        self._check_loop()
        return self._stop(promise, "Операция отменена")

    def _deliver(self, promise, task, error):
        if task.done():
            self._tasks.discard(task)
        if error is None:
            try:
                value = task.result()
            except asyncio.CancelledError:
                error = rt.OneCError("Операция отменена")
            except rt.OneCError as failure:
                error = failure
            except OSError as failure:
                error = rt.OneCError(str(failure))
            else:
                self.vm.resolve(promise, value)
                return
        self.vm.reject(promise, error)

    async def drain(self):
        """Обрабатывать ответы и по одному обороту ВМ до завершения всех операций."""
        self._check_driver()
        self._driver = self._loop.create_future()
        queue = self.vm._queue
        try:
            while self._loop is not None:
                self._wake.clear()
                while self._answers:
                    self._deliver(*self._answers.popleft())
                if self._pending and isinstance(self.vm.clock, VirtualClock) and queue.next_delay(timers=True):
                    # Отдельная задача уступает оборот готовым операциям и их обработчикам
                    # завершения. За это время могли прийти ответы или измениться часы.
                    await self._loop.create_task(asyncio.sleep(0))
                    if self._wake.is_set() or any(task.done() for task, _ in self._pending.values()):
                        continue
                    if delay := queue.next_delay(timers=True):
                        queue.advance(delay)
                        continue
                if self.vm.run_turn():
                    await asyncio.sleep(0)
                elif self._pending:
                    await self._wake.wait()
                else:
                    self.vm.drain(final=True)
                    return
            raise asyncio.CancelledError
        finally:
            if not self._driver.done():
                self._driver.set_result(None)
            self._driver = None

    async def call(self, name: str, *args):
        """Вызвать метод и дождаться итогового значения, включая прямой возврат обещания."""
        self._check_driver()
        result = self.vm.dispatch(name, *args)
        await self.drain()
        return result.result() if isinstance(result, rt.Promise) else result
