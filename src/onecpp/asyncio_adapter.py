# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Доставка внешних ответов в ВМ из одного работающего цикла asyncio."""

from __future__ import annotations

import asyncio
import math
from contextvars import copy_context
from decimal import Decimal
from functools import partial

from . import runtime as rt
from .clock import VirtualClock
from .scheduler import MAX_PENDING
from .vm import VM


class AsyncAdapter:
    """Один владелец очереди ВМ на время async with. Только drain продолжает исполнение."""

    def __init__(self, vm: VM):
        self.vm = vm
        self._loop = None
        self._driver = None
        self._pending = {}
        self._tasks = set()

    async def __aenter__(self):
        if self.vm._adapter_active or self.vm._running:
            raise RuntimeError("ВМ уже занята")
        self.vm._require_idle()
        self._loop = asyncio.get_running_loop()
        self._context = copy_context()
        self._answers = asyncio.Queue()
        self.vm._adapter_active = True
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self._loop = None
        try:
            if self._driver is not None:
                self._answers.put_nowait(None)
                await self._driver
            if self._pending or not self._answers.empty() or self.vm.pending_tasks():
                self.vm.cancel_pending()
            for promise in tuple(self._pending):
                self._take(promise)
            self._answers = self._context = None
            tasks = tuple(self._tasks)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self.vm._adapter_active = False

    def _check_loop(self):
        if self._loop is None or asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("Адаптер требует свой активный цикл asyncio")

    def _check_driver(self):
        self._check_loop()
        if self._driver is not None:
            raise RuntimeError("Очередь уже обрабатывается")

    def submit(self, operation, *args, timeout: float | None = None) -> rt.Promise:
        """Запланировать асинхронную функцию и сразу вернуть обещание ВМ."""
        self._check_loop()
        clock = self.vm.clock
        deadline = None
        if timeout is not None:
            timeout = float(timeout)
            if not math.isfinite(timeout) or timeout < 0:
                raise ValueError("Таймаут должен быть конечным неотрицательным числом секунд")
            if timeout and isinstance(clock, VirtualClock):
                # Вверх до целой миллисекунды без погрешности умножения float.
                n, d = Decimal(str(timeout)).as_integer_ratio()
                deadline = clock._deadline((n * 1000 + d - 1) // d)
        if len(self._tasks) + self._answers.qsize() >= MAX_PENDING:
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
            elif isinstance(clock, VirtualClock):
                cancel_timer = self._loop.call_soon(expire, context=context).cancel
            else:
                cancel_timer = self._loop.call_later(timeout, expire, context=context).cancel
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
        self._tasks.discard(task)
        if not task.cancelled():
            task.exception()  # забрать также позднюю ошибку после отмены
        if self._take(promise) is not None:
            self._answers.put_nowait((promise, task, None))

    def _stop(self, promise, message):
        task = self._take(promise)
        if task is None:
            return False
        task.cancel()
        self._answers.put_nowait((promise, None, rt.OneCError(message)))
        return True

    def cancel(self, promise: rt.Promise) -> bool:
        """Отменить одну операцию. В точке Ждать можно обработать отказ."""
        self._check_loop()
        return self._stop(promise, "Операция отменена")

    def _deliver(self, promise, task, error):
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
        try:
            while self._loop is not None:
                while not self._answers.empty():
                    self._deliver(*self._answers.get_nowait())
                if self.vm.run_turn():
                    await asyncio.sleep(0)
                elif self._pending:
                    answer = await self._answers.get()
                    if self._loop is not None:
                        self._deliver(*answer)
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
