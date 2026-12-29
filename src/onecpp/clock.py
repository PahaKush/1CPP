# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Часы экземпляра ВМ. Даты 1С не несут часового пояса."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from decimal import ROUND_CEILING, Decimal
from functools import partial
from threading import get_ident

from .dates import EMPTY_DATE
from .numbers import EXACT


def timeout_ms(seconds: Decimal) -> Decimal:
    """Срок наступает на первой целой миллисекунде, без округления исходных секунд."""
    return seconds.scaleb(3, context=EXACT).to_integral_value(rounding=ROUND_CEILING)


def _milliseconds(utc: datetime) -> int:
    elapsed = utc - EMPTY_DATE
    return (elapsed.days * 86400 + elapsed.seconds) * 1000 + elapsed.microseconds // 1000


_MAX_MS = _milliseconds(datetime.max)


def _check_zone(zone):
    if not isinstance(zone, timezone) or zone.utcoffset(None) % timedelta(minutes=1):
        raise ValueError("Требуется фиксированное смещение в целых минутах")


class Clock:
    def __init__(self, *, session_zone: timezone | None = None):
        if session_zone is not None:
            _check_zone(session_zone)
        self._session_zone = session_zone

    def _read(self) -> datetime:
        return datetime.now(timezone.utc).astimezone()

    def local_date(self) -> datetime:
        return self._read().replace(tzinfo=None, microsecond=0)

    def session_date(self) -> datetime:
        if self._session_zone is None:
            return self.local_date()
        return self._read().astimezone(self._session_zone).replace(tzinfo=None, microsecond=0)

    def universal_date(self) -> datetime:
        return self._read().astimezone(timezone.utc).replace(tzinfo=None, microsecond=0)

    def milliseconds(self) -> Decimal:
        return Decimal(_milliseconds(self._read().astimezone(timezone.utc).replace(tzinfo=None)))


class VirtualClock(Clock):
    """Фиксированное местное смещение. Момент без пояса понимается как UTC."""

    def __init__(self, now: datetime, *, session_zone: timezone | None = None):
        super().__init__(session_zone=session_zone)
        if now.microsecond % 1000:
            raise ValueError("Точность виртуальных часов — миллисекунда")
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        _check_zone(now.tzinfo)
        self._now = self._checked(now)
        self._timers: dict[Callable[[], None], datetime] = {}
        self._timer_thread = None

    def _read(self) -> datetime:
        return self._now

    def _checked(self, now: datetime) -> datetime:
        # Проверить все представления до смены показаний на краях диапазона дат.
        now.astimezone(timezone.utc)
        if self._session_zone is not None:
            now.astimezone(self._session_zone)
        return now

    def _deadline(self, milliseconds: int | Decimal) -> datetime:
        if self._timers and self._timer_thread != get_ident():
            raise RuntimeError("Управляйте часами с таймерами в потоке цикла")
        integer = type(milliseconds) is int or (isinstance(milliseconds, Decimal) and milliseconds.is_finite()
                                                and milliseconds == milliseconds.to_integral_value())
        if not integer or milliseconds < 0:
            raise ValueError("Ожидается целое неотрицательное число миллисекунд")
        if milliseconds > _MAX_MS:
            raise OverflowError("Сдвиг превышает диапазон дат 1С")
        return self._checked(self._now + timedelta(milliseconds=int(milliseconds)))

    def _schedule(self, deadline: datetime, callback: Callable[[], None]):
        self._timer_thread = get_ident()
        self._timers[callback] = deadline
        return partial(self._timers.pop, callback, None)

    def _next_timeout(self) -> int | None:
        if self._timers:
            return (min(self._timers.values()) - self._now) // timedelta(milliseconds=1)
        return None

    def advance(self, milliseconds: int | Decimal):
        self._now = self._deadline(milliseconds)
        # При равных сроках сохраняем порядок регистрации. Отмена сразу освобождает обработчик.
        due = [callback for callback, at in self._timers.items() if at <= self._now]
        for callback in sorted(due, key=self._timers.__getitem__):
            if self._timers.pop(callback, None) is not None:
                callback()


CLOCK_FUNCTIONS = {
    "текущаядата": Clock.local_date,
    "текущаядатасеанса": Clock.session_date,
    "текущаяуниверсальнаядата": Clock.universal_date,
    "текущаяуниверсальнаядатавмиллисекундах": Clock.milliseconds,
}
