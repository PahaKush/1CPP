# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Проверенные в 1С сигнатуры глобальных методов и конструкторов коллекций."""

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

DATA = Path(__file__).with_name("data")
MANY_ARGS = 10**6
# Новое и прежнее английские имена компилируются в 8.3.27.
CALLBACK_RUNNERS = frozenset({"выполнитьобработкуоповещения", "runcallback", "executenotifyprocessing"})


class CollectionConstructor(NamedTuple):
    counts: tuple[int, ...]
    argument: str | None
    message: str


# Статический Новый проверяет число аргументов до исполнения, тип — при вызове.
COLLECTION_CONSTRUCTORS = {
    name.lower(): CollectionConstructor(counts, argument, f"Конструктор не найден для Новый {name}. {hint}"
                                        + (f" {argument}" if argument else ""))
    for ru, en, counts, hint, argument in (
        ("ТаблицаЗначений", "ValueTable", (0,), "Уберите аргументы", None),
        ("СписокЗначений", "ValueList", (0,), "Уберите аргументы", None),
        ("ДеревоЗначений", "ValueTree", (0,), "Уберите аргументы", None),
        ("Соответствие", "Map", (0, 1), "Допустим один необязательный аргумент", "ФиксированноеСоответствие"),
        ("ФиксированныйМассив", "FixedArray", (1,), "Нужен один аргумент", "Массив"),
        ("ФиксированноеСоответствие", "FixedMap", (1,), "Нужен один аргумент", "Соответствие"),
    )
    for name in (ru, en)
}


@lru_cache(maxsize=1)
def platform_signatures() -> dict[str, tuple[str, int, int, bool]]:
    out: dict[str, tuple[str, int, int, bool]] = {}
    for line in (DATA / "bsl_signatures.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        ru, en, lo, hi, kind = line.split("\t")
        sig = (ru, int(lo), MANY_ARGS if hi == "*" else int(hi), kind == "f")
        out[ru.lower()] = out[en.lower()] = sig
    out.update(dict.fromkeys(CALLBACK_RUNNERS, out["выполнитьобработкуоповещения"]))
    return out


def platform_signature(name: str) -> tuple[str, int, int, bool] | None:
    return platform_signatures().get(name.lower())
