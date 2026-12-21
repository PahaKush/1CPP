# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Проверенные в 1С сигнатуры глобальных методов для ВМ и обоих анализаторов."""

from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).with_name("data")
MANY_ARGS = 10**6
# Новое и прежнее английские имена компилируются в 8.3.27.
CALLBACK_RUNNERS = frozenset({"выполнитьобработкуоповещения", "runcallback", "executenotifyprocessing"})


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
