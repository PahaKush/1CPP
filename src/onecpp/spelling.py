# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Сравнение имён в нижнем регистре для подсказок в диагностике."""


def distance(a: str, b: str, limit: int) -> int:
    """Расстояние Дамерау — Левенштейна (перестановка соседних — одна правка); больше limit — limit + 1."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


LATIN_LOOKALIKES = str.maketrans("abcehkmoptxy", "авсенкмортху")
CYRILLIC_LOOKALIKES = str.maketrans("авсенкмортху", "abcehkmoptxy")


def unique_spelling(name, candidates):
    """Сначала совпадение похожих букв, затем одна правка. Равные варианты не различаем."""
    folded = name.translate(LATIN_LOOKALIKES)
    best = None
    rank = 2
    for candidate in candidates:
        if abs(len(candidate) - len(name)) > 1:
            continue
        if candidate == name:
            return None
        if candidate.translate(LATIN_LOOKALIKES) == folded:
            score = 0
        elif rank > 0 and min(len(name), len(candidate)) >= 3 and distance(name, candidate, 1) == 1:
            score = 1
        else:
            continue
        if score < rank:
            best, rank = candidate, score
        elif score == rank and candidate != best:
            best = None
    return best
