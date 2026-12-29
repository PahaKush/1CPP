# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Трёхуровневые ключи сравнения строк по измеренному порядку 1С."""

from __future__ import annotations

import re
import unicodedata
from functools import cache

from .runtime_base import EmulatorLimit, from_utf16

COLLATION_ORDER = (
    "\t\n\x0b\x0c\r "
    "_-–—,;:!¡?¿.·'‘’‚‹›\"“”„«»()[]{}@*/\\&#%‰†‡•`^§¶©®°+±÷×<=>¬|¦~"
    "𝄞🌍🍎🎉🎵🐍👍💡💩💻📁📄📦🔥🔧😁😂😃😄😅😆😇😈😉😊😋😌😍😎😏😐😒😓😔😖😘😚😜😝😞"
    "😠😡😢😣😤😥😨😩😪😫😭😰😱😲😳😵😶😷😸😹😺😻😼😽😾😿🙀🙅🙆🙇🙈🙉🙊🙋🙌🙍🙎🙏🚀"
    "¤¢$£¥€"
    "0123456789"
    "abcdefghijklmnopqrstuvwxyz"
    "αβγδεζηθικλμνξοπρστυφχψω"
    "аәбвгғдђеєжзѕиійјкқлљмнңњоөпрстћуүфхһцчџшщъыьэюя"
)
_PRIMARY = {ch: i + 1 for i, ch in enumerate(COLLATION_ORDER)}
_UNKNOWN_PRIMARY = 0x100000  # неизвестный символ — после всех букв таблицы, по коду
_AFTER_BMP = "𠀀😀😑😕😗😙😛😟😦😧😬😮😯😴🙁🙂🙃🙄🧪"
_PRIMARY.update({ch: _UNKNOWN_PRIMARY + 0x10000 + i for i, ch in enumerate(_AFTER_BMP)})
_MARKS = {0x301: 1, 0x300: 2, 0x306: 3, 0x302: 4, 0x30C: 5, 0x30A: 6, 0x308: 7, 0x303: 8, 0x307: 9,
          0x328: 10, 0x304: 11, 0x323: 12}
_UPTURN = 13  # ґ = г со знаком: «г < ѓ < ґ», «ґа» < «гб»
# Третий уровень: строчная < совместимая форма (², ﬁ, NBSP, ς, ß) < прописная.
_LOWER, _COMPAT, _UPPER = 0, 1, 2
_EXPANSIONS = {"ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE"}


@cache
def _char_elements(ch: str) -> tuple:
    """Элементы сравнения символа: (буква, знак, регистр); пустой кортеж — символ игнорируется."""
    low = ch.lower()
    if len(low) != 1:
        low = ch
    tert = _UPPER if low != ch else _LOWER
    if low in _PRIMARY:
        return ((_PRIMARY[low], 0, tert),)
    if ch in _EXPANSIONS:
        return tuple((p, s, max(t, _COMPAT)) for c in _EXPANSIONS[ch] for p, s, t in _char_elements(c))
    if low == "ς":
        return ((_PRIMARY["σ"], 0, _COMPAT),)
    if low == "ґ":
        return ((_PRIMARY["г"], 0, tert), (0, _UPTURN, _LOWER))
    if unicodedata.category(ch) in ("Mn", "Me"):
        return ((0, _MARKS.get(ord(ch), 20 + ord(ch)), _LOWER),)
    if unicodedata.category(ch) in ("Cc", "Cf"):
        return ()  # управляющие и форматные (мягкий перенос, ZWSP, BOM) — игнорируются
    if (nfd := unicodedata.normalize("NFD", ch)) != ch:
        return tuple(e for c in nfd for e in _char_elements(c))
    if (digit := unicodedata.decimal(ch, None)) is not None:
        return ((_PRIMARY[str(digit)], 0, _COMPAT),)
    if (nfkd := unicodedata.normalize("NFKD", ch)) != ch:
        return tuple((p, s, max(t, _COMPAT) if p else t) for c in nfkd for p, s, t in _char_elements(c))
    return ((_UNKNOWN_PRIMARY + ord(ch), 0, tert),)


# ВМ передаёт пары UTF-16, Python также передаёт символ целиком.
_NON_BMP_OR_SURROGATE = re.compile("[\ud800-\udfff\U00010000-\U0010ffff]")


def collation_key(text: str, *, for_sort: bool = False) -> tuple:
    """Ключ сравнения: сначала все буквы, потом все знаки, потом регистры — как уровни ICU."""
    text = from_utf16(text)
    if any(m[0] not in _PRIMARY for m in _NON_BMP_OR_SURROGATE.finditer(text)):
        operation = "сортировка" if for_sort else "сравнение на больше-меньше"
        raise EmulatorLimit(f"{operation} строк с символами вне BMP или неполной парой UTF-16 — "
                            "порядок неизвестен, запустите программу в 1С")
    elements = [e for ch in text for e in _char_elements(ch)]
    return (
        tuple(p for p, _, _ in elements if p),
        tuple(sec for _, sec, _ in elements),
        tuple(t for _, _, t in elements),
    )
