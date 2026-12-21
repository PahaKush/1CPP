# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Проверка кода BSL до запуска и диагностика обращений к известным типам."""

from ..bsl_views import preproc_condition as preproc_condition
from .checker import KEYWORDS as KEYWORDS
from .checker import check as check
from .checker import check_file as check_file
from .checker import module_kind as module_kind
from .diagnostics import RULES as RULES
from .diagnostics import Diagnostic as Diagnostic
from .members import member_constructor_re as member_constructor_re
