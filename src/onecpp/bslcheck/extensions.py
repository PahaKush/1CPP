# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Контроль исходного текста расширения до применения вставок и удалений."""

import re

from .. import bsl_parser
from ..ast_utils import compile_side, directive_name
from ..bsl_lexer import EXTENSION_MARKS
from ..bsl_views import module_projections
from ..context import ModuleContext, method_views
from ..parser import suppressions
from ..platform_data import EDIT_ANNOTATIONS
from .diagnostics import Diagnostic

_MARK = re.compile(r"#\s*(\w+)\s*(?://.*)?$")


def original_body(lines: list[str], method: bsl_parser.MethodDecl) -> tuple[str, ...] | None:
    """Границы берём из действующего метода, строки между ними — из исходного файла.

    Метки могут разрывать выражения, строки запросов и блоки. Платформа исключает
    целиком строки заголовка и конца метода. При неоднозначных границах воздерживаемся.
    """
    if method.header_end >= method.end:
        return None
    result = []
    active = None
    for raw in lines[method.header_end:method.end - 1]:
        line = raw.strip()
        mark = _MARK.fullmatch(line)
        if not mark or mark[1].lower() not in EXTENSION_MARKS:
            if line and active != "insert":
                result.append(line)
            continue
        word = mark[1].lower()
        kind = "insert" if word.endswith(("вставка", "вставки", "insert")) else "delete"
        if word.startswith(("конец", "end")):
            if active != kind:
                return None
            active = None
        elif active:
            return None
        else:
            active = kind
    return tuple(result) if active is None else None


def control_diagnostics(text, tokens, pre, comments, config: ModuleContext):
    """Сравниваем только варианты метода, активные в одном виде компиляции с основой."""
    annotations = [t for t in tokens if t.kind == "directive"]
    if not config.extension_headers or not any(
            directive_name(t.text) in EDIT_ANNOTATIONS for t in annotations):
        return
    headers = config.extension_headers()
    lines = text.split("\n")
    spans = {line for t in annotations for line in range(t.line, t.line + t.text.count("\n") + 1)}
    # Как в parser.annotation_lines, пропускаем только строки без кода после аннотации.
    spans.difference_update(t.line for t in tokens if t.kind != "directive")
    ignored, _ = suppressions(comments, text, spans, {p[2] for p in pre})
    for view in module_projections(tokens, pre, config.modes, config.module_kind()) or ():
        try:
            items = bsl_parser.parse_projected(view.toks)
        except bsl_parser.BslError:
            continue
        for m in items:
            if not isinstance(m, bsl_parser.MethodDecl):
                continue
            side = compile_side(m.directives)
            for d, line in m.directives:
                if directive_name(d) not in EDIT_ANNOTATIONS:
                    continue
                target = bsl_parser.extension_target(d)
                end = line + d.count("\n")
                if not target or any({"W338", "*"}.intersection(ignored.get(i, ())) for i in (0, line, end, m.line)):
                    continue
                original = original_body(lines, m)
                if original is None:
                    continue
                for mode in method_views(side, view.modes, config.directives_split, command=config.is_command):
                    base = headers.get(mode, {}).get(target.lower())
                    if base is not None and base.body is not None and base.body != original:
                        col = lines[line - 1].find(d.split("\n")[0]) + 1
                        yield Diagnostic(line, max(1, col), "W338",
                                         f'Текст метода "{m.name}" до правок отличается от метода "{target}" '
                                         'основной конфигурации. Проверьте применимость расширения в 1С')
                        break
