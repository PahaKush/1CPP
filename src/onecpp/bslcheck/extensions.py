# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Проверка целей расширения и исходного текста до применения вставок и удалений."""

import re

from .. import bsl_parser
from ..ast_utils import compile_side, directive_name
from ..bsl_lexer import EXTENSION_MARKS
from ..bsl_views import module_projections
from ..context import ModuleContext, method_views
from ..parser import suppressions
from ..platform_data import EDIT_ANNOTATIONS, EXTENSION_ANNOTATIONS, function_annotation_error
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
    """Отсутствие цели проверяем по всем видам основы, текст сравниваем в общих видах."""
    annotations = [t for t in tokens if t.kind == "directive"]
    if not config.extension_headers or not any(
            directive_name(t.text) in EXTENSION_ANNOTATIONS for t in annotations):
        return
    headers = config.extension_headers()
    if not headers:
        return
    kind = config.module_kind()
    complete = config.complete and config.found_in_dump and set(kind.projection_modes(config.modes)) <= headers.keys()
    lines = text.split("\n")
    spans = {line for t in annotations for line in range(t.line, t.line + t.text.count("\n") + 1)}
    # Как в parser.annotation_lines, пропускаем только строки без кода после аннотации.
    spans.difference_update(t.line for t in tokens if t.kind != "directive")
    ignored, _ = suppressions(comments, text, spans, {p[2] for p in pre})
    for view in module_projections(tokens, pre, config.modes, kind) or ():
        try:
            items = bsl_parser.parse_projected(view.toks)
        except bsl_parser.BslError:
            continue
        for m in items:
            if not isinstance(m, bsl_parser.MethodDecl):
                continue
            side = compile_side(m.directives)
            active = method_views(side, view.modes, config.directives_split, command=config.is_command)
            if not active:
                continue
            for d, line in m.directives:
                name = directive_name(d)
                if name not in EXTENSION_ANNOTATIONS or m.is_func and function_annotation_error(name):
                    continue
                target = bsl_parser.extension_target(d)
                if not target:
                    continue
                key = target.lower()
                if complete and all(key not in methods for methods in headers.values()):
                    code = "W341"
                    message = (f'В модуле основной конфигурации не найден метод "{target}" '
                               f'из аннотации метода "{m.name}". Проверьте применимость расширения в 1С')
                elif name in EDIT_ANNOTATIONS:
                    original = original_body(lines, m)
                    bases = (headers.get(mode, {}).get(key) for mode in active)
                    if original is None or not any(base and base.body is not None and base.body != original for base in bases):
                        continue
                    code = "W338"
                    message = (f'Текст метода "{m.name}" до правок отличается от метода "{target}" '
                               'основной конфигурации. Проверьте применимость расширения в 1С')
                else:
                    continue
                end = line + d.count("\n")
                if not any({code, "*"}.intersection(ignored.get(i, ())) for i in (0, line, end, m.line)):
                    col = lines[line - 1].find(d.split("\n")[0]) + 1
                    yield Diagnostic(line, max(1, col), code, message)
