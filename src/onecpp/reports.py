# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Машиночитаемые отчёты onecpp test и verify."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict

from .testing import Case, Problem, Report, Result


def _case(case: Case, result: Result | None, listing: bool) -> dict:
    record = dict(id=case.id, name=case.name, number=case.number, label=case.label, tags=case.tags,
                  file=case.file, module=case.module, line=case.line, col=case.col,
                  skip=case.skip, expected=case.expected, result=None,
                  state="listed" if listing else "not_run")
    if result:
        record.update(state="finished", result=dict(
            status=result.status, file=result.file, module=result.module, line=result.line, col=result.col,
            duration_seconds=result.duration, actual=result.actual, message=result.message,
            messages=result.messages, output=result.output, problems=[asdict(p) for p in result.problems]))
    return record


def json_report(report: Report) -> str:
    totals = report.statuses
    statuses = ("PASS", "FAIL", "ERROR", "SKIP", "TIMEOUT", "UNSUPPORTED")
    data = dict(schema_version=1, mode="list" if report.listing else "run",
                exit_code=report.exit_code, stop=report.stop or None, counts=report.counts,
                statuses={status: totals[status] for status in statuses},
                problems=[asdict(p) for p in report.problems],
                cases=[_case(case, result, report.listing) for case, result in report.items()])
    if report.diagnostics is not None:
        data.update(mode="verify", diagnostics=[asdict(d) for d in report.diagnostics])
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


_INVALID_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _detail(issue: Problem) -> str:
    location = issue.file or issue.module
    if issue.line:
        location += f":{issue.line}:{issue.col}"
    return f"{issue.phase} {issue.status} {location} — {issue.message}"


def _totals(element):
    tests = failures = errors = skipped = 0
    duration = 0.0
    for node in element.iter("testcase"):
        tests += 1
        failures += node.find("failure") is not None
        errors += node.find("error") is not None
        skipped += node.find("skipped") is not None
        duration += float(node.get("time"))
    element.attrib.update(tests=str(tests), failures=str(failures), errors=str(errors),
                          skipped=str(skipped), time=f"{duration:.9f}")


def junit_report(report: Report) -> str:
    root = ET.Element("testsuites", name="onecpp")
    suites = {}
    modules = {case.suite or "onecpp" for case, _ in report.items()}

    def suite(name):
        if name not in suites:
            suites[name] = ET.SubElement(root, "testsuite", name=name)
        return suites[name]

    def service(name):
        while name in modules:
            name += ".service"
        return suite(name)

    if report.diagnostics:
        analysis = service("onecpp.analysis")
        notes = []
        for i, d in enumerate(report.diagnostics, 1):
            text = f"{d.file}:{d.line}:{d.col}: {d.code} {d.message}"
            if not d.blocking:
                notes.append(text)
                continue
            node = ET.SubElement(analysis, "testcase", classname=analysis.get("name"), name=f"{d.code}[{i}]",
                                 time="0", file=d.file, line=str(d.line))
            tag = "error" if d.code.startswith("E") else "failure"
            ET.SubElement(node, tag, type=d.code, message=d.message).text = text
        if notes:
            ET.SubElement(analysis, "system-err").text = "\n".join(notes)

    if report.problems:
        errors = service("onecpp")
        first = report.problems[0]
        detail = "\n".join(map(_detail, report.problems))
        if report.stop == "empty":
            ET.SubElement(errors, "system-err").text = detail
        else:
            node = ET.SubElement(errors, "testcase", classname=errors.get("name"), name=first.phase,
                                 time="0", file=first.file, line=str(first.line))
            ET.SubElement(node, "error", type=first.status, message=first.message).text = detail

    for case, result in report.items():
        name = case.suite or "onecpp"
        node = ET.SubElement(suite(name), "testcase", classname=name, name=case.local_id,
                             file=case.file, line=str(case.line), time=f"{result.duration:.9f}" if result else "0")
        if result is None:
            reason = "listed" if report.listing else report.stop
            ET.SubElement(node, "skipped", message=reason)
            continue
        if result.status == "SKIP":
            ET.SubElement(node, "skipped", message=result.message)
        elif result.status != "PASS":
            tag = "failure" if result.status == "FAIL" else "error"
            issue = ET.SubElement(node, tag, type=result.status, message=result.message)
            issue.text = "\n".join(map(_detail, result.problems))
        if result.messages:
            ET.SubElement(node, "system-out").text = result.output

    for element in suites.values():
        _totals(element)
    _totals(root)
    xml = ET.tostring(root, encoding="unicode", xml_declaration=True)
    return _INVALID_XML.sub(lambda m: f"\\u{ord(m[0]):04x}", xml).replace("\r", "&#13;")
