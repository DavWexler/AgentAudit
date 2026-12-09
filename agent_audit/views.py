"""What the Executors read about an episode, and the per-check table of an audit.

``executor_view`` lays every tool's finding out as one evidence entry per check,
in the Decomposer's order, with each fact once. ``check_rows`` is the same
audit as a table (one row per check, with the Executors' bearing when a
question was answered), written to ``checks.csv``.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

from . import metrics

_FORMULA_LEAD = ("=", "+", "-", "@", "\t", "\r")
_MAX_LIST_CELL = 300

# Why a check was not performed, as the Executors read it.
_NOT_PERFORMED = {"skipped": "not performed: the subject has no records of its activity types",
                  "not_built": "not performed: no tool could be built for it",
                  "missing": "not performed: no tool output was produced"}


def cell(value) -> str:
    """One CSV cell: numbers as numbers, and log text that cannot run as a formula.

    Field values come from audited logs, which are untrusted input, and a text
    cell beginning with = + - or @ is a formula to Excel, Sheets and
    LibreOffice. Text that starts with one is prefixed with an apostrophe.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return "" if not math.isfinite(value) else f"{value:.6g}"
    if isinstance(value, int):
        return str(value)
    text = metrics.compact(value, _MAX_LIST_CELL)
    return "'" + text if text[:1] in _FORMULA_LEAD else text


def _tool_output(item, check) -> dict:
    """The tool's summary as the Executors read it: each fact once.

    The runner's provenance is dropped, and the assessment is dropped when the
    finding already ends with it (or added from the finding when the tool
    stated none separately).
    """
    summary = {key: value for key, value in (item.get("summary") or {}).items() if key != "_execution"}
    text = summary.get("text") if isinstance(summary.get("text"), str) else ""
    assessment = summary.get("assessment")
    if assessment is None:
        summary["assessment"] = check["assessment"]
    elif isinstance(assessment, str) and text.lower().rstrip(" .").endswith(assessment.lower().rstrip(" .")):
        summary.pop("assessment")
    if isinstance(summary.get("records"), list):
        summary["records"] = [{key: value for key, value in record.items() if key != "user"}
                              if isinstance(record, dict) else record for record in summary["records"]]
    return summary


def executor_view(record, tasks) -> dict:
    """What each Executor reads about one measured episode (``record``)."""
    descriptions = {task["id"]: task.get("description") for task in tasks}
    items = {item.get("id"): item for item in record.get("evidence", []) if isinstance(item, dict)}
    evidence = []
    for check in record["checks"]:
        item = items.get(check["evidence_id"], {})
        entry = {"id": check["evidence_id"], "task_id": check["task_id"],
                 "description": descriptions.get(check["task_id"])}
        if check["status"] != "computed":
            entry.update(status="not performed", summary={"text": _NOT_PERFORMED.get(check["status"], "not performed")})
            evidence.append(entry)
            continue
        entry["summary"] = _tool_output(item, check)
        # Record examples a tool returned are the records it cites; listing
        # their IDs again would say the same thing twice.
        examples = entry["summary"].get("records")
        shown = {row.get("id") for row in examples if isinstance(row, dict)} if isinstance(examples, list) else set()
        cited = [event for event in check["event_ids"] if event not in shown]
        if cited:
            entry["event_ids"] = cited
        if check["truncated"]:
            entry["truncated"] = True
        evidence.append(entry)
    own = {key: value for key, value in record.get("activity_counts", {}).items() if value}
    everything = {key: value for key, value in record.get("history", {}).get("activity_counts", {}).items() if value}
    # start and end are always null: the episode is analysed whole.
    return {"subject": {"id": record["subject"], "user": record["user"], "start": None, "end": None,
                        "records": own, "all_records": everything},
            "evidence": evidence}


def executor_views(results, tasks) -> dict:
    """``executor_view`` of every measured episode, by subject."""
    return {record["subject"]: executor_view(record, tasks) for record in results
            if isinstance(record.get("checks"), list)}


CHECK_COLUMNS = ["task_id", "description", "activity_types", "tool_name", "status", "assessment",
                 "needs_attention", "finding", "bearing", "executor_result", "evidence_id", "supporting_events",
                 "event_ids", "tool_error"]


def check_rows(report) -> list[dict]:
    """One row per check of the (single) episode in ``report``."""
    failures = {failure["task_id"]: failure.get("error") for failure in report.get("tool_failures") or []}
    tasks = {task["id"]: task for task in report.get("tasks") or []}
    answer = next(iter(report.get("assessments") or []), None) or {}
    bearings = {item.get("task_id"): item for item in answer.get("subtasks") or [] if isinstance(item, dict)}
    rows = []
    for record in report.get("results") or []:
        for check in record.get("checks") or []:
            task = tasks.get(check["task_id"], {})
            bearing = bearings.get(check["task_id"], {})
            rows.append({"task_id": check["task_id"], "description": task.get("description"),
                         "activity_types": "; ".join(task.get("activity_types", [])),
                         "tool_name": check.get("tool_name"), "status": check["status"],
                         "assessment": check["assessment"], "needs_attention": check.get("attention"),
                         "finding": check.get("finding"), "bearing": bearing.get("bearing"),
                         "executor_result": bearing.get("result"), "evidence_id": check.get("evidence_id"),
                         "supporting_events": len(check.get("event_ids", [])),
                         "event_ids": "; ".join(check.get("event_ids", [])[:20]),
                         "tool_error": failures.get(check["task_id"])})
    return rows


def write_checks(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(CHECK_COLUMNS)
        for row in rows:
            writer.writerow([cell(row.get(column)) for column in CHECK_COLUMNS])
