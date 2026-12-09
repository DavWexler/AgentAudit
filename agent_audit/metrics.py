"""Tool evidence, taken apart into spreadsheet cells.

The paper's Executors read a generated tool's finding as a sentence. A
spreadsheet needs the numbers behind that sentence in columns of their own, so
the same check can be lined up across every subject in the run. The tools
already return them: the Tool Builder contract (paper III-C) asks for a summary
whose ``text`` ends with the assessment and whose remaining keys are the JSON
numbers, strings and lists the tool computed. This module splits those keys into
cells and recovers the assessment -- the paper's tool decoration, III-C3 -- from
``summary.assessment``, or from the end of the finding when a tool wrote it only
into the sentence.

Nothing here interprets a finding. A cell is what the tool reported; whether a
cell answers a question is the Executors' job, and without ``--executor-mode``
nobody makes that call. "Needs attention" means a measurement differs from what
its tool compared it with -- the subject's reference records -- as the tool
itself states in ``summary.needs_attention``, whatever words its assessment
uses; it does not mean that a policy was broken or that anyone intended anything.
"""
from __future__ import annotations

import math
import re

# The assessments the Tool Builder's examples end a comparison with the
# subject's reference records with. The paper's fourth, "untrusted", is a
# judgment rather than a comparison, so a tool that still writes it is reported
# as it wrote it, as is any other label a tool chooses.
ASSESSMENTS = ("above average", "below average", "new", "within normal range")
# A tool that measures the records alone, or has nothing to compare them with,
# says so. Whether its value stands out is for the cohort columns to show, so
# it is neither flagged nor cleared.
NOT_COMPARED = "not compared"
LABELS = (*ASSESSMENTS, NOT_COMPARED)
# Analyses made before v5 compared with earlier records and said "first time".
EARLIER_LABELS = ("first time",)
_KNOWN = (*LABELS, *EARLIER_LABELS)
_LABEL_PATTERNS = {label: re.compile(r"\b" + re.escape(label) + r"\b") for label in _KNOWN}
NOT_PERFORMED = "not performed"
# Declarative query tools state neither an assessment nor whether their finding
# needs attention, so both are read from the query:
# a filter that matched found what it looked for, an unfiltered query counted.
OBSERVED, NONE_OBSERVED, COUNTED = "observed", "none observed", "counted"
ATTENTION = frozenset({"above average", "below average", "new", "first time", OBSERVED})
QUIET = frozenset({"within normal range", NONE_OBSERVED, NOT_PERFORMED})

# Summary keys that are not measurements: the finding itself, the assessment
# (which gets its own column), the runner's provenance, and the bounded record
# examples, which are evidence rather than a computed quantity.
NOT_METRICS = frozenset({"text", "assessment", "needs_attention", "_execution", "records", "group_by"})
MAX_CELLS = 40
_MAX_DEPTH = 3
_MAX_TEXT = 200
_MAX_FINDING = 600
_WHITESPACE = re.compile(r"\s+")


def compact(value, limit: int) -> str:
    """One line of at most ``limit`` characters; log text is arbitrary."""
    text = _WHITESPACE.sub(" ", str(value)).strip()
    return text if len(text) <= limit else text[:limit] + "..."


def status_of(item) -> str:
    """computed, skipped (no records of the check's activity types), or not_built."""
    if not item.get("skipped"):
        return "computed"
    return "not_built" if item.get("tool_name") is None else "skipped"


def _stated(value: str) -> str | None:
    lowered = _WHITESPACE.sub(" ", value).strip().lower()
    return next((phrase for phrase in _KNOWN if _LABEL_PATTERNS[phrase].search(lowered)), None)


def _last_label(text: str) -> str | None:
    """The label that ends the sentence: the one whose last whole-word match comes last."""
    lowered = text.lower()
    found = [(match.start(), label) for label in _KNOWN
             for match in list(_LABEL_PATTERNS[label].finditer(lowered))[-1:]]
    return max(found)[1] if found else None


def assessment_of(item) -> str:
    """The tool's own assessment of its finding, however the tool recorded it."""
    if item.get("skipped"):
        return NOT_PERFORMED
    summary = item.get("summary") if isinstance(item.get("summary"), dict) else {}
    stated = summary.get("assessment")
    if isinstance(stated, str) and stated.strip():
        return _stated(stated) or compact(stated.lower().rstrip("."), 60)
    text = summary.get("text")
    if isinstance(text, str):
        # The prompt asks the finding to END with its assessment, so the last
        # phrase in the sentence is the conclusion rather than the preamble.
        phrase = _last_label(text)
        if phrase:
            return phrase
    count = summary.get("count")
    if isinstance(count, int) and not isinstance(count, bool):
        query = item.get("query") if isinstance(item.get("query"), dict) else {}
        if not query.get("filters"):
            # A volume count is a measurement, not a finding: how many records a
            # subject produced is only notable next to the other subjects, which
            # is what the cohort columns are for.
            return COUNTED
        return OBSERVED if count else NONE_OBSERVED
    return "reported"


def attention(assessment) -> bool | None:
    """Whether an assessment label stands out; None when the label is not one of ours."""
    if assessment in ATTENTION:
        return True
    if assessment in QUIET:
        return False
    return None


def attention_of(item, assessment) -> bool | None:
    """Whether the check's finding needs attention, as its tool stated it.

    A generated tool states it itself in ``summary.needs_attention`` (null when
    it compared nothing), so a label of its own -- "significant shift
    detected" -- counts as well as one of the examples'. Query tools, and tools
    of analyses made before tools stated it, fall back to the assessment label.
    """
    if item.get("skipped"):
        return False
    summary = item.get("summary") if isinstance(item.get("summary"), dict) else {}
    stated = summary.get("needs_attention", "unstated")
    if stated is None or type(stated) is bool:
        return stated
    return attention(assessment)


def finding_of(item) -> str:
    """The sentence the tool reported, bounded to one spreadsheet cell."""
    summary = item.get("summary") if isinstance(item.get("summary"), dict) else {}
    text = summary.get("text")
    if isinstance(text, str) and text.strip():
        return compact(text, _MAX_FINDING)
    count = summary.get("count")
    if isinstance(count, int) and not isinstance(count, bool):
        return f"{count} matching records."
    return ""


def _flatten(key: str, value, cells: dict, limit: int, dense: set, depth: int = 0) -> bool:
    """Add ``value`` to ``cells`` as one or more named cells.

    ``dense`` collects the keys whose absence for another subject means zero
    rather than unknown: a group aggregate names only the groups that occurred,
    so a subject the check ran on but which produced no records for a group
    scored zero there, and ranking the column needs to know that.

    Returns False once the cell budget is spent, which the caller records as a
    truncation rather than dropping measurements silently.
    """
    if len(cells) >= limit:
        return False
    if value is None or isinstance(value, (str, bool)):
        cells[key] = compact(value, _MAX_TEXT) if isinstance(value, str) else value
        return True
    if isinstance(value, (int, float)):
        cells[key] = value if not isinstance(value, float) or math.isfinite(value) else None
        return True
    if isinstance(value, dict):
        if depth >= _MAX_DEPTH:
            cells[key + "#keys"] = len(value)
            return True
        for name, item in value.items():
            if isinstance(name, str) and not _flatten(f"{key}.{name}", item, cells, limit, dense, depth + 1):
                return False
        return True
    if isinstance(value, list):
        if value and all(isinstance(item, dict) and set(item) == {"value", "count"} for item in value):
            # A group_count aggregate: one column per group the tool observed.
            for item in value:
                column = f"{key}[{compact(item['value'], 60)}]"
                if not _flatten(column, item["count"], cells, limit, dense, depth + 1):
                    return False
                dense.add(column)
            return True
        cells[key + "#count"] = len(value)
        if all(item is None or isinstance(item, (str, int, float, bool)) for item in value):
            cells[key] = compact("; ".join("" if item is None else str(item) for item in value), _MAX_TEXT)
        return True
    return True


def metric_cells(item, limit: int = MAX_CELLS) -> tuple[dict, bool, set]:
    """Every quantity the tool computed for this subject.

    Returns the cells, whether the cell budget cut any off, and the keys whose
    absence elsewhere means zero rather than unknown.
    """
    summary = item.get("summary") if isinstance(item.get("summary"), dict) else {}
    cells: dict = {}
    dense: set = set()
    for name, value in summary.items():
        if not isinstance(name, str) or name in NOT_METRICS:
            continue
        if not _flatten(name, value, cells, limit, dense):
            return cells, True, dense
    return cells, False, dense


def subject_checks(tasks, evidence, limit: int = MAX_CELLS) -> list[dict]:
    """One row per sub-task: the tool's finding, its assessment, its measurements.

    Every sub-task appears, including the ones whose tool could not be built and
    the ones skipped because the window holds no records of their activity
    types. A check missing from the table would read as a check that passed.
    """
    by_task = {}
    for item in evidence:
        by_task.setdefault(item.get("task_id"), item)
    checks = []
    for task in tasks:
        item = by_task.get(task["id"])
        if item is None:
            checks.append({"task_id": task["id"], "tool_name": None, "status": "missing",
                           "assessment": NOT_PERFORMED, "attention": False,
                           "finding": "No evidence item was produced for this check.",
                           "evidence_id": None, "event_ids": [], "truncated": False,
                           "metrics": {}, "metrics_truncated": False, "zero_when_absent": []})
            continue
        cells, truncated, dense = metric_cells(item, limit)
        assessment = assessment_of(item)
        checks.append({"task_id": task["id"], "tool_name": item.get("tool_name"),
                       "status": status_of(item), "assessment": assessment,
                       "attention": attention_of(item, assessment), "finding": finding_of(item),
                       "evidence_id": item.get("id"),
                       "event_ids": [event for event in item.get("event_ids") or [] if isinstance(event, str)],
                       "truncated": bool(item.get("truncated")),
                       "metrics": cells, "metrics_truncated": truncated,
                       "zero_when_absent": sorted(dense)})
    return checks
