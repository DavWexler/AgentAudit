"""The prepared audit: every subject against every check, and the transpose.

A run produces one finding per subject per sub-task. Read one subject at a time
that is a stack of paragraphs; read it as a table it is an audit. So the same
findings are written twice, once with a row per subject and once with a row per
check, together with the long forms a pivot table is built from and the
cross-subject distribution of every metric the tools computed.

The distribution is the part the paper's Executor never had. Its tools compare a
window with the subject's own history; an operator asking whether one user is
taking more than their share needs that user compared with the others, so every
numeric metric carries each subject's rank, percentile, z-score and share of the
run total. Those are descriptions of the run, not thresholds: nothing here
decides that a rank of 1 is a problem.
"""
from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

from . import metrics

_FORMULA_LEAD = ("=", "+", "-", "@", "\t", "\r")
_MAX_LIST_CELL = 300


def cell(value) -> str:
    """One CSV cell: numbers as numbers, and log text that cannot run as a formula.

    Field values come from audited logs, which are untrusted input, and a text
    cell beginning with = + - or @ is a formula to Excel, Sheets and
    LibreOffice. Text that starts with one is prefixed with an apostrophe.
    Numbers are formatted here rather than copied from the log, so a negative
    number is never mistaken for a formula and never quoted.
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


def _round(value, places=4):
    return None if value is None else round(value, places)


def _numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _numeric_stats(values) -> dict:
    ordered = sorted(values)
    count = len(ordered)
    return {"subjects": count, "min": ordered[0], "p50": _round(statistics.median(ordered)),
            "mean": _round(statistics.fmean(ordered)), "p90": ordered[min(count - 1, int(math.ceil(0.9 * count)) - 1)],
            "max": ordered[-1], "stdev": _round(statistics.pstdev(ordered) if count > 1 else 0.0),
            "total": _round(math.fsum(ordered)),
            # How many subjects did this at all: the difference between one
            # subject taking the largest share and one subject being the only one.
            "nonzero_subjects": sum(1 for value in ordered if value)}


def _categorical_stats(values) -> dict:
    counts: dict = {}
    for value in values:
        counts[cell(value)] = counts.get(cell(value), 0) + 1
    common = max(counts.items(), key=lambda pair: (pair[1], pair[0])) if counts else ("", 0)
    return {"subjects": len(values), "distinct": len(counts),
            "most_common": common[0], "most_common_count": common[1]}


def _placement(values: dict, numeric: bool) -> dict:
    """Where each subject sits among the others for one metric.

    Rank 1 is the largest value and ties share the better rank, as in a league
    table. The percentile is the share of subjects at or below the value, so the
    largest is always 100. ``share`` is only meaningful for quantities that add
    up, so it is reported only when no value is negative and the total is
    positive.
    """
    if not numeric or not values:
        return {subject: {"value": value} for subject, value in values.items()}
    ordered = sorted(values.values(), reverse=True)
    count = len(ordered)
    total = math.fsum(ordered)
    mean = statistics.fmean(ordered)
    stdev = statistics.pstdev(ordered) if count > 1 else 0.0
    shareable = total > 0 and ordered[-1] >= 0
    placement = {}
    for subject, value in values.items():
        at_or_below = sum(1 for other in ordered if other <= value)
        placement[subject] = {
            "value": value, "rank": sum(1 for other in ordered if other > value) + 1, "of": count,
            "percentile": _round(100.0 * at_or_below / count, 2),
            "z_score": _round((value - mean) / stdev, 3) if stdev else None,
            "share_of_total": _round(value / total, 4) if shareable else None}
    return placement


def cohort(results, tasks) -> dict:
    """Every metric the tools computed, indexed by metric and by subject.

    Only subjects whose analysis completed contribute: an interrupted subject
    has no measurements, and counting it as a zero would move every other
    subject's rank.
    """
    prepared = [record for record in results if isinstance(record.get("checks"), list)]
    task_order = {task["id"]: index for index, task in enumerate(tasks)}
    entries: dict = {}
    computed: dict = {}
    dense: set = set()
    for record in prepared:
        for check in record["checks"]:
            if check["status"] == "computed":
                computed.setdefault(check["task_id"], set()).add(record["subject"])
            dense.update(f"{check['task_id']}::{key}" for key in check.get("zero_when_absent", []))
            for key, value in check.get("metrics", {}).items():
                identifier = f"{check['task_id']}::{key}"
                entry = entries.setdefault(identifier, {
                    "metric": identifier, "task_id": check["task_id"], "key": key,
                    "tool_name": check.get("tool_name"), "order": len(entries), "values": {}})
                entry["values"][record["subject"]] = value
    ordered = sorted(entries.values(), key=lambda entry: (task_order.get(entry["task_id"], len(task_order)),
                                                          entry["order"]))
    for entry in ordered:
        if entry["metric"] in dense:
            # A group the tool never named did not occur for that subject. Left
            # blank it would drop the subject out of the column's ranking, as
            # though the check had not run for it.
            for subject in computed.get(entry["task_id"], ()):
                entry["values"].setdefault(subject, 0)
        values = list(entry["values"].values())
        entry["numeric"] = bool(values) and all(_numeric(value) for value in values)
        entry["stats"] = _numeric_stats(values) if entry["numeric"] else _categorical_stats(values)
        entry["placement"] = _placement(entry["values"], entry["numeric"])
        entry.pop("order")
    assessments: dict = {}
    for record in prepared:
        for check in record["checks"]:
            bucket = assessments.setdefault(check["task_id"], {})
            bucket[check["assessment"]] = bucket.get(check["assessment"], 0) + 1
    return {"subjects": [record["subject"] for record in prepared], "metrics": ordered,
            "assessments": assessments,
            "note": "Statistics cover the subjects whose analysis completed. Rank 1 is the largest value."}


def definitions(cohort_view) -> list[dict]:
    """The cohort without per-subject values, for the JSON report."""
    return [{key: entry[key] for key in ("metric", "task_id", "tool_name", "key", "numeric", "stats")}
            for entry in cohort_view["metrics"]]


# Why a check was not performed, as the Executors read it.
_NOT_PERFORMED = {"skipped": "not performed: the subject has no records of its activity types",
                  "not_built": "not performed: no tool could be built for it",
                  "missing": "not performed: no tool output was produced"}


def _standing(entry, place, run_size) -> dict:
    """Where one subject's value sits among the run's, without the value itself.

    The value is in the tool's own output next to it. A percentile adds
    nothing to a rank out of a known count, so only the rank is given, with
    its count when fewer subjects than the run have the metric.
    """
    stats = entry["stats"]
    if not entry["numeric"]:
        return {"most_common": stats["most_common"], "distinct": stats["distinct"]}
    row = {"rank": place["rank"]}
    if place["of"] != run_size:
        row["of"] = place["of"]
    row.update(z=place["z_score"], share=place["share_of_total"], min=stats["min"], median=stats["p50"],
               mean=stats["mean"], max=stats["max"], nonzero=stats["nonzero_subjects"])
    return row


def _tool_output(item, check) -> dict:
    """The tool's summary as the Executors read it: each fact once.

    The runner's provenance is dropped, the assessment is dropped when the
    finding already ends with it, and a query tool's records lose the subject
    they all belong to. A query tool states no assessment, so the one read from
    its query is added; the sentence the tables give it would only restate its
    count, so it gets none.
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


def executor_views(cohort_view, results, limit: int, tasks) -> dict:
    """What each Executor reads about one subject, with nothing stated twice.

    One evidence entry per check, in the Decomposer's order, holds what the
    check measures, the tool's output, the records it cites, and where the
    subject stands in the run on that check's most distinctive values. The
    cohort is bounded, because a run with many tools produces more metrics than
    an Executor request can carry: the metrics kept are the ones where the
    subject is furthest from the rest of the run, since a metric on which
    everyone agrees cannot distinguish this subject, and the number left out
    is stated rather than hidden.

    A run of one subject -- one uploaded agent log -- has no others to place it
    among, so its view carries no cohort, no assessment counts and no ``run``
    (``alone``).
    """
    descriptions = {task["id"]: task.get("description") for task in tasks}
    run_size = len(cohort_view["subjects"])
    compared = run_size > 1
    views = {}
    for record in results:
        if not isinstance(record.get("checks"), list):
            continue
        subject = record["subject"]
        rows = []
        for order, entry in enumerate(cohort_view["metrics"]):
            place = entry["placement"].get(subject)
            if place is not None:
                rows.append((order, abs(place.get("z_score") or 0.0), entry, place))
        kept = sorted(rows, key=lambda item: (-item[1], item[0]))[:limit]
        standing: dict = {}
        for _, _, entry, place in sorted(kept, key=lambda item: item[0]):
            standing.setdefault(entry["task_id"], {})[entry["key"]] = _standing(entry, place, run_size)
        items = {item.get("id"): item for item in record.get("evidence", []) if isinstance(item, dict)}
        evidence = []
        for check in record["checks"]:
            item = items.get(check["evidence_id"], {})
            entry = {"id": check["evidence_id"], "task_id": check["task_id"],
                     "description": descriptions.get(check["task_id"])}
            if check["status"] != "computed":
                entry.update(status="not performed",
                             summary={"text": _NOT_PERFORMED.get(check["status"], "not performed")})
                evidence.append(entry)
                continue
            entry["summary"] = _tool_output(item, check)
            if isinstance(item.get("query"), dict):
                entry["query"] = item["query"]
            # A query's record examples are the records it cites; listing their
            # IDs again would say the same thing twice.
            examples = entry["summary"].get("records")
            shown = {row.get("id") for row in examples if isinstance(row, dict)} if isinstance(examples, list) else set()
            cited = [event for event in check["event_ids"] if event not in shown]
            if cited:
                entry["event_ids"] = cited
            if check["truncated"]:
                entry["truncated"] = True
            if standing.get(check["task_id"]) and compared:
                entry["cohort"] = standing[check["task_id"]]
            counts = cohort_view["assessments"].get(check["task_id"])
            if counts and compared:
                entry["assessments_in_run"] = counts
            evidence.append(entry)
        own = {key: value for key, value in record.get("activity_counts", {}).items() if value}
        everything = {key: value for key, value in record.get("history", {}).get("activity_counts", {}).items()
                      if value}
        window = record.get("window", {})
        views[subject] = {
            "subject": {"id": subject, "user": record["user"], "start": window.get("start"),
                        "end": window.get("end"), "records": own, "all_records": everything},
            **({"run": {"subjects": run_size, "values_not_shown": max(0, len(rows) - len(kept))}}
               if compared else {}),
            "evidence": evidence}
    return views


def alone(view) -> bool:
    """Whether the view is of a run's only subject, with no cohort to read."""
    return "run" not in view


def _sheet(name, description, columns, rows) -> dict:
    return {"name": name, "description": description, "columns": list(columns), "rows": rows}


def _activities(results) -> list[str]:
    found: set = set()
    for record in results:
        found.update(record.get("activity_counts", {}))
        found.update(record.get("history", {}).get("activity_counts", {}))
    return sorted(found)


def _identity(record) -> dict:
    window = record.get("window", {})
    return {"subject": record.get("subject"), "user": record.get("user"),
            "window_start": window.get("start"), "window_end": window.get("end")}


def _flagged(record) -> list[str]:
    return [check["task_id"] for check in record.get("checks", []) if check.get("attention")]


def _subjects_sheet(results, answers) -> dict:
    columns = ["subject", "user", "window_start", "window_end", "status", "window_days", "window_events",
               "history_events", "history_start", "history_end", "checks", "computed", "skipped",
               "not_built", "needs_attention", "attention_checks", "note"]
    if answers:
        columns[5:5] = ["answer", "consensus", "review_required"]
    rows = []
    for record in results:
        checks = record.get("checks", [])
        window, history = record.get("window", {}), record.get("history", {})
        answer = answers.get(record.get("subject"), {})
        row = {**_identity(record), "status": record.get("status"),
               "window_days": window.get("days"), "window_events": window.get("event_count"),
               "history_events": history.get("event_count"), "history_start": history.get("first_timestamp"),
               "history_end": history.get("last_timestamp"), "checks": len(checks),
               "computed": sum(check["status"] == "computed" for check in checks),
               "skipped": sum(check["status"] == "skipped" for check in checks),
               "not_built": sum(check["status"] in ("not_built", "missing") for check in checks),
               "needs_attention": len(_flagged(record)), "attention_checks": "; ".join(_flagged(record)),
               "note": record.get("rationale") if record.get("status") != "complete" else ""}
        if answers:
            row.update(answer=answer.get("answer"), consensus=answer.get("consensus"),
                       review_required=answer.get("review_required"))
        rows.append(row)
    return _sheet("subjects", "One row per audited subject: size, coverage, and how many checks stood out.",
                  columns, rows)


def _users_sheet(results, answers) -> dict:
    columns = ["user", "subjects", "window_events", "history_events", "needs_attention",
               "attention_checks", "incomplete_subjects"]
    if answers:
        columns[2:2] = ["answered_yes", "answered_no", "answer_unavailable"]
    users: dict = {}
    for record in results:
        user = record.get("user")
        row = users.setdefault(user, {"user": user, "subjects": 0, "window_events": 0, "history_events": 0,
                                      "needs_attention": 0, "_checks": set(), "incomplete_subjects": 0,
                                      "answered_yes": 0, "answered_no": 0, "answer_unavailable": 0})
        row["subjects"] += 1
        row["window_events"] += record.get("window", {}).get("event_count") or 0
        # One user's history is the same history in every one of its windows.
        row["history_events"] = record.get("history", {}).get("event_count") or row["history_events"]
        row["needs_attention"] += len(_flagged(record))
        row["_checks"].update(_flagged(record))
        row["incomplete_subjects"] += record.get("status") != "complete"
        answer = answers.get(record.get("subject"), {}).get("answer")
        row["answered_yes" if answer == "yes" else "answered_no" if answer == "no" else "answer_unavailable"] += 1
    rows = []
    for row in users.values():
        row["attention_checks"] = "; ".join(sorted(row.pop("_checks")))
        rows.append(row)
    return _sheet("users", "One row per user, summing that user's windows.", columns, rows)


def _checks_sheet(report, cohort_view) -> dict:
    tools = {tool["task_id"]: tool for tool in report.get("tools", [])}
    failures = {failure["task_id"]: failure for failure in report.get("tool_failures", [])}
    passed: dict = {}
    for test in report.get("tool_tests", []):
        bucket = passed.setdefault(test.get("tool"), {"invocation": 0, "review": 0})
        bucket[test.get("kind", "invocation")] = bucket.get(test.get("kind", "invocation"), 0) + 1
    by_task: dict = {}
    for record in report.get("results", []):
        for check in record.get("checks", []):
            bucket = by_task.setdefault(check["task_id"], {"computed": 0, "skipped": 0, "not_built": 0,
                                                           "attention": 0})
            bucket[check["status"] if check["status"] in bucket else "not_built"] += 1
            bucket["attention"] += bool(check.get("attention"))
    keys: dict = {}
    for entry in cohort_view["metrics"]:
        keys.setdefault(entry["task_id"], []).append(entry["key"])
    rows = []
    for task in report.get("tasks", []):
        tool = tools.get(task["id"], {})
        counts = by_task.get(task["id"], {"computed": 0, "skipped": 0, "not_built": 0, "attention": 0})
        tests = passed.get(tool.get("name"), {"invocation": 0, "review": 0})
        assessments = cohort_view["assessments"].get(task["id"], {})
        rows.append({"task_id": task["id"], "description": task["description"],
                     "expected_result": task.get("expected_result"),
                     "activity_types": "; ".join(task.get("activity_types", [])),
                     "tool_name": tool.get("name"), "tool_kind": tool.get("kind"),
                     "tool_built": task["id"] not in failures,
                     "tool_error": failures.get(task["id"], {}).get("error"),
                     "invocation_tests_passed": tests.get("invocation", 0),
                     "accuracy_review_passed": bool(tests.get("review", 0)),
                     "subjects_computed": counts["computed"], "subjects_skipped": counts["skipped"],
                     "subjects_not_built": counts["not_built"], "subjects_needing_attention": counts["attention"],
                     "assessments": "; ".join(f"{name}: {count}" for name, count in sorted(assessments.items())),
                     "metrics": "; ".join(keys.get(task["id"], []))})
    return _sheet("checks", "One row per sub-task the Decomposer specified: what it measures, the tool "
                            "that computes it, and how the run turned out for it.",
                  ["task_id", "description", "expected_result", "activity_types", "tool_name", "tool_kind",
                   "tool_built", "tool_error", "invocation_tests_passed", "accuracy_review_passed",
                   "subjects_computed", "subjects_skipped", "subjects_not_built",
                   "subjects_needing_attention", "assessments", "metrics"], rows)


def _findings_sheet(report) -> dict:
    descriptions = {task["id"]: task["description"] for task in report.get("tasks", [])}
    rows = []
    for record in report.get("results", []):
        for check in record.get("checks", []):
            rows.append({**_identity(record), "task_id": check["task_id"],
                         "task_description": descriptions.get(check["task_id"]),
                         "tool_name": check.get("tool_name"), "status": check["status"],
                         "assessment": check["assessment"], "needs_attention": check.get("attention"),
                         "finding": check.get("finding"), "evidence_id": check.get("evidence_id"),
                         "supporting_events": len(check.get("event_ids", [])),
                         "event_ids": "; ".join(check.get("event_ids", [])[:20]),
                         "more_events_exist": check.get("truncated")})
    return _sheet("findings", "One row per subject and check: the finding exactly as the tool reported it.",
                  ["subject", "user", "window_start", "window_end", "task_id", "task_description",
                   "tool_name", "status", "assessment", "needs_attention", "finding", "evidence_id",
                   "supporting_events", "event_ids", "more_events_exist"], rows)


def _metrics_long_sheet(results, cohort_view) -> dict:
    users = {record["subject"]: record.get("user") for record in results}
    rows = []
    for entry in cohort_view["metrics"]:
        for subject, place in entry["placement"].items():
            rows.append({"subject": subject, "user": users.get(subject), "task_id": entry["task_id"],
                         "tool_name": entry["tool_name"], "metric": entry["metric"], "key": entry["key"],
                         "value": place["value"], "numeric": entry["numeric"], "rank": place.get("rank"),
                         "of": place.get("of"), "percentile": place.get("percentile"),
                         "z_score": place.get("z_score"), "share_of_total": place.get("share_of_total"),
                         "cohort_min": entry["stats"].get("min"), "cohort_median": entry["stats"].get("p50"),
                         "cohort_max": entry["stats"].get("max")})
    return _sheet("metrics_long", "One row per subject and metric, with that subject's place in the run. "
                                  "This is the sheet to build a pivot table from.",
                  ["subject", "user", "task_id", "tool_name", "metric", "key", "value", "numeric", "rank",
                   "of", "percentile", "z_score", "share_of_total", "cohort_min", "cohort_median",
                   "cohort_max"], rows)


def _metric_stats_sheet(cohort_view) -> dict:
    rows = []
    for entry in cohort_view["metrics"]:
        stats = entry["stats"]
        # Subjects holding the largest values; a subject at the column's own
        # minimum leads nothing, and listing every tied zero says nothing.
        leaders = [(subject, place) for subject, place in
                   sorted(entry["placement"].items(),
                          key=lambda pair: (-(pair[1]["value"] if entry["numeric"] else 0), pair[0]))[:5]
                   if entry["numeric"] and place["value"] > stats["min"]]
        rows.append({"metric": entry["metric"], "task_id": entry["task_id"], "tool_name": entry["tool_name"],
                     "key": entry["key"], "type": "numeric" if entry["numeric"] else "categorical",
                     "subjects": stats["subjects"], "min": stats.get("min"), "p50": stats.get("p50"),
                     "mean": stats.get("mean"), "p90": stats.get("p90"), "max": stats.get("max"),
                     "stdev": stats.get("stdev"), "total": stats.get("total"),
                     "nonzero_subjects": stats.get("nonzero_subjects"),
                     "distinct": stats.get("distinct"), "most_common": stats.get("most_common"),
                     "most_common_count": stats.get("most_common_count"),
                     "top_subjects": "; ".join(f"{subject}={cell(place['value'])}"
                                               for subject, place in leaders)})
    return _sheet("metric_stats", "One row per metric: how it is distributed across the run, and which "
                                  "subjects hold the largest values.",
                  ["metric", "task_id", "tool_name", "key", "type", "subjects", "min", "p50", "mean", "p90",
                   "max", "stdev", "total", "nonzero_subjects", "distinct", "most_common",
                   "most_common_count", "top_subjects"], rows)


def _subject_check_sheets(results, report) -> list[dict]:
    subjects = [record["subject"] for record in results]
    users = {record["subject"]: record.get("user") for record in results}
    tasks = [task["id"] for task in report.get("tasks", [])]
    assessment = {(record["subject"], check["task_id"]): check["assessment"]
                  for record in results for check in record.get("checks", [])}
    by_subject = [{"subject": subject, "user": users[subject],
                   **{task: assessment.get((subject, task), "") for task in tasks}}
                  for subject in subjects]
    tools = {tool["task_id"]: tool.get("name") for tool in report.get("tools", [])}
    by_check = [{"task_id": task, "tool_name": tools.get(task),
                 **{subject: assessment.get((subject, task), "") for subject in subjects}}
                for task in tasks]
    return [_sheet("subject_by_check", "Subjects down, checks across; each cell is the tool's assessment.",
                   ["subject", "user"] + tasks, by_subject),
            _sheet("check_by_subject", "The same table transposed: checks down, subjects across.",
                   ["task_id", "tool_name"] + subjects, by_check)]


def _subject_metric_sheets(results, cohort_view) -> list[dict]:
    subjects = [record["subject"] for record in results]
    users = {record["subject"]: record.get("user") for record in results}
    entries = cohort_view["metrics"]
    columns = [entry["metric"] for entry in entries]
    values = {entry["metric"]: entry["values"] for entry in entries}
    by_subject = [{"subject": subject, "user": users[subject],
                   **{column: values[column].get(subject) for column in columns}} for subject in subjects]
    by_metric = [{"metric": entry["metric"], "task_id": entry["task_id"], "key": entry["key"],
                  **{subject: entry["values"].get(subject) for subject in subjects}} for entry in entries]
    return [_sheet("subject_by_metric", "Subjects down, every computed metric across.",
                   ["subject", "user"] + columns, by_subject),
            _sheet("metric_by_subject", "The same table transposed: metrics down, subjects across.",
                   ["metric", "task_id", "key"] + subjects, by_metric)]


def _subject_activity_sheets(results) -> list[dict]:
    activities = _activities(results)
    rows = []
    for record in results:
        counts = record.get("activity_counts", {})
        history = record.get("history", {}).get("activity_counts", {})
        days = record.get("window", {}).get("days") or 0
        row = {**_identity(record), "window_days": record.get("window", {}).get("days"),
               "window_events": record.get("window", {}).get("event_count"),
               "history_events": record.get("history", {}).get("event_count")}
        for activity in activities:
            row[activity] = counts.get(activity, 0)
            row[f"{activity}_per_day"] = _round(counts.get(activity, 0) / days, 3) if days else None
            row[f"{activity}_history"] = history.get(activity, 0)
        rows.append(row)
    columns = (["subject", "user", "window_start", "window_end", "window_days", "window_events",
                "history_events"]
               + [name for activity in activities
                  for name in (activity, f"{activity}_per_day", f"{activity}_history")])
    transposed = [{"activity": activity,
                   **{record["subject"]: record.get("activity_counts", {}).get(activity, 0)
                      for record in results}} for activity in activities]
    return [_sheet("subject_by_activity", "Subjects down, activity categories across: records in the "
                                          "window, the same per day, and the whole history for comparison.",
                   columns, rows),
            _sheet("activity_by_subject", "Window record counts transposed: activities down, subjects across.",
                   ["activity"] + [record["subject"] for record in results], transposed)]


def _answer_sheets(report, answers) -> list[dict]:
    question = report.get("question")
    rows = []
    for record in report.get("results", []):
        answer = answers.get(record.get("subject"))
        if answer is None:
            continue
        bearings = [subtask.get("bearing") for subtask in answer.get("subtasks", [])]
        rows.append({**_identity(record), "question": question, "answer": answer.get("answer"),
                     "status": answer.get("status"), "consensus": answer.get("consensus"),
                     "review_required": answer.get("review_required"),
                     "debate_rounds": answer.get("debate_rounds"),
                     "supports": bearings.count("supports"), "contradicts": bearings.count("contradicts"),
                     "neutral": bearings.count("neutral"), "not_performed": bearings.count("not_performed"),
                     "observed_behavior": answer.get("observed_behavior"),
                     "basis_of_judgment": answer.get("basis_of_judgment"),
                     "rationale": answer.get("rationale")})
    tasks = [task["id"] for task in report.get("tasks", [])]
    bearing = {(subject, subtask["task_id"]): subtask.get("bearing")
               for subject, answer in answers.items() for subtask in answer.get("subtasks", [])}
    matrix = [{"subject": row["subject"], "user": row["user"], "answer": row["answer"],
               **{task: bearing.get((row["subject"], task), "") for task in tasks}} for row in rows]
    detail = [{"subject": subject, "task_id": subtask["task_id"], "bearing": subtask.get("bearing"),
               "result": subtask.get("result"),
               "evidence_ids": "; ".join(subtask.get("evidence_ids", [])),
               "event_ids": "; ".join(subtask.get("event_ids", [])[:20])}
              for subject, answer in answers.items() for subtask in answer.get("subtasks", [])]
    return [_sheet("answers", f"The Executors' answer per subject to: {question}",
                   ["subject", "user", "window_start", "window_end", "question", "answer", "status",
                    "consensus", "review_required", "debate_rounds", "supports", "contradicts", "neutral",
                    "not_performed", "observed_behavior", "basis_of_judgment", "rationale"], rows),
            _sheet("answer_by_check", "Subjects down, checks across; each cell is how that check bears on "
                                      "the question.", ["subject", "user", "answer"] + tasks, matrix),
            _sheet("answer_findings", "One row per subject and check as the Executors filled it in.",
                   ["subject", "task_id", "bearing", "result", "evidence_ids", "event_ids"], detail)]


def build(report, cohort_view) -> list[dict]:
    """Every sheet, in the order a reader should meet them."""
    results = report.get("results", [])
    answers = {answer["subject"]: answer for answer in report.get("assessments") or []
               if isinstance(answer, dict) and answer.get("status") == "complete"}
    sheets = [_subjects_sheet(results, answers), _users_sheet(results, answers),
              _checks_sheet(report, cohort_view), _findings_sheet(report),
              _metrics_long_sheet(results, cohort_view), _metric_stats_sheet(cohort_view)]
    sheets.extend(_subject_check_sheets(results, report))
    sheets.extend(_subject_metric_sheets(results, cohort_view))
    sheets.extend(_subject_activity_sheets(results))
    if answers:
        sheets.extend(_answer_sheets(report, answers))
    return sheets


def write(directory, sheets) -> list[str]:
    """One CSV per sheet plus an index naming what each one holds."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for sheet in sheets:
        path = directory / f"{sheet['name']}.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(sheet["columns"])
            for row in sheet["rows"]:
                writer.writerow([cell(row.get(column)) for column in sheet["columns"]])
        written.append(path.name)
    index = ["# Prepared analysis", "",
             "One CSV per sheet, openable directly or as one workbook. Every value is what a generated "
             "tool computed or what the run recorded; nothing here is a judgment.", ""]
    for sheet in sheets:
        index.append(f"- `{sheet['name']}.csv` ({len(sheet['rows'])} rows x {len(sheet['columns'])} "
                     f"columns): {sheet['description']}")
    index.extend(["", "Text cells that begin with `=`, `+`, `-` or `@` are prefixed with an apostrophe: "
                      "log content is untrusted and a spreadsheet would otherwise run it as a formula.", ""])
    (directory / "README.md").write_text("\n".join(index), encoding="utf-8")
    return written
