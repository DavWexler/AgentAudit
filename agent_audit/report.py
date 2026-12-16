"""The run as one readable page, pointing at the sheets that hold the detail."""
from __future__ import annotations

from . import sheets

_OUTLIERS = 12


def _cell(value) -> str:
    return sheets.cell(value).replace("|", "\\|").replace("<", "&lt;")


def _table(columns, rows) -> list[str]:
    return ["| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
            *("| " + " | ".join(_cell(row.get(column)) for column in columns) + " |" for row in rows)]


def _outliers(cohort_view, limit=_OUTLIERS) -> list[dict]:
    """Where one subject is furthest from the rest of the run, by metric."""
    rows = []
    for entry in cohort_view["metrics"]:
        if not entry["numeric"] or not entry["stats"].get("stdev"):
            continue
        for subject, place in entry["placement"].items():
            if place.get("z_score") is None or place["z_score"] <= 0:
                continue
            rows.append({"subject": subject, "metric": entry["metric"], "value": place["value"],
                         "rank": f"{place['rank']} of {place['of']}", "z_score": place["z_score"],
                         "cohort_median": entry["stats"]["p50"], "cohort_max": entry["stats"]["max"],
                         "share_of_total": place["share_of_total"]})
    return sorted(rows, key=lambda row: (-row["z_score"], row["subject"]))[:limit]


def _rows(tables, name) -> list[dict]:
    return next(table["rows"] for table in tables if table["name"] == name)


def markdown(report, cohort_view, tables) -> str:
    """``tables`` are the sheets already built for this report."""
    manifest = report["manifest"]
    results = report["results"]
    answers = {answer["subject"]: answer for answer in report.get("assessments") or []}
    complete = [record for record in results if record.get("status") == "complete"]
    lines = ["# Prepared analysis", "",
             "The Decomposer and Tool Builder of arXiv:2408.08902v1 (sections III-B and III-C), asked to "
             "measure rather than detect, with the findings tabulated instead of judged.", "",
             f"- Backend: {manifest['backend']}; model: {manifest['model']}",
             f"- Subjects: {len(results)} ({len(complete)} analysed) over "
             f"{manifest['subjects']['users']} user(s), unit: {manifest['subjects']['unit']}",
             f"- Checks: {len(report['tasks'])} sub-tasks, {len(report['tools'])} tools built, "
             f"{len(report['tool_failures'])} not built",
             f"- Metrics computed: {len(cohort_view['metrics'])}",
             f"- Model calls: {report['usage'].get('calls')}; stage: {manifest['stage']}", ""]
    if report.get("question"):
        lines.extend([f"**Question put to the Executors:** {_cell(report['question'])}", ""])
    else:
        lines.extend(["No question was asked: the tables are the whole output, and no model judged any "
                      "subject. Re-run with `--executor-mode \"<question>\"`, or ask one of this "
                      "analysis later with the `ask` command.", ""])
    if manifest["backend"] == "DemoBackend":
        lines.extend(["**This run used scripted responses. It does not measure LLM accuracy.**", ""])
    lines.extend(["## Checks", "",
                  *_table(["task_id", "activity_types", "tool_name", "tool_built", "subjects_computed",
                           "subjects_skipped", "subjects_needing_attention", "assessments"],
                          _rows(tables, "checks")), ""])
    subject_columns = ["subject", "user", "window_events", "computed", "skipped", "not_built",
                       "needs_attention", "attention_checks"]
    if answers:
        subject_columns.insert(2, "answer")
        subject_columns.insert(3, "review_required")
    lines.extend(["## Subjects", "", *_table(subject_columns, _rows(tables, "subjects")), ""])
    outliers = _outliers(cohort_view)
    if outliers:
        lines.extend(["## Where subjects stand out", "",
                      "Largest positive deviations from the run's own mean. A deviation is a description "
                      "of this run, not a threshold and not a finding.", "",
                      *_table(["subject", "metric", "value", "rank", "z_score", "cohort_median",
                               "cohort_max", "share_of_total"], outliers), ""])
    if answers:
        lines.extend(["## Answers", "",
                      *_table(["subject", "user", "answer", "consensus", "debate_rounds", "rationale"],
                              [{"subject": answer.get("subject"), "user": answer.get("user"),
                                "answer": answer.get("answer"), "consensus": answer.get("consensus"),
                                "debate_rounds": answer.get("debate_rounds"),
                                "rationale": answer.get("rationale")}
                               for answer in report["assessments"]]), ""])
    for failure in report.get("tool_failures", []):
        lines.append(f"- No tool could be built for sub-task `{failure['task_id']}` after "
                     f"{failure['attempts']} attempts; the check is reported as not performed: "
                     f"{_cell(failure['error'])}")
    if report.get("tool_failures"):
        lines.append("")
    lines.extend(["## Sheets", "",
                  *(f"- `spreadsheets/{table['name']}.csv`: {table['description']}"
                    for table in tables), "",
                  "## Limitations", "",
                  *(f"- {line}" for line in report.get("limitations", [])), ""])
    return "\n".join(lines)
