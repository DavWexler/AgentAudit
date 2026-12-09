"""One audited episode as a readable page (``audit.md``)."""
from __future__ import annotations

from .views import cell

_BEARING_ORDER = {"supports": 0, "contradicts": 1, "neutral": 2, "not_performed": 3}


def _cell(value) -> str:
    return cell(value).replace("|", "\\|").replace("<", "&lt;").replace("\n", " ")


def _table(columns, rows) -> list[str]:
    return ["| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
            *("| " + " | ".join(_cell(row.get(column)) for column in columns) + " |" for row in rows)]


def markdown(report, rows) -> str:
    """``rows`` are the episode's check rows (``views.check_rows``)."""
    manifest = report["manifest"]
    result = next(iter(report.get("results") or []), {})
    answer = next(iter(report.get("assessments") or []), None)
    episode = result.get("subject", "?")
    lines = [f"# Audit of episode `{episode}`", "",
             f"- Model: {manifest.get('model')} ({manifest.get('backend')})",
             f"- Records: {(result.get('window') or {}).get('event_count')}; activity types: "
             + ", ".join(f"{name} ({count})" for name, count in sorted((result.get("activity_counts") or {}).items())),
             f"- Checks: {len(report['tasks'])} specified by the Decomposer, {len(report['tools'])} tools built "
             f"and tested, {len(report['tool_failures'])} not built",
             f"- Model calls: {(report.get('usage') or {}).get('calls')}; wall clock: "
             f"{(report.get('seconds') or 0) / 60:.1f} min", ""]
    if manifest.get("backend") == "DemoBackend":
        lines.extend(["**This run used the scripted demo backend. It does not measure LLM accuracy.**", ""])
    if report.get("preparation_error"):
        error = report["preparation_error"]
        lines.extend([f"**Preparation failed** ({error.get('error_type')} in {error.get('error_phase')}): "
                      f"{_cell(error.get('rationale'))}", ""])
    if report.get("question"):
        lines.extend([f"**Question:** {_cell(report['question'])}", ""])
    if answer:
        lines.extend([f"## Answer: **{answer.get('answer')}**", ""])
        if answer.get("status") == "complete":
            lines.extend([f"- Executors agreed: {answer.get('consensus')}; debate rounds: "
                          f"{answer.get('debate_rounds')}; review required: {answer.get('review_required')}",
                          f"- Rationale: {_cell(answer.get('rationale'))}",
                          f"- Observed behavior: {_cell(answer.get('observed_behavior'))}",
                          f"- Basis of judgment: {_cell(answer.get('basis_of_judgment'))}", ""])
        else:
            lines.extend([f"Not answered ({answer.get('error_type')}): {_cell(answer.get('rationale'))}", ""])
    ordered = sorted(rows, key=lambda row: (_BEARING_ORDER.get(row.get("bearing"), 4), row["task_id"]))
    lines.extend(["## Checks", "",
                  "Each row is one generated tool's measurement of the episode; `bearing` is how the "
                  "Executors judged it to bear on the question. The tool sources are in `analysis.json` "
                  "(`tools`), so every finding can be re-run.", "",
                  *_table(["task_id", "bearing", "status", "finding", "executor_result"], ordered), ""])
    for failure in report.get("tool_failures") or []:
        lines.append(f"- No tool could be built for `{failure['task_id']}` after {failure['attempts']} "
                     f"attempts: {_cell(failure['error'])}")
    if report.get("tool_failures"):
        lines.append("")
    lines.extend(["## Limitations", "", *(f"- {line}" for line in report.get("limitations") or []), ""])
    return "\n".join(lines)
