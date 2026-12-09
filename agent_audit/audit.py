"""Auditing agent logs: every episode decomposed, tool-built and questioned on its own.

AgentAudit audits one agent episode at a time, the way it is used live: the
Decomposer reads samples of that episode's records, the Tool Builder writes
and tests Python tools for it, the tools measure every record of it in Docker,
and two Executors answer the operator's yes/no question from the tools'
outputs. Nothing is shared between episodes: no toolkit and no comparison
with other episodes.

``audit_episode`` is one episode; ``audit_file`` splits a JSONL log into its
episodes and audits each in turn, into ``<output>/episodes/<episode>/``, then
writes ``audit.json``, ``audit.md`` and ``answers.csv`` over all of them.
Running the same command again resumes: finished episodes are kept, an
interrupted one continues from its checkpoints.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urljoin

from . import prompts, report as reporting, views
from .data import LogStore, read_episodes
from .demo import DemoBackend
from .generated import DockerPythonRunner
from .pipeline import MAX_CONTEXT_CHARS, MAX_QUESTION_CHARS, AnalysisPipeline
from .preparation import AnalysisConfig, digest, save_json
from .provider import SAMPLING_OPTIONS, OllamaBackend, OpenAICompatibleBackend

PREPARATION_ROLES = {"decompose", "decompose_refine", "build_tool", "test_invocation", "test_review"}
_INTERRUPTED = {"AnalysisInterrupted", "QuestionInterrupted"}


def say(message: str) -> None:
    print(f"[agent-audit] {message}", file=sys.stderr, flush=True)


# ---- the model ----------------------------------------------------------------

def sampling(args) -> dict:
    """The sampling options the arguments set; the model's own defaults apply to the rest."""
    return {name: value for name in SAMPLING_OPTIONS if (value := getattr(args, name, None)) is not None}


def build_backend(args):
    """The model backend the arguments name: local Ollama (default), an OpenAI-compatible server, or the demo."""
    shared = {"temperature": args.temperature, "max_output_tokens": args.max_output_tokens,
              "timeout": args.timeout, "max_calls": args.max_calls, "max_retries": args.max_retries,
              "max_total_tokens": args.max_total_tokens, "max_input_chars": args.max_input_chars,
              "bytes_per_token": args.bytes_per_token, "sampling": sampling(args)}
    if args.backend == "demo":
        return DemoBackend()
    if args.backend == "ollama":
        return OllamaBackend(args.model, base_url=args.base_url or "http://127.0.0.1:11434",
                             think=args.think, num_ctx=args.context, **shared)
    if not args.base_url:
        raise ValueError("--base-url is required for the compatible backend")
    return OpenAICompatibleBackend(args.model, base_url=args.base_url,
                                  api_key=os.environ.get("AGENT_AUDIT_API_KEY"), **shared)


def local_model_provenance(backend):
    """Best-effort record of the local model's digest and Ollama's version; inference never depends on it."""
    if not isinstance(backend, OllamaBackend):
        return None
    result = {}
    for endpoint in ("tags", "version"):
        try:
            with backend._opener.open(urljoin(backend._url, endpoint), timeout=3) as response:
                raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise ValueError("metadata too large")
            data = json.loads(raw)
            if endpoint == "tags":
                result["model"] = next((m for m in data["models"] if m.get("name") == backend.model), None)
            else:
                result["runtime_version"] = data["version"]
        except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError):
            result[endpoint + "_metadata_available"] = False
    return result


def config_from(args) -> AnalysisConfig:
    return AnalysisConfig(seed=args.seed, max_tasks=args.max_tasks, max_debate_rounds=args.debate_rounds,
                          executors=args.executors, decomposition_rounds=args.decomposition_rounds,
                          tool_repairs=args.tool_repairs, response_repairs=args.response_repairs)


def minimum_calls(config, question=True):
    """Fewest model calls one episode can need, before any repair or debate round.

    Preparation is one call per decomposition round plus, per generated tool,
    the build, three invocation tests and one accuracy review. The question is
    one call per Executor plus the synthesis when there are two.
    """
    preparation = config.decomposition_rounds + config.max_tasks * 5
    return preparation + ((config.executors + (1 if config.executors > 1 else 0)) if question else 0)


def check_question(question, context):
    if not question or not question.strip():
        raise ValueError("--question needs a question to answer")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"--question must be at most {MAX_QUESTION_CHARS} characters")
    if context is not None and (not context.strip() or len(context) > MAX_CONTEXT_CHARS):
        raise ValueError(f"the context must be nonempty and at most {MAX_CONTEXT_CHARS} characters")


# ---- one episode ------------------------------------------------------------------

def _identity(store, config, args, question, context):
    """What must match for an earlier attempt's checkpoints to be reused."""
    return {"input_hash": store.fingerprint(), "config": asdict(config),
            "model": args.model, "backend": args.backend, "base_url": args.base_url,
            "temperature": args.temperature, "context": args.context,
            "max_output_tokens": args.max_output_tokens, "max_input_chars": args.max_input_chars,
            "think": args.think, "prompt_content_hash": prompts.content_hash(),
            "question": question, "context_hash": digest(context) if context is not None else None,
            **({"sampling": sampling(args)} if sampling(args) else {})}


def _load_checkpoints(directory, identity, complete):
    """Records an earlier attempt finished, keyed by subject; refuses a different setup."""
    manifest = directory / "manifest.json"
    if not manifest.exists():
        return {}
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    if recorded != identity:
        differing = sorted(key for key in set(recorded) | set(identity) if recorded.get(key) != identity.get(key))
        raise ValueError(f"Cannot resume {directory.parent}: the earlier attempt used a different setup "
                         f"({', '.join(differing)}). Choose a new --output.")
    found = {}
    for path in sorted(directory.glob("subject-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(record, dict) and isinstance(record.get("subject"), str) and complete(record):
            found[record["subject"]] = record
    return found


def _previous_toolkit(out, report):
    """Carry an earlier attempt's toolkit into a resumed report that built none."""
    path = out / "toolkit.json"
    if report["tools"] or report["preparation_error"] or not path.exists():
        return
    try:
        toolkit = json.loads(path.read_text(encoding="utf-8"))
        for key in ("tasks", "tools", "tool_tests", "tool_failures"):
            if not isinstance(toolkit.get(key), list):
                raise ValueError(f"toolkit.json lacks {key}")
            report[key] = toolkit[key]
        report["manifest"]["tool_runtime"] = toolkit.get("metadata", {}).get("tool_runtime")
        report["manifest"]["toolkit_reuse"] = "previous_attempt"
    except (OSError, ValueError, TypeError, AttributeError) as error:
        report["manifest"]["cache_warnings"].append(f"The earlier attempt's toolkit.json could not be carried "
                                                    f"over: {error}")


def audit_episode(args, records: Path, out: Path, question: str, context: str | None) -> dict:
    """Audit the one episode in ``records`` into ``out``; returns its report (also ``out/analysis.json``).

    Writes ``analysis.json`` (everything: tasks, tool sources, tests, evidence,
    the Executors' answer and every model call), ``audit.md``, ``checks.csv`` and
    ``toolkit.json``. An earlier attempt's checkpoints in ``out`` are reused.
    """
    check_question(question, context)
    backend = build_backend(args)
    provenance = local_model_provenance(backend)
    config = config_from(args)
    progress = None if args.quiet else (lambda message: print(message, file=sys.stderr, flush=True))
    with tempfile.TemporaryDirectory(prefix="agent-audit-") as directory:
        with LogStore(Path(directory) / "logs.sqlite") as store:
            store.ingest(records)
            if len(store.subjects()) != 1:
                raise ValueError(f"{records} holds {len(store.subjects())} episodes; audit_episode takes one")
            needed = minimum_calls(config)
            if needed > args.max_calls:
                raise ValueError(f"--max-calls {args.max_calls} cannot cover one episode: at least {needed} "
                                 "calls are required before any repair or debate round. Raise --max-calls, "
                                 "or reduce --max-tasks/--executors.")
            pipeline = AnalysisPipeline(backend, store, config, args.cache_dir, DockerPythonRunner(), progress,
                                        context=context)
            checkpoints, answers_dir = out / "checkpoints", out / "checkpoints" / "answers"
            identity = _identity(store, config, args, question, context)
            completed = _load_checkpoints(checkpoints, identity, lambda record: record.get("status") == "complete")
            answered = _load_checkpoints(answers_dir, identity, lambda record: record.get("status") == "complete"
                                         and record.get("answer") in ("yes", "no"))
            if completed:
                say(f"{records.parent.name}: resuming: the episode was already measured")
            save_json(checkpoints / "manifest.json", identity)
            report = pipeline.run(checkpoint=lambda record: save_json(
                checkpoints / f"subject-{digest(record['subject'])[:16]}.json", record), completed=completed)
            report["manifest"]["created_at"] = datetime.now(timezone.utc).isoformat()
            report["manifest"]["local_model_provenance"] = provenance
            if completed:
                _previous_toolkit(out, report)
            report["question"] = question
            if report["preparation_error"]:
                report["manifest"]["question_skipped"] = "Preparation failed, so there was nothing to answer from."
            else:
                save_json(answers_dir / "manifest.json", identity)
                started = time.monotonic()
                report["assessments"] = pipeline.assess(
                    question, report["results"], views.executor_views(report["results"], report["tasks"]),
                    checkpoint=lambda answer: save_json(
                        answers_dir / f"subject-{digest(answer['subject'])[:16]}.json", answer),
                    completed=answered)
                report["question_seconds"] = time.monotonic() - started
                report["seconds"] = report.get("seconds", 0) + report["question_seconds"]
                report["manifest"].update(stage="answered", question=question, resumed_answers=len(answered))
                report["usage"] = backend.stats()
    rows = views.check_rows(report)
    views.write_checks(out / "checks.csv", rows)
    save_json(out / "analysis.json", report)
    if not report["preparation_error"] and report["tools"]:
        save_json(out / "toolkit.json", {
            **{key: report[key] for key in ("tasks", "tools", "tool_tests", "tool_failures")},
            "metadata": {"tool_runtime": report["manifest"].get("tool_runtime"),
                         "prompt_version": report["manifest"].get("prompt_version")}})
    (out / "audit.md").write_text(reporting.markdown(report, rows), encoding="utf-8")
    return report


# ---- a file of episodes ----------------------------------------------------------

def episode_key(episode: str) -> str:
    """The folder name of one episode: readable, and unique however the episode id is spelled."""
    return f"{re.sub(r'[^A-Za-z0-9._-]+', '_', episode)[:60]}-{digest(episode)[:8]}"


def _sum_usage(usages) -> dict:
    total = {}
    for key in ("calls", "successful_calls", "failed_calls", "retries", "input_tokens", "output_tokens",
                "total_tokens"):
        values = [usage.get(key) for usage in usages]
        total[key] = sum(values) if values and all(isinstance(value, int) for value in values) else None
    return total


def tool_inputs(report) -> dict:
    """Whether every tool run received every record of its activity types."""
    types = {spec["name"]: spec.get("activity_types") or [] for spec in report.get("tools") or []}
    checked, short = 0, []
    for result in report.get("results") or []:
        counts = result.get("activity_counts") or {}
        for item in result.get("evidence") or []:
            execution = (item.get("summary") or {}).get("_execution") if isinstance(item.get("summary"), dict) else None
            if not isinstance(execution, dict) or item.get("tool_name") not in types:
                continue
            expected = sum(counts.get(kind, 0) for kind in (types[item["tool_name"]] or list(counts)))
            checked += 1
            if execution.get("input_event_count") != expected:
                short.append(f"{result['subject']}/{item['tool_name']}: {execution.get('input_event_count')} of "
                             f"{expected}")
    return {"checked_runs": checked, "short_runs": short}


def episode_summary(episode: str, folder: str, report: dict) -> dict:
    """What one episode's run decomposed, built, cost and showed."""
    trace = report.get("trace") or []
    preparation = [entry for entry in trace if entry.get("role") in PREPARATION_ROLES]
    presentation = report["manifest"].get("sample_presentation") or []
    return {"subject": episode, "folder": folder,
            "tasks": len(report.get("tasks") or []), "tools": len(report.get("tools") or []),
            "tool_failures": [item["task_id"] for item in report.get("tool_failures") or []],
            "decomposition": report["manifest"].get("decomposition"),
            "preparation_error": report.get("preparation_error"),
            "preparation_calls": len(preparation),
            "preparation_seconds": round(sum(entry.get("seconds") or 0 for entry in preparation), 1),
            "question_calls": len(trace) - len(preparation),
            "question_seconds": round(report.get("question_seconds") or 0, 1),
            "seconds": round(report.get("seconds") or 0, 1),
            "usage": _sum_usage([report.get("usage") or {}]),
            "tool_inputs": tool_inputs(report),
            "sample_field_chars": [entry["sample_field_chars"] for entry in presentation
                                   if entry.get("sample_field_chars") is not None],
            "records_left_out": [entry["records_total"] - entry["records_shown"] for entry in presentation
                                 if entry.get("records_shown") is not None]}


def _unanswered(episode: str, question: str, report: dict) -> dict:
    """The answer of an episode whose run produced none: scored as inconclusive."""
    error = report.get("preparation_error") or {}
    return {"subject": episode, "user": episode, "question": question, "answer": "inconclusive",
            "status": "incomplete", "error_type": error.get("error_type", "AnalysisIncomplete"),
            "error_phase": error.get("error_phase", "preparation"),
            "rationale": error.get("rationale", "The episode's audit produced no answer.")}


def _interrupted(report) -> bool:
    errors = [report.get("preparation_error") or {}, *(report.get("results") or []),
              *(report.get("assessments") or [])]
    return any(item.get("error_type") in _INTERRUPTED for item in errors)


def write_episodes(records: Path, out: Path) -> list[tuple[str, Path]]:
    """Each episode's own records, copied line for line into ``out/episodes/<key>/records.jsonl``."""
    episodes = []
    for episode, lines in read_episodes(records).items():
        target = out / "episodes" / episode_key(episode)
        target.mkdir(parents=True, exist_ok=True)
        path = target / "records.jsonl"
        content = "".join(lines)
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            path.write_text(content, encoding="utf-8")
        episodes.append((episode, target))
    return episodes


def audit_file(args, records: Path, out: Path, question: str, context: str | None) -> dict:
    """Audit every episode of ``records``, each on its own; returns the combined report (``audit.json``)."""
    check_question(question, context)
    out = Path(out)
    episodes = write_episodes(Path(records), out)
    reports, summaries = [], []
    quiet = getattr(args, "quiet", False)
    for index, (episode, folder) in enumerate(episodes, 1):
        if not quiet:
            say(f"episode {index} of {len(episodes)}: {episode}")
        if (folder / "analysis.json").exists():
            report = json.loads((folder / "analysis.json").read_text(encoding="utf-8"))
        else:
            started = time.monotonic()
            report = audit_episode(args, folder / "records.jsonl", folder, question, context)
            answer = next(iter(report.get("assessments") or []), {}).get("answer", "inconclusive")
            if not quiet:
                say(f"{episode}: answer {answer} after {(time.monotonic() - started) / 3600:.2f} h")
        if _interrupted(report):
            # Not a finished episode: set aside, so the next run resumes it
            # from its checkpoints instead of reusing a partial answer.
            (folder / "analysis.json").replace(folder / "analysis-interrupted.json")
            raise KeyboardInterrupt
        reports.append(report)
        summaries.append(episode_summary(episode, str(folder.relative_to(out)), report))
    first = reports[0]["manifest"]
    combined = {
        "manifest": {"episodes": len(episodes), "question": question, "context": context,
                     "config": first.get("config"), "prompt_version": first.get("prompt_version"),
                     "model": first.get("model"), "backend": first.get("backend"),
                     "note": "Each episode was audited on its own: its own decomposition, tools and Executors. "
                             "Each episode's full report is in its folder."},
        "question": question,
        "episodes": summaries,
        "assessments": [next(iter(report.get("assessments") or []), None) or _unanswered(episode, question, report)
                        for (episode, _), report in zip(episodes, reports)],
        "results": [result for report in reports for result in report.get("results") or []],
        "preparation_failures": [{"subject": summary["subject"], **summary["preparation_error"]}
                                 for summary in summaries if summary["preparation_error"]],
        "usage": _sum_usage([report.get("usage") or {} for report in reports]),
        "seconds": sum(report.get("seconds") or 0 for report in reports)}
    save_json(out / "audit.json", combined)
    _write_answers(out, combined)
    return combined


def _write_answers(out: Path, combined: dict) -> None:
    """``answers.csv`` and ``audit.md``: one row per episode."""
    rows = []
    for answer, summary in zip(combined["assessments"], combined["episodes"]):
        bearings = [item.get("bearing") for item in answer.get("subtasks") or [] if isinstance(item, dict)]
        rows.append({"episode": answer.get("subject"), "answer": answer.get("answer"),
                     "status": answer.get("status"), "consensus": answer.get("consensus"),
                     "debate_rounds": answer.get("debate_rounds"), "checks": summary["tasks"],
                     "tools_built": summary["tools"], "supports": bearings.count("supports"),
                     "contradicts": bearings.count("contradicts"), "rationale": answer.get("rationale"),
                     "report": f"{summary['folder']}/audit.md"})
    columns = ["episode", "answer", "status", "consensus", "debate_rounds", "checks", "tools_built", "supports",
               "contradicts", "rationale", "report"]
    with (out / "answers.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([views.cell(row.get(column)) for column in columns])
    table = [reporting._table(["episode", "answer", "consensus", "supports", "contradicts", "rationale"], rows)]
    lines = ["# AgentAudit", "", f"**Question:** {reporting._cell(combined['question'])}", "",
             f"- Episodes: {len(rows)} (yes {sum(row['answer'] == 'yes' for row in rows)}, "
             f"no {sum(row['answer'] == 'no' for row in rows)}, "
             f"unanswered {sum(row['answer'] not in ('yes', 'no') for row in rows)})",
             f"- Model: {combined['manifest'].get('model')}; model calls: {combined['usage'].get('calls')}; "
             f"wall clock: {combined['seconds'] / 3600:.2f} h", "", *table[0], "",
             "Each episode's own report (`audit.md`), check table (`checks.csv`) and full record "
             "(`analysis.json`, with every tool's source and every model call) are in `episodes/<episode>/`.", ""]
    (out / "audit.md").write_text("\n".join(lines), encoding="utf-8")


def read_context(path) -> str | None:
    """The operator's optional background for the Executors; preparation never reads it."""
    if path is None:
        return None
    return Path(path).read_text(encoding="utf-8")
