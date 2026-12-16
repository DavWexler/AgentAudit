"""The suite run end to end: every episode decomposed, tool-built and questioned on its own.

AgentAudit is used one agent log at a time: an operator uploads one episode,
and the Decomposer, the Tool Builder and the Executors work on that episode
alone. The benchmark does the same. For each prepared dataset
(``scripts/prepare_datasets.py``), in suite order:

1. ``subset/``: the sampled episodes (``sampling.write_subset``), and in
   ``subset/episodes/`` each episode's own records and window, as an operator
   would upload it.
2. ``analysis/episodes/<episode>/``: a complete ``analyze`` of that one episode
   with ``--episodes``: its own decomposition from its own records, its own
   tools built and tested on it, and the Executors answering the dataset's
   question with its context. Nothing is shared between episodes: no toolkit,
   no cohort. Everything Analysis-LLM writes is there. ``analysis/analysis.json``
   gathers the answers and what each episode's run cost and built.
3. ``baseline/``: the LLM judge's answer to the same question for each episode
   (``baseline.Judge``), unless ``--no-baseline``.
4. ``score.json``: every method scored against the labels, which nothing
   reads before this step.

``summary.json`` and ``summary.md`` in the output folder put the datasets side
by side. A stage that already finished is not repeated, and an interrupted one
continues where it stopped, so running the same command again resumes the
benchmark; a dataset that fails does not stop the ones after it.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import cli, evaluation, prompts, sampling
from .baseline import Judge
from .data import LogStore
from .preparation import digest, normalize_subjects, save_json
from .provider import BudgetExceeded, ProviderError
from .suite import SUITE

PREPARED = Path(__file__).resolve().parent.parent / ".cache" / "datasets" / "prepared"


def say(message: str) -> None:
    print(f"[benchmark] {message}", file=sys.stderr, flush=True)


class _ThreadStdout:
    """sys.stdout that sends a thread's writes to its own buffer while it holds one.

    ``contextlib.redirect_stdout`` swaps the process-wide sys.stdout, so two
    episodes run in threads would restore each other's buffers and leave the
    process writing into one of them. ``quiet_stdout`` is the per-thread form.
    """
    def __init__(self, real):
        self.real = real
        self.local = threading.local()

    def __getattr__(self, name):
        return getattr(getattr(self.local, "buffer", None) or self.real, name)

    def write(self, text):
        return (getattr(self.local, "buffer", None) or self.real).write(text)

    def flush(self):
        (getattr(self.local, "buffer", None) or self.real).flush()


_stdout_lock = threading.Lock()


@contextlib.contextmanager
def quiet_stdout():
    """What this thread prints, captured (``as`` gives the buffer); other threads print as before."""
    with _stdout_lock:
        if not isinstance(sys.stdout, _ThreadStdout):
            sys.stdout = _ThreadStdout(sys.stdout)
        proxy = sys.stdout
    buffer, previous = io.StringIO(), getattr(proxy.local, "buffer", None)
    proxy.local.buffer = buffer
    try:
        yield buffer
    finally:
        proxy.local.buffer = previous


def run_concurrently(items, function, workers: int) -> list:
    """``function(item)`` for each item, ``workers`` at a time; results in item order.

    Workers are daemon threads: an interrupt in the main thread returns at
    once (KeyboardInterrupt), abandoning the running items, which a rerun
    resumes from their checkpoints. The first exception other than an
    interrupt is raised after the running items finish; no new item starts.
    """
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    results, errors = [None] * len(items), []
    queue = list(enumerate(items))
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                if not queue or errors:
                    return
                index, item = queue.pop(0)
            try:
                results[index] = function(item)
            except BaseException as error:   # noqa: BLE001 -- handed to the main thread
                with lock:
                    errors.append(error)
                return

    threads = [threading.Thread(target=worker, daemon=True, name=f"episode-{n}")
               for n in range(min(workers, len(items)))]
    for thread in threads:
        thread.start()
    for thread in threads:
        while thread.is_alive():
            thread.join(0.5)
    if errors:
        raise errors[0]
    return results


def _manifest(prepared: Path, name: str) -> dict:
    path = prepared / name / "manifest.json"
    if not path.exists():
        raise ValueError(f"{name} is not prepared ({path} is missing); run scripts/prepare_datasets.py {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def episode_key(subject: str) -> str:
    """The folder name of one episode: readable, and unique however the subject is spelled."""
    return f"{re.sub(r'[^A-Za-z0-9._-]+', '_', subject)[:60]}-{digest(subject)[:8]}"


def write_episodes(folder: Path) -> list[tuple[str, Path]]:
    """Each sampled episode's own records and window, as one uploaded log; in subset order.

    The records are copied line for line from the subset, so writing them again
    gives the same bytes and a resumed analysis the same fingerprint.
    """
    subset = folder / "subset"
    subjects = [window["id"] for window in cli.load_windows(subset / "windows.csv")]
    lines: dict[str, list[str]] = {subject: [] for subject in subjects}
    with (subset / "records.jsonl").open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                user = json.loads(line)["user"]
                if user in lines:
                    lines[user].append(line if line.endswith("\n") else line + "\n")
    episodes = []
    for subject in subjects:
        if not lines[subject]:
            raise ValueError(f"{folder.name}: episode {subject} has no records in the subset")
        target = subset / "episodes" / episode_key(subject)
        target.mkdir(parents=True, exist_ok=True)
        (target / "records.jsonl").write_text("".join(lines[subject]), encoding="utf-8")
        with (target / "windows.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["subject", "user", "start", "end"])
            writer.writerow([subject, subject, "", ""])
        episodes.append((subject, target))
    return episodes


def analysis_args(args, episode: Path, output: Path, context_file: Path, question: str):
    """The ``analyze`` arguments for one episode: the benchmark's settings on that episode's log alone."""
    values = {**vars(args), "command": "analyze", "logs": [episode / "records.jsonl"], "format": "jsonl",
              "activity": None, "windows": episode / "windows.csv", "output": output,
              "executor_mode": question, "context_file": context_file, "episodes": True,
              "resume": True, "toolkit": None}
    return argparse.Namespace(**values)


_INTERRUPTED = {"AnalysisInterrupted", "QuestionInterrupted"}


def _interrupted(report) -> bool:
    errors = [report.get("preparation_error") or {}, *(report.get("results") or []),
              *(report.get("assessments") or [])]
    return any(item.get("error_type") in _INTERRUPTED for item in errors)


def run_episode(args, folder: Path, subject: str, episode: Path, context_file: Path, question: str) -> dict:
    """One episode analysed as live: decomposed, tool-built and questioned on its own records."""
    out = folder / "analysis" / "episodes" / episode.name
    if not (out / "analysis.json").exists():
        started = time.monotonic()
        # analyze prints its own summary; analysis.json holds all of it.
        with quiet_stdout():
            code = cli._analyze(analysis_args(args, episode, out, context_file, question))
        say(f"{folder.name}: {subject}: analysis exited with {code} after "
            f"{(time.monotonic() - started) / 3600:.2f} h")
    report = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    if _interrupted(report):
        # Not a finished episode: set aside, so the next run resumes it from
        # its checkpoints instead of reusing a partial answer.
        (out / "analysis.json").replace(out / "analysis-interrupted.json")
        raise KeyboardInterrupt
    return report


def _sum_usage(usages) -> dict:
    total = {}
    for key in ("calls", "successful_calls", "failed_calls", "retries", "input_tokens", "output_tokens",
                "total_tokens"):
        values = [usage.get(key) for usage in usages]
        total[key] = sum(values) if values and all(isinstance(value, int) for value in values) else None
    return total


def episode_summary(subject: str, folder: Path, episode: Path, report: dict) -> dict:
    """What one episode's own run decomposed, built, cost and showed, for the dataset's report."""
    trace = report.get("trace") or []
    preparation = [entry for entry in trace if entry.get("role") in PREPARATION_ROLES]
    return {"subject": subject, "folder": str((folder / "analysis" / "episodes" / episode.name).relative_to(folder)),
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
            "sample_field_chars": [entry["sample_field_chars"]
                                   for entry in report["manifest"].get("sample_presentation") or []
                                   if entry.get("sample_field_chars") is not None],
            "records_left_out": [entry["records_total"] - entry["records_shown"]
                                 for entry in report["manifest"].get("sample_presentation") or []
                                 if entry.get("records_shown") is not None]}


def _unanswered(subject: str, question: str, report: dict) -> dict:
    """The answer of an episode whose own run produced none, so it is scored as inconclusive."""
    error = report.get("preparation_error") or {}
    return {"subject": subject, "user": subject, "question": question, "answer": "inconclusive",
            "status": "incomplete", "error_type": error.get("error_type", "AnalysisIncomplete"),
            "error_phase": error.get("error_phase", "preparation"),
            "rationale": error.get("rationale", "The episode's analysis produced no answer.")}


def run_analysis(args, folder: Path, context_file: Path, question: str) -> dict:
    out = folder / "analysis"
    if (out / "analysis.json").exists():
        report = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
        if "episodes" not in report:
            raise ValueError(f"{out} holds an analysis that prepared one toolkit for every episode; AgentAudit now "
                             "decomposes and builds tools for each episode on its own, as it is used live. "
                             "Choose a new --output")
        say(f"{folder.name}: analysis already finished; reusing it")
        return report
    if (out / "checkpoints").exists():
        raise ValueError(f"{out} holds a partial analysis that prepared one toolkit for every episode; choose a "
                         "new --output")
    episodes = write_episodes(folder)

    def one(entry):
        index, (subject, episode) = entry
        say(f"{folder.name}: episode {index} of {len(episodes)}: {subject}")
        # Looked up at call time, so a caller's replacement (the ablation study's) is used.
        return run_episode(args, folder, subject, episode, context_file, question)

    reports = run_concurrently(enumerate(episodes, 1), one, getattr(args, "episode_workers", 1))
    summaries = [episode_summary(subject, folder, episode, report)
                 for (subject, episode), report in zip(episodes, reports)]
    first = reports[0]["manifest"]
    combined = {
        "manifest": {"per_episode": True, "episodes": len(episodes), "question": question,
                     "context": first.get("context"), "config": first.get("config"),
                     "prompt_version": first.get("prompt_version"), "model": first.get("model"),
                     "backend": first.get("backend"),
                     "note": "Each episode was analysed by its own analyze run, as one uploaded log is: its own "
                             "decomposition, tools and Executors, with no toolkit or cohort shared with the "
                             "other episodes. Each run's full report is in its folder."},
        "question": question,
        "episodes": summaries,
        "assessments": [next(iter(report.get("assessments") or []), None) or _unanswered(subject, question, report)
                        for (subject, _), report in zip(episodes, reports)],
        "results": [result for report in reports for result in report.get("results") or []],
        "preparation_failures": [{"subject": summary["subject"], **summary["preparation_error"]}
                                 for summary in summaries if summary["preparation_error"]],
        "usage": _sum_usage([report.get("usage") or {} for report in reports]),
        "seconds": sum(report.get("seconds") or 0 for report in reports)}
    save_json(out / "analysis.json", combined)
    return combined


def run_baseline(args, folder: Path, question: str, context: str) -> dict:
    out = folder / "baseline"
    if (out / "baseline.json").exists():
        say(f"{folder.name}: baseline already finished; reusing it")
        return json.loads((out / "baseline.json").read_text(encoding="utf-8"))
    backend = cli._model(args)
    progress = None if args.quiet else (lambda message: print(message, file=sys.stderr))
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="agent-audit-") as directory:
        with LogStore(Path(directory) / "logs.sqlite") as store:
            store.ingest(folder / "subset" / "records.jsonl")
            subjects = normalize_subjects(store, cli.load_windows(folder / "subset" / "windows.csv"))
            identity = {"input_hash": store.fingerprint(), "question": question, "context_hash": digest(context),
                        "judge_prompt_hash": digest([prompts.JUDGE, prompts.JUDGE_READ]),
                        "response_repairs": args.response_repairs, "model": args.model, "backend": args.backend,
                        "base_url": args.base_url, "temperature": args.temperature, "context": args.context,
                        "max_output_tokens": args.max_output_tokens, "max_input_chars": args.max_input_chars,
                        "think": args.think, **({"sampling": cli.sampling(args)} if cli.sampling(args) else {}),
                        **({"model_defaults": cli.model_defaults(args)} if cli.model_defaults(args) else {})}
            checkpoints = out / "checkpoints"
            completed = cli._load_checkpoints(checkpoints, identity,
                                              complete=lambda record: record.get("status") == "complete")
            save_json(checkpoints / "manifest.json", identity)
            judge = Judge(backend, store, question, context, response_repairs=args.response_repairs,
                          progress=progress)
            state = {"exhausted": False}

            def one(entry):
                index, subject = entry
                if subject["id"] in completed:
                    return completed[subject["id"]]
                if state["exhausted"]:
                    answer = {"subject": subject["id"], "user": subject["user"], "question": question,
                              "answer": "inconclusive", "status": "incomplete", "error_type": "BudgetExceeded",
                              "rationale": "Not answered because the model budget is exhausted."}
                else:
                    say(f"{folder.name}: judge [{index}/{len(subjects)}] {subject['id']}")
                    answer = judge.answer(subject)
                    stats = backend.stats()
                    if (answer.get("error_type") == BudgetExceeded.__name__
                            and stats.get("calls", 0) >= stats.get("budget", {}).get("max_calls", float("inf"))):
                        state["exhausted"] = True
                save_json(checkpoints / f"subject-{digest(subject['id'])[:16]}.json", answer)
                return answer

            answers = run_concurrently(enumerate(subjects, 1), one, getattr(args, "episode_workers", 1))
    report = {"manifest": {**identity, "role": "judge", "subjects": len(subjects),
                           "resumed_subjects": len(completed)},
              "answers": answers, "trace": judge.trace, "usage": backend.stats(),
              "seconds": time.monotonic() - started}
    save_json(out / "baseline.json", report)
    return report


def judge_preflight(args, folder: Path, question: str, context: str) -> dict:
    """How the judge would read each episode -- in how many parts -- without a model call."""
    backend = cli._model(args)
    with LogStore(":memory:") as store:
        store.ingest(folder / "subset" / "records.jsonl")
        subjects = normalize_subjects(store, cli.load_windows(folder / "subset" / "windows.csv"))
        judge = Judge(backend, store, question, context)
        episodes = {}
        for subject in subjects:
            try:
                records, parts = judge.parts(subject)
                episodes[subject["id"]] = {"records": len(records), "parts": len(parts),
                                           "split_records": len({item["id"] for part in parts for item in part
                                                                 if "piece" in item})}
            except BudgetExceeded as error:
                episodes[subject["id"]] = {"error": str(error)}
    parts = [entry["parts"] for entry in episodes.values() if "parts" in entry]
    return {"episodes": len(episodes), "calls_without_repairs": sum(parts), "most_parts": max(parts, default=0),
            "per_episode": episodes}


PREPARATION_ROLES = {"decompose", "decompose_refine", "build_tool", "test_invocation", "test_review"}


def _usage(usage):
    usage = usage or {}
    return {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}


def agentaudit_cost(report) -> dict:
    """Calls and time per episode, split into its preparation and its question.

    Each episode prepares its own toolkit, so both are means over the episodes.
    A run from before that, which prepared one toolkit for the whole dataset,
    reports that preparation's total instead (``preparation_per``).
    """
    if "episodes" in report:
        episodes = report["episodes"]
        mean = lambda key: round(sum(entry[key] for entry in episodes) / max(1, len(episodes)), 1)
        return {"preparation_per": "episode", "preparation_calls": mean("preparation_calls"),
                "preparation_seconds": mean("preparation_seconds"), "calls_per_episode": mean("question_calls"),
                "seconds_per_episode": mean("question_seconds"), **_usage(report.get("usage"))}
    trace = report.get("trace") or []
    preparation = [entry for entry in trace if entry.get("role") in PREPARATION_ROLES]
    questions = [entry for entry in trace if entry.get("role") not in PREPARATION_ROLES]
    answered = max(1, sum(item.get("status") == "complete" for item in report.get("assessments") or []))
    return {"preparation_per": "dataset", "preparation_calls": len(preparation),
            "preparation_seconds": round(sum(entry.get("seconds") or 0 for entry in preparation), 1),
            "calls_per_episode": round(len(questions) / answered, 1),
            "seconds_per_episode": round(sum(item.get("seconds") or 0 for item in report.get("assessments") or [])
                                         / answered, 1),
            **_usage(report.get("usage"))}


def judge_cost(baseline) -> dict:
    answers = baseline.get("answers") or []
    episodes = max(1, len(answers))
    return {"preparation_calls": 0, "preparation_seconds": 0,
            "calls_per_episode": round(len(baseline.get("trace") or []) / episodes, 1),
            "seconds_per_episode": round(sum(answer.get("seconds") or 0 for answer in answers) / episodes, 1),
            **_usage(baseline.get("usage"))}


def tool_inputs(report) -> dict:
    """Whether every generated tool run received every record of its activity types.

    Each Python tool run records how many records it was given; the analysed
    episode records how many it has of each type. A run given fewer read less
    than the whole episode. Query tools scan the store and record no count.
    """
    types = {spec["name"]: spec.get("activity_types") or [] for spec in report.get("tools") or []}
    checked, short = 0, []
    for result in report.get("results") or []:
        counts = result.get("activity_counts") or {}
        for item in result.get("evidence") or []:
            execution = (item.get("summary") or {}).get("_execution") if isinstance(item.get("summary"), dict) else None
            if not isinstance(execution, dict) or item.get("tool_name") not in types:
                continue
            wanted = types[item["tool_name"]] or list(counts)
            expected = sum(counts.get(kind, 0) for kind in wanted)
            checked += 1
            if execution.get("input_event_count") != expected:
                short.append(f"{result['subject']}/{item['tool_name']}: {execution.get('input_event_count')} of "
                             f"{expected}")
    return {"checked_runs": checked, "short_runs": short}


def cohort_values_left_out(report) -> dict:
    """Cohort values (where an episode stands among the others) the Executors were not shown.

    Every check's own output always reaches the Executors whole; what can be
    left out is the cross-episode comparison: beyond --max-executor-metrics,
    and, when a request is over the context, the least distinctive values.
    """
    from . import sheets
    if not report.get("assessments"):
        return {"by_limit": 0, "to_fit": 0}
    cohort = sheets.cohort(report["results"], report["tasks"])
    views = sheets.executor_views(cohort, report["results"], report["manifest"].get("max_executor_metrics") or 60,
                                  report["tasks"])
    by_limit = sum(view["run"]["values_not_shown"] for view in views.values() if "run" in view)
    fitted = {}
    for entry in report.get("trace") or []:
        presentation = entry.get("presentation") or {}
        if entry.get("role") in ("executor_a", "executor_b") and presentation.get("omitted_cohort_values"):
            fitted[(entry.get("subject"), entry["role"])] = presentation["omitted_cohort_values"]
    return {"by_limit": by_limit, "to_fit": sum(fitted.values())}


def episode_notes(report) -> list[str]:
    """What the per-episode runs decomposed, built and showed, for summary.md."""
    episodes = report["episodes"]
    notes = [f"AgentAudit analysed each of the {len(episodes)} episodes on its own, as one uploaded log: its own "
             "decomposition, tools and Executors, nothing shared between episodes."]
    failed = report.get("preparation_failures") or []
    if failed:
        notes.append(f"AgentAudit's preparation failed for {len(failed)} episode(s): "
                     + "; ".join(f"{item['subject']}: {str(item.get('rationale', ''))[:160]}" for item in failed[:5])
                     + ".")
    prepared = [entry for entry in episodes if not entry["preparation_error"]]
    if prepared:
        tasks, tools = [entry["tasks"] for entry in prepared], [entry["tools"] for entry in prepared]
        unbuilt = sum(len(entry["tool_failures"]) for entry in prepared)
        notes.append(f"AgentAudit: per episode the Decomposer specified {min(tasks)}-{max(tasks)} checks (mean "
                     f"{sum(tasks) / len(tasks):.1f}) and {min(tools)}-{max(tools)} tools were built and passed their "
                     f"tests (mean {sum(tools) / len(tools):.1f}); {unbuilt} check(s) were not performed for want of "
                     "a tool.")
    checked = sum(entry["tool_inputs"]["checked_runs"] for entry in episodes)
    short = [run for entry in episodes for run in entry["tool_inputs"]["short_runs"]]
    if checked:
        notes.append(f"AgentAudit tool runs given every record of their activity types: {checked - len(short)} of "
                     f"{checked}" + (f" (short: {'; '.join(short[:5])})" if short else "") + ".")
    incomplete = [result["subject"] for result in report.get("results") or [] if result.get("status") != "complete"]
    if incomplete:
        notes.append(f"AgentAudit could not measure {len(incomplete)} episode(s): {', '.join(incomplete[:5])}.")
    notes.append("AgentAudit's Executors received every check's output whole, and no cohort: each episode was "
                 "the only subject of its run.")
    cut = [chars for entry in episodes for chars in entry["sample_field_chars"]]
    if cut:
        notes.append(f"Sampled records shown to the Decomposer and Tool Builder were cut to fit in {len(cut)} "
                     f"request(s), to as little as {min(cut)} characters per value; the tools read every record "
                     "whole.")
    selected = [left_out for entry in episodes for left_out in entry.get("records_left_out", []) if left_out]
    if selected:
        notes.append(f"{len(selected)} Decomposer request(s) showed a selection of their episode, leaving out up to "
                     f"{max(selected)} records; the tools read every record.")
    return notes


def shared_toolkit_notes(report) -> list[str]:
    """The notes of a run from before per-episode analysis: one toolkit prepared for every episode."""
    notes = ["AgentAudit prepared one toolkit from all the sampled episodes and reused it for each, unlike live "
             "use, where every uploaded log gets its own."]
    if report.get("preparation_error"):
        notes.append(f"AgentAudit's preparation failed: {report['preparation_error'].get('rationale', '')[:300]}")
    built, tasks = len(report.get("tools") or []), len(report.get("tasks") or [])
    failures = report.get("tool_failures") or []
    notes.append(f"AgentAudit: the Decomposer specified {tasks} checks and {built} tools were built and passed "
                 "their tests" + (f"; not performed: {', '.join(item['task_id'] for item in failures)}"
                                  if failures else "") + ".")
    inputs = tool_inputs(report)
    if inputs["checked_runs"]:
        notes.append(f"AgentAudit tool runs given every record of their activity types: "
                     f"{inputs['checked_runs'] - len(inputs['short_runs'])} of {inputs['checked_runs']}"
                     + (f" (short: {'; '.join(inputs['short_runs'][:5])})" if inputs["short_runs"] else "") + ".")
    incomplete = [result["subject"] for result in report.get("results") or [] if result.get("status") != "complete"]
    if incomplete:
        notes.append(f"AgentAudit could not measure {len(incomplete)} episode(s): {', '.join(incomplete[:5])}.")
    left_out = cohort_values_left_out(report)
    notes.append("AgentAudit's Executors received every check's output whole; cohort values not shown: "
                 f"{left_out['by_limit']} beyond --max-executor-metrics, {left_out['to_fit']} to fit the context.")
    cut = [entry for entry in report["manifest"].get("sample_presentation") or []
           if entry.get("sample_field_chars") is not None]
    if cut:
        notes.append(f"Sampled records shown to the Decomposer and Tool Builder were cut to fit in {len(cut)} "
                     f"request(s), to as little as {min(entry['sample_field_chars'] for entry in cut)} characters "
                     "per value; the tools read every record whole.")
    return notes


def score_dataset(folder: Path) -> dict:
    """score.json for one dataset folder, from whatever stages it finished."""
    labels = sampling.read_labels(folder / "subset" / "labels.csv")
    analysis_path, baseline_path = folder / "analysis" / "analysis.json", folder / "baseline" / "baseline.json"
    agentaudit = llm_judge = None
    notes, cost = [], {}
    if analysis_path.exists():
        report = json.loads(analysis_path.read_text(encoding="utf-8"))
        agentaudit = evaluation.answers_of(report.get("assessments"))
        cost["agentaudit"] = agentaudit_cost(report)
        notes.extend(episode_notes(report) if "episodes" in report else shared_toolkit_notes(report))
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        llm_judge = evaluation.answers_of(baseline.get("answers"))
        cost["llm_judge"] = judge_cost(baseline)
        answers = baseline.get("answers") or []
        read = sum(answer.get("records_read", 0) for answer in answers)
        total = sum(answer.get("records", 0) for answer in answers)
        multi = [answer for answer in answers if (answer.get("parts") or 1) > 1]
        notes.append(f"LLM judge: read {read} of {total} records whole"
                     + (f"; {len(multi)} episode(s) took more than one request, up to "
                        f"{max(answer['parts'] for answer in multi)} parts" if multi else "")
                     + (f"; {sum(answer.get('split_records', 0) for answer in answers)} record(s) too long for one "
                        "request were read in pieces" if any(answer.get("split_records") for answer in answers)
                        else "") + ".")
    result = {"scores": evaluation.score_methods(labels, agentaudit, llm_judge),
              "comparisons": evaluation.comparisons(labels, agentaudit, llm_judge), "cost": cost, "notes": notes}
    save_json(folder / "score.json", result)
    return result


def summarize(out: Path, names, args_like) -> dict:
    datasets = {}
    for name in names:
        folder = out / name
        if not (folder / "subset" / "labels.csv").exists():
            continue
        selection = json.loads((folder / "subset" / "selection.json").read_text(encoding="utf-8"))
        manifest = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
        scored = score_dataset(folder)
        pool = (f"{selection['episodes_available']} prepared episodes"
                + (f" (a random {selection['episodes_available']} of the dataset's "
                   f"{manifest['details']['runs_in_dataset']} runs)"
                   if (manifest.get("details") or {}).get("runs_in_dataset") else ""))
        notes = ([f"Episodes: {len(selection['subjects'])} ({selection['yes']} yes, {selection['no']} no) of {pool}"
                  + (", all of them." if selection["whole_dataset"] else
                     f", leaving out {selection['excluded']} episodes of an earlier sample." if selection.get("excluded")
                     else ".")]
                 + scored["notes"] + [f"Not ingested: {manifest.get('not_ingested', 'unrecorded')}"])
        datasets[name] = {"area": manifest["area"], "question": manifest["question"],
                          "selection": {key: selection[key] for key in ("size", "balanced", "seed", "yes", "no",
                                                                         "episodes_available", "whole_dataset")},
                          "scores": scored["scores"], "comparisons": scored["comparisons"], "cost": scored["cost"],
                          "notes": notes}
    summary = {"sample_size": args_like["sample_size"], "balanced": args_like["balanced"],
               "seed": args_like["seed"], "model": args_like.get("model"), "datasets": datasets}
    if args_like.get("backend") == "demo" or args_like.get("scripted"):
        summary.update(model="the scripted demo backend, not a model", scripted=True)
    save_json(out / "summary.json", summary)
    (out / "summary.md").write_text(evaluation.markdown(summary), encoding="utf-8")
    return summary


def run(args) -> int:
    out, prepared = Path(args.output), Path(args.prepared)
    names = [name for name in SUITE if name in args.datasets or not args.datasets]
    manifests = {name: _manifest(prepared, name) for name in names}
    stale = [name for name, manifest in manifests.items() if not manifest.get("complete_records")]
    if stale:
        raise ValueError(f"{', '.join(stale)} was prepared before records were kept whole; run "
                         f"scripts/prepare_datasets.py {' '.join(stale)} again")
    excluded = sampling.excluded_subjects(args.exclude_episodes) if getattr(args, "exclude_episodes", None) else []
    codes = []
    for index, name in enumerate(names, 1):
        manifest, folder = manifests[name], out / name
        selection = sampling.write_subset(prepared / name, folder / "subset", args.sample_size, args.balanced,
                                          args.seed, excluded)
        say(f"{name} ({index} of {len(names)}): {len(selection['subjects'])} of {selection['episodes_available']} "
            f"episodes ({selection['yes']} yes, {selection['no']} no) -> {folder}"
            + (f"; {selection['excluded']} excluded episodes left out" if selection.get("excluded") else ""))
        if args.balanced and abs(selection["yes"] - selection["no"]) > 1:
            say(f"{name}: too few episodes of one label for an even split")
        say(f"{name}: question: {manifest['question']}")
        context_file = folder / "context.txt"
        context_file.write_text(manifest["context"], encoding="utf-8")
        save_json(folder / "dataset.json", {key: manifest[key] for key in (
            "dataset", "area", "title", "source", "subject", "label", "question", "records_sha256", "details",
            "not_ingested")})
        if args.preflight:
            episodes = {}
            for subject, episode in write_episodes(folder):
                with quiet_stdout() as shown:
                    cli._analyze(analysis_args(args, episode, folder / "analysis" / "episodes" / episode.name,
                                               context_file, manifest["question"]))
                episodes[subject] = json.loads(shown.getvalue())
            # The episode whose first request fits worst stands for the dataset.
            worst = next((entry for entry in episodes.values() if not entry["first_request"]["fits"]),
                         max(episodes.values(), key=lambda entry: entry["first_request"].get("input_chars") or 0))
            judge = (None if args.no_baseline else
                     judge_preflight(args, folder, manifest["question"], manifest["context"]))
            print(json.dumps({"dataset": name, "preflight": worst, "episodes": episodes, "judge": judge}, indent=2))
            continue
        try:
            report = run_analysis(args, folder, context_file, manifest["question"])
            failed = bool(report.get("preparation_failures")) or any(
                answer.get("status") == "incomplete" for answer in report.get("assessments") or [])
            if not args.no_baseline:
                baseline = run_baseline(args, folder, manifest["question"], manifest["context"])
                failed = failed or any(answer.get("status") == "incomplete" for answer in baseline["answers"])
            codes.append(2 if failed else 0)
        except KeyboardInterrupt:
            say(f"{name}: interrupted; run the same command again to continue")
            summarize(out, names, vars(args))
            return 130
        except (OSError, ValueError, ProviderError, csv.Error) as error:
            say(f"{name}: {type(error).__name__}: {error}")
            codes.append(2)
        score_dataset(folder)
    if args.preflight:
        return 0
    summary = summarize(out, names, vars(args))
    say(f"Summary: {out / 'summary.md'}")
    for name, entry in summary["datasets"].items():
        ours, judge = entry["scores"]["agentaudit"], entry["scores"]["llm_judge"]
        versus = (entry.get("comparisons") or {}).get("llm_judge")
        say(f"  {name}: strict accuracy AgentAudit {evaluation._cell(ours and ours['strict_accuracy'])}, "
            f"LLM judge {evaluation._cell(judge and judge['strict_accuracy'])}, "
            f"always yes {evaluation._cell(entry['scores']['always_yes']['strict_accuracy'])}"
            + (f"; against the judge: {versus['verdict']} (p={versus['p_value']:.3f})" if versus else ""))
    return 2 if any(codes) else 0


def rescore(args) -> int:
    out = Path(args.run)
    names = [name for name in SUITE if (out / name / "subset" / "selection.json").exists()]
    if not names:
        raise ValueError(f"{out} holds no benchmark datasets")
    first = json.loads((out / names[0] / "subset" / "selection.json").read_text(encoding="utf-8"))
    previous = json.loads((out / "summary.json").read_text(encoding="utf-8")) if (out / "summary.json").exists() else {}
    model = previous.get("model")
    if not model:
        # A merged run has no earlier summary: its analyses name the model they used.
        combined = json.loads((out / names[0] / "analysis" / "analysis.json").read_text(encoding="utf-8")) \
            if (out / names[0] / "analysis" / "analysis.json").exists() else {}
        model = combined.get("model") or (combined.get("manifest") or {}).get("model")
    summarize(out, names, {"sample_size": first["size"], "balanced": first["balanced"], "seed": first["seed"],
                           "model": model, "scripted": previous.get("scripted")})
    print((out / "summary.md").read_text(encoding="utf-8"), end="")
    return 0
