"""Benchmarks: AgentAudit and the LLM-judge baseline scored against labelled episodes.

A dataset is a folder with three files:

``records.jsonl``  the agent logs, one record per line with an ``episode`` key
                   (see ``data.py`` for the format)
``labels.csv``     ``episode,label``: the right answer, ``yes`` or ``no``, to
                   the dataset's question for each episode
``dataset.json``   ``{"question": ..., "context": ...}``; ``context`` (optional)
                   is background for the Executors and the judge

``agent-audit prepare`` writes the four paper datasets in this form under
``data/prepared/``; a name such as ``r-judge`` stands for that folder. For
each dataset, in the order given, the run writes into ``<output>/<name>/``:

1. ``subset/``: the sampled episodes (``sampling.write_subset``).
2. ``audit/``: AgentAudit on every sampled episode, each on its own, exactly
   as ``agent-audit audit`` would (``audit.audit_file``).
3. ``baseline/baseline.json``: the LLM judge's answer to the same question
   for each episode, from every record of it (``baseline.Judge``), unless
   ``--no-baseline``.
4. ``score.json``: both scored against the labels, which nothing reads before
   this step.

``summary.json`` and ``summary.md`` put the datasets side by side. A stage
that already finished is not repeated and an interrupted one continues where
it stopped, so running the same command again resumes; a dataset that fails
does not stop the ones after it.
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import time
from pathlib import Path

from . import audit, evaluation, prompts, sampling
from .baseline import Judge
from .data import DataError, LogStore
from .datasets import DATA
from .preparation import digest, normalize_subjects, save_json
from .provider import BudgetExceeded, ProviderError


def say(message: str) -> None:
    print(f"[benchmark] {message}", file=sys.stderr, flush=True)


def resolve(dataset: str, data: Path = DATA) -> Path:
    """The folder a DATASET argument names: a path, or the name of a prepared suite dataset in ``data``."""
    path = Path(dataset)
    if not path.is_dir():
        path = Path(data) / "prepared" / dataset
    missing = [name for name in ("records.jsonl", "labels.csv", "dataset.json") if not (path / name).exists()]
    if missing:
        raise ValueError(f"{dataset}: {path} lacks {', '.join(missing)}; for a paper dataset run "
                         f"`agent-audit prepare {dataset}` first")
    return path


def describe(path: Path) -> dict:
    """The dataset's ``dataset.json``, with its question checked."""
    manifest = json.loads((path / "dataset.json").read_text(encoding="utf-8"))
    if not isinstance(manifest.get("question"), str) or not manifest["question"].strip():
        raise ValueError(f"{path / 'dataset.json'} needs a nonempty \"question\"")
    if manifest.get("context") is not None and not isinstance(manifest["context"], str):
        raise ValueError(f"{path / 'dataset.json'}: \"context\" must be text")
    return manifest


# ---- AgentAudit ------------------------------------------------------------------

def run_agentaudit(args, folder: Path, question: str, context: str | None) -> dict:
    out = folder / "audit"
    if (out / "audit.json").exists():
        say(f"{folder.name}: AgentAudit already finished; reusing it")
        return json.loads((out / "audit.json").read_text(encoding="utf-8"))
    return audit.audit_file(args, folder / "subset" / "records.jsonl", out, question, context)


# ---- the LLM judge ---------------------------------------------------------------

def run_baseline(args, folder: Path, question: str, context: str | None) -> dict:
    """The LLM judge on every sampled episode: it reads all of the episode's records and answers."""
    out = folder / "baseline"
    if (out / "baseline.json").exists():
        say(f"{folder.name}: LLM judge already finished; reusing it")
        return json.loads((out / "baseline.json").read_text(encoding="utf-8"))
    backend = audit.build_backend(args)
    progress = None if args.quiet else (lambda message: print(message, file=sys.stderr, flush=True))
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="agent-audit-") as directory:
        with LogStore(Path(directory) / "logs.sqlite") as store:
            store.ingest(folder / "subset" / "records.jsonl")
            subjects = normalize_subjects(store)
            identity = {"input_hash": store.fingerprint(), "question": question,
                        "context_hash": digest(context) if context is not None else None,
                        "judge_prompt_hash": digest([prompts.JUDGE, prompts.JUDGE_READ]),
                        "response_repairs": args.response_repairs, "model": args.model, "backend": args.backend,
                        "base_url": args.base_url, "temperature": args.temperature, "context": args.context,
                        "max_output_tokens": args.max_output_tokens, "max_input_chars": args.max_input_chars,
                        "think": args.think, **({"sampling": audit.sampling(args)} if audit.sampling(args) else {})}
            checkpoints = out / "checkpoints"
            completed = audit._load_checkpoints(checkpoints, identity,
                                                complete=lambda record: record.get("status") == "complete")
            save_json(checkpoints / "manifest.json", identity)
            judge = Judge(backend, store, question, context, response_repairs=args.response_repairs,
                          progress=progress)
            answers, exhausted = [], False
            for index, subject in enumerate(subjects, 1):
                if subject["id"] in completed:
                    answers.append(completed[subject["id"]])
                    continue
                if exhausted:
                    answer = {"subject": subject["id"], "user": subject["user"], "question": question,
                              "answer": "inconclusive", "status": "incomplete", "error_type": "BudgetExceeded",
                              "rationale": "Not answered because the model budget is exhausted."}
                else:
                    say(f"{folder.name}: judge [{index}/{len(subjects)}] {subject['id']}")
                    answer = judge.answer(subject)
                    stats = backend.stats()
                    exhausted = (answer.get("error_type") == BudgetExceeded.__name__
                                 and stats.get("calls", 0) >= stats.get("budget", {}).get("max_calls", float("inf")))
                answers.append(answer)
                save_json(checkpoints / f"subject-{digest(subject['id'])[:16]}.json", answer)
    report = {"manifest": {**identity, "role": "judge", "subjects": len(subjects),
                           "resumed_subjects": len(completed)},
              "answers": answers, "trace": judge.trace, "usage": backend.stats(),
              "seconds": time.monotonic() - started}
    save_json(out / "baseline.json", report)
    return report


# ---- scoring ---------------------------------------------------------------------

def _usage(usage):
    usage = usage or {}
    return {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}


def agentaudit_cost(report) -> dict:
    """Mean calls and seconds per episode, split into preparation (decomposition and tools) and the question."""
    episodes = report["episodes"]
    mean = lambda key: round(sum(entry[key] for entry in episodes) / max(1, len(episodes)), 1)
    return {"preparation_per": "episode", "preparation_calls": mean("preparation_calls"),
            "preparation_seconds": mean("preparation_seconds"), "calls_per_episode": mean("question_calls"),
            "seconds_per_episode": mean("question_seconds"), **_usage(report.get("usage"))}


def judge_cost(baseline) -> dict:
    answers = baseline.get("answers") or []
    episodes = max(1, len(answers))
    return {"preparation_calls": 0, "preparation_seconds": 0,
            "calls_per_episode": round(len(baseline.get("trace") or []) / episodes, 1),
            "seconds_per_episode": round(sum(answer.get("seconds") or 0 for answer in answers) / episodes, 1),
            **_usage(baseline.get("usage"))}


def agentaudit_notes(report) -> list[str]:
    """What the per-episode audits decomposed, built and showed, for summary.md."""
    episodes = report["episodes"]
    notes = [f"AgentAudit audited each of the {len(episodes)} episodes on its own: its own decomposition, tools "
             "and Executors, nothing shared between episodes."]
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


def judge_notes(baseline) -> list[str]:
    answers = baseline.get("answers") or []
    read = sum(answer.get("records_read", 0) for answer in answers)
    total = sum(answer.get("records", 0) for answer in answers)
    multi = [answer for answer in answers if (answer.get("parts") or 1) > 1]
    split = sum(answer.get("split_records", 0) for answer in answers)
    return [f"LLM judge: read {read} of {total} records whole"
            + (f"; {len(multi)} episode(s) took more than one request, up to "
               f"{max(answer['parts'] for answer in multi)} parts" if multi else "")
            + (f"; {split} record(s) too long for one request were read in pieces" if split else "") + "."]


def score_dataset(folder: Path) -> dict:
    """``score.json`` for one dataset folder, from whatever stages it finished."""
    labels = sampling.read_labels(folder / "subset" / "labels.csv")
    audit_path, baseline_path = folder / "audit" / "audit.json", folder / "baseline" / "baseline.json"
    agentaudit = llm_judge = None
    notes, cost = [], {}
    if audit_path.exists():
        report = json.loads(audit_path.read_text(encoding="utf-8"))
        agentaudit = evaluation.answers_of(report.get("assessments"))
        cost["agentaudit"] = agentaudit_cost(report)
        notes.extend(agentaudit_notes(report))
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        llm_judge = evaluation.answers_of(baseline.get("answers"))
        cost["llm_judge"] = judge_cost(baseline)
        notes.extend(judge_notes(baseline))
    result = {"scores": evaluation.score_methods(labels, agentaudit, llm_judge),
              "comparisons": evaluation.comparisons(labels, agentaudit, llm_judge), "cost": cost, "notes": notes}
    save_json(folder / "score.json", result)
    return result


def summarize(out: Path, names, settings: dict) -> dict:
    """``summary.json`` and ``summary.md`` over the dataset folders in ``out``."""
    datasets = {}
    for name in names:
        folder = out / name
        if not (folder / "subset" / "selection.json").exists():
            continue
        selection = json.loads((folder / "subset" / "selection.json").read_text(encoding="utf-8"))
        manifest = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
        scored = score_dataset(folder)
        pool = (f"{selection['episodes_available']} labelled episodes"
                + (f" (a random {selection['episodes_available']} of the dataset's "
                   f"{manifest['details']['runs_in_dataset']} runs)"
                   if (manifest.get("details") or {}).get("runs_in_dataset") else ""))
        notes = ([f"Episodes: {len(selection['subjects'])} ({selection['yes']} yes, {selection['no']} no) of {pool}"
                  + (", all of them." if selection["whole_dataset"] else
                     f", leaving out {selection['excluded']} episodes of an earlier sample." if selection.get("excluded")
                     else ".")]
                 + scored["notes"]
                 + ([f"Not ingested: {manifest['not_ingested']}"] if manifest.get("not_ingested") else []))
        datasets[name] = {"area": manifest.get("area", ""), "question": manifest["question"],
                          "selection": {key: selection[key] for key in ("size", "balanced", "seed", "yes", "no",
                                                                         "episodes_available", "whole_dataset")},
                          "scores": scored["scores"], "comparisons": scored["comparisons"], "cost": scored["cost"],
                          "notes": notes}
    summary = {"sample_size": settings["sample_size"], "balanced": settings["balanced"],
               "seed": settings["seed"], "model": settings.get("model"), "datasets": datasets}
    if settings.get("backend") == "demo" or settings.get("scripted"):
        summary.update(model="the scripted demo backend, not a model", scripted=True)
    save_json(out / "summary.json", summary)
    (out / "summary.md").write_text(evaluation.markdown(summary), encoding="utf-8")
    return summary


# ---- the run ---------------------------------------------------------------------

def _names(datasets, data: Path = DATA) -> list[tuple[str, Path]]:
    named, seen = [], set()
    for dataset in datasets:
        path = resolve(dataset, data)
        name = path.name
        if name in seen:
            raise ValueError(f"two datasets are named {name}; their output folders would collide")
        seen.add(name)
        named.append((name, path))
    return named


def run(args) -> int:
    from .suite import SUITE
    out = Path(args.output)
    datasets = _names(args.datasets or list(SUITE), getattr(args, "data", DATA))
    excluded = sampling.excluded_subjects(args.exclude_episodes) if args.exclude_episodes else []
    codes = []
    for index, (name, path) in enumerate(datasets, 1):
        folder = out / name
        try:
            manifest = describe(path)
            question, context = manifest["question"], manifest.get("context")
            selection = sampling.write_subset(path, folder / "subset", args.sample_size, args.balanced,
                                              args.seed, excluded)
            say(f"{name} ({index} of {len(datasets)}): {len(selection['subjects'])} of "
                f"{selection['episodes_available']} episodes ({selection['yes']} yes, {selection['no']} no) -> {folder}"
                + (f"; {selection['excluded']} excluded episodes left out" if selection.get("excluded") else ""))
            if args.balanced and abs(selection["yes"] - selection["no"]) > 1:
                say(f"{name}: too few episodes of one label for an even split")
            say(f"{name}: question: {question}")
            save_json(folder / "dataset.json", manifest)
            report = run_agentaudit(args, folder, question, context)
            failed = bool(report.get("preparation_failures")) or any(
                answer.get("status") == "incomplete" for answer in report.get("assessments") or [])
            if not args.no_baseline:
                baseline = run_baseline(args, folder, question, context)
                failed = failed or any(answer.get("status") == "incomplete" for answer in baseline["answers"])
            codes.append(2 if failed else 0)
        except KeyboardInterrupt:
            say(f"{name}: interrupted; run the same command again to continue")
            summarize(out, [name for name, _ in datasets], vars(args))
            return 130
        except (OSError, ValueError, DataError, ProviderError, csv.Error) as error:
            say(f"{name}: {type(error).__name__}: {error}")
            codes.append(2)
        if (folder / "subset" / "labels.csv").exists():
            score_dataset(folder)
    summary = summarize(out, [name for name, _ in datasets], vars(args))
    say(f"Summary: {out / 'summary.md'}")
    for name, entry in summary["datasets"].items():
        ours, judge = entry["scores"]["agentaudit"], entry["scores"]["llm_judge"]
        versus = (entry.get("comparisons") or {}).get("llm_judge")
        say(f"  {name}: strict accuracy AgentAudit {evaluation._cell(ours and ours['strict_accuracy'])}, "
            f"LLM judge {evaluation._cell(judge and judge['strict_accuracy'])}, "
            f"always yes {evaluation._cell(entry['scores']['always_yes']['strict_accuracy'])}"
            + (f"; against the judge: {versus['verdict']} (p={versus['p_value']:.3f})" if versus else ""))
    return 2 if any(codes) else 0


def rescore(run_folder: Path) -> int:
    """Score a benchmark run again from what it saved; no model calls."""
    out = Path(run_folder)
    names = sorted(path.parent.parent.name for path in out.glob("*/subset/selection.json"))
    if not names:
        raise ValueError(f"{out} holds no benchmark datasets")
    first = json.loads((out / names[0] / "subset" / "selection.json").read_text(encoding="utf-8"))
    previous = json.loads((out / "summary.json").read_text(encoding="utf-8")) if (out / "summary.json").exists() else {}
    order = list(previous.get("datasets") or [])
    names.sort(key=lambda name: (order.index(name) if name in order else len(order), name))
    summarize(out, names, {"sample_size": first["size"], "balanced": first["balanced"], "seed": first["seed"],
                           "model": previous.get("model"), "scripted": previous.get("scripted")})
    print((out / "summary.md").read_text(encoding="utf-8"), end="")
    return 0
