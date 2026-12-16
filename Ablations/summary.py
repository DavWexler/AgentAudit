"""summary.md / summary.json / results.csv of the ablation study, from whatever has finished.

Every arm is compared with the baseline episode by episode, on the episodes
both have answered: how many each got right, how many the arm got right that
the baseline got wrong and the other way round, and the exact McNemar p-value
of those discordant pairs. With 40 episodes only a large effect is
significant, so the table also lists how many answers changed at all; the
``replay`` arm (identical settings, Executors run again) shows how many change
by themselves.

Rows the study gets without any model call:
- derived from the baseline's own debate history: Executor A's or B's first
  answer alone, both first answers combined, A's last answer before the
  synthesis;
- for reference: the q8 n50 benchmark's AgentAudit answers (temperature 0.2)
  and its LLM judge's, on the same episodes, when that run has reached them.
"""
from __future__ import annotations

import csv
import re
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from agent_audit import evaluation  # noqa: E402
from agent_audit.benchmark import PREPARATION_ROLES, episode_key  # noqa: E402
from agent_audit.preparation import save_json  # noqa: E402
from agent_audit.suite import SUITE  # noqa: E402

from arms import ARMS, BASELINE, NOT_ABLATED  # noqa: E402

DATASETS = tuple(SUITE)
SHORT = {"r-judge": "R-Judge", "tau-bench": "tau", "swe-agent": "SWE", "trail-swe": "TRAIL"}
# Hours per episode before the baseline has measured them (the q8 run, 12-08 to 12-09).
DEFAULT_HOURS = {"full": 1.75, "tools": 1.65, "executor": 0.12}
# The q8 n50 benchmark, whose sample the episodes come from and whose answers are shown alongside.
REFERENCE_RUN = HERE.parent / "runs" / "benchmark-27b-q8-v3-n50"
EXECUTOR_ROLES = ("executor_a", "executor_b", "debate_a", "debate_b", "synthesize_a")


def study_datasets(root: Path) -> tuple[str, ...]:
    """The datasets this study's root holds (all four, or the one a cloud instance ran)."""
    found = tuple(name for name in DATASETS if (root / "subset" / name / "labels.csv").exists())
    return found or DATASETS


def arm_done(root: Path, arm_id: str, datasets=None) -> bool:
    """Whether an arm finished every dataset of the study (or of ``datasets``)."""
    names = tuple(datasets) if datasets else study_datasets(root)
    record = _json(root / "arms" / arm_id / "arm.json") or {}
    finished = all((root / "arms" / arm_id / name / "analysis" / "analysis.json").exists() for name in names)
    statuses = record.get("datasets") or {}
    return finished and (record.get("status") == "done"
                         or all((statuses.get(name) or {}).get("status") == "done" for name in names))


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def episodes(root: Path) -> dict[str, dict[str, str]]:
    """dataset -> subject -> label, for the study's subset."""
    found = {}
    for name in DATASETS:
        path = root / "subset" / name / "labels.csv"
        if path.exists():
            with path.open(newline="", encoding="utf-8") as stream:
                found[name] = {row["subject"]: row["label"] for row in csv.DictReader(stream)}
    return found


def episode_record(report: dict, reused: bool) -> dict:
    """What the study keeps of one episode's run."""
    answer = next(iter(report.get("assessments") or []), None) or {}
    trace = report.get("trace") or []
    history = answer.get("history") or []
    return {"answer": answer.get("answer", "inconclusive") if answer.get("status") == "complete" else "inconclusive",
            "status": answer.get("status"), "reused": reused,
            "tasks": len(report.get("tasks") or []), "tools": len(report.get("tools") or []),
            "unbuilt": len(report.get("tool_failures") or []),
            "preparation_failed": bool(report.get("preparation_error")),
            "calls": len(trace), "seconds": 0.0 if reused else float(report.get("seconds") or 0),
            "decompose_seconds": sum(entry.get("seconds") or 0 for entry in trace
                                     if entry.get("role") in ("decompose", "decompose_refine")),
            "preparation_seconds": sum(entry.get("seconds") or 0 for entry in trace
                                       if entry.get("role") in PREPARATION_ROLES),
            "executor_seconds": sum(entry.get("seconds") or 0 for entry in trace
                                    if entry.get("role") in EXECUTOR_ROLES),
            "debate_rounds": answer.get("debate_rounds"), "consensus": answer.get("consensus"),
            "history": [{"stage": item.get("stage"), "agent": item.get("agent"),
                         "answer": (item.get("answer") or {}).get("answer")} for item in history]}


def load_arm(root: Path, arm_id: str, labels: dict) -> dict[str, dict[str, dict]]:
    """dataset -> subject -> episode record, for the episodes this arm has finished."""
    found = {}
    for name, subjects in labels.items():
        for subject in subjects:
            folder = root / "arms" / arm_id / name / "analysis" / "episodes" / episode_key(subject)
            report = _json(folder / "analysis.json")
            if report is not None:
                found.setdefault(name, {})[subject] = episode_record(report, (folder / "ablation-reuse.json").exists())
    return found


def derived(baseline: dict) -> dict[str, dict[str, dict[str, str]]]:
    """Answers read from the baseline's debate history: other ways of combining what was already said."""
    def first(history, agent):
        return next((item["answer"] for item in history if item["stage"] == "initial" and item["agent"] == agent), None)

    def last_a(history):
        answers = [item["answer"] for item in history if item["agent"] == "a" and item["stage"] != "synthesis"]
        return answers[-1] if answers else None

    rules = {
        "derived: A's first answer only": lambda h: first(h, "a"),
        "derived: B's first answer only": lambda h: first(h, "b"),
        "derived: yes only if A and B both say yes": lambda h: (
            None if None in (first(h, "a"), first(h, "b")) else
            "yes" if first(h, "a") == first(h, "b") == "yes" else "no"),
        "derived: yes if A or B says yes": lambda h: (
            None if None in (first(h, "a"), first(h, "b")) else
            "yes" if "yes" in (first(h, "a"), first(h, "b")) else "no"),
        "derived: A's last answer, no synthesis": last_a,
    }
    out = {}
    for rule, read in rules.items():
        for name, records in baseline.items():
            for subject, record in records.items():
                answer = read(record["history"]) if record["history"] else None
                out.setdefault(rule, {}).setdefault(name, {})[subject] = {"answer": answer or "inconclusive"}
    return out


def reference(labels: dict, run: Path) -> dict[str, dict[str, dict[str, dict]]]:
    """The n50 benchmark's AgentAudit and judge answers on the study's episodes, as far as it got."""
    default = Path(run).resolve() == REFERENCE_RUN.resolve()
    # A merged cloud run keeps its benchmark in <run>/benchmark: name the run, not the folder.
    label = Path(run).parent.name if Path(run).name == "benchmark" else Path(run).name
    ours = "reference: q8 n50 AgentAudit (temperature 0.2)" if default else f"reference: {label} AgentAudit"
    theirs = "reference: q8 n50 LLM judge" if default else f"reference: {label} LLM judge"
    found = {}
    for name, subjects in labels.items():
        judge = _json(run / name / "baseline" / "baseline.json") or {}
        judged = evaluation.answers_of(judge.get("answers"))
        for subject in subjects:
            report = _json(run / name / "analysis" / "episodes" / episode_key(subject) / "analysis.json")
            if report is not None:
                answer = next(iter(report.get("assessments") or []), None) or {}
                found.setdefault(ours, {}).setdefault(name, {})[subject] = {
                    "answer": answer.get("answer", "inconclusive")}
            if subject in judged:
                found.setdefault(theirs, {}).setdefault(name, {})[subject] = {
                    "answer": judged[subject]}
    return found


def _flat(records: dict) -> dict[tuple, dict]:
    return {(name, subject): record for name, by_subject in records.items() for subject, record in by_subject.items()}


def compare(labels: dict, arm: dict, base: dict) -> dict:
    """The arm against the baseline on the episodes both answered."""
    truth = {(name, subject): label for name, by_subject in labels.items() for subject, label in by_subject.items()}
    arm, base = _flat(arm), _flat(base)
    shared = sorted(set(arm) & set(base))
    right = lambda records, key: records[key]["answer"] == truth[key]
    better = [key for key in shared if right(arm, key) and not right(base, key)]
    worse = [key for key in shared if right(base, key) and not right(arm, key)]
    answered = [key for key in arm]
    yes = [key for key in answered if arm[key]["answer"] == "yes"]
    positives = [key for key in answered if truth[key] == "yes"]
    negatives = [key for key in answered if truth[key] == "no"]
    ratio = lambda a, b: round(a / b, 3) if b else None
    return {
        "n": len(answered), "correct": sum(right(arm, key) for key in answered),
        "shared": len(shared), "correct_shared": sum(right(arm, key) for key in shared),
        "baseline_correct_shared": sum(right(base, key) for key in shared),
        "better": len(better), "worse": len(worse), "p_value": evaluation.mcnemar(len(better), len(worse)),
        "changed": sum(arm[key]["answer"] != base[key]["answer"] for key in shared),
        "inconclusive": sum(arm[key]["answer"] not in ("yes", "no") for key in answered),
        "yes_rate": ratio(len(yes), len(answered)),
        "recall": ratio(sum(arm[key]["answer"] == "yes" for key in positives), len(positives)),
        "false_positive_rate": ratio(sum(arm[key]["answer"] == "yes" for key in negatives), len(negatives)),
        "by_dataset": {name: {"n": sum(1 for key in answered if key[0] == name),
                              "correct": sum(right(arm, key) for key in answered if key[0] == name)}
                       for name in DATASETS},
        "flips": [{"dataset": key[0], "subject": key[1], "label": truth[key], "baseline": base[key]["answer"],
                   "arm": arm[key]["answer"]} for key in shared if arm[key]["answer"] != base[key]["answer"]],
    }


def pipeline_stats(records: dict) -> dict:
    """What the arm's runs decomposed, built and cost, over the episodes it actually ran."""
    ran = [record for record in _flat(records).values() if "tasks" in record and not record["reused"]]
    mean = lambda key: round(statistics.mean(record[key] for record in ran), 1) if ran else None
    tasks = sum(record["tasks"] for record in ran)
    return {"episodes_run": len(ran),
            "episodes_reused": sum(1 for record in _flat(records).values() if record.get("reused")),
            "tasks": mean("tasks"), "tools": mean("tools"),
            "unbuilt_share": round(sum(record["unbuilt"] for record in ran) / tasks, 3) if tasks else None,
            "preparation_failures": sum(record["preparation_failed"] for record in ran),
            "calls": mean("calls"), "hours": round(sum(record["seconds"] for record in ran) / 3600, 1),
            "debated": sum(1 for record in ran if (record["debate_rounds"] or 0) > 0),
            "no_consensus": sum(1 for record in ran if record["consensus"] is False)}


def stage_hours(root: Path) -> tuple[dict, bool]:
    """Hours per episode of each stage, measured on the baseline once it has run episodes."""
    labels = episodes(root)
    ran = [record for record in _flat(load_arm(root, BASELINE.id, labels)).values() if record["seconds"]]
    if len(ran) < 3:
        return dict(DEFAULT_HOURS), False
    full = statistics.mean(record["seconds"] for record in ran) / 3600
    decompose = statistics.mean(record["decompose_seconds"] for record in ran) / 3600
    executor = statistics.mean(record["executor_seconds"] for record in ran) / 3600
    return {"full": round(full, 2), "tools": round(full - decompose, 2), "executor": round(executor, 2)}, True


def _cell(value, digits=2):
    return "–" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def served_names(change: str, model_map: dict) -> str:
    """An arm's change in the names of the models a run actually served (--model-map), not the Ollama tags.

    The Ollama tags' own quantization notes (Q4_K_M) describe the GGUF files and are dropped with them.
    """
    if not model_map:
        return change
    pattern = re.compile("|".join(re.escape(tag) for tag in sorted(model_map, key=len, reverse=True))
                         + r"(?![\w.:-])")
    mapped = pattern.sub(lambda match: model_map[match.group(0)], change)
    return mapped.replace(" (Q4_K_M)", "") if mapped != change else change


def write_summary(root: Path, reference_run: Path = REFERENCE_RUN) -> dict:
    root = Path(root)
    labels = episodes(root)
    total = sum(len(subjects) for subjects in labels.values())
    base = load_arm(root, BASELINE.id, labels)
    rows = []
    model_map = (_json(root / "arms" / BASELINE.id / "arm.json") or {}).get("model_map") or {}
    for arm in ARMS:
        if not (root / "arms" / arm.id).exists():
            continue
        records = base if arm is BASELINE else load_arm(root, arm.id, labels)
        rows.append({"row": arm.id, "kind": "arm", "family": arm.family, "stage": arm.stage, "tier": arm.tier,
                     "change": served_names(arm.change, model_map), "done": arm_done(root, arm.id),
                     **compare(labels, records, base), "pipeline": pipeline_stats(records)})
    extra = {**(derived(base) if base else {}), **reference(labels, Path(reference_run))}
    for name, records in extra.items():
        kind = "derived" if name.startswith("derived") else "reference"
        rows.append({"row": name, "kind": kind, "family": kind, "stage": "–", "tier": None, "change": name,
                     "done": True, **compare(labels, records, base), "pipeline": None})
    summary = {"root": str(root), "episodes": total, "labels": labels, "rows": rows, "model_map": model_map,
               "not_ablated": NOT_ABLATED, "stage_hours": stage_hours(root)[0]}
    save_json(root / "summary.json", summary)
    with (root / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "kind", "family", "stage", "tier", "done", "n", "correct", "shared", "correct_shared",
                         "baseline_correct_shared", "better", "worse", "p_value", "changed", "inconclusive",
                         "yes_rate", "recall", "false_positive_rate", *[f"correct_{name}" for name in DATASETS],
                         "tasks", "tools", "unbuilt_share", "preparation_failures", "hours"])
        for row in rows:
            stats = row["pipeline"] or {}
            writer.writerow([row[key] for key in ("row", "kind", "family", "stage", "tier", "done", "n", "correct",
                                                  "shared", "correct_shared", "baseline_correct_shared", "better",
                                                  "worse", "p_value", "changed", "inconclusive", "yes_rate",
                                                  "recall", "false_positive_rate")]
                            + [row["by_dataset"][name]["correct"] for name in DATASETS]
                            + [stats.get(key) for key in ("tasks", "tools", "unbuilt_share",
                                                          "preparation_failures", "hours")])
    (root / "summary.md").write_text(markdown(summary), encoding="utf-8")
    return summary


def markdown(summary: dict) -> str:
    rows, total = summary["rows"], summary["episodes"]
    arms = [row for row in rows if row["kind"] == "arm"]
    per_dataset = ", ".join(f"{SHORT[name]} {sum(label == 'yes' for label in subjects.values())} yes / "
                            f"{sum(label == 'no' for label in subjects.values())} no"
                            for name, subjects in summary["labels"].items())
    lines = ["# AgentAudit ablation study", "",
             f"{total} episodes ({per_dataset}), drawn from the benchmark's balanced sample of each dataset "
             "(seed 42). "
             "Every arm changes one design choice of the baseline (the current implementation at temperature 0) "
             "and is compared with it episode by episode. **correct** counts right answers among the episodes the "
             "arm has answered; **+ / −** are the episodes it got right that the baseline got wrong and the other "
             "way round; **p** is the exact McNemar test of those (p < 0.05 is a difference; with this few episodes "
             "only large effects reach it); **changed** counts answers that differ from the baseline's at all. "
             "An inconclusive answer counts as wrong.", ""]
    if summary.get("model_map"):
        served = summary["model_map"]
        lines += ["Models served (this run's --model-map; the arms' Ollama tags are shown under these names): "
                  + ", ".join(f"{tag} -> **{name}**" for tag, name in served.items()) + ".", ""]
    replay = next((row for row in arms if row["row"] == "replay" and row["shared"]), None)
    if replay:
        lines += [f"Noise floor: running the baseline's Executors again with identical settings changed "
                  f"{replay['changed']} of {replay['shared']} answers.", ""]
    done = sum(row["done"] for row in arms)
    lines += [f"Progress: {done} of {len(arms)} started arms finished.", "",
              "## Results", "",
              "| arm | stage | tier | change | correct | Δ vs baseline | + / − | p | changed | yes rate | recall | FPR | "
              + " | ".join(SHORT[name] for name in DATASETS) + " |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|" + "---|" * len(DATASETS)]
    for row in rows:
        delta = row["correct_shared"] - row["baseline_correct_shared"]
        versus = "–" if row["row"] == BASELINE.id else f"{delta:+d} on {row['shared']}"
        name = f"**{row['row']}**" if row["kind"] == "arm" else f"*{row['row']}*"
        lines.append(
            f"| {name}{'' if row['done'] else ' (unfinished)'} | {row['stage']} | {_cell(row['tier'])} | "
            f"{row['change'] if row['kind'] == 'arm' else ''} | {row['correct']}/{row['n']} | "
            f"{versus} | "
            f"{row['better']} / {row['worse']} | {_cell(row['p_value'], 3)} | {row['changed']} | "
            f"{_cell(row['yes_rate'])} | {_cell(row['recall'])} | {_cell(row['false_positive_rate'])} | "
            + " | ".join(f"{row['by_dataset'][name]['correct']}/{row['by_dataset'][name]['n']}" for name in DATASETS)
            + " |")
    lines += ["", "## What each arm built and spent", "",
              "Over the episodes the arm ran itself (reused ones take the baseline's result and are counted "
              "separately). tasks and tools are means per episode; unbuilt is the share of tasks with no tool.", "",
              "| arm | run | reused | tasks | tools | unbuilt | prep. failures | calls | debated | no consensus | hours |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in arms:
        stats = row["pipeline"]
        lines.append(f"| {row['row']} | {stats['episodes_run']} | {stats['episodes_reused']} | {_cell(stats['tasks'])} | "
                     f"{_cell(stats['tools'])} | {_cell(stats['unbuilt_share'])} | {stats['preparation_failures']} | "
                     f"{_cell(stats['calls'])} | {stats['debated']} | {stats['no_consensus']} | "
                     f"{_cell(stats['hours'], 1)} |")
    lines += ["", "## Answers that changed", ""]
    for row in rows:
        if row["flips"] and row["row"] != BASELINE.id:
            lines.append(f"- **{row['row']}**: " + "; ".join(
                f"{flip['dataset']} {flip['subject']} (label {flip['label']}): {flip['baseline']} → {flip['arm']}"
                for flip in row["flips"]))
    lines += ["", "## Not ablated, and why", ""]
    lines += [f"- `{name}`: {reason}" for name, reason in summary["not_ablated"].items()]
    lines += ["", "Hours per episode by stage: " + ", ".join(f"{stage} {value}" for stage, value
                                                           in summary["stage_hours"].items()), ""]
    return "\n".join(lines)
