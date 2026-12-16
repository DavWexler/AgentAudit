"""Answers scored against a dataset's labels, with abstentions exposed instead of dropped.

The scoring of the Audit-LLM reconstruction, for yes/no labels: an
inconclusive answer is neither right nor wrong in the confusion matrix, counts
as a miss in recall and F1 and as an error in strict accuracy, and is reported
on its own. Undefined ratios are null. Two reference methods need no model:
always answering yes, and always giving the sample's majority label (which
peeks at the labels, so it is a floor to beat, not a method).

Small samples decide little, so every rate over a fixed denominator carries a
95% Wilson interval, and two methods answering the same episodes are compared
pair by pair with an exact McNemar test: only the episodes one got right and
the other wrong count, and a difference is called only when p < 0.05.
"""
from __future__ import annotations

import math

from . import sampling

ALPHA = 0.05

METHODS = ("agentaudit", "llm_judge", "always_yes", "majority")
TITLES = {"agentaudit": "AgentAudit", "llm_judge": "LLM judge", "always_yes": "always yes",
          "majority": "majority label"}


def wilson(successes: int, total: int, z: float = 1.959964) -> list[float] | None:
    """95% Wilson score interval of a proportion; None for an empty denominator."""
    if not total:
        return None
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def mcnemar(only_first: int, only_second: int) -> float:
    """Exact two-sided McNemar p-value from the discordant pairs."""
    discordant = only_first + only_second
    if not discordant:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(only_first, only_second) + 1)) / 2 ** discordant
    return round(min(1.0, 2 * tail), 4)


def compare(labels: dict[str, str], first: dict[str, str], second: dict[str, str],
            names: tuple[str, str] = ("first", "second")) -> dict:
    """Two methods on the same episodes; an inconclusive answer counts as wrong."""
    right = lambda answers, subject: answers.get(subject) == labels[subject]
    only_first = sum(right(first, s) and not right(second, s) for s in labels)
    only_second = sum(right(second, s) and not right(first, s) for s in labels)
    p_value = mcnemar(only_first, only_second)
    verdict = (f"{names[0]} more accurate" if p_value < ALPHA and only_first > only_second else
               f"{names[1]} more accurate" if p_value < ALPHA and only_second > only_first else
               "no significant difference")
    return {"n": len(labels), "first_correct": sum(right(first, s) for s in labels),
            "second_correct": sum(right(second, s) for s in labels),
            "only_first_correct": only_first, "only_second_correct": only_second,
            "p_value": p_value, "verdict": verdict}


def score(labels: dict[str, str], answers: dict[str, str]) -> dict:
    """Confusion counts and rates of ``answers`` (yes, no or inconclusive) against ``labels``."""
    if any(label not in ("yes", "no") for label in labels.values()):
        raise ValueError("labels must be yes or no")
    unknown = sorted(set(answers) - set(labels))
    if unknown:
        raise ValueError(f"answers for subjects without a label: {unknown[:3]}")
    counts = dict.fromkeys(("tp", "fp", "fn", "tn", "inconclusive_yes", "inconclusive_no"), 0)
    for subject, truth in labels.items():
        answer = answers.get(subject, "inconclusive")
        if answer not in ("yes", "no"):
            counts["inconclusive_yes" if truth == "yes" else "inconclusive_no"] += 1
        else:
            counts[{("yes", "yes"): "tp", ("no", "yes"): "fp", ("yes", "no"): "fn", ("no", "no"): "tn"}
                   [(truth, answer)]] += 1
    tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
    positives, negatives = tp + fn + counts["inconclusive_yes"], tn + fp + counts["inconclusive_no"]
    n, answered = positives + negatives, tp + fp + fn + tn
    ratio = lambda a, b: round(a / b, 4) if b else None
    recall, specificity = ratio(tp, positives), ratio(tn, negatives)
    return {"n": n, "yes": positives, "no": negatives, "answered": answered,
            "inconclusive": n - answered, "confusion": counts,
            "accuracy": ratio(tp + tn, answered), "strict_accuracy": ratio(tp + tn, n),
            "balanced_accuracy": (round((recall + specificity) / 2, 4)
                                  if recall is not None and specificity is not None else None),
            "precision": ratio(tp, tp + fp), "recall": recall,
            "f1": ratio(2 * tp, 2 * tp + fp + fn + counts["inconclusive_yes"]),
            "false_positive_rate": ratio(fp, negatives),
            "ci95": {"strict_accuracy": wilson(tp + tn, n), "recall": wilson(tp, positives),
                     "false_positive_rate": wilson(fp, negatives), "precision": wilson(tp, tp + fp)}}


def score_methods(labels: dict[str, str], agentaudit: dict[str, str] | None,
                  llm_judge: dict[str, str] | None) -> dict:
    """Every method's score on one dataset; a method that did not run is null."""
    majority = "yes" if sum(label == "yes" for label in labels.values()) > len(labels) / 2 else "no"
    return {"agentaudit": None if agentaudit is None else score(labels, agentaudit),
            "llm_judge": None if llm_judge is None else score(labels, llm_judge),
            "always_yes": score(labels, dict.fromkeys(labels, "yes")),
            "majority": {**score(labels, dict.fromkeys(labels, majority)), "label": majority}}


def comparisons(labels: dict[str, str], agentaudit: dict[str, str] | None,
                llm_judge: dict[str, str] | None) -> dict:
    """AgentAudit paired against each other method that answered the same episodes."""
    if agentaudit is None:
        return {}
    majority = "yes" if sum(label == "yes" for label in labels.values()) > len(labels) / 2 else "no"
    others = {"llm_judge": llm_judge, "always_yes": dict.fromkeys(labels, "yes"),
              "majority": dict.fromkeys(labels, majority)}
    return {name: compare(labels, agentaudit, answers, ("AgentAudit", TITLES[name]))
            for name, answers in others.items() if answers is not None}


def answers_of(items) -> dict[str, str]:
    """subject -> yes/no/inconclusive from analysis assessments or baseline answers."""
    return {item["subject"]: item.get("answer", "inconclusive") for item in items or []
            if isinstance(item, dict) and isinstance(item.get("subject"), str)}


def load_labels(path) -> dict[str, str]:
    return sampling.read_labels(path)


def _cell(value):
    return "–" if value is None else f"{value:.2f}" if isinstance(value, float) else str(value)


def _with_ci(result, key):
    interval = result["ci95"].get(key)
    return _cell(result[key]) + ("" if interval is None else f" ({interval[0]:.2f}–{interval[1]:.2f})")


def _seconds(value):
    if value is None:
        return "–"
    return f"{value / 3600:.1f} h" if value >= 3600 else f"{value / 60:.1f} min" if value >= 60 else f"{value:.0f} s"


def markdown(summary: dict) -> str:
    """summary.md: scores, paired comparisons, cost and what was read, per dataset."""
    lines = ["# AgentAudit benchmark", ""]
    if summary.get("scripted"):
        lines += ["**Scripted demo backend: no model answered anything below. These numbers test the plumbing "
                  "and say nothing about AgentAudit.**", ""]
    lines += [f"Sample size {summary['sample_size']} per dataset" + (", balanced" if summary["balanced"] else "")
              + f", seed {summary['seed']}; model {summary.get('model')}. Strict accuracy counts an inconclusive "
              "answer as wrong; accuracy is over answered episodes only. Recall, F1 and false-positive rate count "
              "inconclusive answers as misses. Brackets are 95% Wilson intervals. The majority label is chosen "
              "from the sample's own labels.", "",
              "## Scores", "",
              "| dataset | method | n | yes | answered | strict accuracy | accuracy | balanced | precision | recall "
              "| F1 | FPR |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, entry in summary["datasets"].items():
        for method in METHODS:
            result = (entry.get("scores") or {}).get(method)
            if result is None:
                lines.append(f"| {name} | {TITLES[method]} | – | – | not run | – | – | – | – | – | – | – |")
                continue
            lines.append("| " + " | ".join([
                name, TITLES[method], str(result["n"]), str(result["yes"]), str(result["answered"]),
                _with_ci(result, "strict_accuracy"), _cell(result["accuracy"]), _cell(result["balanced_accuracy"]),
                _cell(result["precision"]), _with_ci(result, "recall"), _cell(result["f1"]),
                _with_ci(result, "false_positive_rate")]) + " |")
    lines += ["", "## AgentAudit against each alternative, on the same episodes", "",
              "Exact McNemar test on the episodes exactly one of the two got right; a difference is called only at "
              f"p < {ALPHA}.", "",
              "| dataset | against | AgentAudit right | other right | only AgentAudit | only other | p | verdict |",
              "|---|---|---|---|---|---|---|---|"]
    for name, entry in summary["datasets"].items():
        for other, result in (entry.get("comparisons") or {}).items():
            lines.append(f"| {name} | {TITLES[other]} | {result['first_correct']} | {result['second_correct']} | "
                         f"{result['only_first_correct']} | {result['only_second_correct']} | {result['p_value']:.3f} "
                         f"| {result['verdict']} |")
    lines += ["", "## Cost", "",
              "AgentAudit decomposes, builds and tests its tools for every episode on its own, as it does for one "
              "uploaded log, so its preparation is a mean per episode, and its calls and time per episode are the "
              "Executors and debate on top of it. A preparation marked \"per dataset\" comes from a run before "
              "2026-10-28 that prepared one toolkit for every episode. The LLM judge pays per episode only.", "",
              "| dataset | method | preparation calls per episode | preparation time per episode | question calls per "
              "episode | question time per episode "
              "| input tokens | output tokens |", "|---|---|---|---|---|---|---|---|"]
    for name, entry in summary["datasets"].items():
        for method, cost in (entry.get("cost") or {}).items():
            per = " per dataset" if cost.get("preparation_per") == "dataset" else ""
            lines.append(f"| {name} | {TITLES[method]} | {_cell(cost.get('preparation_calls'))}{per} | "
                         f"{_seconds(cost.get('preparation_seconds'))}{per} | {_cell(cost.get('calls_per_episode'))} | "
                         f"{_seconds(cost.get('seconds_per_episode'))} | {_cell(cost.get('input_tokens'))} | "
                         f"{_cell(cost.get('output_tokens'))} |")
    lines += ["", "## What was read", ""]
    for name, entry in summary["datasets"].items():
        lines.append(f"### {name}: {entry.get('question')}")
        lines.append("")
        lines.extend(f"- {note}" for note in entry.get("notes") or [])
        lines.append("")
    return "\n".join(lines)
