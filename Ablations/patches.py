"""The code-level changes of the arms, applied in an arm's own process only.

AgentAudit itself is not modified: an arm whose change has no command-line
option replaces a prompt constant or overrides one method of the pipeline, in
the process that runs that arm alone (``ablate.py arm``), so nothing leaks into
another arm or into production runs. Every patch checks that the text or the
attribute it replaces still exists and fails loudly otherwise, so a later
change to AgentAudit cannot turn an arm silently into a copy of the baseline
(tests/test_ablations.py applies each one).

``AblationPipeline`` is installed in place of ``AnalysisPipeline`` for every
arm, the baseline included; with no flags set it is the pipeline unchanged.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

from agent_audit import aliases, cli, pipeline as pipeline_module, preparation, prompts
from agent_audit.pipeline import AnalysisPipeline
from agent_audit.preparation import ValidationError

DECOMPOSE_ROLES = ("decompose", "decompose_refine")


class AblationPipeline(AnalysisPipeline):
    """AnalysisPipeline with the arm's behavioural changes, chosen by ``flags``.

    Class attributes, set by the arm's process: ``flags`` (the behaviours
    changed), ``question`` and ``context`` (the dataset being run, for the
    question-aware Decomposer) and ``baseline_tasks`` (subject -> the baseline's
    sub-tasks, for arms that reuse the decomposition).
    """
    flags: frozenset = frozenset()
    question: str | None = None
    dataset_context: str | None = None
    baseline_tasks = None

    def _ask(self, role, system, payload, validate=lambda x: x, *, cited=None, final=None):
        if "reuse_decomposition" in self.flags and role in DECOMPOSE_ROLES:
            # The baseline's own sub-tasks for this episode, as the pass returned
            # them; no model call. ``done`` ends the passes after this one.
            subjects = self.store.subjects()
            if len(subjects) != 1:
                raise ValidationError("reusing the baseline decomposition needs a one-episode run")
            self.progress(f"{role}: the baseline's sub-tasks for this episode, reused")
            return list(type(self).baseline_tasks(subjects[0])), {"done": True}, []
        return super()._ask(role, system, payload, validate, cited=cited, final=final)

    def _invocation_tests(self, spec, probes):
        if "no_tests" in self.flags:
            return []
        return super()._invocation_tests(spec, probes)

    def _review_tests(self, spec, task, tests):
        if "no_review" in self.flags:
            return {"tool": spec["name"], "kind": "review", "status": "skipped",
                    "errors": [], "note": "ablation: no accuracy review"}
        return super()._review_tests(spec, task, tests)

    def decompose_payload(self, activities):
        payload = super().decompose_payload(activities)
        if "no_reference_hint" in self.flags:
            payload.pop("reference", None)
        if "question_aware" in self.flags:
            payload["question"] = type(self).question
            if type(self).dataset_context:
                payload["context"] = type(self).dataset_context
        return payload

    def fit_samples(self, role, system, payload, label=None):
        if "no_reference_hint" in self.flags:
            payload = {key: value for key, value in payload.items() if key != "reference"}
        return super().fit_samples(role, system, payload, label)

    def rank_records(self, pool):
        if "no_ranking" in self.flags:
            records = [event for bucket in pool.values() for event in bucket]
            return sorted(records, key=lambda event: (event["timestamp"], event["id"]))
        return super().rank_records(pool)


def _replace(name: str, old: str, new: str) -> None:
    """Replace ``old`` in the prompt ``name``; it must occur exactly once."""
    text = getattr(prompts, name)
    if text.count(old) != 1:
        raise RuntimeError(f"ablation patch is stale: prompts.{name} no longer contains the text it replaces")
    setattr(prompts, name, text.replace(old, new))


def _flag(name: str):
    def apply():
        AblationPipeline.flags = AblationPipeline.flags | {name}
    return apply


# Prompts derived from other prompts by concatenation when prompts.py is loaded
# must be rebuilt after a part of them changes.
def _rebuild_executor_prompts():
    p = prompts
    p.DEBATE_PROPONENT = p.ASSESS + p.DEBATE_ROUND + p.PROPONENT_ROLE
    p.DEBATE_OPPONENT = p.ASSESS + p.DEBATE_ROUND + p.OPPONENT_ROLE
    p.SYNTHESIZE = p.ASSESS + p.SYNTHESIS_ROLE
    p.DEBATE_PROPONENT_ALONE = p.ASSESS_ALONE + p.DEBATE_ROUND_ALONE + p.PROPONENT_ROLE
    p.DEBATE_OPPONENT_ALONE = p.ASSESS_ALONE + p.DEBATE_ROUND_ALONE + p.OPPONENT_ROLE_ALONE
    p.SYNTHESIZE_ALONE = p.ASSESS_ALONE + p.SYNTHESIS_ROLE_ALONE


def question_aware():
    _replace("DECOMPOSE", "Never ask a tool to\n  decide anything about the given data; no specific reason has been "
                          "given for the analysis.",
             "Never ask a tool to\n  decide anything about the given data. The operator's question about every "
             "subject is supplied as\n  \"question\" (with its \"context\"): choose the measurements that will help "
             "answer it.")
    _flag("question_aware")()


def judging_allowed():
    _replace("DECOMPOSE", "- Measure, do not judge. A sub-task says what to analyze and measure. Never ask a tool to\n"
                          "  decide anything about the given data; no specific reason has been given for the "
                          "analysis.\n", "")
    _replace("BUILD_PYTHON", "- Report specifically what was measured, not what it might imply. The assessment only "
                             "reports the measured results for the task requested by the Decomposer.\n", "")
    _replace("REVIEW", " a finding that judges the behavior instead of measuring it,", "")


def no_code_examples():
    marker = "Examples (their field names are illustrative; use the fields the samples show):\n"
    if prompts.BUILD_PYTHON.count(marker) != 1:
        raise RuntimeError("ablation patch is stale: prompts.BUILD_PYTHON no longer has its examples")
    prompts.BUILD_PYTHON = prompts.BUILD_PYTHON.split(marker)[0]


def revision_adds_only():
    if not prompts.DECOMPOSE_REVISION_FULL or not prompts.DECOMPOSE_REVISION:
        raise RuntimeError("ablation patch is stale: the revision requests are gone")
    prompts.DECOMPOSE_REVISION_FULL = prompts.DECOMPOSE_REVISION


def symmetric_debate():
    # Both Executors get the same plain review instruction instead of the proponent and opponent roles.
    for name in ("PROPONENT_ROLE", "OPPONENT_ROLE", "OPPONENT_ROLE_ALONE"):
        if not getattr(prompts, name, None):
            raise RuntimeError(f"ablation patch is stale: prompts.{name} is gone")
        setattr(prompts, name, "")
    _rebuild_executor_prompts()


def no_aliases():
    if not callable(getattr(aliases, "apply", None)):
        raise RuntimeError("ablation patch is stale: aliases.apply is gone")
    aliases.apply = lambda payload: (payload, aliases.AliasMap({}, {}))


def no_id_masking():
    if not callable(getattr(pipeline_module, "withhold_record_ids", None)):
        raise RuntimeError("ablation patch is stale: pipeline.withhold_record_ids is gone")
    pipeline_module.withhold_record_ids = lambda summary, record_ids: summary


class _NoIdentifiers:
    """A SampledIdentifiers that forbids nothing."""
    def __init__(self, *args, **kwargs):
        pass

    def __iter__(self):
        return iter(())

    def __contains__(self, value):
        return False

    def mentioned(self, text):
        return []


def no_identifier_guard():
    if not isinstance(getattr(preparation, "SampledIdentifiers", None), type):
        raise RuntimeError("ablation patch is stale: preparation.SampledIdentifiers is gone")
    preparation.SampledIdentifiers = _NoIdentifiers


def selection_cut_4000():
    if preparation.SELECTION_CUT not in preparation.SAMPLE_CUTS or 4000 not in preparation.SAMPLE_CUTS:
        raise RuntimeError("ablation patch is stale: SELECTION_CUT and SAMPLE_CUTS changed")
    preparation.SELECTION_CUT = 4000


def _samples_per_activity(count):
    def apply():
        if "samples_per_activity" not in preparation.AnalysisConfig.__dataclass_fields__:
            raise RuntimeError("ablation patch is stale: AnalysisConfig.samples_per_activity is gone")
        cli.AnalysisConfig = functools.partial(preparation.AnalysisConfig, samples_per_activity=count)
    return apply


PATCHES = {
    "no_tests": _flag("no_tests"),
    "no_review": _flag("no_review"),
    "no_reference_hint": _flag("no_reference_hint"),
    "no_ranking": _flag("no_ranking"),
    "reuse_decomposition": _flag("reuse_decomposition"),
    "question_aware": question_aware,
    "judging_allowed": judging_allowed,
    "no_code_examples": no_code_examples,
    "revision_adds_only": revision_adds_only,
    "symmetric_debate": symmetric_debate,
    "no_aliases": no_aliases,
    "no_id_masking": no_id_masking,
    "no_identifier_guard": no_identifier_guard,
    "selection_cut_4000": selection_cut_4000,
    "samples_per_activity_1": _samples_per_activity(1),
    "samples_per_activity_10": _samples_per_activity(10),
}


def install(names) -> None:
    """Apply the named patches and put AblationPipeline in place of AnalysisPipeline."""
    for name in names:
        PATCHES[name]()
    cli.AnalysisPipeline = AblationPipeline


# ---- episodes an arm cannot change -------------------------------------------

def _decompose_presentation(report: dict) -> dict | None:
    """How the baseline's first Decomposer request showed the episode's records."""
    for entry in (report.get("manifest") or {}).get("sample_presentation") or []:
        if entry.get("role") == "decompose":
            return entry
    return None


def all_records_shown(report: dict) -> bool:
    """Every record reached the Decomposer, so the ranking only ordered what is shown sorted anyway."""
    entry = _decompose_presentation(report)
    return bool(entry) and entry.get("records_shown") is not None and entry["records_shown"] == entry["records_total"]


def shown_at_4000_or_more(report: dict) -> bool:
    """Every record reached the Decomposer cut no shorter than 4000 characters: a 4000 floor picks the same."""
    entry = _decompose_presentation(report)
    limit = (entry or {}).get("sample_field_chars")
    return all_records_shown(report) and (limit is None or limit >= 4000)


SAME_AS_BASELINE = {"all_records_shown": all_records_shown, "shown_at_4000_or_more": shown_at_4000_or_more}


def baseline_tasks_from(folder: Path):
    """subject -> the baseline's sub-tasks for that episode, read from the baseline arm's dataset folder."""
    from agent_audit.benchmark import episode_key

    def tasks(subject: str) -> list:
        path = folder / "analysis" / "episodes" / episode_key(subject) / "analysis.json"
        if not path.exists():
            raise ValidationError(f"the baseline has no analysis of {subject}; run the baseline arm first")
        report = json.loads(path.read_text(encoding="utf-8"))
        if not report.get("tasks"):
            raise ValidationError("the baseline's decomposition of this episode produced no sub-tasks: "
                                  + str((report.get("preparation_error") or {}).get("rationale", ""))[:300])
        return report["tasks"]
    return tasks
