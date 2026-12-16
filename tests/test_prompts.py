"""PROMPTS.md is the exact prompt text, and documents exactly what each agent receives."""
from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agent_audit import metrics, prompts, sheets
from agent_audit.baseline import Judge
from agent_audit.cli import main
from agent_audit.data import LogStore
from agent_audit.generated import tool_call
from agent_audit.pipeline import AnalysisPipeline
from agent_audit.preparation import AnalysisConfig, digest

ROOT = Path(__file__).resolve().parent.parent
PREPARATION = ("DECOMPOSE", "BUILD_PYTHON", "BUILD_QUERY", "PROBE", "REVIEW")


def flat(text: str) -> str:
    """Prompt text with its line wrapping undone, lowercased."""
    return " ".join(text.split()).lower()


class PromptFileTests(unittest.TestCase):
    def test_prompts_md_is_generated_from_the_code(self):
        self.assertEqual((ROOT / "PROMPTS.md").read_text(encoding="utf-8"), prompts.markdown(),
                         "PROMPTS.md is stale: run `python3 -m agent_audit prompts > PROMPTS.md`")

    def test_the_prompts_command_prints_it(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["prompts"]), 0)
        self.assertEqual(out.getvalue(), prompts.markdown())

    def test_every_prompt_sent_appears_verbatim(self):
        text = prompts.markdown()
        for name in (*PREPARATION, "ASSESS", "DEBATE_ROUND", "PROPONENT_ROLE", "OPPONENT_ROLE",
                     "SYNTHESIS_ROLE", "DECOMPOSE_REVISION", "DECOMPOSE_REVISION_FULL"):
            with self.subTest(prompt=name):
                self.assertIn(getattr(prompts, name).rstrip("\n"), text)

    def test_the_preparation_prompts_carry_no_question_and_no_policy(self):
        # Audit-LLM's Decomposer is asked to detect abnormal behavior and to
        # prefer what the policy prohibits; here preparation only measures.
        for name in (*PREPARATION, "DECOMPOSE_REVISION", "DECOMPOSE_REVISION_FULL"):
            text = flat(getattr(prompts, name))
            with self.subTest(prompt=name):
                for phrase in ("policy", "prohibited", "abnormal", "detect subjects", "improve detection",
                               '"untrusted"', ": untrusted"):
                    self.assertNotIn(phrase, text)

    def test_no_prompt_assumes_a_data_format(self):
        # The data need not be logs, nor ordered in time: what a subject's
        # records are compared with is the host's choice, not the prompts'.
        for name in (*PREPARATION, "ASSESS", "DEBATE_ROUND", "PROPONENT_ROLE", "OPPONENT_ROLE",
                     "SYNTHESIS_ROLE", "DECOMPOSE_REVISION", "DECOMPOSE_REVISION_FULL"):
            text = flat(getattr(prompts, name))
            with self.subTest(prompt=name):
                for word in ("history", "historical", "window", "timestamp", "log ", "logs", "first time",
                             "per day", "time series", "sorted by"):
                    self.assertNotIn(word, text)

    def test_the_assessments_the_examples_use_are_the_ones_the_tables_read(self):
        # A tool may measure without comparing with history, so the Decomposer
        # and the Executors are held to no vocabulary; the Tool Builder's
        # examples show every label the tables recognise.
        for assessment in metrics.LABELS:
            with self.subTest(assessment=assessment):
                self.assertIn(assessment, flat(prompts.BUILD_PYTHON))


TASK = {"id": "web_volume", "description": "Count web requests in the window and compare with the per-day "
                                           "average over the rest of the history.",
        "expected_result": "3 requests in the window against 1.0 per day: above average",
        "activity_types": ["http"]}
SOURCE = ("def analyze(records, reference, params):\n"
          '    """Count the records. params: none."""\n'
          "    return {'summary': {'text': f'{len(records)} requests: within normal range',\n"
          "                        'requests': len(records), 'assessment': 'within normal range',\n"
          "                        'needs_attention': False},\n"
          "            'event_ids': [r['id'] for r in records], 'truncated': False}\n")
TOOL = {"name": "web_counter", "task_id": "web_volume", "description": "Counts window web requests.",
        "kind": "python", "activity_types": ["http"], "params": {}, "source": SOURCE}


class InProcessRunner:
    """Runs generated Python in-process; the real runner is Docker-only."""
    stats = {"executions": 0}

    def __init__(self, episodes=False):
        self.episodes = episodes

    def check_available(self):
        return {"image": "python:3.12-slim", "image_id": "sha256:" + "a" * 64, "docker_host": "unix:///x.sock"}

    def validate(self, spec):
        return copy.deepcopy(spec)

    def collect(self, spec, store, user, start, end, params=None):
        return tool_call(store, spec, user, start, end, params, episodes=self.episodes)

    def run(self, spec, records, reference, params):
        namespace = {}
        exec(spec["source"], namespace)
        return namespace["analyze"](records, reference, params)

    def execute(self, spec, store, subject):
        records, reference, params = self.collect(spec, store, subject["user"], subject["start"], subject["end"],
                                                  spec.get("params"))
        result = self.run(spec, records, reference, params)
        return {"id": digest([spec["name"], subject["id"]]), "tool_name": spec["name"],
                "task_id": spec["task_id"], "user": subject["user"], **result}


def answer(value, bearing):
    def respond(payload):
        subtasks = [{"task_id": check["task_id"], "bearing": bearing if value == "yes" else "neutral",
                     "result": "scripted", "evidence_ids": [item["id"] for item in payload["evidence"]
                                                           if item["task_id"] == check["task_id"]],
                     "event_ids": []} for check in payload["evidence"]]
        return {"subtasks": subtasks, "observed_behavior": "scripted", "basis_of_judgment": "scripted",
                "answer": value, "rationale": "scripted"}
    return respond


class RecordingBackend:
    """Answers every role, and records each payload's keys by role."""
    model = "recording-test-model"

    def __init__(self):
        self.keys: dict = {}
        self.calls = 0
        self.built = 0

    def complete(self, role, system, payload):
        self.calls += 1
        self.keys.setdefault(role, set()).update(payload)
        user = payload.get("subject", {}).get("user")
        if role == "decompose":
            return {"tasks": [TASK], "done": False}
        if role == "decompose_refine":
            return {"tasks": [TASK], "done": True}
        if role == "build_tool":
            self.built += 1
            # The first tool hard-codes a sampled event id, so a repair is sent.
            return TOOL if self.built > 1 else {**TOOL, "source": SOURCE.replace("r['id'] for", "'alice-1' or r['id'] for")}
        if role == "test_invocation":
            return {"params": {}, "expected": "The window's request count."}
        if role == "test_review":
            return {"accurate": True, "errors": []}
        if role in ("executor_a", "debate_a", "synthesize_a"):
            return answer("yes" if user == "alice" else "no", "supports")(payload)
        if role == "executor_b":
            return answer("no", "neutral")(payload)
        if role == "debate_b":
            return answer("yes" if user == "alice" else "no", "supports")(payload)
        if role == "judge":
            return {"answer": "no", "rationale": "scripted"}
        if role == "judge_read":
            return {"notes": "scripted notes"}
        raise AssertionError(role)

    def stats(self):
        return {"calls": self.calls, "settings": {}, "budget": {}}


class DocumentedPayloadTests(unittest.TestCase):
    def test_every_role_receives_exactly_the_documented_keys(self):
        # Once with log windows and once with episodes, which adds the
        # "reference": "none" host fact; the keys of both runs together are
        # the documented ones.
        backend = RecordingBackend()
        for episodes in (False, True):
            with tempfile.TemporaryDirectory() as folder:
                source = Path(folder) / "events.jsonl"
                source.write_text("".join(json.dumps({"id": f"{user}-{n}", "timestamp": f"2024-01-0{n}T10:00:00Z",
                                                      "user": user, "activity": "http",
                                                      "fields": {"url": f"https://example.test/{n}"}}) + "\n"
                                          for user in ("alice", "bob") for n in (1, 2, 3)))
                with LogStore(":memory:") as store:
                    store.ingest(source)
                    pipeline = AnalysisPipeline(
                        backend, store, AnalysisConfig(decomposition_rounds=2, response_repairs=0, tool_repairs=1,
                                                       tool_mode="python", episodes=episodes),
                        python_runner=InProcessRunner(episodes), include_window_records=True,
                        context="Operator notes.")
                    report = pipeline.run()
                    self.assertIsNone(report["preparation_error"])
                    cohort = sheets.cohort(report["results"], report["tasks"])
                    answers = pipeline.assess("Is this subject busier than the others?", report["results"],
                                              sheets.executor_views(cohort, report["results"], 20, report["tasks"]))
                    self.assertEqual([item["status"] for item in answers], ["complete", "complete"])
                    if episodes:
                        # The baseline judge, once in one call and once with a
                        # context that holds one of alice's three records, so
                        # it reads them in three parts.
                        judge = Judge(backend, store, "Is this subject busier than the others?", "Notes.")
                        subject = {"id": "alice", "user": "alice", "start": None, "end": None}
                        self.assertEqual(judge.answer(subject)["parts"], 1)
                        backend.inspect_request = lambda role, system, sent: {
                            "fits": len(sent.get("records", [])) <= 1, "reason_code": "num_ctx"}
                        try:
                            self.assertEqual(judge.answer(subject)["parts"], 3)
                        finally:
                            del backend.inspect_request
        executor = set(next(call["input"] for call in prompts.CALLS if call["prompt"] == "ASSESS"))
        documented_roles = set()
        for call in prompts.CALLS:
            if call["prompt"] == "BUILD_QUERY":
                continue  # the same role and payload as BUILD_PYTHON, in query mode
            documented_roles.update(call["roles"])
            keys = {key for key in call["input"] if not key.startswith("(")}
            if any(key.startswith("(") for key in call["input"]):
                keys |= executor
            # One entry covers related roles (decompose and its refinement
            # rounds), so the keys they were sent together are compared.
            sent = set().union(*(backend.keys.get(role, set()) for role in call["roles"]))
            with self.subTest(prompt=call["prompt"]):
                self.assertEqual(sent - set(prompts.REPAIR_KEYS), keys)
        self.assertEqual(set(backend.keys), documented_roles, "a role is sent or documented but not both")


class SingleSubjectTests(unittest.TestCase):
    """One uploaded agent log is a run of one subject: nothing to compare it with."""

    def run_executors(self, users):
        sent = []

        class Recording(RecordingBackend):
            def complete(self, role, system, payload):
                sent.append((role, system, payload))
                return super().complete(role, system, payload)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "events.jsonl"
            source.write_text("".join(json.dumps({"id": f"{user}-{n}", "timestamp": f"2024-01-0{n}T10:00:00Z",
                                                  "user": user, "activity": "http",
                                                  "fields": {"url": f"https://example.test/{n}"}}) + "\n"
                                      for user in users for n in (1, 2, 3)))
            with LogStore(":memory:") as store:
                store.ingest(source)
                pipeline = AnalysisPipeline(
                    Recording(), store, AnalysisConfig(decomposition_rounds=1, response_repairs=0, tool_repairs=1,
                                                       tool_mode="python", episodes=True),
                    python_runner=InProcessRunner(True))
                report = pipeline.run()
                cohort = sheets.cohort(report["results"], report["tasks"])
                views = sheets.executor_views(cohort, report["results"], 20, report["tasks"])
                answers = pipeline.assess("Is this subject busy?", report["results"], views)
        self.assertTrue(all(answer["status"] == "complete" for answer in answers))
        return views, [(role, system, payload) for role, system, payload in sent
                       if role in prompts.EXECUTOR_PROMPTS]

    def test_a_single_subject_gets_no_cohort_and_prompts_that_mention_none(self):
        views, calls = self.run_executors(["alice"])
        self.assertTrue(sheets.alone(views["alice"]))
        roles = {role for role, _, _ in calls}
        self.assertEqual(roles, set(prompts.EXECUTOR_PROMPTS))  # the debate ran too
        for role, system, payload in calls:
            with self.subTest(role=role):
                self.assertEqual(system, prompts.executor_prompt(role, True))
                self.assertNotIn("cohort", system.lower())
                self.assertNotIn("run", payload)
                for entry in payload["evidence"]:
                    self.assertNotIn("cohort", entry)
                    self.assertNotIn("assessments_in_run", entry)

    def test_a_run_of_several_subjects_keeps_the_cohort(self):
        views, calls = self.run_executors(["alice", "bob"])
        self.assertFalse(sheets.alone(views["alice"]))
        for role, system, payload in calls:
            with self.subTest(role=role):
                self.assertEqual(system, prompts.executor_prompt(role, False))
                self.assertEqual(payload["run"]["subjects"], 2)

    def test_the_single_subject_prompts_differ_only_where_the_cohort_was(self):
        for name in ("ASSESS_ALONE", "DEBATE_ROUND_ALONE", "OPPONENT_ROLE_ALONE", "SYNTHESIS_ROLE_ALONE",
                     "EXECUTOR_BOUNDARY_ALONE"):
            with self.subTest(prompt=name):
                text = flat(getattr(prompts, name))
                for word in ("cohort", "rank", "other subject", "every other", "history", "window"):
                    self.assertNotIn(word, text)
                self.assertIn(getattr(prompts, name).rstrip("\n"), prompts.markdown())


if __name__ == "__main__":
    unittest.main()
