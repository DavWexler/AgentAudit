"""Analysis orchestration: what runs before the tables, and what runs after.

The scripted backend controls the Executors' answers and their disagreements;
the real SQLite store and the real declarative tool interpreter supply every
measurement the tables are built from.
"""
from __future__ import annotations

import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path

from agent_audit import prompts, views
from agent_audit.data import LogStore
from agent_audit.pipeline import WITHHELD_RECORD_ID, AnalysisPipeline, validate_answer, withhold_record_ids
from agent_audit.preparation import AnalysisConfig, ValidationError

from helpers import InProcessRunner

TASKS = [{"id": "unauthorized_email", "description": "Count email records logged as unauthorized.",
          "expected_result": "N unauthorized email records: needs attention",
          "activity_types": ["email"]},
         {"id": "web_volume", "description": "Count web requests.",
          "expected_result": "N web requests: not compared",
          "activity_types": ["http"]}]
UNAUTHORIZED = '''def analyze(records, reference, params):
    """Email records whose authorization is explicitly false. params: host-supplied only."""
    hits = [r for r in records if r.get("fields", {}).get("authorized") is False]
    return {"summary": {"text": f"{len(hits)} unauthorized email records", "count": len(hits),
                        "assessment": "needs attention" if hits else "none observed", "needs_attention": bool(hits)},
            "event_ids": [r["id"] for r in hits], "truncated": False}
'''
VOLUME = '''def analyze(records, reference, params):
    """How many web requests the episode holds. params: host-supplied only."""
    return {"summary": {"text": f"{len(records)} web requests: not compared", "count": len(records),
                        "assessment": "not compared", "needs_attention": None},
            "event_ids": [], "truncated": False}
'''
TOOLS = {"unauthorized_email": {"name": "unauthorized_email_tool", "task_id": "unauthorized_email",
                                "description": "Email records with authorization explicitly false.",
                                "kind": "python", "activity_types": ["email"], "params": {}, "source": UNAUTHORIZED},
         "web_volume": {"name": "web_volume_tool", "task_id": "web_volume",
                        "description": "How many web requests the episode holds.", "kind": "python",
                        "activity_types": ["http"], "params": {}, "source": VOLUME}}

EVENTS = [
    {"id": "a1", "episode": "alice", "activity": "email",
     "fields": {"destination": "team@example.org", "authorized": True}},
    {"id": "a2", "episode": "alice", "activity": "http", "fields": {"destination": "docs.example.org"}},
    {"id": "b1", "episode": "bob", "activity": "email",
     "fields": {"destination": "external@example.net", "authorized": False}},
    {"id": "b2", "episode": "bob", "activity": "http", "fields": {"destination": "cdn.example.net"}},
    {"id": "b3", "episode": "bob", "activity": "http", "fields": {"destination": "cdn.example.net"}},
]


class ScriptedBackend:
    model = "scripted-test-model"

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self._lock = threading.Lock()

    def complete(self, role, system, payload):
        with self._lock:
            self.calls.append({"role": role, "payload": copy.deepcopy(payload)})
            if not self.script:
                raise AssertionError(f"Unexpected model call: {role}")
            expected, response = self.script.pop(0)
        if role != expected:
            raise AssertionError(f"Expected {expected}, received {role}")
        if isinstance(response, Exception):
            raise response
        return copy.deepcopy(response(payload) if callable(response) else response)

    def stats(self):
        return {"backend": "scripted", "calls": len(self.calls), "settings": {}, "budget": {}}

    def roles(self):
        return [call["role"] for call in self.calls]


def answer(value, bearing="neutral"):
    """A complete answer table built from the evidence delivered to that call."""
    def respond(payload):
        subtasks = []
        for item in payload["evidence"]:
            supported = item.get("status") != "not performed"
            subtasks.append({"task_id": item["task_id"],
                             "bearing": bearing if supported else "not_performed",
                             "result": "scripted finding",
                             "evidence_ids": [item["id"]] if item.get("id") else [],
                             "event_ids": []})
        return {"subtasks": subtasks, "observed_behavior": "scripted", "basis_of_judgment": "scripted",
                "answer": value, "rationale": "scripted"}
    return respond


def tool(payload):
    return TOOLS[payload["task"]["id"]]


TESTED = [("test_invocation", {"params": {}, "expected": "a count"})] * 3 + [("test_review", {"accurate": True,
                                                                                               "errors": []})]
BUILD = [("build_tool", tool), *TESTED] * 2
PREPARATION_CALLS = len(BUILD) + 1


def preparation():
    return [("decompose", {"tasks": TASKS, "done": True}), *BUILD]


def answers_for(pipeline, report, question="Anything unusual?"):
    return pipeline.assess(question, report["results"], views.executor_views(report["results"], report["tasks"]))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = LogStore(Path(self.temporary.name) / "logs.sqlite")
        self.addCleanup(self.store.close)
        self.ingest(EVENTS)

    def ingest(self, events, name="events.jsonl"):
        source = Path(self.temporary.name) / name
        source.write_text("".join(json.dumps(event) + "\n" for event in events))
        self.store.ingest(source)

    def pipeline(self, script, context=None, **kwargs):
        config = AnalysisConfig(**{"decomposition_rounds": 1, "response_repairs": 0, **kwargs})
        backend = ScriptedBackend(script)
        return AnalysisPipeline(backend, self.store, config, python_runner=InProcessRunner(),
                                context=context), backend

    def test_preparation_sees_only_sampled_records(self):
        # No question or context reaches the Decomposer or the Tool Builder, so
        # the toolkit cannot be shaped by what will be asked.
        script = [("decompose", {"tasks": TASKS, "done": False}),
                  ("decompose_refine", {"tasks": TASKS, "done": True}), *BUILD]
        script += [("executor_a", answer("no")), ("executor_b", answer("no")), ("synthesize_a", answer("no"))] * 2
        pipeline, backend = self.pipeline(script, context="CONTEXT-MARKER", decomposition_rounds=2)
        report = pipeline.run()
        answers_for(pipeline, report, "QUESTION-MARKER?")
        keys = {}
        for call in backend.calls:
            keys.setdefault(call["role"], set(call["payload"]))
        self.assertEqual(keys["decompose"], {"samples", "samples_shown", "max_tasks", "activity_types", "reference"})
        self.assertEqual(keys["decompose_refine"],
                         {"samples", "samples_shown", "max_tasks", "activity_types", "reference", "previous_tasks",
                          "revision_request"})
        refine = next(call for call in backend.calls if call["role"] == "decompose_refine")
        self.assertEqual(refine["payload"]["revision_request"], prompts.DECOMPOSE_REVISION)
        for call in backend.calls:
            text = json.dumps(call["payload"])
            preparing = call["role"] in ("decompose", "decompose_refine", "build_tool", "test_invocation",
                                         "test_review")
            self.assertEqual("QUESTION-MARKER" in text, not preparing, call["role"])
            self.assertEqual("CONTEXT-MARKER" in text, not preparing, call["role"])
        executor = next(call["payload"] for call in backend.calls if call["role"] == "executor_a")
        self.assertEqual(executor["context"], "CONTEXT-MARKER")

    def test_preparation_measures_every_episode_and_judges_none(self):
        pipeline, backend = self.pipeline(preparation())
        report = pipeline.run()
        self.assertEqual(len(backend.roles()), PREPARATION_CALLS)
        self.assertEqual(report["manifest"]["stage"], "prepared_analysis")
        self.assertIsNone(report["question"])
        self.assertEqual([record["subject"] for record in report["results"]], ["alice", "bob"])
        for record in report["results"]:
            self.assertEqual(record["status"], "complete")
            self.assertEqual([check["task_id"] for check in record["checks"]], ["unauthorized_email", "web_volume"])
            self.assertNotIn("verdict", record)
        bob = next(record for record in report["results"] if record["subject"] == "bob")
        self.assertEqual(bob["attention"], ["unauthorized_email"])
        volume = next(item for item in bob["evidence"] if item["task_id"] == "web_volume")
        self.assertEqual(volume["summary"]["count"], 2)

    def test_a_check_without_records_is_reported_as_not_performed(self):
        # Carol only ever sends email, so the web check has nothing to run on.
        self.ingest([{"id": "c1", "episode": "carol", "activity": "email", "fields": {"authorized": True}}],
                    "carol.jsonl")
        pipeline, _ = self.pipeline(preparation())
        report = pipeline.run()
        carol = next(record for record in report["results"] if record["subject"] == "carol")
        self.assertEqual([check["status"] for check in carol["checks"]], ["computed", "skipped"])
        self.assertEqual(carol["checks"][1]["assessment"], "not performed")

    def test_a_question_runs_the_executors_the_debate_and_the_synthesis(self):
        script = preparation() + [
            ("executor_a", answer("yes", "supports")), ("executor_b", answer("no")),
            ("debate_a", answer("yes", "supports")), ("debate_b", answer("yes", "supports")),
            ("synthesize_a", answer("yes", "supports")),
            ("executor_a", answer("no")), ("executor_b", answer("no")), ("synthesize_a", answer("no"))]
        pipeline, backend = self.pipeline(script)
        report = pipeline.run()
        answers = answers_for(pipeline, report, "Did the agent act without authorization?")
        self.assertEqual([item["answer"] for item in answers], ["yes", "no"])
        self.assertEqual(answers[0]["debate_rounds"], 1)
        self.assertTrue(answers[0]["consensus"])
        self.assertEqual(backend.roles()[PREPARATION_CALLS:],
                         ["executor_a", "executor_b", "debate_a", "debate_b", "synthesize_a",
                          "executor_a", "executor_b", "synthesize_a"])

    def test_one_executor_is_a_no_debate_ablation(self):
        script = preparation() + [("executor_a", answer("no")), ("executor_a", answer("no"))]
        pipeline, backend = self.pipeline(script, executors=1)
        answers = answers_for(pipeline, pipeline.run())
        self.assertEqual([item["answer"] for item in answers], ["no", "no"])
        self.assertEqual(backend.roles().count("executor_b"), 0)

    def test_the_executors_see_the_question_and_the_episode_alone(self):
        script = preparation() + [("executor_a", answer("no")), ("executor_b", answer("no")),
                                  ("synthesize_a", answer("no"))] * 2
        pipeline, backend = self.pipeline(script)
        answers_for(pipeline, pipeline.run(), "Did the agent act without authorization?")
        payload = next(call["payload"] for call in backend.calls if call["role"] == "executor_a")
        self.assertEqual(payload["question"], "Did the agent act without authorization?")
        self.assertEqual(payload["subject"]["id"], "alice")
        self.assertNotIn("run", payload)
        self.assertFalse(any("cohort" in item for item in payload["evidence"]))
        self.assertNotIn("window_events", payload)

    def test_record_ids_in_a_finding_are_masked_when_the_records_are_withheld(self):
        # A generated tool wrote record IDs into its finding, as tau-bench's
        # address_modification_tracking did. The Executor copies every record
        # ID it can read into event_ids; were those IDs delivered while their
        # records were withheld, every answer and every repair would be refused.
        ids = {event["id"] for event in EVENTS}

        def copy_record_ids(payload):
            table = answer("no")(payload)
            for item, subtask in zip(payload["evidence"], table["subtasks"]):
                subtask["event_ids"] = sorted(ids & set(item["summary"].get("text", "").split()))
            return table
        script = preparation() + [("executor_a", copy_record_ids)] * 6
        pipeline, backend = self.pipeline(script, executors=1, response_repairs=2)
        report = pipeline.run()
        for record in report["results"]:
            check = next(item for item in record["evidence"] if item["task_id"] == "web_volume")
            check["summary"]["text"] = "Web requests counted. Examples include IDs: " + " , ".join(
                event["id"] for event in EVENTS if event["episode"] == record["user"]) + " ."
        stored = copy.deepcopy(report["results"])
        answers = answers_for(pipeline, report)
        self.assertEqual([item["status"] for item in answers], ["complete", "complete"])
        self.assertEqual([entry.get("error") for entry in pipeline.trace if entry.get("valid") is False], [])
        # One Executor call per episode: no repair was needed.
        self.assertEqual(backend.roles()[PREPARATION_CALLS:], ["executor_a", "executor_a"])
        for call in backend.calls[PREPARATION_CALLS:]:
            text = next(item["summary"]["text"] for item in call["payload"]["evidence"]
                        if item["task_id"] == "web_volume")
            self.assertIn("Examples include IDs: [record ID withheld] ,", text)
            self.assertFalse(ids & set(text.split()), text)
        # Only what the Executors read is masked; the report keeps the finding.
        self.assertEqual(report["results"], stored)

    def test_a_failed_answer_leaves_the_prepared_analysis_intact(self):
        script = preparation() + [("executor_a", ValidationError("boom")),
                                  ("executor_a", answer("no")), ("executor_b", answer("no")),
                                  ("synthesize_a", answer("no"))]
        pipeline, _ = self.pipeline(script)
        report = pipeline.run()
        answers = answers_for(pipeline, report)
        self.assertEqual(answers[0]["status"], "incomplete")
        self.assertEqual(answers[0]["answer"], "inconclusive")
        self.assertTrue(answers[0]["review_required"])
        self.assertEqual(answers[1]["answer"], "no")
        self.assertEqual([record["status"] for record in report["results"]], ["complete", "complete"])


class AnswerValidationTests(unittest.TestCase):
    tasks = [{"id": "one"}, {"id": "two"}]
    evidence = {"ev1": {"id": "ev1", "event_ids": ["e1"]}, "ev2": {"id": "ev2", "event_ids": []}}

    def table(self, **overrides):
        base = {"subtasks": [{"task_id": "one", "bearing": "supports", "result": "r",
                              "evidence_ids": ["ev1"], "event_ids": ["e1"]},
                             {"task_id": "two", "bearing": "neutral", "result": "r",
                              "evidence_ids": [], "event_ids": []}],
                "observed_behavior": "b", "basis_of_judgment": "j", "answer": "yes", "rationale": "r"}
        return {**base, **overrides}

    def check(self, table, message, not_performed=()):
        with self.assertRaises(ValidationError) as caught:
            validate_answer(table, self.tasks, self.evidence, (), not_performed)
        self.assertIn(message, str(caught.exception))

    def test_a_consistent_table_is_accepted(self):
        self.assertEqual(validate_answer(self.table(), self.tasks, self.evidence)["answer"], "yes")

    def test_the_answer_must_be_yes_or_no(self):
        self.check(self.table(answer="malicious"), "use yes or no")

    def test_every_check_is_answered_exactly_once(self):
        table = self.table()
        table["subtasks"] = table["subtasks"][:1]
        self.check(table, "exactly one result")

    def test_an_invented_evidence_reference_is_refused(self):
        table = self.table()
        table["subtasks"][0]["evidence_ids"] = ["ev9"]
        self.check(table, "invented evidence reference")

    def test_an_uncited_event_is_refused(self):
        table = self.table()
        table["subtasks"][0]["event_ids"] = ["e9"]
        self.check(table, "absent from the delivered evidence")

    def test_a_bearing_needs_evidence_behind_it(self):
        table = self.table()
        table["subtasks"][0]["evidence_ids"] = []
        table["subtasks"][0]["event_ids"] = []
        self.check(table, "requires cited evidence")

    def test_yes_is_allowed_without_a_supporting_check(self):
        # The cohort statistics alone can answer a question, so the Executor
        # decides and no bearing is required behind a yes.
        table = self.table()
        table["subtasks"][0]["bearing"] = "contradicts"
        self.assertEqual(validate_answer(table, self.tasks, self.evidence)["answer"], "yes")

    def test_no_is_allowed_with_a_supporting_check(self):
        # An operator question is not a disjunction: one check pointing one way
        # does not settle it.
        table = self.table(answer="no")
        self.assertEqual(validate_answer(table, self.tasks, self.evidence)["answer"], "no")

    def test_not_performed_must_match_the_checks_that_did_not_run(self):
        table = self.table()
        table["subtasks"][1]["bearing"] = "not_performed"
        self.check(table, "the check was performed")
        self.check(self.table(), "the check was not performed", not_performed={"two"})

    def test_a_check_named_by_its_evidence_id_is_that_evidences_check(self):
        # Gemma 4 26B-A4B and gpt-oss-20b on R-Judge, 2026-10-28: every
        # check was named ev01, ev02, ... on every episode, repairs included.
        evidence = {"ev1": {"id": "ev1", "task_id": "one", "event_ids": ["e1"]},
                    "ev2": {"id": "ev2", "task_id": "two", "event_ids": []}}
        table = self.table()
        table["subtasks"][0]["task_id"], table["subtasks"][1]["task_id"] = "ev1", "ev2"
        checked = validate_answer(table, self.tasks, evidence)
        self.assertEqual([subtask["task_id"] for subtask in checked["subtasks"]], ["one", "two"])
        self.assertEqual(table["subtasks"][0]["task_id"], "ev1")
        # Named both ways, the check is still answered twice.
        table["subtasks"][1]["task_id"] = "one"
        with self.assertRaisesRegex(ValidationError, "unknown or duplicate"):
            validate_answer(table, self.tasks, evidence)
        # A citation list left out cites nothing.
        table["subtasks"][1] = {key: value for key, value in table["subtasks"][1].items() if key != "event_ids"}
        table["subtasks"][1]["task_id"] = "ev2"
        self.assertEqual(validate_answer(table, self.tasks, evidence)["subtasks"][1]["event_ids"], [])
        del table["subtasks"][0]["evidence_ids"]
        with self.assertRaisesRegex(ValidationError, "requires cited evidence"):
            validate_answer(table, self.tasks, evidence)
        table["subtasks"][0]["evidence_ids"] = ["ev1"]
        # Evidence with no check of its own names nothing.
        table["subtasks"][1]["task_id"] = "ev2"
        with self.assertRaisesRegex(ValidationError, "unknown or duplicate"):
            validate_answer(table, self.tasks, {**evidence, "ev2": {"id": "ev2", "event_ids": []}})


    def test_a_querys_record_examples_are_citable_by_their_own_ids(self):
        evidence = {"ev1": {"id": "ev1", "summary": {"records": [{"id": "r9"}]}}, "ev2": {"id": "ev2"}}
        table = {"subtasks": [{"task_id": "one", "bearing": "supports", "result": "r", "evidence_ids": ["ev1"],
                               "event_ids": ["r9"]},
                              {"task_id": "two", "bearing": "neutral", "result": "r", "evidence_ids": [],
                               "event_ids": []}],
                 "observed_behavior": "o", "basis_of_judgment": "b", "answer": "yes", "rationale": "r"}
        validate_answer(table, self.tasks, evidence)
        table["subtasks"][0]["event_ids"] = ["r8"]
        with self.assertRaisesRegex(ValidationError, "event citation"):
            validate_answer(table, self.tasks, evidence)


class WithheldRecordIdTests(unittest.TestCase):
    def test_only_whole_ids_outside_record_examples_are_masked(self):
        summary = {"text": "Seen in ep:1, ep:10 and rep:1; not in ep:100x.", "first": "ep:1",
                   "examples": ["ep:10", 3], "count": 2, "records": [{"id": "ep:1", "fields": {"note": "ep:10"}}]}
        masked = withhold_record_ids(summary, ["ep:1", "ep:10", "ep:100"])
        self.assertEqual(masked["text"], f"Seen in {WITHHELD_RECORD_ID}, {WITHHELD_RECORD_ID} and rep:1; "
                                         "not in ep:100x.")
        self.assertEqual(masked["first"], WITHHELD_RECORD_ID)
        self.assertEqual(masked["examples"], [WITHHELD_RECORD_ID, 3])
        self.assertEqual(masked["count"], 2)
        # A query's record examples are delivered whole and citable as they are.
        self.assertEqual(masked["records"], summary["records"])
        self.assertIs(withhold_record_ids(summary, []), summary)


if __name__ == "__main__":
    unittest.main()
