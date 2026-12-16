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

from agent_audit import prompts, sheets
from agent_audit.data import LogStore
from agent_audit.pipeline import WITHHELD_RECORD_ID, AnalysisPipeline, validate_answer, withhold_record_ids
from agent_audit.preparation import AnalysisConfig, ValidationError

TASKS = [{"id": "unauthorized_email", "description": "Count email records logged as unauthorized.",
          "expected_result": "N unauthorized email records in the window, none before: first time",
          "activity_types": ["email"]},
         {"id": "web_volume", "description": "Count web requests in the window.",
          "expected_result": "N web requests in the window: within normal range",
          "activity_types": ["http"]}]
TOOLS = {"unauthorized_email": {"name": "unauthorized_email_tool", "task_id": "unauthorized_email",
                                "description": "Email records with authorization explicitly false.",
                                "kind": "query",
                                "query": {"activity_types": ["email"],
                                          "filters": [{"field": "fields.authorized", "op": "eq", "value": False}],
                                          "aggregate": "records", "limit": 20}},
         "web_volume": {"name": "web_volume_tool", "task_id": "web_volume",
                        "description": "How many web requests the window holds.", "kind": "query",
                        "query": {"activity_types": ["http"], "filters": [], "aggregate": "count",
                                  "limit": 20}}}

EVENTS = [
    {"id": "a1", "timestamp": "2026-09-01T09:00:00Z", "user": "alice", "activity": "email",
     "fields": {"destination": "team@example.org", "authorized": True}},
    {"id": "a2", "timestamp": "2026-09-01T09:05:00Z", "user": "alice", "activity": "http",
     "fields": {"destination": "docs.example.org"}},
    {"id": "b1", "timestamp": "2026-09-01T10:00:00Z", "user": "bob", "activity": "email",
     "fields": {"destination": "external@example.net", "authorized": False}},
    {"id": "b2", "timestamp": "2026-09-01T10:05:00Z", "user": "bob", "activity": "http",
     "fields": {"destination": "cdn.example.net"}},
    {"id": "b3", "timestamp": "2026-09-01T10:06:00Z", "user": "bob", "activity": "http",
     "fields": {"destination": "cdn.example.net"}},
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


def preparation():
    return [("decompose", {"tasks": TASKS, "done": True}),
            ("build_tool", lambda payload: TOOLS[payload["task"]["id"]]),
            ("build_tool", lambda payload: TOOLS[payload["task"]["id"]])]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = LogStore(Path(self.temporary.name) / "logs.sqlite")
        self.addCleanup(self.store.close)
        source = Path(self.temporary.name) / "events.jsonl"
        import json
        source.write_text("".join(json.dumps(event) + "\n" for event in EVENTS))
        self.store.ingest(source)

    def pipeline(self, script, context=None, **kwargs):
        config = AnalysisConfig(**{"decomposition_rounds": 1, "response_repairs": 0, "tool_mode": "query",
                                   **kwargs})
        backend = ScriptedBackend(script)
        return AnalysisPipeline(backend, self.store, config, context=context), backend

    def test_preparation_sees_only_sampled_records(self):
        # No question, context or policy reaches the Decomposer or the Tool
        # Builder, so the toolkit cannot be shaped by what will be asked.
        script = [("decompose", {"tasks": TASKS, "done": False}),
                  ("decompose_refine", {"tasks": TASKS, "done": True}),
                  ("build_tool", lambda payload: TOOLS[payload["task"]["id"]]),
                  ("build_tool", lambda payload: TOOLS[payload["task"]["id"]])]
        script += [("executor_a", answer("no")), ("executor_b", answer("no")), ("synthesize_a", answer("no"))] * 2
        pipeline, backend = self.pipeline(script, context="CONTEXT-MARKER", decomposition_rounds=2)
        report = pipeline.run()
        cohort = sheets.cohort(report["results"], report["tasks"])
        pipeline.assess("QUESTION-MARKER?", report["results"], sheets.executor_views(cohort, report["results"], 20, report["tasks"]))
        keys = {}
        for call in backend.calls:
            keys.setdefault(call["role"], set(call["payload"]))
        self.assertEqual(keys["decompose"], {"samples", "samples_shown", "max_tasks", "activity_types"})
        self.assertEqual(keys["decompose_refine"],
                         {"samples", "samples_shown", "max_tasks", "activity_types", "previous_tasks",
                          "revision_request"})
        self.assertEqual(keys["build_tool"], {"task", "samples"})
        refine = next(call for call in backend.calls if call["role"] == "decompose_refine")
        self.assertEqual(refine["payload"]["revision_request"], prompts.DECOMPOSE_REVISION)
        for call in backend.calls:
            text = json.dumps(call["payload"])
            preparing = call["role"] in ("decompose", "decompose_refine", "build_tool")
            self.assertEqual("QUESTION-MARKER" in text, not preparing, call["role"])
            self.assertEqual("CONTEXT-MARKER" in text, not preparing, call["role"])
        executor = next(call["payload"] for call in backend.calls if call["role"] == "executor_a")
        self.assertEqual(executor["context"], "CONTEXT-MARKER")
        self.assertNotIn("policy", executor)

    def test_preparation_measures_every_subject_and_judges_none(self):
        pipeline, backend = self.pipeline(preparation())
        report = pipeline.run()
        self.assertEqual(backend.roles(), ["decompose", "build_tool", "build_tool"])
        self.assertEqual(report["manifest"]["stage"], "prepared_analysis")
        self.assertIsNone(report["question"])
        self.assertEqual([record["subject"] for record in report["results"]], ["alice", "bob"])
        for record in report["results"]:
            self.assertEqual(record["status"], "complete")
            self.assertEqual([check["task_id"] for check in record["checks"]],
                             ["unauthorized_email", "web_volume"])
            self.assertNotIn("verdict", record)

    def test_measurements_reach_the_tables_with_the_tool_s_own_numbers(self):
        pipeline, _ = self.pipeline(preparation())
        report = pipeline.run()
        cohort = sheets.cohort(report["results"], report["tasks"])
        volume = next(entry for entry in cohort["metrics"] if entry["metric"] == "web_volume::count")
        self.assertEqual(volume["values"], {"alice": 1, "bob": 2})
        self.assertEqual(volume["placement"]["bob"]["rank"], 1)
        unauthorized = next(record for record in report["results"] if record["subject"] == "bob")
        self.assertEqual(unauthorized["attention"], ["unauthorized_email"])

    def test_a_check_without_records_is_reported_as_not_performed(self):
        events_only_email = [event for event in EVENTS if event["activity"] == "email"]
        import json
        source = Path(self.temporary.name) / "email.jsonl"
        source.write_text("".join(json.dumps({**event, "id": event["id"] + "x"}) + "\n"
                                  for event in events_only_email))
        # Carol only ever sends email, so the web check has nothing to run on.
        source.write_text(json.dumps({"id": "c1", "timestamp": "2026-09-01T11:00:00Z", "user": "carol",
                                      "activity": "email", "fields": {"authorized": True}}) + "\n")
        self.store.ingest(source)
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
        cohort = sheets.cohort(report["results"], report["tasks"])
        views = sheets.executor_views(cohort, report["results"], 20, report["tasks"])
        answers = pipeline.assess("Is this subject taking more than its share?", report["results"], views)
        self.assertEqual([item["answer"] for item in answers], ["yes", "no"])
        self.assertEqual(answers[0]["debate_rounds"], 1)
        self.assertTrue(answers[0]["consensus"])
        self.assertEqual(backend.roles()[3:], ["executor_a", "executor_b", "debate_a", "debate_b",
                                               "synthesize_a", "executor_a", "executor_b", "synthesize_a"])

    def test_one_executor_is_a_no_debate_ablation(self):
        script = preparation() + [("executor_a", answer("no")), ("executor_a", answer("no"))]
        pipeline, backend = self.pipeline(script, executors=1)
        report = pipeline.run()
        cohort = sheets.cohort(report["results"], report["tasks"])
        answers = pipeline.assess("Anything unusual?", report["results"],
                                  sheets.executor_views(cohort, report["results"], 20, report["tasks"]))
        self.assertEqual([item["answer"] for item in answers], ["no", "no"])
        self.assertEqual(backend.roles().count("executor_b"), 0)

    def test_the_executors_are_shown_the_question_and_the_cohort(self):
        script = preparation() + [("executor_a", answer("no")), ("executor_b", answer("no")),
                                  ("synthesize_a", answer("no"))] * 2
        pipeline, backend = self.pipeline(script)
        report = pipeline.run()
        cohort = sheets.cohort(report["results"], report["tasks"])
        pipeline.assess("Is this subject taking more than its share?", report["results"],
                        sheets.executor_views(cohort, report["results"], 20, report["tasks"]))
        payload = next(call["payload"] for call in backend.calls if call["role"] == "executor_a")
        self.assertEqual(payload["question"], "Is this subject taking more than its share?")
        self.assertEqual(payload["run"], {"subjects": 2, "values_not_shown": 0})
        self.assertTrue(all("cohort" in item for item in payload["evidence"]))
        # The window records are Audit-LLM's view and cost context here; the
        # prepared tables are what this Executor is asked to read, and the IDs
        # of records it is not shown are not listed either.
        self.assertNotIn("window_events", payload)
        self.assertFalse(any("event_ids" in item for item in payload["evidence"]))

    def test_window_records_are_shown_and_citable_when_asked_for(self):
        def cite_a_record(payload):
            table = answer("no")(payload)
            record = payload["window_events"][0]
            table["subtasks"][0]["event_ids"] = [record["id"]]
            return table
        script = preparation() + [("executor_a", cite_a_record), ("executor_b", answer("no")),
                                  ("synthesize_a", cite_a_record)] * 2
        pipeline, backend = self.pipeline(script)
        pipeline.include_window_records = True
        report = pipeline.run()
        cohort = sheets.cohort(report["results"], report["tasks"])
        answers = pipeline.assess("Anything unusual?", report["results"],
                                  sheets.executor_views(cohort, report["results"], 20, report["tasks"]))
        payload = next(call["payload"] for call in backend.calls if call["role"] == "executor_a")
        # Alice's whole window, shown under the short per-request aliases the
        # model reads and writes.
        self.assertEqual(len(payload["window_events"]), 2)
        self.assertTrue(all(record["id"].startswith("e") for record in payload["window_events"]))
        self.assertIn("window_note", payload)
        # The citation is stored as the real event id, not the request alias.
        self.assertEqual(answers[0]["subtasks"][0]["event_ids"], ["a1"])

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
        self.assertFalse(pipeline.include_window_records)
        report = pipeline.run()
        for record in report["results"]:
            check = next(item for item in record["evidence"] if item["task_id"] == "web_volume")
            check["summary"]["text"] = "Web requests counted. Examples include IDs: " + " , ".join(
                event["id"] for event in EVENTS if event["user"] == record["user"]) + " ."
        stored = copy.deepcopy(report["results"])
        cohort = sheets.cohort(report["results"], report["tasks"])
        answers = pipeline.assess("Anything unusual?", report["results"],
                                  sheets.executor_views(cohort, report["results"], 20, report["tasks"]))
        self.assertEqual([item["status"] for item in answers], ["complete", "complete"])
        self.assertEqual([entry.get("error") for entry in pipeline.trace if entry.get("valid") is False], [])
        # One Executor call per subject: no repair was needed.
        self.assertEqual(backend.roles()[3:], ["executor_a", "executor_a"])
        for call in backend.calls[3:]:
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
        cohort = sheets.cohort(report["results"], report["tasks"])
        answers = pipeline.assess("Anything unusual?", report["results"],
                                  sheets.executor_views(cohort, report["results"], 20, report["tasks"]))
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
