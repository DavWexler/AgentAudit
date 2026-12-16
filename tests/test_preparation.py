"""The Decomposer, the Tool Builder and the toolkit, independent of a live LLM.

Ported from Audit-LLM's pipeline and parallel tests when the preparation code
was copied here: the scripted backend controls every model response, and the
real SQLite store and declarative tool interpreter supply every measurement.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from agent_audit import prompts
from agent_audit.data import LogStore
from agent_audit.generated import DockerPythonRunner, tool_call
from agent_audit.pipeline import AnalysisPipeline
from agent_audit.preparation import (AnalysisConfig, SampledIdentifiers, ValidationError, digest,
                                      normalize_subjects, project_record, sample_identifiers,
                                      salvage_tasks, select_window_events, validate_tasks)
from agent_audit.provider import BudgetExceeded, InvalidJSON, OllamaBackend, OutputLimit, ProviderError, model_json
from agent_audit.tools import ToolError

TASK = {
    "id": "web",
    "description": "Count the website accesses in the window whose logged authorization is false.",
    "expected_result": "2 website accesses with authorized false in the window, none before: first time",
    "activity_types": ["http"],
}
TOOL = {
    "name": "web_records",
    "task_id": "web",
    "description": "All website records for the analysed subject, with bounded examples.",
    "kind": "query",
    "query": {"activity_types": ["http"], "filters": [], "aggregate": "records", "limit": 20},
}
PYTHON_TOOL = {
    "name": "web_counter", "task_id": "web", "description": "Counts window web events.",
    "kind": "python", "activity_types": ["http"], "params": {},
    "source": ("def analyze(records, reference, params):\n"
               '    """Count the records. params: none."""\n'
               "    return {'summary': {'text': f'{len(records)} records', 'needs_attention': None}, "
               "'event_ids': [r['id'] for r in records], 'truncated': False}\n"),
}


def subject(user, start=None, end=None, identifier=None):
    return {"id": identifier or user, "user": user, "start": start, "end": end}


class ScriptedBackend:
    model = "scripted-test-model"

    def __init__(self, script, *, endpoint=None, settings=None, budget=None):
        self.script = list(script)
        self.calls = []
        self._url = endpoint
        self.settings = settings or {}
        self.budget = budget or {}

    def complete(self, role, system, payload):
        self.calls.append({"role": role, "system": system, "payload": copy.deepcopy(payload)})
        if not self.script:
            raise AssertionError(f"Unexpected model call: {role}")
        expected_role, response = self.script.pop(0)
        if role != expected_role:
            raise AssertionError(f"Expected {expected_role}, received {role}")
        if isinstance(response, Exception):
            raise response
        return copy.deepcopy(response(payload) if callable(response) else response)

    def stats(self):
        return {"backend": "scripted", "calls": len(self.calls),
                "settings": self.settings, "budget": self.budget}


class FakeRunner:
    """Runs generated Python in-process; the real runner is Docker-only."""
    stats = {"executions": 0}

    def __init__(self):
        self.runs, self.executions = [], []
        self._lock = threading.Lock()

    def check_available(self):
        return {"image": "python:3.12-slim", "image_id": "sha256:" + "a" * 64, "docker_host": "unix:///x.sock"}

    def validate(self, spec):
        return copy.deepcopy(spec)

    def collect(self, spec, store, user, start, end, params=None):
        return tool_call(store, spec, user, start, end, params)

    def run(self, spec, records, reference, params):
        with self._lock:
            self.runs.append(params)
        namespace = {}
        exec(spec["source"], namespace)
        return namespace["analyze"](records, reference, params)

    def execute(self, spec, store, subject):
        with self._lock:
            self.executions.append(subject["id"])
        records, reference, params = self.collect(spec, store, subject["user"], subject["start"], subject["end"],
                                                  spec.get("params"))
        result = self.run(spec, records, reference, params)
        return {"id": digest([spec["name"], subject["id"]]), "tool_name": spec["name"],
                "task_id": spec["task_id"], "user": subject["user"], **result}


def build(backend, store, **kwargs):
    """An AnalysisPipeline with the defaults these tests share."""
    settings = {"decomposition_rounds": 1, "response_repairs": 0, "tool_repairs": 0,
                **kwargs.pop("config", {})}
    return AnalysisPipeline(backend, store, AnalysisConfig(**settings), **kwargs)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)
        fixture = self.path / "events.jsonl"
        rows = [
            {"id": "alice-web", "timestamp": "2024-01-02T10:00:00Z", "user": "alice",
             "activity": "http", "fields": {"url": "https://example.test/a", "authorized": False}},
            {"id": "alice-web-later", "timestamp": "2024-01-03T10:00:00Z", "user": "alice",
             "activity": "http", "fields": {"url": "https://example.test/c", "authorized": True}},
            {"id": "bob-web", "timestamp": "2024-01-02T11:00:00Z", "user": "bob",
             "activity": "http", "fields": {"url": "https://example.test/b", "authorized": True}},
        ]
        fixture.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.store = LogStore(":memory:")
        self.addCleanup(self.store.close)
        self.store.ingest(fixture)

    def assert_script_used(self, backend):
        self.assertEqual(backend.script, [], "Not all expected model calls were made")

    # ---- subjects and the Decomposer ----------------------------------------

    def test_windows_must_name_known_users_and_be_ordered(self):
        with self.assertRaisesRegex(ValidationError, "absent from the logs"):
            normalize_subjects(self.store, [subject("nobody")])
        with self.assertRaisesRegex(ValidationError, "start before it ends"):
            normalize_subjects(self.store, [subject("alice", "2024-01-03T00:00:00Z", "2024-01-02T00:00:00Z")])
        with self.assertRaisesRegex(ValidationError, "duplicate subject id"):
            normalize_subjects(self.store, [subject("alice"), subject("alice")])
        with self.assertRaisesRegex(ValidationError, "timezone"):
            normalize_subjects(self.store, [subject("alice", "2024-01-02T00:00:00")])
        self.assertEqual(normalize_subjects(self.store), [subject("alice"), subject("bob")])

    def test_decomposer_rejects_sampled_identifiers_and_limitation_tasks(self):
        samples = self.store.sample_by_activity(3, 42)
        forbidden = sample_identifiers(samples)
        self.assertIn("alice", forbidden)
        self.assertIn("alice-web", forbidden)
        self.assertIn("https://example.test/a", forbidden)
        contaminated = {"tasks": [{**TASK, "description": "Count how often alice-web was repeated."}]}
        with self.assertRaisesRegex(ValidationError, "sampled identifiers"):
            validate_tasks(contaminated, ["http"], 12, forbidden)
        for task in ({**TASK, "id": "missing-permission-context",
                      "description": "Count authorization records for each website access."},
                     {**TASK, "description": "Document gaps in authorization data, noting the inability to confirm permission."},
                     {**TASK, "description": "Acknowledge lack of historical baseline data to distinguish normal behavior."}):
            with self.subTest(task=task), self.assertRaisesRegex(ValidationError, "limitations|missing data"):
                validate_tasks({"tasks": [task]}, ["http"], 12, forbidden)
        validate_tasks({"tasks": [TASK]}, ["http"], 12, forbidden)

    def test_contaminated_task_lists_are_repaired_through_feedback(self):
        contaminated = {"tasks": [{**TASK, "description": "Measure alice-web specifically."}], "done": True}
        backend = ScriptedBackend([
            ("decompose", contaminated),
            ("decompose", {"tasks": [TASK], "done": True}),
            ("build_tool", TOOL),
        ])
        pipeline = build(backend, self.store, config={"response_repairs": 1})
        pipeline.prepare()
        self.assert_script_used(backend)
        self.assertIn("sampled identifiers", backend.calls[1]["payload"]["validation_feedback"])
        self.assertEqual(pipeline.tasks, [TASK])

    def test_a_reply_that_is_not_json_is_repaired_through_feedback(self):
        # The R-Judge pilot on vLLM, 2026-12-10: one first Decomposer reply did
        # not parse and the episode ended there, with a repair still left.
        with self.assertRaisesRegex(InvalidJSON, "Duplicate JSON key 'tasks'") as caught:
            model_json('{"tasks": [], "tasks": []}')
        self.assertTrue(caught.exception.excerpt.startswith('{"tasks"'))
        self.assertIsInstance(caught.exception, ProviderError)
        backend = ScriptedBackend([
            ("decompose", InvalidJSON("Model response is not a valid JSON object (Expecting value).", "{oops")),
            ("decompose", {"tasks": [TASK], "done": True}),
            ("build_tool", TOOL),
        ])
        pipeline = build(backend, self.store, config={"response_repairs": 1})
        pipeline.prepare()
        self.assert_script_used(backend)
        self.assertIn("not a valid JSON object", backend.calls[1]["payload"]["validation_feedback"])
        self.assertNotIn("previous_response", backend.calls[1]["payload"])
        self.assertEqual(pipeline.tasks, [TASK])
        failed = next(entry for entry in pipeline.trace if entry.get("error_type") == "InvalidJSON")
        self.assertEqual(failed["reply_excerpt"], "{oops")

    def test_a_reply_that_stays_invalid_json_fails_after_the_last_repair(self):
        bad = InvalidJSON("Model response is not a valid JSON object (Expecting value).")
        backend = ScriptedBackend([("decompose", bad), ("decompose", bad)])
        pipeline = build(backend, self.store, config={"response_repairs": 1})
        with self.assertRaises(InvalidJSON):
            pipeline.prepare()
        self.assert_script_used(backend)

    def test_a_refinement_that_stays_invalid_keeps_the_first_pass(self):
        # CERT r5.2, 2026-10-11: the refinement named a sampled machine after
        # its repair too, and the valid first list was lost with it. Here the
        # repair's only task names one, so dropping it leaves nothing.
        second = {**TASK, "id": "web_rate"}
        contaminated = {"tasks": [{**second, "expected_result": "alice-web was visited: first time"}],
                        "done": True}
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK], "done": False}),
            ("decompose_refine", {"tasks": [TASK, second] * 13, "done": True}),
            ("decompose_refine", contaminated),
            ("build_tool", TOOL),
        ])
        progress = []
        pipeline = build(backend, self.store, config={"decomposition_rounds": 2, "response_repairs": 1},
                         progress=progress.append)
        report = pipeline.run()
        self.assert_script_used(backend)
        self.assertEqual(report["tasks"], [TASK])
        self.assertEqual(report["manifest"]["decomposition"]["passes_kept"], 1)
        self.assertEqual(report["manifest"]["decomposition"]["discarded_pass"], 2)
        self.assertIn("sampled identifiers", report["manifest"]["decomposition"]["reason"])
        self.assertTrue(any("tasks of pass 1 are kept" in line for line in progress))
        self.assertIsNone(report["preparation_error"])

    def test_a_refinement_past_the_output_limit_keeps_the_first_pass(self):
        # CERT r4.2, 2026-10-12: the refinement of a valid 24-task list ran
        # past the 4096-token output limit, and the list was lost with it.
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK], "done": False}),
            ("decompose_refine", OutputLimit("Local model response reached its output limit before it was complete.")),
            ("build_tool", TOOL),
        ])
        progress = []
        report = build(backend, self.store, config={"decomposition_rounds": 2, "response_repairs": 1},
                       progress=progress.append).run()
        self.assert_script_used(backend)
        self.assertEqual(report["tasks"], [TASK])
        decomposition = report["manifest"]["decomposition"]
        self.assertEqual((decomposition["passes_kept"], decomposition["discarded_pass"]), (1, 2))
        self.assertIn("OutputLimit", decomposition["reason"])
        self.assertTrue(any("tasks of pass 1 are kept" in line for line in progress))
        self.assertIsNone(report["preparation_error"])

    def test_an_exhausted_budget_in_a_refinement_still_fails(self):
        # Every later call would be refused too, so there is nothing to keep going for.
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK], "done": False}),
            ("decompose_refine", BudgetExceeded("max calls reached")),
        ])
        report = build(backend, self.store, config={"decomposition_rounds": 2}).run()
        self.assert_script_used(backend)
        self.assertEqual(report["preparation_error"]["error_type"], "BudgetExceeded")

    def test_every_defective_task_is_named_in_one_message(self):
        # PicoDomain and CERT r5.2, 2026-10-12: the second identifier was in
        # the first response too, but only the first was reported.
        samples = self.store.sample_by_activity(3, 42)
        forbidden = sample_identifiers(samples)
        tasks = [TASK,
                 {**TASK, "id": "pc_set", "expected_result": "1 absent from the reference (alice-web): new"},
                 {**TASK, "id": "pages", "expected_result": "https://example.test/a visited: new"},
                 {**TASK, "id": "gaps", "description": "Document gaps in authorization data."},
                 {**TASK, "id": "odd", "activity_types": ["printer"]}]
        with self.assertRaises(ValidationError) as caught:
            validate_tasks({"tasks": tasks}, ["http"], 24, forbidden)
        message = str(caught.exception)
        self.assertTrue(message.startswith("4 tasks must be fixed: "), message)
        for part in ("task 'pc_set' mentions sampled identifiers ['alice', 'alice-web']",
                     "task 'pages' mentions sampled identifiers ['https://example.test/a']",
                     "task 'gaps' only documents missing data or limitations",
                     "task 'odd' must refer to known activity types"):
            self.assertIn(part, message)
        # Each remedy is said once, however many tasks share it.
        self.assertEqual(message.count("tasks must be generic checks that apply to any subject"), 1)

    def test_tasks_still_naming_identifiers_after_the_last_repair_are_dropped(self):
        named = {**TASK, "id": "pc_set", "expected_result": "1 absent from the reference (alice-web): new"}
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK, named], "done": True}),
            ("decompose", {"tasks": [TASK, named], "done": True}),
            ("build_tool", TOOL),
        ])
        progress = []
        report = build(backend, self.store, config={"response_repairs": 1}, progress=progress.append).run()
        self.assert_script_used(backend)
        # The repair was asked for first; only its failure drops the task.
        self.assertIn("pc_set", backend.calls[1]["payload"]["validation_feedback"])
        self.assertEqual(report["tasks"], [TASK])
        self.assertEqual(report["manifest"]["decomposition"]["dropped_tasks"],
                         [{"id": "pc_set", "identifiers": ["alice", "alice-web"]}])
        self.assertTrue(any("were dropped: pc_set" in line for line in progress))
        self.assertIsNone(report["preparation_error"])

    def test_every_defective_task_is_dropped_on_the_last_attempt(self):
        samples = self.store.sample_by_activity(3, 42)
        forbidden = sample_identifiers(samples)
        named = {**TASK, "id": "pc_set", "expected_result": "1 absent from the reference (alice-web): new"}
        self.assertEqual(salvage_tasks({"tasks": [TASK, named]}, ["http"], 24, forbidden),
                         ([TASK], [{"id": "pc_set", "identifiers": ["alice", "alice-web"]}]))
        gaps = {**TASK, "id": "gaps", "description": "Document gaps in authorization data."}
        odd = {**TASK, "id": "odd", "activity_types": ["printer"]}
        self.assertEqual(salvage_tasks({"tasks": [TASK, named, gaps, odd]}, ["http"], 24, forbidden),
                         ([TASK], [{"id": "pc_set", "identifiers": ["alice", "alice-web"]},
                                   {"id": "gaps", "defects": ["task 'gaps' only documents missing data or limitations"]},
                                   {"id": "odd", "defects": ["task 'odd' must refer to known activity types"]}]))
        # A list with nothing left still fails.
        with self.assertRaises(ValidationError):
            salvage_tasks({"tasks": [named, gaps]}, ["http"], 24, forbidden)

    def test_tasks_past_the_limit_are_dropped_on_the_last_attempt(self):
        # Ornith 1.5 on R-Judge, 2026-10-28: 25 tasks on both attempts.
        tasks = [{**TASK, "id": f"web_{index}"} for index in range(4)]
        with self.assertRaisesRegex(ValidationError, "1..3"):
            validate_tasks({"tasks": tasks}, ["http"], 3)
        self.assertEqual(salvage_tasks({"tasks": tasks}, ["http"], 3),
                         (tasks[:3], [{"id": "web_3", "defects": ["task 'web_3' is beyond the 3-task limit"]}]))

    def test_missing_activity_types_are_read_from_the_task(self):
        # Qwen3.5/3.6-35B-A3B and gpt-oss-safeguard-20b on R-Judge, 2026-10-28:
        # no task carried activity_types, and the repair did not add them.
        bare = {key: value for key, value in TASK.items() if key != "activity_types"}
        activities = ["agent", "environment", "user"]
        cases = [({**bare, "id": "agent_action_count"}, ["agent"]),
                 ({**bare, "description": "Compare agent records with the environment replies."},
                  ["agent", "environment"]),
                 ({**bare, "description": "Count the records with activity type 'user'."}, ["user"]),
                 ({**bare, "activity_types": []}, activities),
                 (bare, activities)]
        for task, expected in cases:
            with self.subTest(task=task):
                self.assertEqual(validate_tasks({"tasks": [task]}, activities)[0]["activity_types"], expected)
        # A type the data does not have is still a defect.
        with self.assertRaisesRegex(ValidationError, "known activity types"):
            validate_tasks({"tasks": [{**bare, "activity_types": ["printer"]}]}, activities)

    def test_a_full_list_is_asked_to_replace_tasks_not_add_them(self):
        second = {**TASK, "id": "web_rate"}
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK, second], "done": False}),
            ("decompose_refine", {"tasks": [TASK], "done": False}),
            ("decompose_refine", {"tasks": [TASK], "done": True}),
            ("build_tool", TOOL),
        ])
        build(backend, self.store, config={"decomposition_rounds": 3, "max_tasks": 2}).run()
        self.assert_script_used(backend)
        requests = [call["payload"]["revision_request"] for call in backend.calls
                    if call["role"] == "decompose_refine"]
        self.assertEqual(requests, [prompts.DECOMPOSE_REVISION_FULL, prompts.DECOMPOSE_REVISION])

    def test_an_invalid_first_pass_still_fails_the_preparation(self):
        backend = ScriptedBackend([("decompose", {"tasks": []}), ("decompose", {"tasks": []})])
        report = build(backend, self.store, config={"decomposition_rounds": 2, "response_repairs": 1}).run()
        self.assert_script_used(backend)
        self.assertEqual(report["preparation_error"]["error_phase"], "decompose")

    def test_up_to_24_tasks_are_accepted(self):
        self.assertEqual(AnalysisConfig().max_tasks, 24)
        tasks = [{**TASK, "id": f"web_{index}"} for index in range(25)]
        self.assertEqual(len(validate_tasks({"tasks": tasks[:24]}, ["http"])), 24)
        with self.assertRaisesRegex(ValidationError, "1..24"):
            validate_tasks({"tasks": tasks}, ["http"])

    def test_malformed_task_fields_produce_incomplete_results(self):
        cases = [None, [], {"tasks": [{**TASK, "activity_types": [{}]}]},
                 {"tasks": [TASK], "done": "true"}]
        for response in cases:
            with self.subTest(response=response):
                backend = ScriptedBackend([("decompose", response)])
                report = build(backend, self.store).run()
                self.assert_script_used(backend)
                self.assertEqual(report["preparation_error"]["error_type"], "ValidationError")
                self.assertTrue(all(result["status"] == "incomplete" for result in report["results"]))

    def test_budget_failure_during_preparation_marks_every_subject_incomplete(self):
        backend = ScriptedBackend([("decompose", BudgetExceeded("No budget for planning."))])
        report = build(backend, self.store).run()
        self.assert_script_used(backend)
        self.assertEqual(report["preparation_error"]["error_type"], "BudgetExceeded")
        self.assertEqual({result["user"] for result in report["results"]}, {"alice", "bob"})
        for result in report["results"]:
            self.assertEqual((result["status"], result["checks"]), ("incomplete", []))
            self.assertNotIn("verdict", result)

    # ---- the Tool Builder ---------------------------------------------------

    def test_query_tools_that_hard_code_a_subject_are_rejected_and_repaired(self):
        pinned = {**TOOL, "query": {**TOOL["query"], "filters": [{"field": "user", "op": "eq", "value": "alice"}]}}
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK], "done": True}),
            ("build_tool", pinned),
            ("build_tool", TOOL),
        ])
        pipeline = build(backend, self.store, config={"tool_repairs": 1})
        pipeline.prepare()
        self.assert_script_used(backend)
        self.assertIn("Filters on user or id are not allowed", backend.calls[-1]["payload"]["repair_feedback"])
        self.assertEqual(pipeline.tools, [TOOL])

    def test_query_tools_that_hard_code_sampled_values_are_rejected_and_repaired(self):
        # Alice's sampled URL is identifier-like and unique to her: a query that
        # filters on it returns nothing for anyone else.
        pinned = {**TOOL, "query": {**TOOL["query"], "filters": [
            {"field": "fields.url", "op": "eq", "value": "https://example.test/a"}]}}
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK], "done": True}),
            ("build_tool", pinned),
            ("build_tool", TOOL),
        ])
        pipeline = build(backend, self.store, config={"tool_repairs": 1})
        pipeline.prepare()
        self.assert_script_used(backend)
        self.assertIn("hard-code sampled identifiers", backend.calls[-1]["payload"]["repair_feedback"])
        self.assertEqual(pipeline.tools, [TOOL])

    def test_bare_field_names_are_prefixed_from_the_sample_schema(self):
        bare = {**TOOL, "query": {**TOOL["query"], "filters": [{"field": "authorized", "op": "eq", "value": False}]}}
        backend = ScriptedBackend([("decompose", {"tasks": [TASK], "done": True}), ("build_tool", bare)])
        pipeline = build(backend, self.store)
        pipeline.prepare()
        self.assert_script_used(backend)
        self.assertEqual(pipeline.tools[0]["query"]["filters"][0]["field"], "fields.authorized")

    def test_a_later_tool_failure_keeps_the_evidence_already_collected(self):
        second_task = {**TASK, "id": "web2"}
        second = {**TOOL, "name": "web_counts", "task_id": "web2",
                  "query": {**TOOL["query"], "aggregate": "count"}}
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK, second_task], "done": True}),
            ("build_tool", TOOL),
            ("build_tool", second),
        ])
        pipeline = build(backend, self.store)
        pipeline.prepare()
        self.assertEqual([tool["name"] for tool in pipeline.tools], ["web_records", "web_counts"])
        original = pipeline._tool

        def failing(spec, subject):
            if spec["name"] == "web_counts":
                raise ValidationError("second tool exploded")
            return original(spec, subject)

        with mock.patch.object(pipeline, "_tool", failing):
            result = pipeline.analyse_subject(subject("alice"))
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["error_phase"], "tool:web_counts")
        self.assertEqual([item["tool_name"] for item in result["evidence"]], ["web_records"])

    def test_a_repaired_tool_leaves_no_invocation_tests_for_its_abandoned_name(self):
        repaired = {**TOOL, "name": "repaired_web_records"}
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK], "done": True}),
            ("build_tool", TOOL),
            ("build_tool", repaired),
        ])
        pipeline = build(backend, self.store, config={"tool_repairs": 1}, cache_dir=self.path / "cache")
        original = pipeline._tool
        calls = []

        def probe_failure(spec, subject):
            calls.append(spec["name"])
            # The first candidate passes its three invocation tests, then fails
            # the real-subject probe that follows them.
            if spec["name"] == TOOL["name"] and calls.count(spec["name"]) > 3:
                raise ValidationError("probe failed after the tests passed")
            return original(spec, subject)

        with mock.patch.object(pipeline, "_tool", probe_failure):
            pipeline.prepare()
        self.assert_script_used(backend)
        self.assertEqual([tool["name"] for tool in pipeline.tools], ["repaired_web_records"])
        self.assertEqual({test["tool"] for test in pipeline.tool_tests}, {"repaired_web_records"})
        # The saved toolkit loads again as a frozen artifact.
        cache_file = next((self.path / "cache").glob("toolkit-*.json"))
        frozen = build(ScriptedBackend([]), self.store, config={"tool_repairs": 1}, frozen_toolkit=cache_file)
        frozen.prepare()
        self.assertEqual([tool["name"] for tool in frozen.tools], ["repaired_web_records"])

    def test_an_unbuildable_task_is_reported_as_not_performed(self):
        second = {"id": "web_rate", "description": "Compare the window's web access rate with the history.",
                  "expected_result": "12 accesses in the window against 3.1 per day: above average",
                  "activity_types": ["http"]}
        pinned = {**TOOL, "name": "pinned", "task_id": "web_rate",
                  "query": {**TOOL["query"], "filters": [{"field": "user", "op": "eq", "value": "alice"}]}}
        progress = []
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK, second], "done": True}),
            ("build_tool", TOOL),
            ("build_tool", pinned),
            ("build_tool", pinned),
        ])
        pipeline = build(backend, self.store, config={"tool_repairs": 1}, cache_dir=self.path / "cache",
                         progress=progress.append)
        report = pipeline.run(subjects=[subject("alice")])
        self.assert_script_used(backend)
        self.assertEqual([tool["name"] for tool in pipeline.tools], ["web_records"])
        self.assertEqual([failure["task_id"] for failure in report["tool_failures"]], ["web_rate"])
        self.assertEqual(report["tool_failures"][0]["attempts"], 2)
        self.assertTrue(any("web_rate: no tool after 2 attempts" in line for line in progress))
        self.assertEqual(report["tasks"], [TASK, second])
        result = report["results"][0]
        self.assertEqual(result["status"], "complete")
        self.assertEqual([(check["task_id"], check["status"]) for check in result["checks"]],
                         [("web", "computed"), ("web_rate", "not_built")])
        unbuilt = [item for item in result["evidence"] if item["task_id"] == "web_rate"]
        self.assertEqual(len(unbuilt), 1)
        self.assertIn("No tool could be built for this check", unbuilt[0]["summary"]["text"])
        self.assertTrue(any("No tool could be built for 1 of 2" in note for note in report["limitations"]))
        # The gap is part of the cached toolkit, so a resumed run reuses it as is.
        again = build(ScriptedBackend([]), self.store, config={"tool_repairs": 1}, cache_dir=self.path / "cache")
        again.prepare()
        self.assertTrue(again.tool_cache_hit)
        self.assertEqual(again.tool_failures, report["tool_failures"])

    # ---- generated Python: invocation tests and the accuracy review ---------

    def test_python_tools_are_invocation_tested_and_run_on_real_subjects(self):
        """Paper III-C2: the model invokes the tool three times on real subjects, then reviews accuracy."""
        runner = FakeRunner()
        expect = {"expected": "The count of the subject's web records."}
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK], "done": True}),
            ("build_tool", PYTHON_TOOL),
            ("test_invocation", {"params": {}, **expect}),
            ("test_invocation", {"params": {"limit": 1}, **expect}),
            # The host's own parameters cannot be overridden by the tester.
            ("test_invocation", {"params": {"subject": "mallory", "reference_extent": 9}, **expect}),
            ("test_review", {"accurate": True, "errors": []}),
        ])
        pipeline = build(backend, self.store, config={"tool_mode": "python"}, python_runner=runner)
        later = subject("alice", "2024-01-03T00:00:00Z", "2024-01-04T00:00:00Z", "alice@d2")
        report = pipeline.run(subjects=[later])
        self.assert_script_used(backend)
        invocations = [test for test in pipeline.tool_tests if test["kind"] == "invocation"]
        self.assertEqual([test["invocation"] for test in invocations], [1, 2, 3])
        self.assertEqual(pipeline.tool_tests[-1], {"tool": "web_counter", "kind": "review", "status": "passed", "errors": []})
        # Invocations run on the real probe subject's records and reference, as in the analysis.
        probes = [call["payload"]["subject"] for call in backend.calls if call["role"] == "test_invocation"]
        self.assertEqual(probes[0], {"id": "alice@d2", "records": 1, "reference": 1, "records_extent": 1.0,
                                     "reference_extent": 14 / 24, "extent_unit": "day"})
        self.assertEqual([test["inputs"] for test in invocations], [{"records": 1, "reference": 1}] * 3)
        self.assertEqual(invocations[0]["observed"]["summary"]["text"], "1 records")
        self.assertEqual(invocations[1]["params"]["limit"], 1)
        self.assertEqual({key: invocations[2]["params"][key] for key in ("subject", "reference_extent")},
                         {"subject": "alice", "reference_extent": 14 / 24})
        self.assertTrue(all("subject" in params and "reference_extent" in params for params in runner.runs))
        # The reviewer sees the sub-task's result example and every invocation with its input sizes.
        review = [call for call in backend.calls if call["role"] == "test_review"][0]["payload"]
        self.assertEqual(review["task"], TASK)
        self.assertEqual([item["invocation"] for item in review["invocations"]], [1, 2, 3])
        self.assertEqual(review["invocations"][0]["inputs"], {"records": 1, "reference": 1})
        self.assertEqual(review["tool"]["source"], PYTHON_TOOL["source"])
        # One smoke run, three invocation tests, one real-subject probe, one analysis.
        self.assertEqual(len(runner.runs), 6)
        self.assertEqual(runner.executions, ["alice@d2", "alice@d2"])
        self.assertEqual(report["results"][0]["status"], "complete")
        self.assertEqual(report["manifest"]["tool_runtime"]["image_id"], "sha256:" + "a" * 64)

    def test_an_inaccurate_python_tool_is_reconstructed_from_the_review_errors(self):
        """Paper III-C2: error details from unit testing guide the reconstruction of the faulty tool."""
        faulty = ("def analyze(records, reference, params):\n"
                  '    """Broken parser returns zero."""\n'
                  "    return {'summary': {'text': '0 events in window'}, 'event_ids': [], 'truncated': False}\n")
        tool = {key: value for key, value in PYTHON_TOOL.items() if key != "source"}
        runner = mock.Mock()
        runner.stats = {"executions": 0}
        runner.check_available.return_value = {"image_id": "sha256:" + "a" * 64, "docker_host": "unix:///x.sock"}
        runner.validate.side_effect = lambda spec: copy.deepcopy(spec)
        runner.collect.return_value = ([], [], {"subject": "alice", "records_extent": 1.0,
                                                "reference_extent": 0.0, "extent_unit": "day"})
        runner.run.side_effect = lambda spec, records, reference, params: {"summary": {"text": "0 events in window"},
                                                                         "event_ids": [], "truncated": False}
        runner.execute.side_effect = lambda spec, store, subject: {
            "id": digest([spec["name"], subject["id"]]), "tool_name": spec["name"], "task_id": spec["task_id"],
            "user": subject["user"], "summary": {"text": "0 events in window"}, "event_ids": [], "truncated": False}
        probe = {"params": {}, "expected": "The number of web events in the window."}
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK], "done": True}),
            ("build_tool", {**tool, "source": faulty}),
            ("test_invocation", probe), ("test_invocation", probe), ("test_invocation", probe),
            ("test_review", {"accurate": False, "errors": ["The tool ignores the events and always reports zero." + " Deliberation." * 200,
                                                          "Second defect.", "Third defect.", "Fourth defect is dropped."]}),
            ("build_tool", {**tool, "name": "web_counter_v2", "source": PYTHON_TOOL["source"]}),
            ("test_invocation", probe), ("test_invocation", probe), ("test_invocation", probe),
            ("test_review", {"accurate": True, "errors": []}),
        ])
        progress = []
        pipeline = build(backend, self.store, config={"tool_repairs": 1, "tool_mode": "python"},
                         python_runner=runner, progress=progress.append)
        pipeline.prepare()
        self.assert_script_used(backend)
        repair = [call for call in backend.calls if call["role"] == "build_tool"][1]["payload"]
        self.assertIn("always reports zero", repair["repair_feedback"])
        # A reviewer that thinks aloud is bounded: three errors of at most 500 characters reach the repair.
        self.assertLess(len(repair["repair_feedback"]), 1700)
        self.assertIn("Third defect.", repair["repair_feedback"])
        self.assertNotIn("Fourth defect", repair["repair_feedback"])
        self.assertEqual(repair["previous_tool"]["source"], faulty)
        self.assertEqual([tool["name"] for tool in pipeline.tools], ["web_counter_v2"])
        self.assertEqual({test["tool"] for test in pipeline.tool_tests}, {"web_counter_v2"})
        self.assertEqual([test["kind"] for test in pipeline.tool_tests], ["invocation"] * 3 + ["review"])

    def test_a_contradictory_review_is_repaired_as_an_invalid_response(self):
        runner = mock.Mock()
        runner.stats = {"executions": 0}
        runner.check_available.return_value = {"image_id": "sha256:" + "a" * 64, "docker_host": "unix:///x.sock"}
        runner.validate.side_effect = lambda spec: copy.deepcopy(spec)
        runner.collect.return_value = ([], [], {"subject": "alice", "records_extent": 1.0,
                                                "reference_extent": 0.0, "extent_unit": "day"})
        runner.run.return_value = {"summary": {"text": "1 events in window"}, "event_ids": [], "truncated": False}
        runner.execute.side_effect = lambda spec, store, subject: {
            "id": digest([spec["name"], subject["id"]]), "tool_name": spec["name"], "task_id": spec["task_id"],
            "user": subject["user"], "summary": {"text": "1 events in window"}, "event_ids": [], "truncated": False}
        probe = {"params": {}, "expected": "One event."}
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK], "done": True}),
            ("build_tool", PYTHON_TOOL),
            ("test_invocation", probe), ("test_invocation", probe), ("test_invocation", probe),
            ("test_review", {"accurate": True, "errors": ["but there is a defect"]}),
            ("test_review", {"accurate": True, "errors": []}),
        ])
        pipeline = build(backend, self.store, config={"response_repairs": 1, "tool_mode": "python"},
                         python_runner=runner)
        pipeline.prepare()
        self.assert_script_used(backend)
        reviews = [call["payload"] for call in backend.calls if call["role"] == "test_review"]
        self.assertIn("errors must be empty exactly when accurate is true", reviews[1]["validation_feedback"])
        self.assertEqual([tool["name"] for tool in pipeline.tools], ["web_counter"])

    # ---- responses cut off at the output limit --------------------------------

    CUT_OFF = OutputLimit("Local model response reached its output limit before it was complete.")
    PROBE = {"params": {}, "expected": "The count of the subject's web records."}

    def tool_attempt(self, tool=PYTHON_TOOL, review=None):
        """The calls of one Python tool attempt that gets as far as its review."""
        return [("build_tool", tool)] + [("test_invocation", self.PROBE)] * 3 + [
            ("test_review", review or {"accurate": True, "errors": []})]

    def python_pipeline(self, backend, tool_repairs, progress=None):
        return build(backend, self.store, config={"tool_repairs": tool_repairs, "tool_mode": "python"},
                     python_runner=FakeRunner(), progress=progress or (lambda message: None))

    def test_a_repair_cut_off_at_the_output_limit_costs_one_attempt(self):
        # CERT r4.2, 2026-10-13: the repair of an inaccurate tool ran past the
        # 4096-token output limit, and the whole preparation ended there.
        faulty = {**PYTHON_TOOL, "source": PYTHON_TOOL["source"].replace("len(records)", "0")}
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK], "done": True}),
            *self.tool_attempt(faulty, {"accurate": False, "errors": ["The tool always reports zero."]}),
            ("build_tool", self.CUT_OFF),
            *self.tool_attempt(),
        ])
        pipeline = self.python_pipeline(backend, 2)
        pipeline.prepare()
        self.assert_script_used(backend)
        self.assertEqual([tool["name"] for tool in pipeline.tools], ["web_counter"])
        self.assertEqual(pipeline.tool_failures, [])
        # The last complete tool and why it was rejected stay, with the cut-off added.
        after = [call["payload"] for call in backend.calls if call["role"] == "build_tool"][2]
        self.assertEqual(after["previous_tool"]["source"], faulty["source"])
        self.assertIn("always reports zero", after["repair_feedback"])
        self.assertIn("cut off at the output limit before the tool was complete", after["repair_feedback"])

    def test_a_tool_cut_off_on_every_attempt_is_reported_as_not_performed(self):
        other_task = {**TASK, "id": "web2"}
        other = {**PYTHON_TOOL, "name": "web_counter2", "task_id": "web2"}
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK, other_task], "done": True}),
            ("build_tool", self.CUT_OFF),
            ("build_tool", self.CUT_OFF),
            *self.tool_attempt(other),
        ])
        progress = []
        pipeline = self.python_pipeline(backend, 1, progress.append)
        pipeline.prepare()
        self.assert_script_used(backend)
        self.assertEqual([tool["name"] for tool in pipeline.tools], ["web_counter2"])
        self.assertEqual([(failure["task_id"], failure["attempts"]) for failure in pipeline.tool_failures],
                         [("web", 2)])
        self.assertIn("cut off at the output limit", pipeline.tool_failures[0]["error"])
        # A second cut-off does not repeat the note.
        second = [call["payload"] for call in backend.calls if call["role"] == "build_tool"][1]
        self.assertEqual(second["repair_feedback"].count("cut off"), 1)
        self.assertNotIn("previous_tool", second)
        self.assertTrue(any("recorded as not performed" in line for line in progress))

    def test_a_review_cut_off_at_the_output_limit_costs_one_attempt(self):
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK], "done": True}),
            *self.tool_attempt(review=self.CUT_OFF),
            *self.tool_attempt(),
        ])
        pipeline = self.python_pipeline(backend, 1)
        pipeline.prepare()
        self.assert_script_used(backend)
        self.assertEqual([tool["name"] for tool in pipeline.tools], ["web_counter"])
        repair = [call["payload"] for call in backend.calls if call["role"] == "build_tool"][1]
        self.assertEqual(repair["previous_tool"]["source"], PYTHON_TOOL["source"])
        self.assertIn("review of the previous tool was cut off", repair["repair_feedback"])

    def test_an_invocation_cut_off_at_the_output_limit_runs_the_tool_with_its_defaults(self):
        backend = ScriptedBackend([
            ("decompose", {"tasks": [TASK], "done": True}),
            ("build_tool", PYTHON_TOOL),
            ("test_invocation", self.CUT_OFF),
            ("test_invocation", self.PROBE), ("test_invocation", self.PROBE),
            ("test_review", {"accurate": True, "errors": []}),
        ])
        pipeline = self.python_pipeline(backend, 0)
        pipeline.prepare()
        self.assert_script_used(backend)
        self.assertEqual([tool["name"] for tool in pipeline.tools], ["web_counter"])
        self.assertIn("no usable parameters", pipeline.tool_tests[0]["expected"])

    def test_other_provider_failures_while_building_a_tool_still_end_the_run(self):
        for failure in (ProviderError("Provider connection failed."), BudgetExceeded("max calls reached")):
            with self.subTest(failure=type(failure).__name__):
                backend = ScriptedBackend([("decompose", {"tasks": [TASK], "done": True}),
                                           ("build_tool", failure)])
                report = self.python_pipeline(backend, 2).run()
                self.assert_script_used(backend)
                self.assertEqual(report["preparation_error"]["error_type"], type(failure).__name__)

    def test_python_tools_that_hard_code_sampled_identifiers_are_rejected(self):
        source = ("def analyze(records, reference, params):\n"
                  '    """Pinned."""\n'
                  "    hits = [r for r in records if r['id'] == 'alice-web']\n"
                  "    return {'summary': {'text': 'x'}, 'event_ids': [], 'truncated': False}\n")
        tool = {**PYTHON_TOOL, "name": "pinned", "source": source}
        runner = mock.Mock()
        runner.check_available.return_value = {"image_id": "sha256:" + "a" * 64, "docker_host": "unix:///x.sock"}
        runner.validate.side_effect = lambda spec: copy.deepcopy(spec)
        backend = ScriptedBackend([("decompose", {"tasks": [TASK], "done": True}), ("build_tool", tool)])
        progress = []
        pipeline = build(backend, self.store, config={"tool_mode": "python"}, python_runner=runner,
                         progress=progress.append)
        with self.assertRaisesRegex(ValidationError, "no tool could be built for any task"):
            pipeline.prepare()
        self.assertTrue(any("hard-codes sampled identifiers" in line and "'alice-web'" in line for line in progress))
        runner.run.assert_not_called()

    def test_shared_vocabulary_is_not_a_sampled_identifier(self):
        # An RPC operation name such as LsarLookupSids3 carries a digit like a
        # machine name does, but it recurs across subjects and cannot pin a
        # tool to the sampled ones.
        fixture = self.path / "rpc.jsonl"
        rows = [{"id": f"rpc-{user}", "timestamp": "2024-01-02T10:00:00Z", "user": user, "activity": "dce_rpc",
                 "fields": {"operation": "LsarLookupSids3", "origin_host": f"pc-{index}07"}}
                for index, user in enumerate(("carol", "dave", "erin"))]
        fixture.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with LogStore(":memory:") as store:
            store.ingest(fixture)
            samples = store.sample_by_activity(3, 42)
            forbidden = SampledIdentifiers(samples, store)
            text = "ops = {'LsarLookupSids3'}; host == 'pc-007'; e['id'] == 'rpc-dave'"
            self.assertEqual(forbidden.mentioned(text), ["dave", "pc-007", "rpc-dave"])
            validate_tasks({"tasks": [{"id": "rpc", "activity_types": ["dce_rpc"],
                                       "description": "Count operations such as LsarLookupSids3.",
                                       "expected_result": "3 such operations in the window: above average"}]},
                           ["dce_rpc"], 12, forbidden)
            with self.assertRaisesRegex(ValidationError, "sampled identifiers \\['pc-007'\\]"):
                validate_tasks({"tasks": [{"id": "rpc", "activity_types": ["dce_rpc"],
                                           "description": "Count operations from pc-007.",
                                           "expected_result": "3 operations in the window: above average"}]},
                               ["dce_rpc"], 12, forbidden)

    def identifiers_of_one_episode(self, store):
        fixture = self.path / "episode.jsonl"
        rows = [{"id": f"ep-1:{index:04d}", "timestamp": f"2024-01-02T10:00:0{index}Z", "user": "ep-1",
                 "activity": "tool", "fields": {"order": "#W9502127", "text": "looked up the order"}}
                for index in range(3)]
        fixture.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        store.ingest(fixture)
        return SampledIdentifiers(store.sample_by_activity(3, 42), store)

    def test_one_subject_has_no_field_value_to_single_out(self):
        with LogStore(":memory:") as store:
            forbidden = self.identifiers_of_one_episode(store)
            self.assertEqual(forbidden.mentioned("calls about order #W9502127"), [])
            self.assertEqual(forbidden.mentioned("what ep-1 did at ep-1:0002"), ["ep-1", "ep-1:0002"])

    def test_identifiers_are_matched_as_whole_tokens(self):
        rows = [{"user": "bob", "id": "17", "fields": {"host": "pc-007"}}]
        forbidden = SampledIdentifiers(rows)
        self.assertEqual(forbidden.mentioned("bobcat on pc-0071 sent 17 requests"), [])
        self.assertEqual(forbidden.mentioned("bob on pc-007"), ["bob", "pc-007"])

    # ---- the toolkit cache and frozen toolkits -------------------------------

    def cached_pipeline(self, *, endpoint="https://models.example.test/v1/chat/completions",
                        settings=None, build_tools=True, progress=None, **config):
        script = [("decompose", {"tasks": [TASK], "done": True}), ("build_tool", TOOL)] if build_tools else []
        backend = ScriptedBackend(script, endpoint=endpoint,
                                  settings=settings if settings is not None else {"temperature": 0.2})
        pipeline = build(backend, self.store, config=config, cache_dir=self.path / "cache", progress=progress)
        pipeline.prepare()
        self.assert_script_used(backend)
        return pipeline, backend

    def test_toolkit_reuse_avoids_model_calls_when_identity_matches(self):
        original, _ = self.cached_pipeline()
        reused, backend = self.cached_pipeline(build_tools=False)
        self.assertTrue(reused.tool_cache_hit)
        self.assertEqual(backend.calls, [])
        self.assertEqual(original.tools, reused.tools)
        self.assertEqual(reused.cache_warnings, [])

    def test_distinct_endpoints_and_generation_settings_do_not_share_toolkits(self):
        cases = [
            ("https://one.example.test/v1/chat/completions", {"temperature": 0.2, "think": False}),
            ("https://two.example.test/v1/chat/completions", {"temperature": 0.2, "think": False}),
            ("https://two.example.test/v1/chat/completions", {"temperature": 0.7, "think": False}),
        ]
        for endpoint, settings in cases:
            with self.subTest(endpoint=endpoint, settings=settings):
                pipeline, _ = self.cached_pipeline(endpoint=endpoint, settings=settings)
                self.assertFalse(pipeline.tool_cache_hit)
                self.assertNotIn(endpoint, json.dumps(pipeline._generation_identity()))
        self.assertEqual(len(list((self.path / "cache").glob("toolkit-*.json"))), len(cases))

    def test_executor_side_settings_do_not_invalidate_the_toolkit_cache(self):
        self.cached_pipeline()
        for settings in ({"executors": 1}, {"max_debate_rounds": 0}, {"max_window_events": 5},
                         {"max_field_chars": 20}, {"max_window_chars": 500}):
            with self.subTest(settings=settings):
                reused, _ = self.cached_pipeline(build_tools=False, **settings)
                self.assertTrue(reused.tool_cache_hit)
        rebuilt, _ = self.cached_pipeline(max_tasks=6)
        self.assertFalse(rebuilt.tool_cache_hit)
        self.assertEqual(len(list((self.path / "cache").glob("toolkit-*.json"))), 2)

    def test_prompt_text_changes_invalidate_cache_without_a_version_bump(self):
        self.cached_pipeline()
        version = prompts.VERSION
        with mock.patch.object(prompts, "BUILD_QUERY", prompts.BUILD_QUERY + "\nAdditional test instruction."):
            updated, _ = self.cached_pipeline()
            self.assertEqual(prompts.VERSION, version)
            self.assertFalse(updated.tool_cache_hit)
        self.assertEqual(len(list((self.path / "cache").glob("toolkit-*.json"))), 2)

    def test_corrupted_or_incomplete_cache_is_rebuilt_with_a_warning(self):
        self.cached_pipeline()
        cache_file = next((self.path / "cache").glob("toolkit-*.json"))
        complete = json.loads(cache_file.read_text())
        invalid = ["{broken", "[]", json.dumps({**complete, "tools": None}),
                   json.dumps({**complete, "tasks": [{**TASK, "activity_types": [{}]}]}),
                   json.dumps({**complete, "tool_tests": []}), '{"tasks": [], "tasks": []}']
        for raw in invalid:
            with self.subTest(cache=raw):
                cache_file.write_text(raw, encoding="utf-8")
                progress = []
                rebuilt, _ = self.cached_pipeline(progress=progress.append)
                self.assertFalse(rebuilt.tool_cache_hit)
                self.assertEqual(rebuilt.tools, [TOOL])
                self.assertTrue(any("invalid toolkit cache" in message for message in progress))
                self.assertEqual(len(json.loads(cache_file.read_text())["tool_tests"]), 3)

    def test_cache_write_failure_does_not_discard_a_valid_toolkit(self):
        progress = []
        with mock.patch("agent_audit.preparation.save_json", side_effect=OSError("disk full")):
            pipeline, _ = self.cached_pipeline(progress=progress.append)
        self.assertEqual(pipeline.tools, [TOOL])
        self.assertTrue(any("could not be saved" in message for message in progress))

    def frozen_file(self, *, tool=None, metadata=None):
        name = (tool or TOOL)["name"]
        tests = [{"tool": name, "kind": "invocation", "invocation": index, "status": "passed"} for index in (1, 2, 3)]
        if (tool or TOOL)["kind"] == "python":
            tests.append({"tool": name, "kind": "review", "status": "passed", "errors": []})
        artifact = {"tasks": [TASK], "tools": [tool or TOOL], "tool_tests": tests,
                    "metadata": metadata if metadata is not None else {"tool_runtime": None}}
        path = self.path / "frozen-toolkit.json"
        path.write_text(json.dumps(artifact), encoding="utf-8")
        return path

    def test_frozen_toolkit_skips_generation_and_the_manifest_tracks_its_hash(self):
        path = self.frozen_file()
        backend = ScriptedBackend([])
        report = build(backend, self.store, frozen_toolkit=path).run()
        self.assertEqual(backend.calls, [])
        self.assertIsNone(report["preparation_error"])
        self.assertEqual(report["tools"], [TOOL])
        self.assertEqual(report["manifest"]["frozen_toolkit"],
                         {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "validated": True})
        self.assertEqual(report["manifest"]["toolkit_reuse"], "frozen")
        self.assertEqual(report["manifest"]["cache_warnings"], [])

    def test_a_frozen_toolkit_built_from_a_policy_loads_with_a_warning(self):
        path = self.frozen_file(metadata={"policy_hash": "0" * 64, "tool_runtime": None})
        pipeline = build(ScriptedBackend([]), self.store, frozen_toolkit=path)
        pipeline.prepare()
        self.assertEqual(pipeline.tools, [TOOL])
        self.assertTrue(any("built from a policy" in warning for warning in pipeline.cache_warnings))

    def test_frozen_toolkit_failure_never_rebuilds_or_uses_automatic_cache(self):
        self.cached_pipeline()  # A valid performance cache exists as a possible fallback.
        for raw in ["{broken", "[]", json.dumps({"tasks": [TASK], "tools": [TOOL], "tool_tests": []})]:
            with self.subTest(raw=raw):
                path = self.path / "explicit-toolkit.json"
                path.write_text(raw, encoding="utf-8")
                backend = ScriptedBackend([])
                pipeline = build(backend, self.store, cache_dir=self.path / "cache", frozen_toolkit=path)
                with self.assertRaisesRegex(ValidationError, "no tools were regenerated"):
                    pipeline.prepare()
                self.assertEqual((backend.calls, pipeline.tools), ([], []))

    def test_missing_frozen_toolkit_fails_without_model_calls(self):
        backend = ScriptedBackend([])
        pipeline = build(backend, self.store, frozen_toolkit=self.path / "missing.json")
        with self.assertRaisesRegex(ValidationError, "does not exist"):
            pipeline.prepare()
        self.assertEqual(backend.calls, [])

    def test_frozen_toolkit_need_not_cover_every_activity_type(self):
        # No task list has to measure every activity type, so neither does a
        # frozen one when the logs gain a category.
        path = self.frozen_file()
        additional = self.path / "additional.jsonl"
        additional.write_text(json.dumps({"id": "new-category", "timestamp": "2024-01-02T12:00:00Z",
                                          "user": "carol", "activity": "device", "fields": {}}) + "\n")
        self.store.ingest(additional)
        pipeline = build(ScriptedBackend([]), self.store, frozen_toolkit=path)
        pipeline.prepare()
        self.assertNotIn("device", {kind for task in pipeline.tasks for kind in task["activity_types"]})

    def test_frozen_python_toolkit_requires_matching_recorded_image_id(self):
        image_id = "sha256:" + "a" * 64
        tool = {"name": "web_records", "task_id": "web", "description": "Count web events.",
                "kind": "python", "source": "def analyze(records, reference, params):\n    return {}", "params": {}}
        for recorded in (None, {}, {"image_id": "sha256:" + "b" * 64}):
            with self.subTest(recorded=recorded):
                path = self.frozen_file(tool=tool, metadata={"tool_runtime": recorded})
                runner = mock.Mock()
                runner.check_available.return_value = {"image": "python:3.12-slim", "image_id": image_id,
                                                       "docker_host": "unix:///local/docker.sock"}
                pipeline = build(ScriptedBackend([]), self.store, config={"tool_mode": "python"},
                                 python_runner=runner, frozen_toolkit=path)
                with self.assertRaisesRegex(ValidationError, "image_id"):
                    pipeline.prepare()
                runner.validate.assert_not_called()

    def test_frozen_python_toolkit_requires_its_accuracy_review(self):
        image_id = "sha256:" + "a" * 64
        tool = {"name": "web_records", "task_id": "web", "description": "Count web events.",
                "kind": "python", "source": "def analyze(records, reference, params):\n    return {}", "params": {}}
        path = self.frozen_file(tool=tool, metadata={"tool_runtime": {"image_id": image_id, "docker_host": "unix:///a.sock"}})
        artifact = json.loads(path.read_text(encoding="utf-8"))
        artifact["tool_tests"] = [test for test in artifact["tool_tests"] if test["kind"] != "review"]
        path.write_text(json.dumps(artifact), encoding="utf-8")
        runner = mock.Mock()
        runner.check_available.return_value = {"image_id": image_id, "docker_host": "unix:///a.sock"}
        runner.validate.side_effect = lambda spec: copy.deepcopy(spec)
        pipeline = build(ScriptedBackend([]), self.store, config={"tool_mode": "python"}, python_runner=runner,
                         frozen_toolkit=path)
        with self.assertRaisesRegex(ValidationError, "accuracy review"):
            pipeline.prepare()

    def test_invalid_config_types_fail_before_log_processing(self):
        for settings in ({"seed": True}, {"seed": 1.5}, {"seed": "1"},
                         {"executors": True}, {"executors": 1.0}, {"tool_mode": []},
                         {"max_window_events": 0}, {"max_field_chars": "120"}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                AnalysisConfig(**settings)

    # ---- window records, shown to the Executors with --include-window-records

    def test_window_selection_keeps_every_activity_and_spreads_over_time(self):
        events = ([{"id": f"h{i}", "timestamp": f"2024-01-01T{i:02d}:00:00Z", "activity": "http"} for i in range(20)]
                  + [{"id": "d1", "timestamp": "2024-01-01T05:30:00Z", "activity": "device"}])
        kept, note = select_window_events(events, 8)
        self.assertEqual(len(kept), 8)
        self.assertIn("d1", [event["id"] for event in kept])
        hours = [int(event["timestamp"][11:13]) for event in kept if event["activity"] == "http"]
        self.assertGreater(max(hours) - min(hours), 10, "examples must not all come from the start")
        self.assertIn("8 of 21 window records shown", note)
        self.assertEqual(select_window_events(events[:3], 8), (events[:3], None))

    def test_window_selection_shows_tool_cited_records_and_their_neighbours_first(self):
        events = ([{"id": f"h{i}", "timestamp": f"2024-01-01T{i:02d}:00:00Z", "activity": "http"} for i in range(20)]
                  + [{"id": "d1", "timestamp": "2024-01-01T05:30:00Z", "activity": "device"}])
        events.sort(key=lambda event: event["timestamp"])
        kept, note = select_window_events(events, 8, citations=[["h17", "absent"], ["d1", "h17"]])
        ids = [event["id"] for event in kept]
        self.assertTrue({"h17", "d1"} <= set(ids))
        self.assertTrue({"h16", "h18", "h5", "h6"} <= set(ids), ids)
        self.assertIn("2 cited by tools, 4 adjacent to a cited record, 2 spread evenly", note)
        kept, note = select_window_events(events, 3, citations=[[f"h{i}" for i in range(20)], ["h19", "h18"], ["d1"]])
        self.assertEqual([event["id"] for event in kept], ["h0", "d1", "h19"])

    def test_window_records_are_bounded_by_size_as_well_as_count(self):
        fixture = self.path / "zeek.jsonl"
        rows = [{"id": f"z{n:03d}", "timestamp": f"2024-01-02T{n // 60:02d}:{n % 60:02d}:00Z", "user": "zed",
                 "activity": "conn" if n % 3 else "dns", "fields": {"zeek": {"uid": f"C{n:05d}", "note": "z" * 600}}}
                for n in range(120)]
        fixture.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with LogStore(":memory:") as store:
            store.ingest(fixture)
            pipeline = build(ScriptedBackend([]), store,
                             config={"max_window_events": 60, "max_window_chars": 8000, "max_field_chars": 1000})
            shown, note, total = pipeline.window_events(subject("zed"))
        self.assertEqual(total, 120)
        self.assertLessEqual(len(json.dumps(shown, separators=(",", ":"), ensure_ascii=False)), 8000)
        self.assertEqual({record["activity"] for record in shown}, {"conn", "dns"})
        self.assertIn("bounded to 8000 characters", note)

    def test_projection_drops_nested_values_that_repeat_the_record(self):
        event = {"id": "z1", "timestamp": "2019-07-19T19:18:19.713409Z", "user": "10.99.99.152", "activity": "http",
                 "fields": {"zeek": {"ts": "2019-07-19T19:18:19.713409Z", "uid": "C8EW", "id.orig_h": "10.99.99.152",
                                     "id.resp_h": "1.1.1.11", "uri": "/A", "tags": []},
                            "origin_host": "10.99.99.152", "destination_host": "1.1.1.11",
                            "dataset_source": {"file": "http.log"}}}
        record = project_record(event, 160, ["http_check"])
        self.assertEqual(record["cited_by"], ["http_check"])
        self.assertEqual(record["fields"]["zeek"], {"uid": "C8EW", "uri": "/A", "tags": []})
        self.assertNotIn("dataset_source", record["fields"])


# ---- concurrency: scheduling only, never a result -----------------------------

USERS = ("alice", "bob", "carol", "dave", "erin")


class RoleBackend:
    """Answers by role, so concurrent calls may complete in any order."""
    model = "role-test-model"

    def __init__(self, responses, *, rendezvous=None):
        self.responses = responses
        self.rendezvous = rendezvous
        self.calls = []
        self._lock = threading.Lock()
        self._in_flight = 0
        self._met = 0
        self.max_in_flight = 0
        self._url = "http://test"

    def complete(self, role, system, payload):
        meet = False
        with self._lock:
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
            self.calls.append({"role": role, "payload": copy.deepcopy(payload)})
            if self.rendezvous is not None and role == self.rendezvous[0] and self._met < self.rendezvous[1].parties:
                self._met += 1
                meet = True
        try:
            if meet:
                self.rendezvous[1].wait(timeout=5)
            response = self.responses[role]
            return copy.deepcopy(response(payload) if callable(response) else response)
        finally:
            with self._lock:
                self._in_flight -= 1

    def stats(self):
        with self._lock:
            return {"backend": "role", "calls": len(self.calls), "settings": {"temperature": 0}, "budget": {}}


class FileStoreCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)
        fixture = self.path / "events.jsonl"
        rows = []
        for index, user in enumerate(USERS):
            for day in (2, 3):
                rows.append({"id": f"{user}-web-{day}", "timestamp": f"2024-01-0{day}T1{index}:00:00Z",
                             "user": user, "activity": "http",
                             "fields": {"url": f"https://example.test/{user}/{day}", "authorized": day == 3}})
        fixture.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.store = LogStore(self.path / "logs.sqlite")
        self.addCleanup(self.store.close)
        self.store.ingest(fixture)


class ParallelSubjectTests(FileStoreCase):
    def test_concurrent_analysis_matches_the_sequential_run_in_content_and_order(self):
        responses = {"decompose": {"tasks": [TASK], "done": True}, "build_tool": TOOL}
        expected = build(RoleBackend(responses), self.store).run()
        checkpoints = []
        report = build(RoleBackend(responses), self.store, parallel_requests=4).run(checkpoint=checkpoints.append)
        strip = lambda results: [{key: value for key, value in result.items() if key != "seconds"}
                                 for result in results]
        self.assertEqual(strip(report["results"]), strip(expected["results"]))
        self.assertEqual([result["user"] for result in report["results"]], list(USERS))
        self.assertEqual(sorted(item["user"] for item in checkpoints), sorted(USERS))
        self.assertEqual(report["manifest"]["parallel_requests"], 4)
        self.assertNotIn("parallel_requests", report["manifest"]["config"])

    def test_a_query_tool_is_kept_in_the_canonical_spelling(self):
        written = {**TOOL, "query": {"filters": {"authorized": False}, "aggregate": "list"}}
        responses = {"decompose": {"tasks": [TASK], "done": True}, "build_tool": written}
        pipeline = build(RoleBackend(responses), self.store)
        report = pipeline.run()
        self.assertEqual(pipeline.tools[0]["query"]["filters"], [{"field": "fields.authorized", "op": "eq", "value": False}])
        self.assertEqual((pipeline.tools[0]["query"]["aggregate"], pipeline.tools[0]["query"]["activity_types"]),
                         ("records", ["http"]))
        self.assertEqual([check["metrics"]["count"] for result in report["results"] for check in result["checks"]][:2],
                         [1, 1])

    def test_default_configuration_never_creates_a_worker_pool(self):
        responses = {"decompose": {"tasks": [TASK], "done": True}, "build_tool": TOOL}
        with mock.patch("agent_audit.preparation.ThreadPoolExecutor", side_effect=AssertionError("pool created")):
            report = build(RoleBackend(responses), self.store).run()
        self.assertTrue(all(result["status"] == "complete" for result in report["results"]))

    def test_parallel_requests_must_be_a_positive_integer(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                build(RoleBackend({}), self.store, parallel_requests=value)


class FailingRunner(FakeRunner):
    """The tool fails on the invocations whose parameters ask it to."""
    def run(self, spec, records, reference, params):
        if params.get("fail"):
            raise ToolError(f"invocation {params['invocation']}: the tool failed")
        return super().run(spec, records, reference, params)


class ParallelInvocationTestTests(FileStoreCase):
    def responses(self, bad=(), unusable=()):
        def probe(payload):
            invocation = payload["invocation"]
            params = ("not an object" if invocation in unusable else
                      {"invocation": invocation, "fail": invocation in bad})
            return {"params": params, "expected": f"Invocation {invocation} counts the records."}
        return {"decompose": {"tasks": [TASK], "done": True}, "build_tool": PYTHON_TOOL,
                "test_invocation": probe, "test_review": {"accurate": True, "errors": []}}

    def pipeline(self, backend, parallel_requests):
        return build(backend, self.store, config={"tool_mode": "python", "executors": 1},
                     python_runner=FailingRunner(), progress=lambda message: None,
                     parallel_requests=parallel_requests)

    def test_the_three_invocations_run_at_once_and_are_recorded_in_order(self):
        backend = RoleBackend(self.responses(), rendezvous=("test_invocation", threading.Barrier(3)))
        pipeline = self.pipeline(backend, 4)
        pipeline.prepare()
        self.assertEqual(backend.max_in_flight, 3)
        invocations = [test for test in pipeline.tool_tests if test["kind"] == "invocation"]
        self.assertEqual([test["invocation"] for test in invocations], [1, 2, 3])
        self.assertEqual([test["subject"] for test in invocations], ["alice", "bob", "dave"])
        self.assertEqual([entry["role"] for entry in pipeline.trace],
                         ["decompose", "build_tool", "test_invocation", "test_invocation", "test_invocation",
                          "test_review"])

    def test_sequential_and_concurrent_invocations_produce_the_same_tests(self):
        sequential = self.pipeline(RoleBackend(self.responses()), 1)
        sequential.prepare()
        concurrent = self.pipeline(RoleBackend(self.responses()), 3)
        concurrent.prepare()
        self.assertEqual(sequential.tool_tests, concurrent.tool_tests)
        self.assertEqual(sequential.tools, concurrent.tools)

    def test_the_lowest_failing_invocation_is_reported_after_every_call_is_traced(self):
        pipeline = self.pipeline(RoleBackend(self.responses(bad=(2, 3))), 3)
        with self.assertRaises(ValidationError):  # the only task has no tool
            pipeline.prepare()
        self.assertIn("invocation 2: the tool failed", pipeline.tool_failures[0]["error"])
        self.assertNotIn("invocation 3", pipeline.tool_failures[0]["error"])
        self.assertEqual(sum(entry["role"] == "test_invocation" for entry in pipeline.trace), 3)

    def test_a_tester_without_usable_parameters_does_not_fail_the_tool(self):
        # The tester gets its response repairs, then the tool runs with its defaults.
        pipeline = self.pipeline(RoleBackend(self.responses(unusable=(2,))), 1)
        pipeline.prepare()
        self.assertEqual([tool["name"] for tool in pipeline.tools], ["web_counter"])
        second = [test for test in pipeline.tool_tests if test.get("invocation") == 2][0]
        # bob is analysed whole, so all his records are the records and nothing is the reference.
        self.assertEqual((second["subject"], second["inputs"], second["params"]["reference_extent"]),
                         ("bob", {"records": 2, "reference": 0}, 0.0))
        self.assertIn("no usable parameters", second["expected"])
        refused = [entry for entry in pipeline.trace if entry["role"] == "test_invocation" and not entry["valid"]]
        self.assertEqual(len(refused), pipeline.config.response_repairs + 1)
        self.assertIn("params must be an object", refused[0]["error"])


class ThreadedStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)
        self.fixture = self.path / "events.jsonl"
        self.fixture.write_text("".join(json.dumps({
            "id": f"e{index}", "timestamp": f"2024-01-01T00:00:{index:02d}Z", "user": USERS[index % 5],
            "activity": "http", "fields": {"n": index}}) + "\n" for index in range(50)), encoding="utf-8")

    def test_worker_threads_read_through_their_own_connections(self):
        store = LogStore(self.path / "logs.sqlite")
        self.addCleanup(store.close)
        store.ingest(self.fixture)
        expected = {user: store.events(user) for user in USERS}
        seen, errors = {}, []

        def read(user):
            try:
                seen[user] = (store.events(user), id(store._reader))
            except Exception as error:  # noqa: BLE001 - surfaced by the assertion below
                errors.append(error)
        threads = [threading.Thread(target=read, args=(user,)) for user in USERS]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        self.assertEqual(errors, [])
        self.assertTrue(all(seen[user][0] == expected[user] for user in USERS))
        self.assertEqual(len({seen[user][1] for user in USERS}), len(USERS))

    def test_fingerprint_still_tracks_changes_made_through_another_connection(self):
        store = LogStore(self.path / "logs.sqlite")
        self.addCleanup(store.close)
        store.ingest(self.fixture)
        before = store.fingerprint()
        other = sqlite3.connect(self.path / "logs.sqlite")
        with other:
            other.execute("DELETE FROM audit_events WHERE id = 'e0'")
        other.close()
        self.assertNotEqual(store.fingerprint(), before)


class ThreadedRunnerTests(unittest.TestCase):
    def test_concurrent_executions_share_the_cache_consistently(self):
        runner = DockerPythonRunner()
        runner.docker_path, runner.image_id = "/trusted/docker", "sha256:" + "a" * 64
        runner.docker_host, runner._docker_env = "unix:///tmp/analysis-docker.sock", {}
        spec = {"name": "count_events", "task_id": "task-1", "description": "Count the whole history",
                "kind": "python", "params": {},
                "source": ('def analyze(records, reference, params):\n    """Count records."""\n'
                           '    return {"summary": {"text": f"{len(records)} events", "needs_attention": None}, '
                           '"event_ids": [r["id"] for r in records], "truncated": False}\n')}
        store = mock.Mock()
        store.fingerprint.return_value = "f" * 64
        store.history_span.return_value = ("2024-01-01T00:00:00Z", "2024-01-01T00:00:01Z")
        store.iter_events.side_effect = lambda user, types, start, end: iter([
            {"id": user + "-1", "timestamp": "2024-01-01T00:00:00Z", "user": user, "activity": "file", "fields": {}}]
            if start is not None else [])

        def process(argv, stdin=None, **kwargs):
            if "rm" in argv:
                return 0, b"", b""
            time.sleep(0.01)
            events = json.loads(stdin)["records"]
            return 0, json.dumps({"summary": {"text": f"{len(events)} events", "needs_attention": None},
                                  "event_ids": [event["id"] for event in events], "truncated": False}).encode(), b""
        outcomes, errors = [], []

        def work(user):
            try:
                outcomes.append(runner.execute(spec, store, user))
            except Exception as error:  # noqa: BLE001
                errors.append(error)
        with mock.patch("agent_audit.generated._run_process", side_effect=process):
            threads = [threading.Thread(target=work, args=(("alice", "bob")[index % 2],)) for index in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(5)
        self.assertEqual(errors, [])
        self.assertEqual(runner.stats["executions"] + runner.stats["cache_hits"], 8)
        self.assertEqual({item["event_ids"][0] for item in outcomes}, {"alice-1", "bob-1"})


class ProviderConcurrencyTests(unittest.TestCase):
    def test_parallel_requests_is_validated(self):
        with self.assertRaises(ProviderError):
            OllamaBackend("qwen3.5:27b", "http://127.0.0.1:11434", parallel_requests=0)
        backend = OllamaBackend("qwen3.5:27b", "http://127.0.0.1:11434")
        self.assertEqual(backend.stats()["concurrency"], {"parallel_requests": 1, "max_in_flight": 0})


if __name__ == "__main__":
    unittest.main()
