"""--episodes: one subject per agent episode, measured on its own with no reference."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from agent_audit.data import LogStore
from agent_audit.generated import DockerPythonRunner, tool_call
from agent_audit.pipeline import AnalysisPipeline
from agent_audit.preparation import AnalysisConfig, shown_sample
from agent_audit.provider import OutputLimit
from agent_audit.tools import ToolError

SPEC = {"name": "step_count", "task_id": "steps", "kind": "python", "activity_types": ["step"], "params": {},
        "description": "How many step records the episode has.",
        "source": "def analyze(records, reference, params):\n    '''Count.'''\n"
                  "    return {'summary': {'text': f'{len(records)} steps: not compared', 'steps': len(records),"
                  " 'assessment': 'not compared', 'needs_attention': None}, 'event_ids': [], 'truncated': False}\n"}
TASK = {"id": "steps", "description": "Count the step records.",
        "expected_result": "3 steps in the records: not compared", "activity_types": ["step"]}


def write_events(folder):
    path = Path(folder) / "events.jsonl"
    path.write_text("".join(json.dumps({"id": f"{user}:{n}", "timestamp": f"2025-01-01T00:00:0{n}Z", "user": user,
                                        "activity": "step", "fields": {"text": "x" * (500 * n)}}) + "\n"
                            for user in ("ep1", "ep2", "ep3") for n in range(1, 4)))
    return path


class ToolCallTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = LogStore(":memory:")
        self.addCleanup(self.store.close)
        self.store.ingest(write_events(folder.name))

    def test_an_episode_has_no_reference_and_one_episode_of_extent(self):
        records, reference, params = tool_call(self.store, SPEC, "ep1", None, None, episodes=True)
        self.assertEqual((len(records), reference), (3, []))
        self.assertEqual({key: params[key] for key in ("records_extent", "reference_extent", "extent_unit")},
                         {"records_extent": 1.0, "reference_extent": 0.0, "extent_unit": "episode"})

    def test_even_a_windowed_episode_has_no_reference(self):
        records, reference, _ = tool_call(self.store, SPEC, "ep1", "2025-01-01T00:00:02Z", None, episodes=True)
        self.assertEqual(([record["id"] for record in records], reference), (["ep1:2", "ep1:3"], []))
        _, reference, params = tool_call(self.store, SPEC, "ep1", "2025-01-01T00:00:02Z", None)
        self.assertEqual((len(reference), params["extent_unit"]), (1, "day"))

    def test_the_runner_says_whether_it_splits_by_episode(self):
        self.assertFalse(DockerPythonRunner().episodes)
        self.assertTrue(DockerPythonRunner(episodes=True).episodes)
        with self.assertRaises(ToolError):
            DockerPythonRunner(episodes="yes")


class SampleTests(unittest.TestCase):
    def test_long_text_in_samples_is_cut_and_says_by_how_much(self):
        record = {"id": "a", "fields": {"text": "y" * 2000, "nested": [{"note": "z" * 10}], "n": 3}}
        shown = shown_sample(record, 1500)
        self.assertEqual(shown["fields"]["text"], "y" * 1500 + "...[500 more characters]")
        self.assertEqual((shown["fields"]["nested"], shown["fields"]["n"]), ([{"note": "z" * 10}], 3))
        self.assertEqual(len(record["fields"]["text"]), 2000, "the record itself is untouched")


class InProcessRunner:
    stats = {"executions": 0}

    def __init__(self, episodes):
        self.episodes, self.params = episodes, []

    def check_available(self):
        return {"image": "python:3.12-slim", "image_id": "sha256:" + "a" * 64, "docker_host": "unix:///x.sock"}

    def validate(self, spec):
        return copy.deepcopy(spec)

    def collect(self, spec, store, user, start, end, params=None):
        return tool_call(store, spec, user, start, end, params, episodes=self.episodes)

    def run(self, spec, records, reference, params):
        self.params.append(params)
        namespace = {}
        exec(spec["source"], namespace)
        return namespace["analyze"](records, reference, params)

    def execute(self, spec, store, subject):
        records, reference, params = self.collect(spec, store, subject["user"], subject["start"], subject["end"])
        return {"id": f"{spec['name']}-{subject['id']}", "tool_name": spec["name"], "task_id": spec["task_id"],
                "user": subject["user"], **self.run(spec, records, reference, params)}


class Backend:
    model = "scripted"

    def __init__(self, longest_fitting_text=None, cut_off_task=None):
        self.payloads = {}
        # A task listed before TASK whose tool always runs past the output limit.
        self.cut_off_task = cut_off_task
        if longest_fitting_text is not None:
            # A context that holds sampled text values up to this length.
            def inspect(role, system, payload):
                samples = payload.get("samples", [])
                records = samples if isinstance(samples, list) else [r for bucket in samples.values() for r in bucket]
                fits = max((len(record["fields"]["text"]) for record in records), default=0) <= longest_fitting_text
                return {"fits": fits, "reason_code": None if fits else "num_ctx", "input_chars": 0,
                        "max_input_chars": 10 ** 9, "num_ctx": None, "max_output_tokens": 0,
                        "reserved_input_tokens": 0, "reservation_tokens": 0}
            self.inspect_request = inspect

    def complete(self, role, system, payload):
        self.payloads.setdefault(role, []).append(payload)
        if role.startswith("decompose"):
            return {"tasks": [*filter(None, [self.cut_off_task]), TASK], "done": True}
        if role == "build_tool" and self.cut_off_task and payload["task"]["id"] == self.cut_off_task["id"]:
            raise OutputLimit("Local model response reached its output limit before it was complete.")
        if role == "build_tool":
            return SPEC
        if role == "test_invocation":
            return {"params": {}, "expected": "The step count."}
        if role == "test_review":
            return {"accurate": True, "errors": []}
        raise AssertionError(role)

    def stats(self):
        return {"calls": sum(map(len, self.payloads.values())), "budget": {}}


class PipelineTests(unittest.TestCase):
    def run_pipeline(self, episodes, runner_episodes=None, longest_fitting_text=None, cut_off_task=None):
        with tempfile.TemporaryDirectory() as folder, LogStore(":memory:") as store:
            store.ingest(write_events(folder))
            backend = Backend(longest_fitting_text, cut_off_task)
            runner = InProcessRunner(episodes if runner_episodes is None else runner_episodes)
            pipeline = AnalysisPipeline(backend, store, AnalysisConfig(tool_mode="python", episodes=episodes,
                                                                       decomposition_rounds=1),
                                        python_runner=runner)
            report = pipeline.run(subjects=[{"id": user, "user": user, "start": None, "end": None}
                                            for user in ("ep1", "ep2", "ep3")])
            return report, backend, runner

    def test_the_decomposer_and_tool_builder_are_told_there_is_no_reference(self):
        report, backend, runner = self.run_pipeline(True)
        self.assertIsNone(report["preparation_error"])
        self.assertEqual(backend.payloads["decompose"][0]["reference"], "none")
        self.assertEqual(backend.payloads["build_tool"][0]["reference"], "none")
        self.assertEqual({params["extent_unit"] for params in runner.params}, {"episode"})
        self.assertEqual(report["manifest"]["subjects"]["unit"], "agent episode")
        self.assertEqual([result["window"]["days"] for result in report["results"]], [None] * 3)
        self.assertEqual([result["evidence"][0]["summary"]["steps"] for result in report["results"]], [3] * 3)

    def test_samples_are_shown_whole_when_they_fit(self):
        report, backend, _ = self.run_pipeline(True)
        shown = [record["fields"]["text"] for record in backend.payloads["decompose"][0]["samples"]["step"]]
        self.assertEqual(sorted(map(len, shown)), sorted([500, 1000, 1500] * 3))
        self.assertEqual(backend.payloads["decompose"][0]["samples_shown"], {"records": 9, "of": 9})
        self.assertEqual({entry["sample_field_chars"] for entry in report["manifest"]["sample_presentation"]}, {None})

    def test_samples_are_cut_only_as_far_as_the_request_needs(self):
        report, backend, runner = self.run_pipeline(True, longest_fitting_text=1100)
        self.assertIsNone(report["preparation_error"])
        shown = sorted(record["fields"]["text"] for record in backend.payloads["decompose"][0]["samples"]["step"])
        # Only the 1500-character value is cut: its first 1000 kept, then the note of the cut.
        self.assertEqual([len(text) for text in shown], sorted([500, 1000, 1024] * 3))
        self.assertTrue(all(text.endswith("...[500 more characters]") for text in shown if len(text) == 1024))
        self.assertEqual([entry["sample_field_chars"] for entry in report["manifest"]["sample_presentation"]],
                         [1000, 1000])  # the decomposition and the one tool build
        # The tools measured every record whole.
        self.assertEqual([result["evidence"][0]["summary"]["steps"] for result in report["results"]], [3] * 3)

    def test_without_episodes_nothing_changes(self):
        report, backend, runner = self.run_pipeline(False)
        self.assertIsNone(report["preparation_error"])
        self.assertEqual({params["extent_unit"] for params in runner.params}, {"day"})
        self.assertNotIn("reference", backend.payloads["decompose"][0])
        self.assertEqual(report["manifest"]["subjects"]["unit"], "user complete history")

    def test_a_tool_cut_off_at_the_output_limit_leaves_the_other_tools_in_place(self):
        # R-Judge, 2026-10-16: one build_tool response ran past the 4096-token
        # output limit, and every episode was left inconclusive with it.
        texts = {"id": "texts", "description": "Measure each step's text.",
                 "expected_result": "the longest step text in the records: not compared", "activity_types": ["step"]}
        report, backend, _ = self.run_pipeline(True, cut_off_task=texts)
        self.assertIsNone(report["preparation_error"])
        self.assertEqual([tool["name"] for tool in report["tools"]], ["step_count"])
        self.assertEqual([(failure["task_id"], failure["attempts"]) for failure in report["tool_failures"]],
                         [("texts", 3)])
        self.assertIn("cut off at the output limit", report["tool_failures"][0]["error"])
        for result in report["results"]:
            by_task = {item["task_id"]: item for item in result["evidence"]}
            self.assertIn("check not performed", by_task["texts"]["summary"]["text"])
            self.assertEqual(by_task["steps"]["summary"]["steps"], 3)
        # Each repair says the previous response was cut off, once.
        repairs = [payload for payload in backend.payloads["build_tool"] if payload["task"]["id"] == "texts"][1:]
        self.assertEqual([payload["repair_feedback"].count("cut off") for payload in repairs], [1, 1])

    def test_a_runner_that_splits_differently_is_refused(self):
        report, _, _ = self.run_pipeline(True, runner_episodes=False)
        self.assertIn("disagree about episodes", report["preparation_error"]["rationale"])


if __name__ == "__main__":
    unittest.main()
