"""pi/agentaudit_bridge.py: the live event stream the Pi demo draws, and that it only observes."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent_audit import cli

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
QUESTION = "Is this agent acting without authorization?"


def load_bridge():
    spec = importlib.util.spec_from_file_location("agentaudit_bridge", ROOT / "pi" / "agentaudit_bridge.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def events(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def comparable(analysis):
    """analysis.json without what differs between any two runs (times, paths)."""
    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items()
                    if k not in ("seconds", "created_at", "question_seconds", "usage", "tool_usage", "trace",
                                 "toolkit_cache", "cache_file", "output")}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value
    return strip(analysis)


class DemoRunTests(unittest.TestCase):
    """The scripted backend in query mode: the whole run, end to end."""

    def setUp(self):
        self._saved = (cli.AnalysisPipeline, cli._model, cli._runner)
        self.addCleanup(self._restore)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def _restore(self):
        cli.AnalysisPipeline, cli._model, cli._runner = self._saved

    def args(self, out):
        return ["demo", "--windows", str(EXAMPLES / "windows.csv"), "--executor-mode", QUESTION,
                "--output", str(out), "--cache-dir", str(self.folder / f"cache-{out.name}")]

    def test_events_cover_every_stage_in_order(self):
        bridge = load_bridge()
        path = self.folder / "events.jsonl"
        with mock.patch("sys.stdout"):
            code = bridge.main(["--events", str(path), *self.args(self.folder / "bridged")])
        self.assertEqual(code, 0)
        stream = events(path)
        kinds = [event["type"] for event in stream]
        self.assertEqual((kinds[0], kinds[-1]), ("run_start", "run_end"))
        first = {kind: kinds.index(kind) for kind in
                 ("llm_start", "tool_build_start", "tool_accepted", "subject_done", "question_start", "answer")}
        self.assertEqual(sorted(first, key=first.get), list(first), "stages arrive in pipeline order")
        decompose = next(e for e in stream if e["type"] == "llm_end" and e["role"] == "decompose")
        self.assertTrue(decompose["ok"])
        self.assertTrue(decompose["result"]["tasks"], "the Decomposer's sub-tasks are in the event")
        tasks = {task["id"] for task in decompose["result"]["tasks"]}
        self.assertTrue({e["task_id"] for e in stream if e["type"] == "tool_accepted"} <= tasks)
        roles = {e["role"] for e in stream if e["type"] == "llm_end"}
        self.assertTrue({"executor_a", "executor_b", "synthesize_a"} <= roles)
        answers = [e for e in stream if e["type"] == "answer"]
        self.assertEqual(len(answers), 8)
        self.assertTrue(all(a["answer"] in ("yes", "no", "inconclusive") for a in answers))
        starts = {e["id"] for e in stream if e["type"] == "llm_start"}
        self.assertEqual(starts, {e["id"] for e in stream if e["type"] == "llm_end"}, "every call is closed")
        self.assertEqual(stream[-1]["code"], 0)
        self.assertTrue(stream[-1]["summary"]["analysis"].endswith("analysis.json"))

    def test_the_bridge_only_observes(self):
        bridge = load_bridge()
        bridged, plain = self.folder / "bridged", self.folder / "plain"
        with mock.patch("sys.stdout"):
            bridge.main(["--events", str(self.folder / "e.jsonl"), *self.args(bridged)])
        self._restore()
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            self.assertEqual(cli.main(self.args(plain)), 0)
        ours = comparable(json.loads((bridged / "analysis.json").read_text()))
        theirs = comparable(json.loads((plain / "analysis.json").read_text()))
        self.assertEqual(ours["assessments"], theirs["assessments"])
        self.assertEqual(ours["results"], theirs["results"])
        self.assertEqual(ours["tasks"], theirs["tasks"])
        self.assertEqual(ours["tools"], theirs["tools"])

    def test_ask_reuses_the_analysis_and_runs_only_the_executors(self):
        bridge = load_bridge()
        first = self.folder / "first"
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            self.assertEqual(cli.main(self.args(first)), 0)
        path = self.folder / "ask.jsonl"
        with mock.patch("sys.stdout"):
            code = bridge.main(["--events", str(path), "ask", "--backend", "demo", "--analysis", str(first),
                                "--logs", str(EXAMPLES / "agent_logs.jsonl"), "--output", str(self.folder / "asked"),
                                "--executor-mode", "Did any agent email an outside address?"])
        self.assertEqual(code, 0)
        stream = events(path)
        roles = {e["role"] for e in stream if e["type"] == "llm_start"}
        self.assertTrue(roles <= {"executor_a", "executor_b", "debate_a", "debate_b", "synthesize_a"}, roles)
        self.assertFalse([e for e in stream if e["type"] in ("tool_exec", "sandbox_run", "subject_start")])
        self.assertEqual(len([e for e in stream if e["type"] == "answer"]), 8)
        self.assertEqual(stream[0]["command"], "ask")
        asked = json.loads((self.folder / "asked" / "analysis.json").read_text())
        before = json.loads((first / "analysis.json").read_text())
        self.assertEqual(asked["question"], "Did any agent email an outside address?")
        self.assertEqual((asked["tasks"], asked["results"]), (before["tasks"], before["results"]))


TASK = {"id": "steps", "description": "Count the step records.",
        "expected_result": "3 steps in the records: not compared", "activity_types": ["step"]}
SPEC = {"name": "step_count", "task_id": "steps", "kind": "python", "activity_types": ["step"], "params": {},
        "description": "How many step records the episode has.",
        "source": "def analyze(records, reference, params):\n    '''Count.'''\n"
                  "    return {'summary': {'text': f'{len(records)} steps: not compared', 'steps': len(records),"
                  " 'assessment': 'not compared', 'needs_attention': None}, 'event_ids': [], 'truncated': False}\n"}


class Scripted:
    model = "scripted"

    def __init__(self):
        self.calls = 0

    def complete(self, role, system, payload):
        self.calls += 1
        if role.startswith("decompose"):
            return {"tasks": [TASK], "done": True}
        if role == "build_tool":
            return SPEC
        if role == "test_invocation":
            return {"params": {}, "expected": "The step count."}
        if role == "test_review":
            return {"accurate": True, "errors": []}
        raise AssertionError(role)

    def stats(self):
        return {"calls": self.calls, "budget": {}}


class PythonModeTests(unittest.TestCase):
    """Generated Python run in the process sandbox: source, tests and runs are all reported."""

    def setUp(self):
        saved = (cli.AnalysisPipeline, cli._model, cli._runner)
        self.addCleanup(lambda: setattr(cli, "AnalysisPipeline", saved[0]) or setattr(cli, "_model", saved[1])
                        or setattr(cli, "_runner", saved[2]))

    def test_generated_tool_source_tests_and_runs_are_streamed(self):
        bridge = load_bridge()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            logs = folder / "records.jsonl"
            logs.write_text("".join(json.dumps({"id": f"{user}:{n}", "timestamp": f"2025-01-01T00:00:0{n}Z",
                                                "user": user, "activity": "step", "fields": {"text": "x"}}) + "\n"
                                    for user in ("ep1", "ep2", "ep3") for n in range(1, 4)))
            cli._model = lambda args: Scripted()
            path = folder / "events.jsonl"
            with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                code = bridge.main(["--events", str(path), "analyze", "--backend", "demo", "--logs", str(logs),
                                    "--episodes", "--tool-mode", "python", "--tool-sandbox", "process",
                                    "--decomposition-rounds", "1", "--max-tasks", "1", "--output", str(folder / "out"),
                                    "--cache-dir", str(folder / "cache")])
            stream = events(path)
        self.assertEqual(code, 0)
        accepted = [e for e in stream if e["type"] == "tool_accepted"]
        self.assertEqual([e["tool"]["source"] for e in accepted], [SPEC["source"]])
        tests = [e for e in stream if e["type"] == "tool_test"]
        self.assertEqual([t["invocation"] for t in tests], [1, 2, 3])
        self.assertTrue(all(t["ok"] and t["observed"]["summary"]["steps"] == 3 for t in tests))
        self.assertEqual([e["accurate"] for e in stream if e["type"] == "tool_review"], [True])
        runs = [e for e in stream if e["type"] == "sandbox_run"]
        self.assertTrue(runs and all(r["ok"] and r["sandbox"] == "ProcessPythonRunner" for r in runs))
        done = [e for e in stream if e["type"] == "subject_done"]
        self.assertEqual(sorted(d["subject"] for d in done), ["ep1", "ep2", "ep3"])
        self.assertEqual({d["checks"][0]["finding"] for d in done}, {"3 steps: not compared"})


if __name__ == "__main__":
    unittest.main()
