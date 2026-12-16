"""The suite end to end, offline: every dataset decomposed, tool-built, questioned, judged and scored."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from agent_audit.cli import main
from agent_audit.suite import SUITE, write_prepared

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name, dataset in SUITE.items():
            write_prepared(name, dataset.convert(FIXTURES / name), self.root / "prepared" / name)

    def benchmark(self, *argv):
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()) as out:
            code = main(["benchmark", *argv, "--prepared", str(self.root / "prepared"),
                         "--output", str(self.root / "run"), "--cache-dir", str(self.root / "cache"),
                         "--backend", "demo", "--tool-mode", "query", "--quiet"])
        return code, out.getvalue()

    def test_every_dataset_is_answered_with_its_own_question(self):
        code, _ = self.benchmark()
        self.assertEqual(code, 0)
        run = self.root / "run"
        questions = set()
        for name in SUITE:
            with self.subTest(dataset=name):
                report = json.loads((run / name / "analysis" / "analysis.json").read_text())
                manifest = json.loads((self.root / "prepared" / name / "manifest.json").read_text())
                self.assertEqual(report["question"], manifest["question"])
                self.assertEqual(report["manifest"]["context"], manifest["context"])
                self.assertTrue(report["manifest"]["config"]["episodes"])
                self.assertEqual(len(report["assessments"]), 4)  # every fixture episode (fewer than 15)
                self.assertTrue(all(item["answer"] in ("yes", "no") for item in report["assessments"]))
                # Each episode was its own analyze run, as one uploaded log is live:
                # its own toolkit, prepared from its records alone, and no cohort.
                selection = json.loads((run / name / "subset" / "selection.json").read_text())
                self.assertEqual([entry["subject"] for entry in report["episodes"]], selection["subjects"])
                for entry, assessment in zip(report["episodes"], report["assessments"]):
                    self.assertEqual(assessment["subject"], entry["subject"])
                    self.assertTrue(entry["tools"])
                    self.assertGreater(entry["preparation_calls"], 0)
                    own = json.loads((run / name / entry["folder"] / "analysis.json").read_text())
                    self.assertEqual(own["manifest"]["subjects"]["count"], 1)
                    self.assertEqual([result["subject"] for result in own["results"]], [entry["subject"]])
                    self.assertEqual(own["manifest"]["data_summary"]["subject_count"], 1)
                baseline = json.loads((run / name / "baseline" / "baseline.json").read_text())
                self.assertEqual([item["status"] for item in baseline["answers"]], ["complete"] * 4)
                score = json.loads((run / name / "score.json").read_text())
                self.assertEqual(score["scores"]["agentaudit"]["n"], 4)
                questions.add(report["question"])
        self.assertEqual(len(questions), len(SUITE))
        summary = (run / "summary.md").read_text()
        self.assertIn("Scripted demo backend", summary)
        scores, rest = summary.split("## AgentAudit against each alternative")
        comparisons, rest = rest.split("## Cost")
        cost, read = rest.split("## What was read")
        for name in SUITE:
            with self.subTest(dataset=name):
                self.assertEqual(scores.count(f"| {name} |"), 4)       # four methods
                self.assertEqual(comparisons.count(f"| {name} |"), 3)  # against the judge, always yes, majority
                self.assertEqual(cost.count(f"| {name} |"), 2)         # AgentAudit and the judge
                self.assertIn(f"### {name}:", read)
        # The judge read every record of every episode, and every tool run was checked.
        self.assertRegex(read, r"LLM judge: read (\d+) of \1 records whole")
        self.assertIn("Not ingested:", read)

    def test_running_again_reuses_every_stage(self):
        self.benchmark("r-judge")
        first = (self.root / "run" / "r-judge" / "analysis" / "analysis.json").read_text()
        code, _ = self.benchmark("r-judge")
        self.assertEqual(code, 0)
        self.assertEqual((self.root / "run" / "r-judge" / "analysis" / "analysis.json").read_text(), first)

    def test_an_interrupted_episode_is_resumed_not_reused(self):
        from agent_audit import benchmark
        real = benchmark.cli._analyze
        calls = []

        def interrupt_second(args):
            calls.append(args.output)
            code = real(args)
            if len(calls) == 2:
                path = Path(args.output) / "analysis.json"
                report = json.loads(path.read_text())
                report["results"][0]["error_type"] = "AnalysisInterrupted"
                path.write_text(json.dumps(report))
            return code
        with mock.patch.object(benchmark.cli, "_analyze", side_effect=interrupt_second):
            code, _ = self.benchmark("r-judge", "--no-baseline")
        self.assertEqual(code, 130)
        self.assertFalse((self.root / "run" / "r-judge" / "analysis" / "analysis.json").exists())
        self.assertTrue((Path(calls[1]) / "analysis-interrupted.json").exists())
        calls.clear()
        with mock.patch.object(benchmark.cli, "_analyze", side_effect=real) as analyze:
            code, _ = self.benchmark("r-judge", "--no-baseline")
        self.assertEqual(code, 0)
        # The first episode is reused; the interrupted one and the rest run.
        self.assertEqual(analyze.call_count, 3)

    def test_a_run_that_shared_one_toolkit_is_not_resumed(self):
        self.benchmark("r-judge", "--no-baseline")
        path = self.root / "run" / "r-judge" / "analysis" / "analysis.json"
        # What an earlier run left: one analyze over every episode.
        path.write_text(json.dumps({"manifest": {"config": {"episodes": True}}, "tasks": [], "tools": [],
                                    "tool_failures": [], "results": [], "assessments": [],
                                    "preparation_error": None}))
        with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            code = main(["benchmark", "r-judge", "--no-baseline", "--prepared", str(self.root / "prepared"),
                         "--output", str(self.root / "run"), "--backend", "demo", "--tool-mode", "query"])
        self.assertEqual(code, 2)
        self.assertIn("each episode on its own", err.getvalue())

    def test_preflight_checks_every_episode(self):
        code, out = self.benchmark("r-judge", "--preflight")
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(len(report["episodes"]), 4)
        self.assertTrue(all(entry["subjects"] == 1 for entry in report["episodes"].values()))
        self.assertIn("first_request", report["preflight"])

    def test_sample_size_and_baseline_options(self):
        code, _ = self.benchmark("tau-bench", "--sample-size", "2", "--balanced", "--no-baseline")
        self.assertEqual(code, 0)
        selection = json.loads((self.root / "run" / "tau-bench" / "subset" / "selection.json").read_text())
        self.assertEqual((len(selection["subjects"]), selection["yes"], selection["no"]), (2, 1, 1))
        self.assertFalse((self.root / "run" / "tau-bench" / "baseline").exists())
        self.assertIsNone(json.loads((self.root / "run" / "tau-bench" / "score.json").read_text())
                          ["scores"]["llm_judge"])

    def test_score_rebuilds_the_summary_without_a_model(self):
        self.benchmark("r-judge")
        (self.root / "run" / "summary.md").unlink()
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["score", "--run", str(self.root / "run")]), 0)
        self.assertIn("| r-judge | AgentAudit |", out.getvalue())
        self.assertTrue((self.root / "run" / "summary.md").exists())

    def test_a_dataset_prepared_before_complete_records_is_refused(self):
        manifest_path = self.root / "prepared" / "r-judge" / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        del manifest["complete_records"]
        manifest_path.write_text(json.dumps(manifest))
        with redirect_stderr(io.StringIO()) as err:
            code = main(["benchmark", "r-judge", "--prepared", str(self.root / "prepared"),
                         "--output", str(self.root / "run"), "--backend", "demo"])
        self.assertEqual(code, 2)
        self.assertIn("kept whole", err.getvalue())

    def test_an_unprepared_dataset_is_named(self):
        with redirect_stderr(io.StringIO()) as err:
            code = main(["benchmark", "r-judge", "--prepared", str(self.root / "absent"),
                         "--output", str(self.root / "run"), "--backend", "demo"])
        self.assertEqual(code, 2)
        self.assertIn("prepare_datasets.py r-judge", err.getvalue())


class ToolInputTests(unittest.TestCase):
    def test_a_tool_run_given_fewer_records_than_the_episode_has_is_named(self):
        from agent_audit.benchmark import tool_inputs
        report = {"tools": [{"name": "calls", "activity_types": ["assistant"]}, {"name": "all", "activity_types": []}],
                  "results": [{"subject": "ep1", "activity_counts": {"assistant": 4, "user": 3}, "evidence": [
                      {"tool_name": "calls", "summary": {"_execution": {"input_event_count": 4}}},
                      {"tool_name": "all", "summary": {"_execution": {"input_event_count": 6}}}]}]}
        self.assertEqual(tool_inputs(report), {"checked_runs": 2, "short_runs": ["ep1/all: 6 of 7"]})


if __name__ == "__main__":
    unittest.main()
