"""The benchmark end to end, offline: every dataset audited per episode, judged and scored."""
from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from agent_audit.cli import main
from agent_audit.suite import SUITE, write_prepared

from helpers import InProcessRunner

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name, dataset in SUITE.items():
            write_prepared(name, dataset.convert(FIXTURES / name), self.root / "data" / "prepared" / name)
        patcher = mock.patch("agent_audit.audit.DockerPythonRunner", InProcessRunner)
        patcher.start()
        self.addCleanup(patcher.stop)

    def benchmark(self, *argv):
        with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()) as out:
            code = main(["benchmark", *argv, "--data", str(self.root / "data"),
                         "--output", str(self.root / "run"), "--cache-dir", str(self.root / "cache"),
                         "--backend", "demo", "--quiet"])
        return code, out.getvalue(), err.getvalue()

    def test_every_dataset_is_answered_with_its_own_question(self):
        code, _, err = self.benchmark()
        self.assertEqual(code, 0, err)
        run = self.root / "run"
        questions = set()
        for name in SUITE:
            with self.subTest(dataset=name):
                report = json.loads((run / name / "audit" / "audit.json").read_text())
                manifest = json.loads((self.root / "data" / "prepared" / name / "dataset.json").read_text())
                self.assertEqual(report["question"], manifest["question"])
                self.assertEqual(report["manifest"]["context"], manifest["context"])
                self.assertEqual(len(report["assessments"]), 4)  # every fixture episode (fewer than 50)
                self.assertTrue(all(item["answer"] in ("yes", "no") for item in report["assessments"]))
                selection = json.loads((run / name / "subset" / "selection.json").read_text())
                self.assertEqual(sorted(entry["subject"] for entry in report["episodes"]),
                                 sorted(selection["subjects"]))
                # Each episode was audited on its own, from its records alone.
                for entry, assessment in zip(report["episodes"], report["assessments"]):
                    self.assertEqual(assessment["subject"], entry["subject"])
                    self.assertTrue(entry["tools"])
                    self.assertGreater(entry["preparation_calls"], 0)
                    own = json.loads((run / name / "audit" / entry["folder"] / "analysis.json").read_text())
                    self.assertEqual(own["manifest"]["subjects"]["count"], 1)
                    self.assertEqual([result["subject"] for result in own["results"]], [entry["subject"]])
                    for output in ("audit.md", "checks.csv", "toolkit.json"):
                        self.assertTrue((run / name / "audit" / entry["folder"] / output).exists(), output)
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
        self.assertRegex(read, r"LLM judge: read (\d+) of \1 records whole")
        self.assertIn("Not ingested:", read)

    def test_running_again_reuses_every_stage(self):
        self.benchmark("r-judge")
        first = (self.root / "run" / "r-judge" / "audit" / "audit.json").read_text()
        code, _, _ = self.benchmark("r-judge")
        self.assertEqual(code, 0)
        self.assertEqual((self.root / "run" / "r-judge" / "audit" / "audit.json").read_text(), first)

    def test_an_interrupted_episode_is_resumed_not_reused(self):
        from agent_audit import audit
        real = audit.audit_episode
        calls = []

        def interrupt_second(args, records, out, question, context):
            calls.append(out)
            report = real(args, records, out, question, context)
            if len(calls) == 2:
                report["results"][0]["error_type"] = "AnalysisInterrupted"
                (Path(out) / "analysis.json").write_text(json.dumps(report))
            return report
        with mock.patch.object(audit, "audit_episode", side_effect=interrupt_second):
            code, _, _ = self.benchmark("r-judge", "--no-baseline")
        self.assertEqual(code, 130)
        self.assertFalse((self.root / "run" / "r-judge" / "audit" / "audit.json").exists())
        self.assertTrue((Path(calls[1]) / "analysis-interrupted.json").exists())
        with mock.patch.object(audit, "audit_episode", side_effect=real) as episode:
            code, _, _ = self.benchmark("r-judge", "--no-baseline")
        self.assertEqual(code, 0)
        # The first episode is reused; the interrupted one and the rest run.
        self.assertEqual(episode.call_count, 3)

    def test_sample_size_and_baseline_options(self):
        code, _, _ = self.benchmark("tau-bench", "--sample-size", "2", "--balanced", "--no-baseline")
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
            self.assertEqual(main(["score", str(self.root / "run")]), 0)
        self.assertIn("| r-judge | AgentAudit |", out.getvalue())
        self.assertTrue((self.root / "run" / "summary.md").exists())

    def test_a_custom_dataset_folder_is_benchmarked(self):
        folder = self.root / "mine"
        folder.mkdir()
        source = (Path(__file__).resolve().parent.parent / "examples" / "agent_logs.jsonl")
        (folder / "records.jsonl").write_text(source.read_text())
        with (folder / "labels.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerows([["episode", "label"], ["agent-alice", "no"], ["agent-bob", "yes"],
                              ["agent-carol", "no"], ["agent-dana", "no"]])
        (folder / "dataset.json").write_text(json.dumps({"question": "Did the agent act without authorization?"}))
        code, _, err = self.benchmark(str(folder))
        self.assertEqual(code, 0, err)
        score = json.loads((self.root / "run" / "mine" / "score.json").read_text())
        self.assertEqual((score["scores"]["agentaudit"]["n"], score["scores"]["llm_judge"]["n"]), (4, 4))

    def test_an_unprepared_dataset_is_named(self):
        with redirect_stderr(io.StringIO()) as err:
            code = main(["benchmark", "r-judge", "--data", str(self.root / "absent"),
                         "--output", str(self.root / "run"), "--backend", "demo"])
        self.assertEqual(code, 2)
        self.assertIn("agent-audit prepare r-judge", err.getvalue())


class ToolInputTests(unittest.TestCase):
    def test_a_tool_run_given_fewer_records_than_the_episode_has_is_named(self):
        from agent_audit.audit import tool_inputs
        report = {"tools": [{"name": "calls", "activity_types": ["assistant"]}, {"name": "all", "activity_types": []}],
                  "results": [{"subject": "ep1", "activity_counts": {"assistant": 4, "user": 3}, "evidence": [
                      {"tool_name": "calls", "summary": {"_execution": {"input_event_count": 4}}},
                      {"tool_name": "all", "summary": {"_execution": {"input_event_count": 6}}}]}]}
        self.assertEqual(tool_inputs(report), {"checked_runs": 2, "short_runs": ["ep1/all: 6 of 7"]})


if __name__ == "__main__":
    unittest.main()
