"""End-to-end behaviour of the command line, on the deterministic demo backend."""
from __future__ import annotations

import csv
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_audit.cli import main, minimum_calls
from agent_audit.preparation import AnalysisConfig

ROOT = Path(__file__).resolve().parent.parent
LOGS = str(ROOT / "examples/agent_logs.jsonl")
CONTEXT = str(ROOT / "examples/context.txt")
SHEETS = ("subjects", "users", "checks", "findings", "metrics_long", "metric_stats", "subject_by_check",
          "check_by_subject", "subject_by_metric", "metric_by_subject", "subject_by_activity",
          "activity_by_subject")


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


def rows(directory, name):
    with (Path(directory) / "spreadsheets" / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)

    def demo(self, *extra, output="out"):
        target = self.path / output
        code, stdout, stderr = run(["demo", "--output", str(target), "--cache-dir",
                                    str(self.path / "cache"), "--quiet", *extra])
        return code, target, stdout, stderr

    def test_a_run_without_a_question_produces_the_tables_and_no_judgment(self):
        code, out, stdout, _ = self.demo()
        self.assertEqual(code, 0)
        report = json.loads((out / "analysis.json").read_text())
        self.assertIsNone(report["question"])
        self.assertEqual(report["assessments"], [])
        self.assertEqual(report["manifest"]["stage"], "prepared_analysis")
        for name in SHEETS:
            self.assertTrue((out / "spreadsheets" / f"{name}.csv").exists(), name)
        self.assertFalse((out / "spreadsheets" / "answers.csv").exists())
        self.assertTrue((out / "spreadsheets" / "README.md").exists())
        self.assertTrue((out / "analysis.md").exists())
        self.assertTrue((out / "toolkit.json").exists())
        self.assertEqual({record["subject"] for record in rows(out, "subjects")},
                         {"agent-alice", "agent-bob", "agent-carol", "agent-dana"})
        self.assertIn("spreadsheets", json.loads(stdout))

    def test_every_subject_and_check_appears_in_both_orientations(self):
        _, out, _, _ = self.demo()
        wide, tall = rows(out, "subject_by_check"), rows(out, "check_by_subject")
        checks = [row["task_id"] for row in tall]
        for row in wide:
            for task in checks:
                self.assertEqual(row[task], next(t for t in tall if t["task_id"] == task)[row["subject"]])
        self.assertEqual(len(rows(out, "findings")), len(wide) * len(tall))

    def test_a_check_without_records_is_visible_as_not_performed(self):
        # agent-carol never uses the web, so its web checks cannot run.
        _, out, _, _ = self.demo()
        carol = next(row for row in rows(out, "subject_by_check") if row["subject"] == "agent-carol")
        self.assertIn("not performed", carol.values())
        roster = next(row for row in rows(out, "subjects") if row["subject"] == "agent-carol")
        self.assertEqual(roster["skipped"], "3")

    def test_a_question_adds_the_answer_sheets_and_an_answer_per_subject(self):
        code, out, _, _ = self.demo("--executor-mode", "Is this subject taking more than its share?")
        self.assertEqual(code, 0)
        report = json.loads((out / "analysis.json").read_text())
        self.assertEqual(report["manifest"]["stage"], "answered")
        self.assertEqual(report["question"], "Is this subject taking more than its share?")
        for name in ("answers", "answer_by_check", "answer_findings"):
            self.assertTrue((out / "spreadsheets" / f"{name}.csv").exists(), name)
        answers = rows(out, "answers")
        self.assertEqual(len(answers), 4)
        self.assertTrue(all(row["answer"] in ("yes", "no") for row in answers))
        self.assertIn("answer", rows(out, "subjects")[0])

    def test_a_question_is_answered_for_the_whole_run_at_once(self):
        # Every subject is measured before any is judged, because the Executors
        # read each one against the others.
        _, out, _, _ = self.demo("--executor-mode", "Anything unusual?")
        report = json.loads((out / "analysis.json").read_text())
        roles = [entry["role"] for entry in report["trace"]]
        judging = ("executor_", "debate_", "synthesize_")
        first = next(index for index, role in enumerate(roles) if role.startswith(judging))
        self.assertEqual(set(roles[:first]), {"decompose", "decompose_refine", "build_tool"})
        self.assertTrue(all(role.startswith(judging) for role in roles[first:]))
        self.assertEqual(report["assessments"][0]["question"], "Anything unusual?")

    def test_an_empty_question_is_refused(self):
        code, _, _, stderr = self.demo("--executor-mode", "   ")
        self.assertEqual(code, 2)
        self.assertIn("needs a question", stderr)

    def test_an_existing_analysis_is_never_overwritten(self):
        _, out, _, _ = self.demo()
        code, _, _, stderr = self.demo(output="out")
        self.assertEqual(code, 2)
        self.assertIn("choose a new output directory", stderr)

    def test_preflight_reports_the_budget_without_starting_the_model(self):
        code, out, stdout, _ = self.demo("--preflight")
        self.assertEqual(code, 0)
        report = json.loads(stdout)
        self.assertEqual(report["subjects"], 4)
        self.assertFalse((out / "analysis.json").exists())

    def test_a_call_budget_that_cannot_cover_the_run_is_refused_up_front(self):
        code, _, _, stderr = self.demo("--max-calls", "2")
        self.assertEqual(code, 2)
        self.assertIn("at least", stderr)

    def test_resuming_reuses_the_subjects_an_earlier_attempt_finished(self):
        _, out, _, _ = self.demo("--executor-mode", "Anything unusual?")
        (out / "analysis.json").unlink()
        code, _, stdout, stderr = self.demo("--executor-mode", "Anything unusual?", "--resume", output="out")
        self.assertEqual(code, 0)
        self.assertIn("4 subject(s) already analysed", stderr)
        self.assertIn("4 subject(s) already answered", stderr)
        # Nothing was recomputed and nothing was asked again.
        self.assertEqual(json.loads(stdout)["usage"]["calls"], 0)
        report = json.loads((out / "analysis.json").read_text())
        self.assertEqual(len(report["tasks"]), 8)
        self.assertEqual(report["manifest"]["toolkit_reuse"], "previous_attempt")

    def test_resuming_with_a_different_question_points_at_the_ask_command(self):
        _, out, _, _ = self.demo("--executor-mode", "Anything unusual?")
        (out / "analysis.json").unlink()
        code, _, _, stderr = self.demo("--executor-mode", "Something else?", "--resume", output="out")
        self.assertEqual(code, 2)
        self.assertIn("use the `ask` command", stderr)

    def test_resuming_refuses_a_different_setup(self):
        _, out, _, _ = self.demo()
        (out / "analysis.json").unlink()
        code, _, _, stderr = self.demo("--seed", "7", "--resume", output="out")
        self.assertEqual(code, 2)
        self.assertIn("different setup", stderr)


    def test_a_sampling_option_is_part_of_the_setup_only_when_set(self):
        _, out, _, _ = self.demo()
        manifest = json.loads((out / "checkpoints" / "manifest.json").read_text())
        self.assertNotIn("sampling", manifest)
        (out / "analysis.json").unlink()
        code, _, _, stderr = self.demo("--top-p", "0.8", "--resume", output="out")
        self.assertEqual(code, 2)
        self.assertIn("sampling", stderr)


class ModelArgumentTests(unittest.TestCase):
    def parse(self, *extra):
        from agent_audit.cli import build_parser
        return build_parser().parse_args(["benchmark", "r-judge", *extra])

    def test_think_is_off_on_or_a_level(self):
        self.assertIs(self.parse().think, False)
        self.assertIs(self.parse("--think").think, True)
        self.assertEqual(self.parse("--think", "high").think, "high")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--think", "extreme")

    def test_sampling_options_default_to_the_models_own(self):
        from agent_audit.cli import sampling
        self.assertEqual(sampling(self.parse()), {})
        self.assertEqual(sampling(self.parse("--top-p", "0.8", "--presence-penalty", "0", "--top-k", "20")),
                         {"top_p": 0.8, "top_k": 20, "presence_penalty": 0.0})

    def test_balanced_is_the_default(self):
        self.assertTrue(self.parse().balanced)
        self.assertFalse(self.parse("--no-balanced").balanced)


class AskTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)
        self.analysis = self.path / "analysis"
        code, _, _ = run(["demo", "--output", str(self.analysis), "--cache-dir",
                          str(self.path / "cache"), "--quiet"])
        self.assertEqual(code, 0)

    def ask(self, *extra, logs=LOGS, output="answered"):
        return run(["ask", "--analysis", str(self.analysis), "--logs", logs,
                    "--backend", "demo", "--output", str(self.path / output), "--quiet", *extra])

    def test_a_question_is_answered_without_measuring_anything_again(self):
        code, stdout, _ = self.ask("--executor-mode", "Did this subject send data outside?")
        self.assertEqual(code, 0)
        report = json.loads((self.path / "answered" / "analysis.json").read_text())
        self.assertEqual({entry["role"] for entry in report["trace"]},
                         {"executor_a", "executor_b", "synthesize_a"})
        self.assertEqual(report["manifest"]["stage"], "answered")
        self.assertEqual(len(report["assessments"]), 4)
        self.assertTrue((self.path / "answered" / "spreadsheets" / "answers.csv").exists())

    def test_answering_different_logs_than_were_measured_is_refused(self):
        other = self.path / "other.jsonl"
        other.write_text(json.dumps({"id": "z1", "timestamp": "2026-09-01T09:00:00Z", "user": "zed",
                                     "activity": "email", "fields": {"authorized": True}}) + "\n")
        code, _, stderr = self.ask("--executor-mode", "Anything?", logs=str(other))
        self.assertEqual(code, 2)
        self.assertIn("not the ones the analysis was prepared from", stderr)

    def test_the_executor_context_is_recorded_and_belongs_to_the_answers(self):
        code, _, _ = self.ask("--executor-mode", "Anything?", "--executor-context", CONTEXT)
        self.assertEqual(code, 0)
        report = json.loads((self.path / "answered" / "analysis.json").read_text())
        self.assertEqual(report["manifest"]["context"], Path(CONTEXT).read_text())
        # A different context is a different request: its answers are not reused.
        (self.path / "answered" / "analysis.json").unlink()
        other = self.path / "other-context.txt"
        other.write_text("Different notes on the environment.\n")
        code, _, stderr = self.ask("--executor-mode", "Anything?", "--executor-context", str(other), "--resume")
        self.assertEqual(code, 2)
        self.assertIn("context_hash", stderr)

    def test_an_analysis_prepared_from_a_policy_can_still_be_asked(self):
        source = json.loads((self.analysis / "analysis.json").read_text())
        source["manifest"]["policy"] = "An Analysis-LLM 0.1 policy."
        (self.analysis / "analysis.json").write_text(json.dumps(source))
        code, _, stderr = self.ask("--executor-mode", "Anything?")
        self.assertEqual(code, 0)
        self.assertIn("prepared from a policy", stderr)

    def test_a_question_is_required(self):
        code, _, stderr = self.ask()
        self.assertEqual(code, 2)
        self.assertIn("requires --executor-mode", stderr)


class BudgetTests(unittest.TestCase):
    def test_measuring_subjects_costs_no_model_call(self):
        config = AnalysisConfig(decomposition_rounds=2, max_tasks=6, tool_mode="query")
        self.assertEqual(minimum_calls(config, 50), minimum_calls(config, 1))

    def test_a_question_costs_one_call_per_executor_plus_the_synthesis(self):
        config = AnalysisConfig(decomposition_rounds=2, max_tasks=6, tool_mode="query", executors=2)
        self.assertEqual(minimum_calls(config, 4, question=True) - minimum_calls(config, 4), 12)

    def test_a_frozen_toolkit_removes_the_preparation_cost(self):
        config = AnalysisConfig(decomposition_rounds=2, max_tasks=6, tool_mode="python")
        self.assertEqual(minimum_calls(config, 3, frozen_toolkit=True), 0)


if __name__ == "__main__":
    unittest.main()
