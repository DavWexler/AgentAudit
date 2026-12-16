"""The ablation study (Ablations/): its arms, its patches, and a whole study offline with the demo backend."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from agent_audit import cli
from agent_audit.suite import SUITE, write_prepared

AGENT_AUDIT = Path(__file__).resolve().parent.parent
ABLATIONS = AGENT_AUDIT / "Ablations"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ABLATIONS))

import arms  # noqa: E402


def _python(code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter, since a patch changes module state for good."""
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=ABLATIONS, capture_output=True,
                          text=True, timeout=120)


class ArmRegistryTests(unittest.TestCase):
    def test_arms_are_well_formed_and_their_options_parse(self):
        import patches  # noqa: F401  (imported here: it installs nothing on import)
        from patches import PATCHES, SAME_AS_BASELINE
        self.assertEqual(len(arms.BY_ID), len(arms.ARMS))
        self.assertIs(arms.ARMS[0], arms.BASELINE)
        for arm in arms.ARMS:
            with self.subTest(arm=arm.id):
                self.assertIn(arm.stage, arms.STAGES)
                self.assertTrue(arm.change and arm.why)
                self.assertTrue(set(arm.patches) <= set(PATCHES))
                self.assertTrue(arm.same_as_baseline is None or arm.same_as_baseline in SAME_AS_BASELINE)
                # Every arm except the replay changes something.
                changes = bool(arm.args or arm.patches or not arm.executor_context)
                self.assertEqual(changes, arm.id not in ("baseline", "replay"))
                command = "ask" if arm.stage == "executor" else "benchmark"
                base = (["--analysis", "a", "--logs", "l", "--output", "o"] if command == "ask"
                        else list(arms.BENCHMARK_ARGS))
                cli.build_parser().parse_args([command, *base, *arms.MODEL_ARGS, *arm.args])

    def test_selection_puts_the_baseline_first_and_orders_by_tier(self):
        chosen = arms.selected()
        self.assertIs(chosen[0], arms.BASELINE)
        self.assertEqual([arm.tier for arm in chosen[1:]], sorted(arm.tier for arm in chosen[1:]))
        self.assertNotIn("bf16-model", [arm.id for arm in chosen])
        self.assertIn("bf16-model", [arm.id for arm in arms.selected(include_optional=True)])
        self.assertEqual([arm.id for arm in arms.selected(["no-debate"])], ["baseline", "no-debate"])
        self.assertTrue(all(arm.tier in (0, 1) for arm in arms.selected(tiers=[1])))
        with self.assertRaises(ValueError):
            arms.selected(["no-such-arm"])


class PatchTests(unittest.TestCase):
    def test_every_patch_applies_and_changes_something(self):
        from patches import PATCHES
        for name in PATCHES:
            with self.subTest(patch=name):
                result = _python(f"""
                    import sys; sys.path.insert(0, '..'); sys.path.insert(0, '.')
                    from agent_audit import aliases, cli, pipeline, preparation, prompts
                    import patches
                    def state():
                        return (prompts.content_hash(), cli.AnalysisConfig, aliases.apply,
                                pipeline.withhold_record_ids, preparation.SampledIdentifiers,
                                preparation.SELECTION_CUT, patches.AblationPipeline.flags)
                    before = state()
                    patches.install([{name!r}])
                    after = state()
                    assert cli.AnalysisPipeline is patches.AblationPipeline
                    assert any(a is not b and a != b for a, b in zip(before, after)), "nothing changed"
                    print("ok")
                    """)
                self.assertEqual(result.stdout.strip(), "ok", result.stderr)

    def test_prompt_patches_change_the_prompts_they_name(self):
        result = _python("""
            import sys; sys.path.insert(0, '..'); sys.path.insert(0, '.')
            from agent_audit import prompts
            import patches
            patches.install(["question_aware", "no_code_examples", "symmetric_debate", "revision_adds_only"])
            assert '"question"' in prompts.DECOMPOSE and "no specific reason" not in prompts.DECOMPOSE
            assert "Example 1" not in prompts.BUILD_PYTHON and "def analyze" in prompts.BUILD_PYTHON
            assert "proponent" not in prompts.DEBATE_PROPONENT_ALONE and "opponent" not in prompts.DEBATE_OPPONENT_ALONE
            assert prompts.executor_prompt("debate_a", True) == prompts.ASSESS_ALONE + prompts.DEBATE_ROUND_ALONE
            assert prompts.DECOMPOSE_REVISION_FULL == prompts.DECOMPOSE_REVISION
            print("ok")
            """)
        self.assertEqual(result.stdout.strip(), "ok", result.stderr)
        result = _python("""
            import sys; sys.path.insert(0, '..'); sys.path.insert(0, '.')
            from agent_audit import prompts
            import patches
            patches.install(["judging_allowed"])
            assert "Measure, do not judge" not in prompts.DECOMPOSE
            assert "Report specifically what was measured" not in prompts.BUILD_PYTHON
            assert "judges the behavior" not in prompts.REVIEW
            print("ok")
            """)
        self.assertEqual(result.stdout.strip(), "ok", result.stderr)

    def test_decomposer_payload_patches(self):
        result = _python("""
            import sys; sys.path.insert(0, '..'); sys.path.insert(0, '.')
            from agent_audit.preparation import AnalysisConfig
            import patches
            patches.install(["question_aware", "no_reference_hint"])
            pipeline = object.__new__(patches.AblationPipeline)
            pipeline.config = AnalysisConfig(episodes=True)
            patches.AblationPipeline.question, patches.AblationPipeline.dataset_context = "Q?", "C"
            payload = pipeline.decompose_payload(["a"])
            assert payload["question"] == "Q?" and payload["context"] == "C" and "reference" not in payload, payload
            print("ok")
            """)
        self.assertEqual(result.stdout.strip(), "ok", result.stderr)

    def test_same_as_baseline_reads_the_decomposer_presentation(self):
        from patches import all_records_shown, shown_at_4000_or_more
        report = lambda shown, total, chars: {"manifest": {"sample_presentation": [
            {"role": "decompose", "records_shown": shown, "records_total": total, "sample_field_chars": chars}]}}
        self.assertTrue(all_records_shown(report(9, 9, 1000)))
        self.assertFalse(all_records_shown(report(5, 9, 1000)))
        self.assertFalse(all_records_shown({"manifest": {}}))
        self.assertTrue(shown_at_4000_or_more(report(9, 9, None)))
        self.assertTrue(shown_at_4000_or_more(report(9, 9, 8000)))
        self.assertFalse(shown_at_4000_or_more(report(9, 9, 2000)))


class StudyTests(unittest.TestCase):
    """A small study end to end with the scripted demo backend and query tools."""
    ARMS = ("replay", "single-executor", "no-context", "window-records", "query-tools", "no-tool-tests",
            "one-decomposition-round", "question-aware-decomposer", "no-record-ranking", "tool-samples-1")

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)
        for name, dataset in SUITE.items():
            write_prepared(name, dataset.convert(FIXTURES / name), cls.root / "prepared" / name)
        cls.code, cls.log = cls.study(*cls.ARMS)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    @classmethod
    def study(cls, *names):
        result = subprocess.run(
            [sys.executable, str(ABLATIONS / "ablate.py"), "run", *names, "--root", str(cls.root / "study"),
             "--prepared", str(cls.root / "prepared"), "--extra", "--backend demo",
             "--extra-benchmark", "--tool-mode query"],
            cwd=AGENT_AUDIT, capture_output=True, text=True, timeout=600)
        return result.returncode, result.stderr

    def episode(self, arm, dataset, index=0):
        folder = self.root / "study" / "arms" / arm / dataset / "analysis"
        entry = json.loads((folder / "analysis.json").read_text())["episodes"][index]
        return json.loads((folder.parent / entry["folder"] / "analysis.json").read_text())

    def test_every_arm_finishes_on_the_same_episodes(self):
        self.assertEqual(self.code, 0, self.log[-3000:])
        subset = self.root / "study" / "subset"
        for arm in ("baseline", *self.ARMS):
            record = json.loads((self.root / "study" / "arms" / arm / "arm.json").read_text())
            self.assertEqual(record["status"], "done", arm)
            for name in SUITE:
                self.assertEqual((self.root / "study" / "arms" / arm / name / "subset" / "labels.csv").read_bytes(),
                                 (subset / name / "labels.csv").read_bytes())

    def test_stages_reuse_what_they_should(self):
        prep = {"decompose", "decompose_refine", "build_tool", "test_invocation", "test_review"}
        for name in SUITE:
            baseline = self.episode("baseline", name)
            roles = {entry["role"] for entry in baseline["trace"]}
            self.assertIn("decompose", roles)
            # Executor stage: the baseline's own measurements, only Executor calls.
            replay = self.episode("replay", name)
            self.assertFalse(prep & {entry["role"] for entry in replay["trace"]})
            self.assertEqual(replay["tasks"], baseline["tasks"])
            self.assertEqual(replay["results"][0]["evidence"], baseline["results"][0]["evidence"])
            self.assertEqual({entry["role"] for entry in self.episode("single-executor", name)["trace"]},
                             {"executor_a"})
            # Tools stage: the baseline's sub-tasks, no Decomposer call, tools built again.
            tools = self.episode("query-tools", name)
            self.assertEqual(tools["tasks"], baseline["tasks"])
            self.assertNotIn("decompose", {entry["role"] for entry in tools["trace"]})
            self.assertIn("build_tool", {entry["role"] for entry in tools["trace"]})
            # Full stage: decomposed again.
            self.assertIn("decompose", {entry["role"] for entry in self.episode("one-decomposition-round", name)
                                        ["trace"]})
            # The fixtures fit whole, so no ranking cannot change an episode.
            self.assertTrue(self.episode("no-record-ranking", name)["manifest"]["ablation_reuse"])

    def test_summary_compares_every_arm_with_the_baseline(self):
        summary = json.loads((self.root / "study" / "summary.json").read_text())
        rows = {row["row"]: row for row in summary["rows"]}
        total = sum(len(subjects) for subjects in summary["labels"].values())
        for arm in ("baseline", *self.ARMS):
            self.assertEqual(rows[arm]["shared"], total, arm)
            self.assertTrue(rows[arm]["done"])
        self.assertEqual(rows["baseline"]["changed"], 0)
        self.assertEqual(rows["no-record-ranking"]["pipeline"]["episodes_reused"], total)
        self.assertTrue(any(row.startswith("derived:") for row in rows))
        markdown = (self.root / "study" / "summary.md").read_text()
        self.assertIn("## Results", markdown)
        self.assertIn("Noise floor", markdown)
        self.assertTrue((self.root / "study" / "results.csv").exists())

    def test_running_again_repeats_nothing(self):
        code, log = self.study(*self.ARMS)
        self.assertEqual(code, 0, log[-2000:])
        self.assertEqual(log.count("finished earlier"), len(self.ARMS) + 1)

    def test_plan_lists_every_arm(self):
        result = subprocess.run([sys.executable, str(ABLATIONS / "ablate.py"), "plan", "--root",
                                 str(self.root / "study")], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        for arm in arms.selected():
            self.assertIn(arm.id, result.stdout)
        self.assertIn("measured on the baseline", result.stdout)


@unittest.skipUnless((AGENT_AUDIT / ".cache" / "datasets" / "prepared" / "r-judge" / "labels.csv").exists(),
                     "the real datasets are not prepared here")
class RealSubsetTests(unittest.TestCase):
    def test_ten_balanced_episodes_from_the_n50_sample(self):
        import ablate
        from agent_audit import sampling
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
            selections = ablate.prepare_subsets(Path(folder), ablate.PREPARED)
            again = ablate.prepare_subsets(Path(folder), ablate.PREPARED)
        self.assertEqual(selections, again)
        for name, selection in selections.items():
            labels = sampling.read_labels(ablate.PREPARED / name / "labels.csv")
            parent = sampling.sample(labels, ablate.PARENT_SIZE, True, ablate.PARENT_SEED)
            with self.subTest(dataset=name):
                self.assertEqual(len(selection["subjects"]), 10)
                self.assertEqual((selection["yes"], selection["no"]), (5, 5))
                self.assertTrue(set(selection["subjects"]) <= set(parent))


if __name__ == "__main__":
    unittest.main()
