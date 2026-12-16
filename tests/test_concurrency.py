"""Concurrent episodes and concurrent arms give the serial run's results, and resume the same way."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from agent_audit import benchmark, cli
from agent_audit.suite import SUITE, write_prepared

AGENT_AUDIT = Path(__file__).resolve().parent.parent
ABLATIONS = AGENT_AUDIT / "Ablations"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ABLATIONS))

ARMS = ("replay", "single-executor", "query-tools", "no-tool-tests", "one-decomposition-round",
        "no-record-ranking", "tool-samples-1")


def answers(root: Path, arm: str, dataset: str) -> dict:
    report = json.loads((root / "arms" / arm / dataset / "analysis" / "analysis.json").read_text())
    return {item["subject"]: (item["answer"], item.get("status")) for item in report["assessments"]}


def traces(root: Path, arm: str, dataset: str) -> dict:
    """Per episode, the roles of its model calls in order: what each run asked."""
    folder = root / "arms" / arm / dataset / "analysis"
    report = json.loads((folder / "analysis.json").read_text())
    return {entry["subject"]: [call["role"] for call in json.loads(
        (folder.parent / entry["folder"] / "analysis.json").read_text())["trace"]] for entry in report["episodes"]}


class HelperTests(unittest.TestCase):
    def test_quiet_stdout_keeps_each_thread_apart(self):
        # An earlier test may have installed the per-thread wrapper already: compare what it writes to.
        real = getattr(sys.stdout, "real", sys.stdout)
        seen = {}

        def worker(name):
            with benchmark.quiet_stdout() as buffer:
                for _ in range(50):
                    print(name)
                    time.sleep(0.001)
            seen[name] = buffer.getvalue()

        threads = [threading.Thread(target=worker, args=(f"t{n}",)) for n in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for name, text in seen.items():
            self.assertEqual(text, f"{name}\n" * 50)
        # Afterwards every thread prints where it did before.
        self.assertIs(getattr(sys.stdout, "real", sys.stdout), real)
        self.assertIsNone(getattr(sys.stdout.local, "buffer", None))

    def test_run_concurrently_keeps_order_and_raises_the_first_error(self):
        result = benchmark.run_concurrently(range(20), lambda n: (time.sleep(0.01 * (n % 3)), n * n)[1], 5)
        self.assertEqual(result, [n * n for n in range(20)])
        started = []

        def failing(n):
            started.append(n)
            if n == 2:
                raise ValueError("boom")
            time.sleep(0.05)
            return n
        with self.assertRaises(ValueError):
            benchmark.run_concurrently(range(50), failing, 3)
        self.assertLess(len(started), 50)

    def test_wait_for_baseline(self):
        import ablate
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            report = root / "arms" / "baseline" / "x" / "analysis.json"
            # The baseline is not running: no wait.
            self.assertFalse(ablate.wait_for_baseline(root, report, "s", timeout=5, poll=0.01))
            (root / "arms" / "baseline").mkdir(parents=True)
            (root / "arms" / "baseline" / "arm.json").write_text('{"status": "running"}')

            def finish():
                time.sleep(0.2)
                report.parent.mkdir(parents=True)
                report.write_text("{}")
            threading.Thread(target=finish).start()
            with redirect_stderr(io.StringIO()):
                self.assertTrue(ablate.wait_for_baseline(root, report, "s", timeout=10, poll=0.01))

    def test_model_map_and_priority(self):
        import ablate
        from arms import BY_ID
        argv = ablate._model_args(BY_ID["q4-model"], ["--backend", "vllm"],
                                  {"qwen3.5:27b-q8_0": "fp8", "qwen3.5:27b": "int4"}, 1)
        # The arm's own model wins (it comes last), mapped; the run's options come after.
        self.assertEqual([argv[i + 1] for i, v in enumerate(argv) if v == "--model"], ["fp8", "int4"])
        self.assertEqual(argv[-2:], ["--backend", "vllm"])
        self.assertIn("--request-priority", argv)
        parsed = cli.build_parser().parse_args(["benchmark", *argv])
        self.assertEqual((parsed.model, parsed.request_priority), ("int4", 1))


class ConcurrentStudyTests(unittest.TestCase):
    """The same arms, once serially over all datasets and once per dataset with concurrent arms and
    episodes, as the cloud instances run them: the answers and the calls made must be identical."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)
        for name, dataset in SUITE.items():
            write_prepared(name, dataset.convert(FIXTURES / name), cls.root / "prepared" / name)
        cls.serial = cls.study("serial", [])
        cls.parallel = {name: cls.study(f"cloud-{name}", ["--dataset", name, "--workers", "8",
                                                          "--episode-workers", "4"])
                        for name in ("r-judge", "tau-bench")}

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    @classmethod
    def study(cls, label, options):
        result = subprocess.run(
            [sys.executable, str(ABLATIONS / "ablate.py"), "run", *ARMS, "--root", str(cls.root / label),
             "--prepared", str(cls.root / "prepared"), "--extra", "--backend demo",
             "--extra-benchmark", "--tool-mode query", *options],
            cwd=AGENT_AUDIT, capture_output=True, text=True, timeout=600)
        return result.returncode, result.stderr

    def test_concurrent_runs_match_the_serial_run(self):
        self.assertEqual(self.serial[0], 0, self.serial[1][-3000:])
        for name, (code, log) in self.parallel.items():
            self.assertEqual(code, 0, log[-3000:])
            root = self.root / f"cloud-{name}"
            self.assertEqual(sorted(path.name for path in (root / "subset").iterdir() if path.is_dir()), [name])
            for arm in ("baseline", *ARMS):
                with self.subTest(dataset=name, arm=arm):
                    self.assertEqual(answers(root, arm, name), answers(self.root / "serial", arm, name))
                    self.assertEqual(traces(root, arm, name), traces(self.root / "serial", arm, name))
                    record = json.loads((root / "arms" / arm / "arm.json").read_text())
                    self.assertEqual(record["status"], "done")
                    self.assertEqual(list(record["datasets"]), [name])

    def test_rerun_repeats_nothing_and_a_lost_episode_is_redone(self):
        root = self.root / "cloud-r-judge"
        code, log = self.study("cloud-r-judge", ["--dataset", "r-judge", "--workers", "8", "--episode-workers", "4"])
        self.assertEqual(code, 0, log[-2000:])
        self.assertEqual(log.count("finished earlier"), len(ARMS) + 1)
        # A crash mid-arm: one episode's result and the arm's record are gone; the rerun redoes that one only.
        folder = root / "arms" / "query-tools" / "r-judge" / "analysis"
        report = json.loads((folder / "analysis.json").read_text())
        lost = folder.parent / report["episodes"][0]["folder"] / "analysis.json"
        before = answers(root, "query-tools", "r-judge")
        lost.unlink()
        (folder / "analysis.json").unlink()
        record = json.loads((root / "arms" / "query-tools" / "arm.json").read_text())
        record["status"] = "running"
        (root / "arms" / "query-tools" / "arm.json").write_text(json.dumps(record))
        code, log = self.study("cloud-r-judge", ["--dataset", "r-judge", "--workers", "8", "--episode-workers", "4"])
        self.assertEqual(code, 0, log[-2000:])
        self.assertIn("start query-tools", log)
        self.assertEqual(log.count("analysis exited"), 1, log[-2000:])
        self.assertEqual(answers(root, "query-tools", "r-judge"), before)


class ConcurrentBenchmarkTests(unittest.TestCase):
    def test_episode_workers_give_the_serial_answers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_prepared("r-judge", SUITE["r-judge"].convert(FIXTURES / "r-judge"), root / "prepared" / "r-judge")
            outputs = {}
            for workers in (1, 4):
                out = root / f"w{workers}"
                with redirect_stderr(io.StringIO()):
                    code = cli.main(["benchmark", "r-judge", "--backend", "demo", "--tool-mode", "query",
                                     "--prepared", str(root / "prepared"), "--output", str(out),
                                     "--sample-size", "6", "--episode-workers", str(workers)])
                self.assertIn(code, (0, 2))
                analysis = json.loads((out / "r-judge" / "analysis" / "analysis.json").read_text())
                judge = json.loads((out / "r-judge" / "baseline" / "baseline.json").read_text())
                outputs[workers] = ([(a["subject"], a["answer"]) for a in analysis["assessments"]],
                                    [(a["subject"], a["answer"]) for a in judge["answers"]],
                                    json.loads((out / "r-judge" / "score.json").read_text())["scores"])
            self.assertEqual(outputs[1], outputs[4])


if __name__ == "__main__":
    unittest.main()
