"""The cloud job end to end on this machine: fake vLLM servers (the demo backend behind vLLM's API),
the router, the aux GPU walking through the bf16 and int4 models, the benchmark and the study side by
side, the status report, and the merge into the layout the summaries read. No GPU, no network."""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_audit.suite import SUITE, write_prepared

AGENT_AUDIT = Path(__file__).resolve().parent.parent
CLOUD = AGENT_AUDIT / "cloud"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(CLOUD))

OFFSET = 7300   # ports 15400.., 15500, 16300


def free(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) != 0


class RouterTests(unittest.TestCase):
    def test_sticky_by_session_and_by_model(self):
        import router
        backends = [router.Backend(f"http://127.0.0.1:{port}") for port in (1, 2, 3)]
        backends[0].models, backends[1].models, backends[2].models = {"a"}, {"a"}, {"b"}
        for backend in backends:
            backend.healthy = True
        table = object.__new__(router.Router)
        table.backends, table.lock = backends, __import__("threading").Lock()
        table.sessions = __import__("collections").OrderedDict()
        first = table.choose("a", "s1")
        second = table.choose("a", "s2")
        self.assertIsNot(first, second)                 # new sessions spread out
        self.assertIs(table.choose("a", "s1"), first)   # and stay put
        self.assertIs(table.choose("b", "s3"), backends[2])
        self.assertIsNone(table.choose("c", "s4"))
        first.healthy = False                           # a session whose server went away moves
        self.assertIs(table.choose("a", "s1"), second)

    def test_new_and_sticky_sessions_follow_load(self):
        import router
        backends = [router.Backend(f"http://127.0.0.1:{port}") for port in (1, 2)]
        for backend in backends:
            backend.models, backend.healthy = {"a"}, True
        table = object.__new__(router.Router)
        table.backends, table.lock = backends, __import__("threading").Lock()
        table.sessions = __import__("collections").OrderedDict()
        busy, late = backends
        busy.in_flight, late.sessions = 40, 500       # late joined after serving another model's sessions
        self.assertIs(table.choose("a", "new"), late)  # load, not the lifetime session count, decides
        table.sessions["old"] = busy
        busy.sessions += 1
        self.assertIs(table.choose("a", "old"), late)  # 40 in flight vs 1: the session moves
        self.assertIs(table.choose("a", "old"), late)  # and stays there
        late.in_flight = busy.in_flight = 10
        table.sessions["near"] = busy
        busy.sessions += 1
        self.assertIs(table.choose("a", "near"), busy)  # a small gap keeps the prefix cache


class LaunchTests(unittest.TestCase):
    """The launcher's pieces that need no vast.ai account: ssh calls, the key check, the jobs it plans."""

    def instance(self, run: Path):
        import launch
        return launch.Instance({"instance": 7, "dataset": "r-judge", "ssh_host": "h", "ssh_port": 22}, run)

    def test_start_detaches_and_ssh_closes_stdin_without_data(self):
        from unittest import mock
        import launch
        calls = []
        def fake_run(argv, **kwargs):
            calls.append((argv, kwargs))
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(launch.subprocess, "run", fake_run):
            instance = self.instance(Path(folder))
            instance.start()
            instance.ssh("cat > x", b"data")
        (start, start_kwargs), (write, write_kwargs) = calls
        command = start[-1]
        # The remote shell must return at once: start.sh forked off, not a backgrounded subshell of "&&".
        self.assertIn("setsid -f", command)
        self.assertNotIn("&&", command.split(";")[-1])
        self.assertIs(start_kwargs["stdin"], subprocess.DEVNULL)
        self.assertIsNone(start_kwargs["input"])
        self.assertIn("BatchMode=yes", start)
        self.assertEqual(write_kwargs["input"], b"data")
        self.assertIsNone(write_kwargs["stdin"])

    def test_start_failure_raises(self):
        from unittest import mock
        import launch
        failed = lambda argv, **kwargs: subprocess.CompletedProcess(argv, 255, b"", b"Permission denied")
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(launch.subprocess, "run", failed):
            with self.assertRaisesRegex(RuntimeError, "Permission denied"):
                self.instance(Path(folder)).start()

    def test_ssh_key_check_stops_before_renting(self):
        from unittest import mock
        import launch
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            (home / ".ssh").mkdir()
            (home / ".ssh" / "id_ed25519.pub").write_text("ssh-ed25519 AAAAmine me@mac\n")
            with mock.patch.object(launch.Path, "home", lambda: home):
                with mock.patch.object(launch, "vast", lambda *a, **k: [{"public_key": "ssh-ed25519 AAAAother x"}]):
                    with self.assertRaisesRegex(SystemExit, "nothing rented"):
                        launch.check_ssh_key()
                with mock.patch.object(launch, "vast", lambda *a, **k: []):
                    with self.assertRaises(SystemExit):
                        launch.check_ssh_key()
                with mock.patch.object(launch, "vast", lambda *a, **k: [{"public_key": "ssh-ed25519 AAAAmine other"}]):
                    launch.check_ssh_key()   # the same key under another comment is fine

    def test_hf_token_from_the_environment_or_the_cli_file(self):
        from unittest import mock
        import launch
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.dict(os.environ, {"HF_TOKEN": "", "HF_HOME": folder}):
                self.assertIsNone(launch.hf_token())
                (Path(folder) / "token").write_text("hf_file\n")
                self.assertEqual(launch.hf_token(), "hf_file")
            with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_env", "HF_HOME": folder}):
                self.assertEqual(launch.hf_token(), "hf_env")

    def test_split_jobs_and_speculative_decoding(self):
        import launch
        args = launch.parse(["run", "--split", "--gpus", "r-judge-benchmark=2,r-judge-ablations=4"])
        keys = launch.job_keys(["r-judge"], args.split)
        self.assertEqual([key for key, _, _ in keys], ["r-judge-benchmark", "r-judge-ablations"])
        counts = launch.gpu_counts(args, [key for key, _, _ in keys])
        bench = launch.job_for("r-judge", args, False, counts["r-judge-benchmark"], "benchmark")
        study = launch.job_for("r-judge", args, False, counts["r-judge-ablations"], "ablations")
        self.assertEqual((bench["main_gpus"], bench["aux_gpu"], bench["benchmark"], bench["ablations"]),
                         ([0, 1], None, True, False))
        self.assertEqual((study["main_gpus"], study["aux_gpu"], study["benchmark"], study["ablations"]),
                         ([0, 1, 2], 3, False, True))
        self.assertIn("--speculative-config", bench["vllm_args"])
        self.assertIn('"num_speculative_tokens": 2', bench["vllm_args"][-1])
        self.assertNotIn("--speculative-config", study["aux_vllm_args"])
        whole = launch.job_for("r-judge", launch.parse(["run", "--speculative", "0"]), False, 8)
        self.assertNotIn("--speculative-config", whole["vllm_args"])
        self.assertEqual((whole["benchmark"], whole["ablations"], whole["aux_gpu"]), (True, True, 7))

    def test_max_cost_stops_before_renting(self):
        import launch
        plan = [("r-judge", {"id": 1, "num_gpus": 2, "gpu_name": "A100", "dph_total": 30.0})]
        args = launch.parse(["run", "--yes", "--max-hours", "5", "--max-cost", "145"])
        with self.assertRaisesRegex(SystemExit, "over --max-cost"):
            launch.confirm(plan, 5, args)
        plan[0][1]["dph_total"] = 25.0
        launch.confirm(plan, 5, args)   # $125 under the cap: goes ahead (--yes)

    def test_cap_overrides_max_hours_for_one_instance(self):
        import launch
        from unittest import mock
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            states = {name: {"dataset": name, "key": name, "instance": i, "created_at": 0, "dph": 1.0,
                             "pilot": False, "started": True}
                      for i, name in enumerate(("r-judge", "tau-bench"))}
            launch.save(run, states)
            args = launch.parse(["watch", "--run", folder, "--max-hours", "5.5", "--cap", "r-judge=12",
                                 "--interval", "0"])
            destroyed = []
            hours = {"r-judge": 6.0, "tau-bench": 6.0}
            with mock.patch.object(launch.Instance, "status", lambda self: {"finished": None, "benchmark": {
                         "episodes": 0, "of": 50, "judged": 0}, "arms_done": 0, "arms": []}), \
                 mock.patch.object(launch.Instance, "hours", lambda self: hours[self.state["dataset"]]), \
                 mock.patch.object(launch.Instance, "spent", lambda self: 0.0), \
                 mock.patch.object(launch.Instance, "pull", lambda self: None), \
                 mock.patch.object(launch.Instance, "destroy", lambda self: (
                     destroyed.append(self.state["dataset"]), self.state.update(destroyed=True))), \
                 mock.patch.object(launch.time, "sleep", lambda s: hours.update({"r-judge": 13.0})), \
                 mock.patch.object(launch, "merge", lambda run: None):
                launch.watch(run, args)
            self.assertEqual(destroyed, ["tau-bench", "r-judge"])   # r-judge outlived 5.5 h until its own 12 h
            self.assertEqual(json.loads((run / "cloud.json").read_text())["r-judge"]["max_hours"], 12.0)

    def test_waits_for_gpus_then_rents_and_replaces_a_bad_instance(self):
        import launch
        from unittest import mock
        offers = {"now": []}
        created, destroyed, brought = [], [], []

        def fake_vast(*argv, raw=True, check=True):
            if argv[:2] == ("search", "offers"):
                return offers["now"]
            if argv[:2] == ("create", "instance"):
                created.append(int(argv[2]))
                return {"success": True, "new_contract": 100 + len(created)}
            raise AssertionError(argv)

        def ticks(seconds):
            # The first check finds nothing; then an 8-GPU machine appears.
            offers["now"] = [{"id": 5, "num_gpus": 8, "gpu_name": "A100 SXM4", "dph_total": 12.0}]

        def wait_ready(self):
            brought.append(self.id)
            if self.id == 101:
                raise RuntimeError("never reachable")   # the first machine is bad: destroyed, another rented
            self.state.update(ssh_host="h", ssh_port=22)

        with tempfile.TemporaryDirectory() as folder:
            prepared = Path(folder) / "prepared"
            (prepared / "trail-swe").mkdir(parents=True)
            (prepared / "trail-swe" / "manifest.json").write_text("{}")
            run = Path(folder) / "run"
            args = launch.parse(["run", "--datasets", "trail-swe", "--yes", "--run", str(run), "--interval", "0"])
            self.assertEqual(args.gpus, "r-judge=2,tau-bench=4,swe-agent=4,trail-swe=8")   # the paper's
            with mock.patch.object(launch, "PREPARED", prepared), \
                 mock.patch.object(launch, "vast", fake_vast), \
                 mock.patch.object(launch, "check_ssh_key", lambda: None), \
                 mock.patch.object(launch, "hf_token", lambda: "x"), \
                 mock.patch.object(launch.time, "sleep", ticks), \
                 mock.patch.object(launch.Instance, "wait_ready", wait_ready), \
                 mock.patch.object(launch.Instance, "upload", lambda self, job: None), \
                 mock.patch.object(launch.Instance, "start", lambda self: None), \
                 mock.patch.object(launch.Instance, "status", lambda self: {"finished": "DONE", "benchmark": {
                     "episodes": 31, "of": 50, "judged": 31}, "arms_done": 0, "arms": []}), \
                 mock.patch.object(launch.Instance, "pull", lambda self: True), \
                 mock.patch.object(launch.Instance, "destroy", lambda self: (
                     destroyed.append(self.id), self.state.update(destroyed="now"))), \
                 mock.patch.object(launch, "merge", lambda run: None):
                launch.launch(args, ["trail-swe"], False)
            state = json.loads((run / "cloud.json").read_text())["trail-swe"]
        self.assertEqual(created, [5, 5])           # rented once the offer appeared, then again after the bad one
        self.assertEqual(brought, [101, 102])
        self.assertEqual(destroyed, [101, 102])     # the bad one at once, the good one when DONE
        self.assertEqual((state["gpus"], state["job"]["main_gpus"], state["job"]["aux_gpu"]),
                         (8, [0, 1, 2, 3, 4, 5, 6], 7))
        self.assertEqual(state["setup_failures"], 1)

    def test_no_wait_stops_when_no_gpus_are_for_rent(self):
        import launch
        from unittest import mock
        with tempfile.TemporaryDirectory() as folder:
            prepared = Path(folder)
            (prepared / "r-judge").mkdir()
            (prepared / "r-judge" / "manifest.json").write_text("{}")
            args = launch.parse(["run", "--datasets", "r-judge", "--yes", "--wait-hours", "0"])
            with mock.patch.object(launch, "PREPARED", prepared), \
                 mock.patch.object(launch, "vast", lambda *a, **k: []), \
                 mock.patch.object(launch, "check_ssh_key", lambda: None), \
                 mock.patch.object(launch, "hf_token", lambda: "x"):
                with self.assertRaisesRegex(SystemExit, "nothing rented"):
                    launch.launch(args, ["r-judge"], False)

    def test_resume_from_copies_an_earlier_folder_up_before_start(self):
        import launch
        from unittest import mock
        with tempfile.TemporaryDirectory() as folder:
            earlier = Path(folder) / "swe-agent"
            (earlier / "benchmark").mkdir(parents=True)
            state = {"dataset": "swe-agent", "key": "swe-agent", "instance": 1, "ssh_host": "h", "ssh_port": 22}
            instance = launch.Instance(state, Path(folder))
            with mock.patch.object(launch.subprocess, "run",
                                   return_value=mock.Mock(returncode=0, stderr="")) as run:
                instance.push(earlier)
            command = run.call_args[0][0]
            self.assertEqual(command[0], "rsync")
            self.assertIn("logs/", command)                       # the new instance writes its own logs
            self.assertEqual(command[-2:], [str(earlier) + "/", f"root@h:{launch.REMOTE_RUN}/"])
            args = launch.parse(["run", "--datasets", "swe-agent", "--resume-from", f"swe-agent={folder}/none"])
            with self.assertRaisesRegex(SystemExit, "no benchmark/ or ablations/"):
                launch.launch(args, ["swe-agent"], False)

    def test_serve_drops_speculative_decoding_in_job_json(self):
        import job as job_module
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "job.json"
            saved = {"run": folder, "vllm_args": ["--a", "--speculative-config", "{}", "--b"], "aux_vllm_args": []}
            path.write_text(json.dumps(saved))
            loaded = job_module.load(path)
            self.assertTrue(job_module.drop_speculative(loaded))
            self.assertEqual(loaded["vllm_args"], ["--a", "--b"])
            self.assertEqual(json.loads(path.read_text())["vllm_args"], ["--a", "--b"])
            self.assertIn("speculative_dropped", json.loads(path.read_text()))
            self.assertFalse(job_module.drop_speculative(loaded))


@unittest.skipUnless(all(free(port) for port in (8100 + OFFSET, 8101 + OFFSET, 8200 + OFFSET, 9000 + OFFSET)),
                     "the dry run's ports are taken")
class DryRunTests(unittest.TestCase):
    DATASET = "r-judge"
    ARMS = ["replay", "query-tools", "one-decomposition-round", "q4-model", "bf16-model"]

    @classmethod
    def setUpClass(cls):
        import config
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        write_prepared(cls.DATASET, SUITE[cls.DATASET].convert(FIXTURES / cls.DATASET),
                       root / "prepared" / cls.DATASET)
        cls.run_dir = root / "instance"
        job = {"dataset": cls.DATASET, "run": str(cls.run_dir), "prepared": str(root / "prepared"),
               "main_gpus": [0, 1], "aux_gpu": 2, "vllm_args": [], "aux_vllm_args": [],
               "model_defaults": config.MODEL_DEFAULTS, "benchmark_temperature": 0, "sample_size": 4,
               "subset_size": 4, "arms": cls.ARMS, "benchmark": True, "tool_mode": "query"}
        cls.job_path = root / "job.json"
        cls.job_path.write_text(json.dumps(job))
        env = {**os.environ, "AGENT_AUDIT_FAKE_VLLM": "1", "AGENT_AUDIT_JOB_TICK": "0.5",
               "ABLATE_MODEL_POLL": "1", "AGENT_AUDIT_PORT_OFFSET": str(OFFSET)}
        # GPU numbers 0-2 here only pick ports; the aux "GPU" is 8100+2, so move it clear of the main ones.
        cls.serve = subprocess.Popen([sys.executable, str(CLOUD / "job.py"), "serve", "--job", str(cls.job_path)],
                                     env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     start_new_session=True)
        work = subprocess.run([sys.executable, str(CLOUD / "job.py"), "work", "--job", str(cls.job_path)],
                              env=env, capture_output=True, text=True, timeout=900)
        cls.work = work
        cls.status = json.loads(subprocess.run(
            [sys.executable, str(CLOUD / "job.py"), "status", "--job", str(cls.job_path)], env=env,
            capture_output=True, text=True, timeout=60).stdout)
        cls.router = json.loads(subprocess.run(
            ["curl", "-s", f"http://127.0.0.1:{9000 + OFFSET}/router"], capture_output=True, text=True).stdout)

    @classmethod
    def tearDownClass(cls):
        os.killpg(cls.serve.pid, signal.SIGTERM)
        cls.serve.wait(timeout=30)
        cls.folder.cleanup()

    def test_the_job_finishes_everything(self):
        logs = self.run_dir / "logs"
        self.assertEqual(self.work.returncode, 0, self.work.stderr[-3000:])
        self.assertTrue((logs / "DONE").exists(), (logs / "job.log").read_text()[-3000:])
        self.assertEqual(json.loads((logs / "DONE").read_text()), {"benchmark": 0, "ablations": 0})
        bench = self.run_dir / "benchmark" / self.DATASET
        self.assertTrue((bench / "baseline" / "baseline.json").exists())
        self.assertEqual(len(json.loads((bench / "analysis" / "analysis.json").read_text())["episodes"]), 4)
        for arm in ["baseline", *self.ARMS]:
            record = json.loads((self.run_dir / "ablations" / "arms" / arm / "arm.json").read_text())
            self.assertEqual(record["status"], "done", arm)

    def test_requests_went_through_the_vllm_backend_and_the_right_models(self):
        bench = self.run_dir / "benchmark" / self.DATASET / "analysis" / "episodes"
        report = json.loads(next(bench.glob("*/analysis.json")).read_text())
        self.assertEqual(report["usage"]["backend"], "vllm")
        self.assertEqual(report["usage"]["settings"]["model_defaults"], {"top_k": 20, "top_p": 0.95})
        self.assertEqual(report["manifest"]["local_model_provenance"]["runtime_version"], "fake-0")
        for arm, model in (("baseline", "qwen3.5-27b-fp8"), ("q4-model", "qwen3.5-27b-gptq-int4"),
                           ("bf16-model", "qwen3.5-27b-bf16")):
            folder = self.run_dir / "ablations" / "arms" / arm / self.DATASET / "analysis" / "episodes"
            episode = json.loads(next(folder.glob("*/analysis.json")).read_text())
            self.assertEqual(episode["usage"]["model"], model, arm)
        # Two main replicas shared the sessions; the aux one ended serving the main model.
        backends = {entry["url"]: entry for entry in self.router["backends"]}
        mains = [entry for url, entry in backends.items() if url.endswith(str(8200 + OFFSET)) is False]
        self.assertTrue(all(entry["served"] > 0 for entry in mains), self.router)
        job_log = (self.run_dir / "logs" / "job.log").read_text()
        self.assertIn("aux: serving qwen3.5-27b-bf16", job_log)
        self.assertIn("aux: serving qwen3.5-27b-gptq-int4", job_log)
        self.assertLess(job_log.index("serving qwen3.5-27b-bf16"), job_log.index("serving qwen3.5-27b-gptq-int4"))

    def test_status_and_metrics(self):
        self.assertEqual(self.status["finished"], "DONE")
        self.assertEqual(self.status["benchmark"]["episodes"], 4)
        self.assertEqual(self.status["arms_done"], len(self.ARMS) + 1)
        samples = (self.run_dir / "logs" / "metrics.jsonl").read_text().splitlines()
        self.assertGreater(json.loads(samples[-1])["generation_tokens"], 0)

    def test_pilot_estimate_runs_on_the_results(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "cloud-pilot-test"
            shutil.copytree(self.run_dir, run / self.DATASET)
            result = subprocess.run([sys.executable, str(CLOUD / "estimate.py"), str(run)], capture_output=True,
                                    text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        for text in ("throughput per GPU", "longest dependent chain", "trail-swe", "all four"):
            self.assertIn(text, result.stdout)

    def test_merge_builds_the_summary_layout(self):
        import launch
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "cloud-test"
            shutil.copytree(self.run_dir, run / self.DATASET)
            launch.merge(run)
            self.assertTrue((run / "benchmark" / "summary.md").exists())
            summary = json.loads((run / "ablations" / "summary.json").read_text())
            rows = {row["row"]: row for row in summary["rows"]}
            for arm in ["baseline", *self.ARMS]:
                self.assertTrue(rows[arm]["done"], arm)
                self.assertEqual(rows[arm]["n"], 4, arm)
            self.assertTrue(any(name.startswith(f"reference: {run.name}") for name in rows), list(rows))
            merged = json.loads((run / "ablations" / "arms" / "baseline" / "arm.json").read_text())
            self.assertEqual(list(merged["datasets"]), [self.DATASET])

    def test_merge_joins_a_split_dataset(self):
        import launch
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "cloud-test"
            shutil.copytree(self.run_dir, run / f"{self.DATASET}-benchmark", ignore=shutil.ignore_patterns("ablations"))
            shutil.copytree(self.run_dir, run / f"{self.DATASET}-ablations", ignore=shutil.ignore_patterns("benchmark"))
            launch.merge(run)
            self.assertTrue((run / "benchmark" / self.DATASET / "score.json").exists())
            rows = {row["row"]: row for row in json.loads((run / "ablations" / "summary.json").read_text())["rows"]}
            self.assertTrue(rows["baseline"]["done"])
            merged = json.loads((run / "ablations" / "arms" / "baseline" / "arm.json").read_text())
            self.assertEqual((merged["status"], merged["instances"]), ("done", [f"{self.DATASET}-ablations"]))


if __name__ == "__main__":
    unittest.main()
