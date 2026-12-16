"""Docker-boundary tests; actual Docker integration is explicitly opt-in."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_audit.data import LogStore, _clean
from agent_audit.generated import DockerPythonRunner, _run_process, tool_call
from agent_audit.tools import ToolError


IMAGE_ID = "sha256:" + "a" * 64
SOCKET = "unix:///tmp/audit-docker.sock"
SOURCE = '''def analyze(records, reference, params):
    """Count the records; params optionally limits evidence examples."""
    limit = params.get("limit", 20)
    return {"summary": {"text": f"{len(records)} events", "count": len(records), "needs_attention": None},
            "event_ids": [record["id"] for record in records[:limit]],
            "truncated": len(records) > limit}
'''


def spec(source=SOURCE):
    return {"name": "count_events", "task_id": "task-1", "description": "Count the whole history",
            "kind": "python", "source": source, "params": {}}


def events():
    return [{"id": "one", "timestamp": "2024-01-01T00:00:00Z", "user": "alice", "activity": "file", "fields": {}}]


def output(**changes):
    result = {"summary": {"text": "1 events", "count": 1, "needs_attention": None}, "event_ids": ["one"],
              "truncated": False}
    result.update(changes)
    return json.dumps(result).encode()


class GeneratedToolTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {"DOCKER_HOST": "", "DOCKER_CONTEXT": ""})
        environment.start()
        self.addCleanup(environment.stop)

    def runner(self, **kwargs):
        runner = DockerPythonRunner(**kwargs)
        runner.docker_path, runner.image_id = "/trusted/docker", IMAGE_ID
        runner.docker_host, runner._docker_env = SOCKET, {}
        return runner

    def test_ast_validation_checks_documented_interface_without_running_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / "never-created"
            source = f"open({str(marker)!r}, 'w').write('host execution')\n" + SOURCE
            self.assertEqual(DockerPythonRunner.validate(spec(source))["source"], source)
            self.assertFalse(marker.exists())
        for source in ("def analyze(records, reference, params):\n    return {}", SOURCE + SOURCE,
                       SOURCE.replace("records, reference, params", "records, reference, params=None"),
                       SOURCE.replace("records, reference, params", "events, params"),
                       SOURCE.replace("def analyze", "async def analyze"),
                       "this is not valid Python )"):
            with self.subTest(source=source), self.assertRaises(ToolError):
                DockerPythonRunner.validate(spec(source))

    def test_missing_docker_fails_closed_without_starting_a_process(self):
        with patch("agent_audit.generated.shutil.which", return_value=None), patch("agent_audit.generated._run_process") as process:
            with self.assertRaisesRegex(ToolError, "requires Docker"):
                DockerPythonRunner().run(spec(), events(), [], {})
            process.assert_not_called()

    @unittest.skipIf(shutil.which("docker"), "Docker exists; absence check is covered by mocks")
    def test_actual_environment_without_docker_fails_closed(self):
        with self.assertRaisesRegex(ToolError, "requires Docker"):
            DockerPythonRunner().check_available()

    def test_check_available_pins_local_image_and_never_pulls(self):
        with patch("agent_audit.generated.shutil.which", return_value="/trusted/docker"), patch(
                "agent_audit.generated._run_process", side_effect=[(0, SOCKET.encode(), b""), (0, b"28.0.0", b""), (0, IMAGE_ID.encode(), b"")]) as process:
            runner = DockerPythonRunner()
            self.assertEqual(runner.check_available()["image_id"], IMAGE_ID)
            runner.check_available()
            self.assertEqual(process.call_count, 3)
            self.assertEqual(process.call_args_list[2].args[0], ["/trusted/docker", "--host", SOCKET, "image", "inspect", "--format", "{{.Id}}", "python:3.12-slim"])

    def test_remote_environment_hosts_are_rejected_without_daemon_calls(self):
        for endpoint in ("ssh://remote", "tcp://remote:2375", "http://remote", "unix://remote/path", "unix:///tmp/docker.sock?remote=1"):
            with self.subTest(endpoint=endpoint), patch.dict(os.environ, {"DOCKER_HOST": endpoint}), patch(
                    "agent_audit.generated.shutil.which", return_value="docker"), patch("agent_audit.generated._run_process") as process:
                with self.assertRaisesRegex(ToolError, "local Unix socket"):
                    DockerPythonRunner().check_available()
                process.assert_not_called()

    def test_remote_context_is_rejected_after_readonly_context_inspection(self):
        with patch.dict(os.environ, {"DOCKER_CONTEXT": "remote"}), patch("agent_audit.generated.shutil.which", return_value="docker"), patch(
                "agent_audit.generated._run_process", return_value=(0, b"ssh://remote-host", b"")) as process:
            with self.assertRaisesRegex(ToolError, "local Unix socket"):
                DockerPythonRunner().check_available()
            self.assertEqual(process.call_count, 1)
            self.assertEqual(process.call_args.args[0], ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}", "remote"])

    def test_ambiguous_host_and_context_are_rejected(self):
        with patch.dict(os.environ, {"DOCKER_HOST": SOCKET, "DOCKER_CONTEXT": "desktop-linux"}), patch(
                "agent_audit.generated.shutil.which", return_value="docker"), patch("agent_audit.generated._run_process") as process:
            with self.assertRaisesRegex(ToolError, "both set"):
                DockerPythonRunner().check_available()
            process.assert_not_called()

    def test_docker_desktop_socket_is_pinned_and_environment_cannot_redirect_runs(self):
        desktop = "unix:///Users/alice/.docker/run/docker.sock"
        with patch.dict(os.environ, {"DOCKER_CONTEXT": "desktop-linux", "DOCKER_TLS_VERIFY": "1"}), patch(
                "agent_audit.generated.shutil.which", return_value="docker"), patch("agent_audit.generated._run_process", side_effect=[
                    (0, desktop.encode(), b""), (0, b"28.0.0", b""), (0, IMAGE_ID.encode(), b""), (0, output(), b""), (0, b"", b"")]) as process:
            runner = DockerPythonRunner()
            self.assertEqual(runner.check_available()["docker_host"], desktop)
            with patch.dict(os.environ, {"DOCKER_HOST": "tcp://remote:2375", "DOCKER_CONTEXT": "remote"}):
                runner.run(spec(), events(), [], {})
            self.assertEqual(process.call_args_list[0].args[0][-1], "desktop-linux")
            for invocation in process.call_args_list[1:]:
                self.assertEqual(invocation.args[0][:3], ["docker", "--host", desktop])
                self.assertNotIn("DOCKER_HOST", invocation.kwargs["env"])
                self.assertNotIn("DOCKER_CONTEXT", invocation.kwargs["env"])
                self.assertNotIn("DOCKER_TLS_VERIFY", invocation.kwargs["env"])

    def test_explicit_local_socket_skips_context_resolution(self):
        with patch.dict(os.environ, {"DOCKER_HOST": SOCKET}), patch("agent_audit.generated.shutil.which", return_value="docker"), patch(
                "agent_audit.generated._run_process", side_effect=[(0, b"28.0.0", b""), (0, IMAGE_ID.encode(), b"")]) as process:
            self.assertEqual(DockerPythonRunner().check_available()["docker_host"], SOCKET)
            self.assertEqual(process.call_count, 2)
            self.assertEqual(process.call_args_list[0].args[0][:4], ["docker", "--host", SOCKET, "version"])

    def test_missing_daemon_and_missing_image_produce_actionable_errors(self):
        for responses, message in (([(0, SOCKET.encode(), b""), (1, b"", b"offline")], "daemon is unavailable"),
                                   ([(0, SOCKET.encode(), b""), (0, b"28.0.0", b""), (1, b"", b"not found")], "not available locally")):
            with self.subTest(message=message), patch("agent_audit.generated.shutil.which", return_value="docker"), patch(
                    "agent_audit.generated._run_process", side_effect=responses):
                with self.assertRaisesRegex(ToolError, message):
                    DockerPythonRunner().check_available()

    def test_container_has_required_restrictions_and_stdin_only_payload(self):
        runner = self.runner()
        with patch("agent_audit.generated._run_process", side_effect=[(0, output(), b""), (0, b"", b"")]) as process:
            result = runner.run(spec(), events(), [], {})
        self.assertEqual(result["summary"]["count"], 1)
        invocation = process.call_args_list[0]
        argv, stdin = invocation.args
        for key, value in (("--network", "none"), ("--cap-drop", "ALL"), ("--security-opt", "no-new-privileges"),
                           ("--pids-limit", "32"), ("--memory", "2g"), ("--cpus", "2"), ("--user", "65534:65534")):
            self.assertEqual(argv[argv.index(key) + 1], value)
        self.assertIn("--read-only", argv)
        self.assertIn("--pull=never", argv)
        self.assertIn(IMAGE_ID, argv)
        self.assertNotIn(SOURCE, argv)
        for forbidden in ("--volume", "-v", "--mount", "--env", "-e", "--env-file", "--privileged"):
            self.assertNotIn(forbidden, argv)
        decoded = json.loads(stdin)
        self.assertEqual(decoded["source"], SOURCE)
        self.assertEqual(decoded["records"][0]["id"], "one")
        self.assertEqual(decoded["reference"], [])
        self.assertEqual(set(decoded), {"source", "records", "reference", "params"})
        container = argv[argv.index("--name") + 1]
        self.assertEqual(process.call_args_list[1].args[0], ["/trusted/docker", "--host", SOCKET, "rm", "--force", container])
        self.assertEqual(runner.stats["last_run"]["input_event_count"], 1)
        self.assertEqual(runner.stats["last_run"]["image_id"], IMAGE_ID)

    def test_timeout_and_container_error_always_attempt_named_cleanup(self):
        for first in (ToolError("Docker execution exceeded 1 seconds"), (1, b"", b"bad tool")):
            with self.subTest(first=first), patch("agent_audit.generated._run_process", side_effect=[first, (0, b"", b"")]) as process:
                with self.assertRaises(ToolError):
                    self.runner().run(spec(), events(), [], {})
                self.assertEqual(process.call_count, 2)
                self.assertEqual(process.call_args_list[1].args[0][3:5], ["rm", "--force"])

    def test_unconfirmed_cleanup_fails_closed_and_latches_runner(self):
        for cleanup in ((1, b"", b"daemon unavailable"), ToolError("Docker timeout")):
            runner = self.runner()
            with self.subTest(cleanup=cleanup), patch("agent_audit.generated._run_process", side_effect=[(0, output(), b""), cleanup]):
                with self.assertRaisesRegex(ToolError, "cleanup could not be confirmed"):
                    runner.run(spec(), events(), [], {})
            self.assertTrue(runner.stats["cleanup_unconfirmed"].startswith("agent-audit-"))
            self.assertIn("disabled", runner.stats["blocked_reason"])
            with patch("agent_audit.generated._run_process") as process:
                with self.assertRaisesRegex(ToolError, "disabled"):
                    runner.run(spec(), events(), [], {})
                with self.assertRaisesRegex(ToolError, "disabled"):
                    runner.check_available()
                with self.assertRaisesRegex(ToolError, "disabled"):
                    runner.execute(spec(), None, "alice")
                process.assert_not_called()

    def test_already_removed_container_does_not_latch_runner(self):
        runner = self.runner()
        with patch("agent_audit.generated._run_process", side_effect=[(0, output(), b""), (1, b"", b"Error response from daemon: No such container: agent-audit-123")]):
            self.assertEqual(runner.run(spec(), events(), [], {})["summary"]["count"], 1)
        self.assertNotIn("cleanup_unconfirmed", runner.stats)

    def test_repeated_citations_are_collapsed_in_order_and_counted(self):
        incoming = [{**events()[0], "id": name} for name in ("one", "two", "three")]
        runner = self.runner()
        cited = output(event_ids=["two", "one", "two", "three", "one"])
        with patch("agent_audit.generated._run_process", side_effect=[(0, cited, b""), (0, b"", b"")]):
            result = runner.run(spec(), incoming, [], {})
        self.assertEqual(result["event_ids"], ["two", "one", "three"])
        self.assertFalse(result["truncated"])
        self.assertEqual(runner.stats["duplicate_citations"], 2)
        with patch("agent_audit.generated._run_process", side_effect=[(0, output(), b""), (0, b"", b"")]):
            runner.run(spec(), events(), [], {})
        self.assertEqual(runner.stats["duplicate_citations"], 2)

    def test_rejects_fabricated_ids_invalid_types_duplicate_keys_and_nonfinite_output(self):
        candidates = [output(event_ids=["invented"]), output(event_ids=["one", "invented", "one"]), output(event_ids="one"),
                      output(truncated="false"), output(summary=[]), output(summary={"bad": float("nan")}),
                      output(summary={"text": "1 events"}), output(summary={"text": "1 events", "needs_attention": 1}),
                      output(summary={"text": "1 events", "needs_attention": "yes"}),
                      b'{"summary":{},"summary":{},"event_ids":[],"truncated":false}', b"not JSON"]
        for candidate in candidates:
            with self.subTest(candidate=candidate), patch("agent_audit.generated._run_process", side_effect=[(0, candidate, b""), (0, b"", b"")]):
                with self.assertRaises(ToolError):
                    self.runner().run(spec(), events(), [], {})

    def test_input_cap_and_types_are_checked_before_docker(self):
        for incoming, parameters in ((events(), {"payload": "x" * 1000}), ([{"id": "bad"}], {}),
                                     (events() + events(), {}), (events(), [])):
            with self.subTest(incoming=incoming), patch("agent_audit.generated._run_process") as process:
                with self.assertRaises(ToolError):
                    self.runner(max_input_bytes=128).run(spec(), incoming, [], parameters)
                process.assert_not_called()

    def test_payload_cap_stops_normalizing_long_input_lists(self):
        incoming = [{**events()[0], "id": str(index)} for index in range(10000)]
        with patch("agent_audit.generated._clean", wraps=_clean) as normalize, patch("agent_audit.generated._run_process") as process:
            with self.assertRaisesRegex(ToolError, "max_input_bytes"):
                self.runner(max_input_bytes=1000).run(spec(), incoming, [], {})
            self.assertLess(normalize.call_count, 10)
            process.assert_not_called()

    def test_excessive_input_nesting_raises_tool_error(self):
        nested = {}
        for _ in range(2000):
            nested = {"nested": nested}
        with patch("agent_audit.generated._run_process") as process:
            with self.assertRaisesRegex(ToolError, "excessively nested"):
                self.runner().run(spec(), [], [{**events()[0], "fields": nested}], {})
            process.assert_not_called()

    @unittest.skipUnless(0 < getattr(sys, "get_int_max_str_digits", lambda: 0)() < 5000,
                         "Python integer conversion guard is unavailable or configured above 5000 digits")
    def test_oversized_integer_output_raises_tool_error(self):
        candidate = b'{"summary":{"n":' + b"9" * 5000 + b'},"event_ids":[],"truncated":false}'
        with patch("agent_audit.generated._run_process", side_effect=[(0, candidate, b""), (0, b"", b"")]):
            with self.assertRaisesRegex(ToolError, "valid JSON"):
                self.runner().run(spec(), events(), [], {})

    def test_output_cap_trims_whole_ids_and_rejects_oversized_summary(self):
        runner = self.runner(max_evidence_events=0)
        with patch("agent_audit.generated._run_process", side_effect=[(0, output(), b""), (0, b"", b"")]):
            result = runner.run(spec(), events(), [], {})
        self.assertEqual(result["event_ids"], [])
        self.assertTrue(result["truncated"])
        with patch("agent_audit.generated._run_process", side_effect=[(0, output(summary={"text": "huge", "huge": "x" * 1000, "needs_attention": True}), b""), (0, b"", b"")]):
            with self.assertRaisesRegex(ToolError, "summary exceeds"):
                self.runner(max_output_chars=200).run(spec(), events(), [], {})
        with patch("agent_audit.generated._run_process", side_effect=[(0, output(summary={"count": 1}), b""), (0, b"", b"")]):
            with self.assertRaisesRegex(ToolError, "summary.text"):
                self.runner().run(spec(), events(), [], {})

    def test_evidence_records_runtime_provenance_caches_and_invalidates(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "events.jsonl"
            path.write_text(json.dumps(events()[0]) + "\n")
            with LogStore(":memory:") as store:
                store.ingest(path)
                runner = self.runner()
                with patch("agent_audit.generated._run_process", side_effect=[(0, output(), b""), (0, b"", b""),
                                                                          (0, output(summary={"text": "2 events", "count": 2, "needs_attention": False}), b""), (0, b"", b"")]) as process:
                    first = runner.execute(spec(), store, "alice")
                    cached = runner.execute(spec(), store, "alice")
                    self.assertEqual(first, cached)
                    self.assertEqual(process.call_count, 2)
                    # The host injects the subject and window; provenance never travels.
                    # The whole-history window is half-open, so it ends just after
                    # the last event rather than on it (a single event is inside).
                    sent = json.loads(process.call_args_list[0].args[1])
                    self.assertEqual(sent["params"], {"subject": "alice", "records_extent": 1e-6 / 86400,
                                                      "reference_extent": 0.0, "extent_unit": "day"})
                    self.assertEqual(sent["reference"], [])
                    self.assertNotIn("_source", sent["records"][0]["fields"])
                    self.assertEqual(first["window"], {"start": None, "end": None})
                    provenance = first["summary"]["_execution"]
                    self.assertEqual(provenance["input_event_count"], 1)
                    self.assertEqual(provenance["image_id"], IMAGE_ID)
                    self.assertEqual(len(provenance["source_sha256"]), 64)
                    path.write_text(json.dumps({**events()[0], "id": "two"}) + "\n")
                    store.ingest(path)
                    updated = runner.execute(spec(), store, "alice")
                    self.assertNotEqual(first["id"], updated["id"])
                    self.assertEqual(updated["summary"]["_execution"]["input_event_count"], 2)
                    self.assertEqual(runner.stats["cache_hits"], 1)

    def test_execute_input_cap_stops_collecting_large_histories(self):
        class LargeStore:
            yielded = 0

            def fingerprint(self):
                return "fake-dataset-fingerprint"

            def history_span(self, user):
                return ("2024-01-01T00:00:00.000000Z", "2024-01-01T00:00:00.000000Z")

            def iter_events(self, user, activity_types=None, start=None, end=None):
                for index in range(10000):
                    self.yielded += 1
                    yield {**events()[0], "id": str(index)}

        store = LargeStore()
        with patch("agent_audit.generated._run_process") as process:
            with self.assertRaisesRegex(ToolError, "max_input_bytes"):
                self.runner(max_input_bytes=1000).execute(spec(), store, "alice")
            process.assert_not_called()
        self.assertLess(store.yielded, 10)


class RecordsAndReferenceTests(unittest.TestCase):
    """The host, not the tool, decides what a subject's records are compared with."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "events.jsonl"
        rows = [("h1", "2024-01-01T12:00:00Z", "file"), ("h2", "2024-01-02T08:00:00Z", "http"),
                ("w1", "2024-01-03T09:00:00Z", "file"), ("w2", "2024-01-03T23:59:00Z", "http"),
                ("after", "2024-01-04T10:00:00Z", "file")]
        path.write_text("".join(json.dumps({"id": i, "timestamp": t, "user": "alice", "activity": a,
                                            "fields": {"path": "x"}}) + "\n" for i, t, a in rows))
        self.store = LogStore(":memory:")
        self.addCleanup(self.store.close)
        self.store.ingest(path)

    def call(self, start, end, spec=None, params=None):
        records, reference, params = tool_call(self.store, spec or {"source": SOURCE}, "alice", start, end, params)
        return [r["id"] for r in records], [r["id"] for r in reference], params

    def test_the_reference_is_every_earlier_record_and_nothing_after(self):
        records, reference, params = self.call("2024-01-03T00:00:00Z", "2024-01-04T00:00:00Z", params={"gap": 5})
        self.assertEqual((records, reference), (["w1", "w2"], ["h1", "h2"]))
        self.assertEqual(params, {"gap": 5, "subject": "alice", "records_extent": 1.0, "reference_extent": 1.5,
                                  "extent_unit": "day"})
        records, reference, _ = self.call("2024-01-03T00:00:00Z", "2024-01-04T00:00:00Z",
                                          spec={"source": SOURCE, "activity_types": ["file"]})
        self.assertEqual((records, reference), (["w1"], ["h1"]))

    def test_a_subject_analysed_from_its_first_record_has_no_reference(self):
        records, reference, params = self.call("2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z")
        self.assertEqual((records, reference, params["reference_extent"]), (["h1"], [], 0.0))
        records, reference, params = self.call(None, None)
        self.assertEqual((len(records), reference, params["reference_extent"]), (5, [], 0.0))

    def test_the_host_parameters_win_over_the_tools_own(self):
        _, _, params = self.call("2024-01-03T00:00:00Z", None, params={"reference_extent": 99, "subject": "x"})
        self.assertEqual((params["subject"], params["reference_extent"]), ("alice", 1.5))


class ProcessBoundsTests(unittest.TestCase):
    """Run fixed trusted test helpers, never any generated tool source on the host."""

    def test_stdout_and_stderr_floods_are_bounded(self):
        for stream in ("stdout", "stderr"):
            with self.subTest(stream=stream), self.assertRaisesRegex(ToolError, "bounded output"):
                _run_process([sys.executable, "-c", f"import sys; sys.{stream}.write('x'*20000)"],
                             max_stdout=1024, max_stderr=1024, timeout=2)

    def test_timeout_remains_active_while_stdin_is_blocked(self):
        with self.assertRaisesRegex(ToolError, "exceeded"):
            _run_process([sys.executable, "-c", "import time; time.sleep(10)"], payload=b"x" * 1000000, timeout=0.1)


@unittest.skipUnless(os.environ.get("RUN_DOCKER_TESTS") == "1", "Set RUN_DOCKER_TESTS=1 after explicitly pulling python:3.12-slim")
class DockerIntegrationTests(unittest.TestCase):
    def test_real_container_executes_count_tool(self):
        runner = DockerPythonRunner()
        self.assertEqual(runner.run(spec(), events(), [], {}), json.loads(output()))

    def test_real_container_cannot_create_host_file_or_access_external_network(self):
        source = '''def analyze(records, reference, params):
    """Check the configured filesystem and network restrictions; params is unused."""
    import socket
    readonly = False
    try:
        open("/host-file", "w").close()
    except OSError:
        readonly = True
    offline = False
    try:
        connection = socket.create_connection(("1.1.1.1", 80), timeout=1)
        connection.close()
    except OSError:
        offline = True
    return {"summary": {"text": "checked", "readonly": readonly, "offline": offline, "needs_attention": None},
            "event_ids": [], "truncated": False}
'''
        result = DockerPythonRunner().run(spec(source), events(), [], {})
        self.assertEqual({key: result["summary"][key] for key in ("readonly", "offline")},
                         {"readonly": True, "offline": True})


if __name__ == "__main__":
    unittest.main()
