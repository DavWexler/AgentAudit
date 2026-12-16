"""The Docker-free tool sandbox (``--tool-sandbox process``): Docker's contract, and what it refuses.

Runs anywhere; inside a Linux container as root (``cloud/test_sandbox_linux.sh``)
it also checks the nobody user and the memory limit, which macOS does not
enforce. Equivalence with Docker on real saved toolkits: ``cloud/check_sandbox.py``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_audit import cli
from agent_audit.data import LogStore
from agent_audit.generated import DockerPythonRunner, ProcessPythonRunner, python_runner
from agent_audit.preparation import normalize_subjects
from agent_audit.tools import ToolError

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
LINUX_ROOT = sys.platform.startswith("linux") and hasattr(os, "geteuid") and os.geteuid() == 0


def tool(body: str, name: str = "t") -> dict:
    source = ("def analyze(records, reference, params):\n    \"\"\"Test tool.\"\"\"\n"
              + "".join("    " + line + "\n" for line in body.strip().splitlines()))
    return {"name": name, "task_id": name, "description": "d", "kind": "python", "source": source}


COUNT = tool('''
by = {}
for record in records:
    by[record["activity"]] = by.get(record["activity"], 0) + 1
text = ", ".join(f"{key}: {value}" for key, value in sorted(by.items())) or "none"
return {"summary": {"text": f"{len(records)} records ({text}); {len(reference)} in the reference",
                    "needs_attention": len(records) > len(reference), "counts": by},
        "event_ids": [record["id"] for record in records[:5]], "truncated": len(records) > 5}
''', "count")

REFUSED = {
    "network": "import socket\nsocket.create_connection(('1.1.1.1', 53), timeout=2)",
    "write": "open('written.txt', 'w').write('x')",
    "write_tmp": "import os\nos.open('/tmp/sandbox-test', os.O_WRONLY | os.O_CREAT)",
    "subprocess": "import subprocess\nsubprocess.run(['true'])",
    "system": "import os\nos.system('true')",
    "fork": "import os\nos.fork()",
    "ctypes": "import ctypes",
    "remove": "import os\nos.remove('/etc/hostname')",
}


class SandboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.store = LogStore(Path(cls.folder.name) / "logs.sqlite")
        cls.store.ingest(EXAMPLES / "agent_logs.jsonl", format="jsonl")
        cls.subjects = normalize_subjects(cls.store, cli.load_windows(EXAMPLES / "windows.csv"))
        cls.runner = ProcessPythonRunner(timeout_seconds=20)

    @classmethod
    def tearDownClass(cls):
        cls.store.close()
        cls.folder.cleanup()

    def test_runtime_identity_has_dockers_shape(self):
        runtime = self.runner.check_available()
        self.assertRegex(runtime["image_id"], r"^sha256:[0-9a-f]{64}$")
        self.assertTrue(runtime["image"].startswith("process:python-3."))
        self.assertIsInstance(python_runner("process"), ProcessPythonRunner)
        self.assertIs(type(python_runner("docker")), DockerPythonRunner)
        with self.assertRaises(ToolError):
            python_runner("none")

    def test_examples_give_the_documented_contract(self):
        for subject in self.subjects:
            evidence = self.runner.execute(COUNT, self.store, subject)
            self.assertIn("records", evidence["summary"]["text"])
            self.assertEqual(evidence["summary"]["_execution"]["image_id"], self.runner.image_id)
            self.assertLessEqual(len(evidence["event_ids"]), 5)

    @unittest.skipUnless(shutil.which("docker") and subprocess.run(
        ["docker", "image", "inspect", "python:3.12-slim"], capture_output=True).returncode == 0,
        "Docker with python:3.12-slim is not available here")
    def test_examples_match_docker(self):
        docker = DockerPythonRunner()
        for subject in self.subjects:
            ours, theirs = self.runner.execute(COUNT, self.store, subject), docker.execute(COUNT, self.store, subject)
            for evidence in (ours, theirs):
                evidence.pop("id")
                evidence["summary"]["_execution"].pop("image_id")
            self.assertEqual(ours, theirs)

    def test_only_the_standard_library_is_importable(self):
        result = self.runner.run(tool('''
import sys
names = sorted(m for m in ("numpy", "pandas", "requests", "yaml") if __import__("importlib.util").util.find_spec(m))
return {"summary": {"text": "found: " + (", ".join(names) or "none") + "; " + str(sys.flags.isolated),
                    "needs_attention": None}, "event_ids": [], "truncated": False}
'''), [], [], {})
        self.assertEqual(result["summary"]["text"], "found: none; 1")

    def test_refused_operations(self):
        for name, body in REFUSED.items():
            with self.subTest(operation=name):
                with self.assertRaisesRegex(ToolError, "not permitted|Permission|exited with status"):
                    self.runner.run(tool(body + "\nreturn {}"), [], [], {})
        self.assertFalse(Path("written.txt").exists())

    def test_timeout(self):
        runner = ProcessPythonRunner(timeout_seconds=2)
        with self.assertRaisesRegex(ToolError, "exceeded 2 seconds"):
            runner.run(tool("while True:\n    pass"), [], [], {})

    @unittest.skipUnless(LINUX_ROOT, "the memory limit and the nobody user apply on Linux as root")
    def test_memory_limit_and_nobody(self):
        with self.assertRaisesRegex(ToolError, "MemoryError|exited with status"):
            self.runner.run(tool("x = bytearray(4 * 1024 ** 3)\nreturn {}"), [], [], {})
        result = self.runner.run(tool('''
import os
return {"summary": {"text": f"{os.getuid()}:{os.getgid()}:{os.getgroups()}", "needs_attention": None},
        "event_ids": [], "truncated": False}
'''), [], [], {})
        self.assertEqual(result["summary"]["text"], "65534:65534:[]")


if __name__ == "__main__":
    unittest.main()
