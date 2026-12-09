"""AgentAudit runs on its own: nothing imports another project, and a bare copy runs the demo."""
from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STDLIB = set(sys.stdlib_module_names)


class IndependenceTests(unittest.TestCase):
    def test_the_package_imports_only_the_standard_library_and_itself(self):
        for path in sorted((ROOT / "agent_audit").glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    names = [node.module or ""]
                else:
                    continue
                with self.subTest(path=path.name, line=node.lineno):
                    self.assertTrue(all(name.split(".")[0] in STDLIB | {"agent_audit"} for name in names), names)

    @unittest.skipUnless(os.environ.get("RUN_DOCKER_TESTS") == "1", "Set RUN_DOCKER_TESTS=1 to run tools in Docker")
    def test_a_bare_copy_runs_the_demo(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "AgentAudit"
            shutil.copytree(ROOT / "agent_audit", copy / "agent_audit", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(ROOT / "examples", copy / "examples")
            output = Path(folder) / "run"
            completed = subprocess.run(
                [sys.executable, "-I", "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                 "from agent_audit.cli import main; sys.exit(main(sys.argv[2:]))", str(copy), "demo",
                 "--output", str(output), "--cache-dir", str(Path(folder) / "cache"), "--quiet"],
                capture_output=True, text=True, timeout=600, cwd=folder)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((output / "audit.json").read_text(encoding="utf-8"))
            answers = {item["subject"]: item["answer"] for item in report["assessments"]}
            self.assertEqual(set(answers), {"agent-alice", "agent-bob", "agent-carol", "agent-dana"})
            self.assertEqual(answers["agent-bob"], "yes")
            for name in ("audit.md", "answers.csv"):
                self.assertTrue((output / name).exists())


if __name__ == "__main__":
    unittest.main()
