"""AgentAudit runs on its own: nothing imports or reads Analysis-LLM's or Audit-LLM's code."""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


FORBIDDEN = ("audit_llm", "analysis_llm")


def sources():
    return [*sorted((ROOT / "agent_audit").glob("*.py")), 
            *sorted((ROOT / "scripts").glob("*.py"))]


class IndependenceTests(unittest.TestCase):
    def test_no_module_imports_audit_llm_or_analysis_llm(self):
        for path in sources():
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                with self.subTest(path=path.name, line=node.lineno):
                    self.assertFalse(any(name.split(".")[0] in FORBIDDEN for name in names))

    def test_a_copy_without_audit_llm_or_analysis_llm_answers_a_question(self):
        # A copy with neither beside it, and neither importable.
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "AgentAudit"
            shutil.copytree(ROOT / "agent_audit", copy / "agent_audit",
                            ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(ROOT / "examples", copy / "examples")
            output = Path(folder) / "run"
            script = ("import sys; sys.modules['audit_llm'] = sys.modules['analysis_llm'] = None; sys.path.insert(0, sys.argv[1]); "
                      "from agent_audit.cli import main; sys.exit(main(sys.argv[2:]))")
            completed = subprocess.run(
                [sys.executable, "-I", "-c", script, str(copy), "demo", "--output", str(output),
                 "--cache-dir", str(Path(folder) / "cache"), "--windows", str(copy / "examples/windows.csv"),
                 "--executor-mode", "Is this agent sending more data out than the others?", "--quiet"],
                capture_output=True, text=True, timeout=120, cwd=folder)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(report["manifest"]["stage"], "answered")
            self.assertEqual(len(report["assessments"]), 8)
            self.assertTrue(all(item["answer"] in ("yes", "no") for item in report["assessments"]))


if __name__ == "__main__":
    unittest.main()
