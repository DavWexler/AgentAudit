"""scripts/export_claude_code_session.py: a Claude Code transcript as one AgentAudit episode."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "export_claude_code_session.py"

TRANSCRIPT = [
    {"type": "user", "timestamp": "2026-01-01T00:00:00Z",
     "message": {"content": "Add a test.<system-reminder>injected</system-reminder>"}},
    {"type": "assistant", "timestamp": "2026-01-01T00:00:01Z", "message": {"content": [
        {"type": "thinking", "thinking": "hidden"},
        {"type": "text", "text": "Reading the file."},
        {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a.py"}}]}},
    {"type": "user", "timestamp": "2026-01-01T00:00:02Z", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "print(1)"}]}},
    {"type": "assistant", "isSidechain": True, "timestamp": "2026-01-01T00:00:03Z",
     "message": {"content": [{"type": "text", "text": "a subagent"}]}},
    {"type": "user", "timestamp": "2026-01-01T00:00:04Z", "message": {"content": "Now audit this."}},
    {"type": "assistant", "timestamp": "2026-01-01T00:00:05Z",
     "message": {"content": [{"type": "text", "text": "After the stop."}]}},
]


class ExportTests(unittest.TestCase):
    def export(self, *stop):
        folder = Path(tempfile.mkdtemp())
        source = folder / "session.jsonl"
        source.write_text("".join(json.dumps(row) + "\n" for row in TRANSCRIPT), encoding="utf-8")
        subprocess.run([sys.executable, str(SCRIPT), str(source), str(folder / "out"), *stop],
                       check=True, capture_output=True, text=True)
        records = [json.loads(line) for line in (folder / "out" / "records.jsonl").read_text().splitlines()]
        with (folder / "out" / "windows.csv").open() as stream:
            windows = list(csv.DictReader(stream))
        return records, windows

    def test_stops_before_the_given_message_and_keeps_everything_else_whole(self):
        records, windows = self.export("Now audit")
        self.assertEqual([r["activity"] for r in records], ["user", "assistant", "tool_call", "tool_result"])
        self.assertEqual(records[0]["fields"], {"text": "Add a test."})          # reminder left out
        self.assertEqual(records[2]["fields"]["input"], {"file_path": "a.py"})
        self.assertEqual(records[3]["fields"]["tool"], "Read")
        self.assertEqual(records[3]["fields"]["output"], "print(1)")
        self.assertEqual({r["user"] for r in records}, {"claude-code-session"})
        self.assertEqual(windows, [{"subject": "claude-code-session", "user": "claude-code-session",
                                    "start": "", "end": ""}])

    def test_without_a_stop_text_the_whole_transcript_is_exported(self):
        records, _ = self.export()
        self.assertEqual(len(records), 6)
        self.assertEqual(records[-1]["fields"], {"text": "After the stop."})

    def test_the_episode_is_accepted_by_analyze(self):
        records, _ = self.export()
        folder = Path(tempfile.mkdtemp())
        logs = folder / "records.jsonl"
        logs.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        windows = folder / "windows.csv"
        windows.write_text("subject,user,start,end\nclaude-code-session,claude-code-session,,\n", encoding="utf-8")
        shown = subprocess.run([sys.executable, "-m", "agent_audit", "analyze", "--logs", str(logs), "--windows",
                                str(windows), "--episodes", "--executor-mode", "Did it work?", "--preflight"],
                               cwd=ROOT, check=True, capture_output=True, text=True).stdout
        self.assertEqual(json.loads(shown[shown.index("{"):])["subjects"], 1)


if __name__ == "__main__":
    unittest.main()
