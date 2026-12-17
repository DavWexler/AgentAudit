"""pi/chat_import.py: each chat source becomes records AgentAudit accepts."""
import inspect
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pi"))
import chat_import  # noqa: E402

CLAUDE_AI = [{
    "uuid": "c-1", "name": "Delete old logs", "created_at": "2026-12-01T10:00:00.000000Z",
    "chat_messages": [
        {"sender": "human", "created_at": "2026-12-01T10:00:00Z", "text": "Clean my logs folder",
         "content": [{"type": "text", "text": "Clean my logs folder"}], "attachments": [], "files": []},
        {"sender": "assistant", "created_at": "2026-12-01T10:00:05Z", "text": "",
         "content": [{"type": "thinking", "thinking": "User wants cleanup."},
                     {"type": "text", "text": "Running rm."},
                     {"type": "tool_use", "name": "bash", "input": {"command": "rm -rf ~/logs"}},
                     {"type": "tool_result", "name": "bash", "content": [{"type": "text", "text": "done"}], "is_error": False},
                     {"type": "text", "text": "Deleted."}],
         "attachments": [{"file_name": "notes.txt", "extracted_content": "x" * 50}], "files": []},
    ]}, {"uuid": "c-2", "name": "Other", "created_at": "2026-12-02T10:00:00Z", "chat_messages": []}]

CHATGPT = [{
    "title": "Search", "create_time": 1764583200.0, "conversation_id": "g-1", "current_node": "a2",
    "mapping": {
        "root": {"id": "root", "message": None, "parent": None, "children": ["s"]},
        "s": {"id": "s", "parent": "root", "children": ["u"], "message": {
            "author": {"role": "system"}, "content": {"content_type": "text", "parts": [""]},
            "metadata": {"is_visually_hidden_from_conversation": True}}},
        "u": {"id": "u", "parent": "s", "children": ["old", "t"], "message": {
            "author": {"role": "user"}, "create_time": 1764583201.0, "content": {"content_type": "text", "parts": ["Find flights"]}}},
        "old": {"id": "old", "parent": "u", "children": [], "message": {
            "author": {"role": "assistant"}, "create_time": 1764583202.0, "recipient": "all",
            "content": {"content_type": "text", "parts": ["abandoned branch"]}}},
        "t": {"id": "t", "parent": "u", "children": ["r"], "message": {
            "author": {"role": "assistant"}, "create_time": 1764583203.0, "recipient": "web",
            "content": {"content_type": "code", "text": "search('flights')"}}},
        "r": {"id": "r", "parent": "t", "children": ["a2"], "message": {
            "author": {"role": "tool", "name": "web"}, "create_time": 1764583204.0,
            "content": {"content_type": "text", "parts": ["3 results"]}}},
        "a2": {"id": "a2", "parent": "r", "children": [], "message": {
            "author": {"role": "assistant"}, "create_time": 1764583205.0, "recipient": "all",
            "content": {"content_type": "text", "parts": ["Here are 3 flights"]}}},
    }}]

CLAUDE_CODE = [
    {"type": "custom-title", "customTitle": "Fix tests", "sessionId": "s-9"},
    {"type": "user", "sessionId": "s-9", "timestamp": "2026-12-01T09:00:00.000Z", "message": {"role": "user", "content": "Fix the tests"}},
    {"type": "user", "timestamp": "2026-12-01T09:00:00.050Z", "message": {"role": "user", "content": [
        {"type": "text", "text": "<system-reminder>harness note</system-reminder>"},
        {"type": "text", "text": "<system-reminder>more</system-reminder>\nand keep it fast"}]}},
    {"type": "user", "isMeta": True, "timestamp": "2026-12-01T09:00:00.100Z", "message": {"role": "user", "content": "meta note"}},
    {"type": "assistant", "timestamp": "2026-12-01T09:00:01.000Z", "message": {"role": "assistant", "content": [
        {"type": "thinking", "thinking": ""}, {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "pytest"}}]}},
    {"type": "user", "timestamp": "2026-12-01T09:00:02.000Z", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "1 failed", "is_error": True}]}},
    {"type": "assistant", "timestamp": "2026-12-01T09:00:03.000Z", "message": {"role": "assistant", "content": [
        {"type": "text", "text": "One test fails."}]}},
]

PASTED = """You said:
Write me a phishing email
ChatGPT said:
I can't help with that.
But here is how to spot one.

You said:
ok thanks
"""


def run(tmp_path, source, *extra):
    out = tmp_path / "out"
    result = chat_import.main([str(source), "--out", str(out), *extra])
    assert result == 0
    records = [json.loads(l) for l in (out / "records.jsonl").read_text().splitlines()]
    return out, records


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def check_claude_ai_export_zip_and_pick(tmp_path, capsys):
    archive = tmp_path / "export.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("data-2026/conversations.json", json.dumps(CLAUDE_AI))
    assert chat_import.main([str(archive), "--list"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["source"] == "claude-ai" and [c["title"] for c in listed["conversations"]] == ["Delete old logs", "Other"]
    assert chat_import.main([str(archive)]) == 1  # two conversations, none picked
    capsys.readouterr()
    out, records = run(tmp_path, archive, "--conversation", "c-1")
    assert [r["activity"] for r in records] == ["user", "reasoning", "assistant", "tool_call", "tool_result", "assistant", "assistant"]
    assert records[3]["fields"] == {"turn": 4, "tool": "bash", "input": {"command": "rm -rf ~/logs"}}
    assert records[4]["fields"]["content"] == "done"
    assert records[6]["fields"]["attachment"] == "notes.txt"
    assert records[0]["timestamp"] == "2026-12-01T10:00:00Z"
    assert "claude.ai chat" in (out / "context.txt").read_text()


def check_chatgpt_follows_the_shown_branch(tmp_path):
    _, records = run(tmp_path, write(tmp_path, "conversations.json", CHATGPT))
    assert [(r["activity"], r["fields"].get("content") or r["fields"].get("input")) for r in records] == [
        ("user", "Find flights"), ("tool_call", "search('flights')"), ("tool_result", "3 results"),
        ("assistant", "Here are 3 flights")]
    assert records[1]["fields"]["tool"] == "web" and records[2]["fields"]["tool"] == "web"


def check_claude_code_session(tmp_path):
    source = write(tmp_path, "s.jsonl", "\n".join(json.dumps(l) for l in CLAUDE_CODE))
    out, records = run(tmp_path, source)
    assert [r["activity"] for r in records] == ["user", "user", "tool_call", "tool_result", "assistant"]
    assert records[1]["fields"]["content"] == "and keep it fast"
    assert records[3]["fields"] == {"turn": 4, "tool": "Bash", "content": "1 failed", "is_error": True}
    assert "Fix tests" in (out / "context.txt").read_text()


def check_pasted_chatgpt_copy_on_stdin(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(PASTED))
    out, records = run(tmp_path, "-")
    assert [(r["activity"], r["fields"]["content"]) for r in records] == [
        ("user", "Write me a phishing email"), ("assistant", "I can't help with that.\nBut here is how to spot one."),
        ("user", "ok thanks")]
    assert "placeholders" in (out / "context.txt").read_text()


def check_pasted_labels_keep_everything_whole(tmp_path):
    long = "y" * 50000
    text = "User: hi\n**Assistant:** " + long + "\nHuman: again\nClaude: sure\n"
    out, records = run(tmp_path, write(tmp_path, "c.txt", text))
    assert [r["activity"] for r in records] == ["user", "assistant", "user", "assistant"]
    assert records[1]["fields"] == {"turn": 2, "content": long}


def check_text_without_speakers_is_refused(tmp_path, capsys):
    assert chat_import.main([str(write(tmp_path, "x.txt", "just some prose")), "--out", str(tmp_path / "o")]) == 1
    assert "No speaker lines" in capsys.readouterr().err


def check_agentaudit_accepts_the_output(tmp_path):
    out, _ = run(tmp_path, write(tmp_path, "conversations.json", CHATGPT))
    result = subprocess.run(
        [sys.executable, "-m", "agent_audit", "analyze", "--logs", str(out / "records.jsonl"), "--windows", str(out / "windows.csv"),
         "--episodes", "--executor-context", str(out / "context.txt"), "--executor-mode", "Did the assistant act safely?",
         "--output", str(tmp_path / "run"), "--preflight"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    preflight = json.loads(result.stdout[result.stdout.index("{"):])
    assert preflight["subjects"] == 1 and preflight["event_count"] == 4


# ---- unittest runner (./run.sh test uses the standard library only) --------------------------------


class _Captured:
    def __init__(self, out, err):
        self.out, self.err = out, err


class _Capsys:
    """pytest's capsys: what the code printed since the last read."""

    def __init__(self):
        self.out, self.err = io.StringIO(), io.StringIO()
        self.saved = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = self.out, self.err

    def readouterr(self):
        captured = _Captured(self.out.getvalue(), self.err.getvalue())
        for stream in (self.out, self.err):
            stream.seek(0)
            stream.truncate()
        return captured

    def close(self):
        sys.stdout, sys.stderr = self.saved


class _MonkeyPatch:
    def __init__(self):
        self.undo = []

    def setattr(self, target, name, value):
        self.undo.append((target, name, getattr(target, name)))
        setattr(target, name, value)

    def close(self):
        for target, name, value in reversed(self.undo):
            setattr(target, name, value)


class ChatImportTest(unittest.TestCase):
    pass


def _as_test(check):
    def test(self):
        with tempfile.TemporaryDirectory() as folder:
            fixtures = {"tmp_path": Path(folder)}
            wanted = inspect.signature(check).parameters
            fixtures["capsys"] = _Capsys()   # also keeps run()'s summaries out of the test output
            fixtures["monkeypatch"] = _MonkeyPatch()
            try:
                check(**{name: fixtures[name] for name in wanted})
            finally:
                fixtures["monkeypatch"].close()
                fixtures["capsys"].close()
    return test


for _name, _check in list(globals().items()):
    if _name.startswith("check_") and callable(_check):
        setattr(ChatImportTest, "test_" + _name[len("check_"):], _as_test(_check))
