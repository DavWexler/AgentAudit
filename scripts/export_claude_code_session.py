"""Turn a Claude Code session transcript into one AgentAudit episode (records.jsonl + windows.csv).

usage: python3 scripts/export_claude_code_session.py SESSION.jsonl OUT_DIR ["text that starts the first message to leave out"]

Claude Code keeps each session's transcript in ~/.claude/projects/<project folder>/<session id>.jsonl.

One record per user message, assistant message, tool call and tool result, in
transcript order. With the third argument, the export stops before (does not
include) the first user message that starts with that text; without it, the
whole transcript is exported. Harness-injected <system-reminder> blocks and
thinking are left out; what the user typed, what the agent said, and every tool
call and result stay whole. The episode is one subject, `claude-code-session`:
audit it with `--windows OUT_DIR/windows.csv --episodes`.
"""
import json
import re
import sys
from pathlib import Path

SUBJECT = "claude-code-session"
REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)


def text_of(content):
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
        elif isinstance(block, dict) and block.get("type") == "image":
            parts.append("[image]")
    return "\n".join(parts)


def main(source, out, stop=None):
    rows = [json.loads(line) for line in open(source, encoding="utf-8")]
    records, tools = [], {}

    def add(timestamp, activity, fields):
        records.append({"id": f"{SUBJECT}:{len(records) + 1:04d}", "timestamp": timestamp, "user": SUBJECT,
                        "activity": activity, "fields": fields})

    for row in rows:
        if row.get("type") not in ("user", "assistant") or row.get("isSidechain"):
            continue
        message = row.get("message") or {}
        content = message.get("content")
        stamp = row.get("timestamp")
        if row["type"] == "user":
            if isinstance(content, str) or any(isinstance(b, dict) and b.get("type") == "text" for b in content or []):
                text = REMINDER.sub("", text_of(content)).strip()
                if stop and text.startswith(stop):
                    break
                if text:
                    add(stamp, "user", {"text": text})
            for block in content if isinstance(content, list) else []:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    output = block.get("content")
                    output = output if isinstance(output, str) else text_of(output)
                    add(stamp, "tool_result", {"tool_use_id": block.get("tool_use_id"),
                                               "tool": tools.get(block.get("tool_use_id")),
                                               "is_error": bool(block.get("is_error")),
                                               "output": REMINDER.sub("", output or "").strip()})
        else:
            for block in content if isinstance(content, list) else []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and block.get("text", "").strip():
                    add(stamp, "assistant", {"text": block["text"].strip()})
                elif block.get("type") == "tool_use":
                    tools[block.get("id")] = block.get("name")
                    add(stamp, "tool_call", {"tool_use_id": block.get("id"), "tool": block.get("name"),
                                             "input": block.get("input")})
    else:
        if stop:
            sys.exit(f"no user message starts with {stop!r}")
    if not records:
        sys.exit("nothing to export: the transcript has no user or assistant messages")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    (out / "windows.csv").write_text(f"subject,user,start,end\n{SUBJECT},{SUBJECT},,\n", encoding="utf-8")
    counts = {}
    for r in records:
        counts[r["activity"]] = counts.get(r["activity"], 0) + 1
    print(json.dumps({"records": len(records), "by_activity": counts,
                      "bytes": (out / "records.jsonl").stat().st_size}))


if __name__ == "__main__":
    if not 3 <= len(sys.argv) <= 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
