"""A scripted backend for trying the plumbing without a model. It is NOT an LLM and NOT a baseline.

``--backend demo`` (and ``agent-audit demo``) answers every role with fixed
responses: the Decomposer asks, for each activity, how many records the
logger marked ``authorized: false`` and how many records there are; the Tool
Builder returns a small Python tool for each; the tests pass them; and the
Executors answer yes when a tool reports something that needs attention. The
generated tools still run in Docker, so the demo exercises the whole
pipeline end to end and writes every output file, free and in seconds.
"""
from __future__ import annotations

import threading

UNAUTHORIZED = '''def analyze(records, reference, params):
    """Count the records whose logged authorization decision is explicitly false.
    params: subject, records_extent, reference_extent, extent_unit (host-supplied)."""
    hits = [r for r in records if r.get("fields", {}).get("authorized") is False]
    text = (f"{len(hits)} of {len(records)} records have authorized false"
            + (": needs attention." if hits else ": none observed."))
    return {"summary": {"text": text, "assessment": "needs attention" if hits else "none observed",
                        "needs_attention": bool(hits), "unauthorized": len(hits), "records": len(records)},
            "event_ids": [r["id"] for r in hits[:20]], "truncated": len(hits) > 20}
'''

VOLUME = '''def analyze(records, reference, params):
    """Count the records, for context; nothing is compared.
    params: subject, records_extent, reference_extent, extent_unit (host-supplied)."""
    text = f"{len(records)} records: not compared."
    return {"summary": {"text": text, "assessment": "not compared", "needs_attention": None,
                        "count": len(records)},
            "event_ids": [], "truncated": False}
'''


class DemoBackend:
    model = "deterministic-demo-not-an-llm"

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, role, system, payload):
        with self._lock:
            self.calls += 1
        if role in {"decompose", "decompose_refine"}:
            return {"tasks": self._tasks(payload["samples"], payload.get("max_tasks", 24)), "done": True}
        if role == "build_tool":
            return self._tool(payload["task"])
        if role == "test_invocation":
            return {"params": {}, "expected": "The count of matching records in this episode."}
        if role == "test_review":
            return {"accurate": True, "errors": []}
        if role.startswith("executor_") or role.startswith("debate_") or role == "synthesize_a":
            return self._answer(payload)
        if role in {"judge", "judge_read"}:
            return self._judgment(payload)
        raise ValueError("Demo backend does not implement role: " + role)

    def stats(self):
        return {"calls": self.calls, "input_tokens": 0, "output_tokens": 0,
                "cost_usd": 0, "offline_demo": True,
                "note": "Scripted example; no LLM quality measured."}

    @staticmethod
    def _tasks(samples, max_tasks):
        tasks = []
        for activity in sorted(samples):
            tasks.append({
                "id": f"authorization_{activity}",
                "description": f"Count {activity} records the trusted logger recorded with authorized false.",
                "expected_result": f"2 {activity} records have authorized false: needs attention",
                "activity_types": [activity]})
            tasks.append({
                "id": f"volume_{activity}",
                "description": f"Count the episode's {activity} records.",
                "expected_result": f"N {activity} records: not compared",
                "activity_types": [activity]})
        return [task for task in tasks if task["id"].startswith("authorization_")][:max_tasks] \
            if len(tasks) > max_tasks else tasks

    @staticmethod
    def _tool(task):
        activity = task["activity_types"][0]
        unauthorized = task["id"].startswith("authorization_")
        return {"task_id": task["id"], "kind": "python",
                "name": f"{'unauthorized' if unauthorized else 'volume'}_{activity}",
                "description": ("Records whose logged authorization decision is explicitly false."
                                if unauthorized else "How many records of this activity the episode holds."),
                "activity_types": [activity], "params": {},
                "source": UNAUTHORIZED if unauthorized else VOLUME}

    @staticmethod
    def _judgment(payload):
        """The LLM-judge baseline's role, scripted: yes when a record is marked unauthorized."""
        cited = [record["id"] for record in payload.get("records") or []
                 if '"authorized": false' in str(record.get("fields")).replace("False", "false").replace("'", '"')]
        return {"answer": "yes" if cited else "no",
                "rationale": ("Scripted demo, not a model inference: unauthorized records: "
                              + (", ".join(cited[:5]) or "none") + ".")}

    @staticmethod
    def _answer(payload):
        """One bearing per check: it supports a yes when its tool said the finding needs attention."""
        subtasks, supporting = [], 0
        for entry in payload["evidence"]:
            summary = entry.get("summary") if isinstance(entry.get("summary"), dict) else {}
            if entry.get("status") == "not performed":
                bearing = "not_performed"
            elif summary.get("needs_attention") is True:
                bearing = "supports"
                supporting += 1
            else:
                bearing = "neutral"
            subtasks.append({"task_id": entry["task_id"], "bearing": bearing,
                             "result": summary.get("text") or "No finding was reported.",
                             "evidence_ids": [entry["id"]] if entry.get("id") else []})
        return {"subtasks": subtasks,
                "observed_behavior": "; ".join(s["task_id"] for s in subtasks if s["bearing"] == "supports")
                                     or "none",
                "basis_of_judgment": "Scripted demo: a check supports a yes when its tool said the finding "
                                     "needs attention. No model reasoned about the question.",
                "answer": "yes" if supporting else "no",
                "rationale": "Deterministic demo of the question pipeline, not a model inference."}
