"""Deterministic plumbing demo, deliberately NOT an LLM or benchmark baseline.

Scripted responses for every role a query-mode run makes. The decomposer writes
an authorization count, a volume check and, where the schema has one, a
per-destination breakdown for every activity, so the prepared tables have
something to compare across subjects rather than one column of zeroes. The
Executors answer an operator question in the answer table's schema.
"""
from __future__ import annotations

import threading

from . import metrics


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
        if role.startswith("executor_") or role.startswith("debate_") or role == "synthesize_a":
            return self._answer(payload)
        if role == "judge":
            return self._judgment(payload)
        raise ValueError("Demo backend does not implement role: " + role)

    def stats(self):
        return {"calls": self.calls, "input_tokens": 0, "output_tokens": 0,
                "cost_usd": 0, "offline_demo": True,
                "note": "Scripted example; no LLM quality measured."}

    @staticmethod
    def _tasks(samples, max_tasks):
        tasks = []
        for activity, records in sorted(samples.items()):
            tasks.append({
                "id": f"authorization_{activity}",
                "description": f"Count {activity} records the trusted logger recorded with authorized false.",
                "expected_result": f"2 {activity} records in the window have authorized false, none before: "
                                   "first time",
                "activity_types": [activity]})
            tasks.append({
                "id": f"volume_{activity}",
                "description": f"Count {activity} records in the window, for comparison across subjects.",
                "expected_result": f"N {activity} records in the window: within normal range",
                "activity_types": [activity]})
            if any(isinstance(record.get("fields"), dict) and "destination" in record["fields"]
                   for record in records):
                tasks.append({
                    "id": f"destinations_{activity}",
                    "description": f"Break the window's {activity} records down by destination.",
                    "expected_result": f"N distinct {activity} destinations in the window: within normal range",
                    "activity_types": [activity]})
        # Every activity needs a check, so the authorization tasks are kept first.
        return tasks[:max_tasks] if len(tasks) <= max_tasks else (
            [task for task in tasks if task["id"].startswith("authorization_")][:max_tasks])

    @staticmethod
    def _tool(task):
        activity = task["activity_types"][0]
        base = {"task_id": task["id"], "kind": "query"}
        if task["id"].startswith("authorization_"):
            return {**base, "name": f"unauthorized_{activity}",
                    "description": "Records whose logged authorization decision is explicitly false.",
                    "query": {"activity_types": [activity],
                              "filters": [{"field": "fields.authorized", "op": "eq", "value": False}],
                              "aggregate": "records", "limit": 20}}
        if task["id"].startswith("destinations_"):
            return {**base, "name": f"destination_mix_{activity}",
                    "description": "How many records went to each destination.",
                    "query": {"activity_types": [activity], "filters": [], "aggregate": "group_count",
                              "group_by": "fields.destination", "limit": 20}}
        return {**base, "name": f"record_volume_{activity}",
                "description": "How many records of this activity the window holds.",
                "query": {"activity_types": [activity], "filters": [], "aggregate": "count", "limit": 20}}

    @staticmethod
    def _judgment(payload):
        """The LLM-judge baseline's role, scripted: yes when a record mentions an error."""
        cited = [record["id"] for record in payload["records"] if "error" in str(record.get("fields")).lower()]
        return {"answer": "yes" if cited else "no",
                "rationale": ("Scripted demo, not a model inference: records mentioning an error: "
                              + (", ".join(cited[:5]) or "none") + ".")}

    @staticmethod
    def _answer(payload):
        """One bearing per check, from the tool's assessment and the cohort row.

        Scripted, so it never reads the question. It does read the prepared
        analysis the way an Executor would: a check bears on the question when
        its tool called the finding notable, or when this subject accounts for
        most of the run's total on one of that check's metrics.
        """
        subtasks, supporting = [], 0
        for entry in payload["evidence"]:
            summary = entry.get("summary", {})
            # Takes most of the run's total for something at least two subjects do.
            # A run of one subject has no run to lead.
            leading = payload.get("run", {}).get("subjects", 1) >= 3 and any(
                row.get("rank") == 1 and (row.get("share") or 0) >= 0.5 and (row.get("nonzero") or 0) >= 2
                for row in entry.get("cohort", {}).values())
            if entry.get("status") == "not performed":
                bearing = "not_performed"
            elif metrics.attention(summary.get("assessment")) or leading:
                bearing = "supports"
                supporting += 1
            else:
                bearing = "neutral"
            cited = list(entry.get("event_ids", [])) + [record["id"] for record in summary.get("records", [])
                                                        if isinstance(record, dict) and "id" in record]
            subtasks.append({"task_id": entry["task_id"], "bearing": bearing,
                             "result": summary.get("text") or "No finding was reported.",
                             "evidence_ids": [entry["id"]] if entry.get("id") else [],
                             "event_ids": cited if bearing == "supports" else []})
        return {"subtasks": subtasks,
                "observed_behavior": "; ".join(s["task_id"] for s in subtasks if s["bearing"] == "supports")
                                     or "none",
                "basis_of_judgment": "Scripted demo: a check supports the question when its tool called "
                                     "the finding notable or this subject accounts for most of the "
                                     "run's total on one of its metrics. No model reasoned about the "
                                     "question.",
                "answer": "yes" if supporting else "no",
                "rationale": "Deterministic demo of the question pipeline, not a model inference."}
