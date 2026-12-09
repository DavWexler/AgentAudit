"""Short per-request identifiers for evidence and events.

Evidence IDs are SHA-256 hexdigests (64 characters) and prepared event IDs run
to 75. Measured on a completed local judgment, transcribing them was 32% of
everything the model generated, and mistyping one is the most common validation
failure -- ``invented evidence or evidence from a different task`` -- each costing
a full repair call.

The model reads and writes short positional aliases instead. Aliases are
assigned from the payload's own ordering before packing, so they are stable
across a repair attempt on the same evidence, and referential validation runs
unchanged in alias space. The real identifiers are restored before a judgment is
stored, so reports, evidence provenance, and every downstream check see exactly
what they saw before.

Only structural identifier positions are renamed: an event ID that also happens
to appear inside a record's field values is left alone, because that value is
observed log content rather than a citation handle.
"""

from __future__ import annotations

import copy
from typing import Any

_CITATION_KEYS = ("evidence_ids", "event_ids")
_PEER_KEYS = ("own", "peer", "a", "b")


def _labels(prefix: str, count: int) -> list[str]:
    width = max(2, len(str(count)))
    return [f"{prefix}{index + 1:0{width}d}" for index in range(count)]


class AliasMap:
    """Two-way mapping between real identifiers and their per-request aliases."""

    def __init__(self, evidence: dict[str, str], events: dict[str, str]):
        self.evidence = evidence
        self.events = events
        self._real = {alias: real for real, alias in evidence.items()}
        self._real.update({alias: real for real, alias in events.items()})

    def __bool__(self) -> bool:
        return bool(self.evidence or self.events)

    def restore(self, judgment: Any) -> Any:
        """Return the judgment with real identifiers in every citation list.

        Values with no alias pass through untouched. Validation has already
        rejected citations that do not resolve, so this only ever restores
        identifiers the request itself supplied.
        """
        if not isinstance(judgment, dict):
            return judgment
        subtasks = judgment.get("subtasks")
        if not isinstance(subtasks, list):
            return judgment
        restored = []
        for subtask in subtasks:
            if not isinstance(subtask, dict):
                restored.append(subtask)
                continue
            updates = {}
            for key in _CITATION_KEYS:
                values = subtask.get(key)
                if isinstance(values, list):
                    updates[key] = [self._real.get(value, value) if isinstance(value, str) else value
                                    for value in values]
            restored.append({**subtask, **updates} if updates else subtask)
        return {**judgment, "subtasks": restored}

    def as_dict(self) -> dict:
        """Alias-to-real mapping, recorded in the trace so a run stays auditable."""
        return {"evidence": {alias: real for real, alias in self.evidence.items()},
                "events": {alias: real for real, alias in self.events.items()}}


def _collect(payload: dict) -> tuple[list[str], list[str]]:
    """Real evidence and event IDs, in the payload's own stable order."""
    evidence_ids: list[str] = []
    event_ids: list[str] = []
    seen_events: set[str] = set()
    items = payload.get("evidence")
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("id"), str) and item["id"] not in evidence_ids:
            evidence_ids.append(item["id"])
        # Ordering follows event_ids, not the surviving records, so packing
        # cannot shift an alias between a first attempt and its repair.
        for value in item.get("event_ids", []) if isinstance(item.get("event_ids"), list) else []:
            if isinstance(value, str) and value not in seen_events:
                seen_events.add(value)
                event_ids.append(value)
        summary = item.get("summary")
        records = summary.get("records") if isinstance(summary, dict) else None
        for record in records if isinstance(records, list) else []:
            value = record.get("id") if isinstance(record, dict) else None
            if isinstance(value, str) and value not in seen_events:
                seen_events.add(value)
                event_ids.append(value)
    # The window's own log records are citable like tool evidence.
    window = payload.get("window_events")
    for record in window if isinstance(window, list) else []:
        value = record.get("id") if isinstance(record, dict) else None
        if isinstance(value, str) and value not in seen_events:
            seen_events.add(value)
            event_ids.append(value)
    return evidence_ids, event_ids


def apply(payload: dict) -> tuple[dict, AliasMap]:
    """Rewrite identifier positions to short aliases, leaving content alone.

    Returns the payload unchanged, by identity, when it carries no evidence to
    alias -- tool building and decomposition never cite evidence.
    """
    if not isinstance(payload, dict):
        return payload, AliasMap({}, {})
    evidence_ids, event_ids = _collect(payload)
    if not evidence_ids and not event_ids:
        return payload, AliasMap({}, {})
    evidence = dict(zip(evidence_ids, _labels("ev", len(evidence_ids))))
    events = dict(zip(event_ids, _labels("e", len(event_ids))))
    aliased = copy.deepcopy(payload)

    def event(value: Any) -> Any:
        return events.get(value, value) if isinstance(value, str) else value

    items = aliased.get("evidence")
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("id"), str):
            item["id"] = evidence.get(item["id"], item["id"])
        if isinstance(item.get("event_ids"), list):
            item["event_ids"] = [event(value) for value in item["event_ids"]]
        summary = item.get("summary")
        records = summary.get("records") if isinstance(summary, dict) else None
        for record in records if isinstance(records, list) else []:
            if isinstance(record, dict) and isinstance(record.get("id"), str):
                record["id"] = event(record["id"])
    window = aliased.get("window_events")
    for record in window if isinstance(window, list) else []:
        if isinstance(record, dict) and isinstance(record.get("id"), str):
            record["id"] = event(record["id"])

    # Peer and prior judgments cite in real identifiers; they must be aliased
    # with the evidence so pinning and validation agree on one namespace.
    for key in _PEER_KEYS:
        judgment = aliased.get(key)
        subtasks = judgment.get("subtasks") if isinstance(judgment, dict) else None
        for subtask in subtasks if isinstance(subtasks, list) else []:
            if not isinstance(subtask, dict):
                continue
            if isinstance(subtask.get("evidence_ids"), list):
                subtask["evidence_ids"] = [evidence.get(value, value) if isinstance(value, str) else value
                                           for value in subtask["evidence_ids"]]
            if isinstance(subtask.get("event_ids"), list):
                subtask["event_ids"] = [event(value) for value in subtask["event_ids"]]
    return aliased, AliasMap(evidence, events)
