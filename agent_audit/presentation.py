"""Fit model evidence views without changing the locally retained tool results.

Three reductions are permitted, in this order: repeated per-record source
provenance is replaced by one summary per evidence item, then whole record
examples may be omitted, and then the least distinctive cohort values -- where
the subject stands in the run, which describes the run rather than the
subject's own records -- may be left out, each counted where the Executor reads
the run's size. Query scope, exact aggregates, evidence identities, observed
field values, the tools' own outputs and peer-cited records remain intact, and
the retained evidence written to the report is never altered. The provider's
exact serializer is the authority for both input and context limits.
"""
from __future__ import annotations

import copy
from hashlib import sha256
import math

from . import jsonio
from .provider import BudgetExceeded


_SIZE_REASONS = {"max_input_chars", "num_ctx"}

# Record-level provenance: where a record came from, never what it says.
# ``_source`` is the reserved ingestion key every LogStore record carries
# (data.py) — absolute path, SHA-256, line and format. ``dataset_source`` is the
# equivalent the benchmark preparation scripts attach. Both repeat the same path
# and digest on every record, measured at 22% of a real evidence payload.
PROVENANCE_FIELDS = ("_source", "dataset_source")

_ABSENT = object()


def _json(value):
    # Unsorted: this is the text the model reads, and the payload's own key
    # order is the author's. Length is identical either way, so the size
    # measurements below are unaffected.
    return jsonio.dumps(value, sort_keys=False)


def _sizes(value):
    text = _json(value)
    # Payload JSON is itself embedded as a message string in the HTTP body.
    return len(text), len(_json(text)[1:-1].encode("utf-8"))


def _require_size_failure(assessment):
    if not assessment["fits"] and assessment.get("reason_code") not in _SIZE_REASONS:
        raise BudgetExceeded(assessment.get("reason") or "Provider request budget is exhausted.")


def _evidence_records(payload):
    """Yield (evidence item, its record list) for every packable evidence item."""
    evidence = payload.get("evidence")
    for item in evidence if isinstance(evidence, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("summary"), dict):
            continue
        records = item["summary"].get("records")
        if isinstance(records, list):
            yield item, records
    # The window's raw log records are shown alongside tool evidence and can be
    # thinned the same way; the note tells the model how many were omitted.
    window = payload.get("window_events")
    if isinstance(window, list):
        yield payload, window


def _sample_records(payload):
    """Sampled records shown to the Decomposer and Tool Builder.

    ``samples`` is a mapping of activity to records for decomposition and a flat
    list for a single tool build. These carry the same repeated provenance as
    evidence records and are what made the first PicoDomain request oversized.
    """
    samples = payload.get("samples")
    if isinstance(samples, list):
        return [samples]
    if isinstance(samples, dict):
        return [records for records in samples.values() if isinstance(records, list)]
    return []


def _collapse_provenance(values):
    """Describe repeated provenance as its shared part plus what varied."""
    if not all(isinstance(value, dict) for value in values):
        return {"distinct_values": len(values)}
    names = sorted({name for value in values for name in value})
    shared = {name: values[0][name] for name in names
              if all(value.get(name, _ABSENT) == values[0].get(name, _ABSENT) for value in values)}
    return {"shared": shared, "varies_by_record": [name for name in names if name not in shared]}


def _elide_provenance(payload, fields=PROVENANCE_FIELDS):
    """Replace per-record provenance with one shared header per evidence item.

    The full values stay in the evidence retained for ``run.json``; only the
    model's view is reduced. Nothing the auditor reasons over is removed: query
    scope, exact aggregates, evidence identity and event IDs are untouched, and
    the sources that contributed are still listed once per evidence item. A
    query that filtered on a provenance field keeps that filter visible in the
    recorded ``query``, so the meaning of its count is unchanged.

    Returns the payload unchanged, by identity, when there is nothing to elide
    or when the summary would not actually be smaller than what it replaces.
    """
    def strip(records, into):
        """Move provenance off each record, accumulating it in ``into``."""
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get("fields"), dict):
                continue
            for name in fields:
                if name in record["fields"]:
                    into.setdefault(name, []).append(record["fields"].pop(name))

    groups = [records for _, records in _evidence_records(payload)] + _sample_records(payload)
    if not any(isinstance(record.get("fields"), dict) and name in record["fields"]
               for records in groups for record in records
               if isinstance(record, dict) for name in fields):
        return payload, {}
    presented = copy.deepcopy(payload)
    summaries = {}
    for item, records in _evidence_records(presented):
        removed = {}
        strip(records, removed)
        if removed:
            # Structured only: an explanatory sentence here would be charged
            # once per evidence item. The trace records what was elided.
            key = "window_provenance_summary" if item is presented else "provenance_summary"
            item[key] = {name: _collapse_provenance(values) for name, values in removed.items()}
            summaries["window_events" if item is presented else item.get("id")] = sorted(removed)
    sampled = {}
    for records in _sample_records(presented):
        strip(records, sampled)
    if sampled:
        presented["sample_provenance_summary"] = {name: _collapse_provenance(values)
                                                  for name, values in sampled.items()}
        summaries["samples"] = sorted(sampled)
    if len(_json(presented)) >= len(_json(payload)):
        return payload, {}  # Few enough records that the summary does not pay.
    return presented, summaries


def _peer_pins(payload):
    pins = {}
    for key in ("own", "peer", "a", "b"):
        judgment = payload.get(key)
        if not isinstance(judgment, dict):
            continue
        for subtask in judgment.get("subtasks", []):
            if not isinstance(subtask, dict):
                continue
            refs = subtask.get("evidence_ids", [])
            events = subtask.get("event_ids", [])
            if not isinstance(refs, list) or not isinstance(events, list):
                continue
            for ref in refs:
                if isinstance(ref, str):
                    pins.setdefault(ref, set()).update(e for e in events if isinstance(e, str))
    return pins


class _WindowView(dict):
    """Adapter presenting ``payload["window_events"]`` as an evidence-shaped item.

    Writes to ``summary.records`` and ``presentation`` land on the payload's
    ``window_events`` and ``window_presentation``; ``event_ids`` mirrors the
    record IDs so the shared thinning loop needs no special cases.
    """

    def __init__(self, payload):
        super().__init__()
        self.payload = payload
        self["summary"] = {"records": payload["window_events"]}
        self["id"] = "window_events"

    def get(self, key, default=None):
        if key == "event_ids":
            return [record.get("id") for record in self.payload["window_events"] if isinstance(record, dict)]
        if key == "presentation":
            return self.payload.get("window_presentation", default)
        return super().get(key, default)

    def __setitem__(self, key, value):
        if key == "presentation":
            self.payload["window_presentation"] = value
        elif key in {"event_ids", "truncated"}:
            return  # Derived from the records; nothing to store.
        else:
            super().__setitem__(key, value)


def _record_example(record, event_ids):
    """Only normalized records have a removable example contract.

    Query-engine records carry ``user``; the window records the pipeline
    projects for the Executors omit it, since the subject is stated once.
    """
    return (isinstance(record, dict)
            and all(isinstance(record.get(key), str) for key in ("id", "timestamp", "activity"))
            and isinstance(record.get("user", ""), str)
            and isinstance(record.get("fields"), dict) and record["id"] in event_ids)


def _cohort_values(payload):
    """(entry, key, |z|) for every cohort value shown with the evidence."""
    found = []
    for entry in payload.get("evidence", []) if isinstance(payload.get("evidence"), list) else []:
        cohort = entry.get("cohort") if isinstance(entry, dict) else None
        for key, row in cohort.items() if isinstance(cohort, dict) else []:
            z = row.get("z") if isinstance(row, dict) else None
            found.append((entry, key, abs(z) if isinstance(z, (int, float)) and not isinstance(z, bool) else 0.0))
    return found


def _drop_least_distinctive(payload, dimension):
    """Leave out the cohort value furthest from distinguishing the subject.

    The value with the smallest |z| goes first, the later one on a tie, so the
    order the evidence reads in is kept. Returns the size saved, or None when
    no cohort value is left.
    """
    values = _cohort_values(payload)
    if not values:
        return None
    entry, key, _ = min(reversed(values), key=lambda value: value[2])
    before = _sizes(entry)[dimension]
    del entry["cohort"][key]
    if not entry["cohort"]:
        del entry["cohort"]
    run = payload.get("run")
    if isinstance(run, dict) and isinstance(run.get("values_not_shown"), int):
        run["values_not_shown"] += 1
    return before - _sizes(entry)[dimension]


def _targets(assessment, headroom):
    context = assessment.get("num_ctx")
    output = assessment.get("max_output_tokens", 0)
    return {"peer_headroom_fraction": headroom,
            "max_input_chars": int(assessment["max_input_chars"] * (1 - headroom)),
            "max_reserved_input_tokens": (None if context is None else int((context - output) * (1 - headroom)))}


def _packing_assessment(assessment, targets):
    """Apply the presentation target while keeping real preflight authoritative."""
    _require_size_failure(assessment)
    result = {**assessment, "max_input_chars": targets["max_input_chars"]}
    reserved = targets["max_reserved_input_tokens"]
    if reserved is not None:
        result["num_ctx"] = reserved + assessment["max_output_tokens"]
    if assessment["input_chars"] > result["max_input_chars"]:
        result.update(fits=False, reason_code="max_input_chars")
    elif reserved is not None and assessment["reserved_input_tokens"] > reserved:
        result.update(fits=False, reason_code="num_ctx")
    return result


def _metadata(original, presented, first, final, targets, previous_hash=None, elided_provenance=None):
    evidence = []
    before = original.get("evidence", [])
    after = presented.get("evidence", [])
    for source, shown in zip(before, after):
        if not isinstance(source, dict) or not isinstance(shown, dict):
            continue
        records = source.get("summary", {}).get("records", [])
        kept = shown.get("summary", {}).get("records", [])
        records = records if isinstance(records, list) else []
        kept = kept if isinstance(kept, list) else []
        shown_events = shown.get("event_ids", [])
        evidence.append({
            "id": shown.get("id"), "task_id": shown.get("task_id"),
            "shown_event_ids": list(shown_events),
            "shown_record_ids": [record["id"] for record in kept
                                 if isinstance(record, dict) and isinstance(record.get("id"), str)],
            "removed_event_ids": [event for event in source.get("event_ids", [])
                                  if event not in shown_events],
            "omitted_record_count": len(records) - len(kept),
            "presentation": copy.deepcopy(shown.get("presentation")),
        })
    # v2 added the provenance summary ahead of example removal and v3 the
    # cohort values after it; the label distinguishes traces across changes.
    result = {"strategy": "provenance_summary_then_whole_record_examples_then_cohort_values_v3",
              "original_assessment": first,
              "assessment": final, "targets": targets, "evidence": evidence,
              "elided_provenance_fields": elided_provenance or {},
              "omitted_cohort_values": len(_cohort_values(original)) - len(_cohort_values(presented)),
              "previous_response_omitted": previous_hash is not None}
    if isinstance(original.get("window_events"), list):
        shown = presented.get("window_events") if isinstance(presented.get("window_events"), list) else []
        result["window_events"] = {
            "shown_record_ids": [record["id"] for record in shown
                                 if isinstance(record, dict) and isinstance(record.get("id"), str)],
            "omitted_record_count": len(original["window_events"]) - len(shown),
            "presentation": copy.deepcopy(presented.get("window_presentation"))}
    shortfall = {"input_chars": max(0, final["input_chars"] - targets["max_input_chars"]),
                 "reserved_input_tokens": (0 if targets["max_reserved_input_tokens"] is None else
                                            max(0, final["reserved_input_tokens"] - targets["max_reserved_input_tokens"]))}
    result["target_satisfied"] = not any(shortfall.values())
    if not result["target_satisfied"]:
        result["headroom_shortfall"] = shortfall
    if previous_hash is not None:
        result["previous_response_sha256"] = previous_hash
    return result


def fit_request(backend, role, system, payload, *, peer_headroom=None):
    """Return an independently packed payload and reconstructable trace metadata.

    Backends without request inspection retain their existing behavior. A request
    that already fits its presentation target is returned by identity. Initial
    executors reserve 30% of input capacity for later peer judgments by default;
    pass peer_headroom=0 when there will be no debate or synthesis. Subsequent
    stages use full capacity. Headroom is a soft target: immutable evidence that
    fits actual provider limits is retained with a recorded shortfall. Packing
    never changes provider budgets or exact aggregates, truncates strings, or
    consumes model calls. Actual size and cumulative budget failures are explicit.
    """
    inspect = getattr(backend, "inspect_request", None)
    if not callable(inspect):
        return payload, {}
    if peer_headroom is None:
        peer_headroom = 0.30 if role in {"executor_a", "executor_b"} and payload.get("evidence") else 0.0
    if (isinstance(peer_headroom, bool) or not isinstance(peer_headroom, (int, float))
            or not math.isfinite(peer_headroom) or not 0 <= peer_headroom < 1):
        raise ValueError("peer_headroom must be a finite fraction from zero up to, but excluding, one")
    first = inspect(role, system, payload)
    # Repeated source provenance is dropped before anything else, because
    # eliding boilerplate is always preferable to omitting evidence.
    presented, elided = _elide_provenance(payload)
    actual = inspect(role, system, presented) if elided else first
    targets = _targets(actual, peer_headroom)
    assessment = _packing_assessment(actual, targets)
    if assessment["fits"]:
        return presented, _metadata(payload, presented, first, actual, targets, elided_provenance=elided)
    presented = copy.deepcopy(presented) if not elided else presented
    previous_hash = None
    # Invalid model text is less useful than original evidence for a repair.
    if "previous_response" in presented:
        previous_hash = sha256(_json(presented.pop("previous_response")).encode("utf-8")).hexdigest()
        presented["previous_response_omitted"] = {
            "sha256": previous_hash,
            "reason": "Invalid previous response omitted to fit request; use validation_feedback.",
        }
        actual = inspect(role, system, presented)
        assessment = _packing_assessment(actual, targets)
        if assessment["fits"]:
            return presented, _metadata(payload, presented, first, actual, targets, previous_hash, elided)

    pins = _peer_pins(presented)
    pinned_events = set().union(*pins.values()) if pins else set()
    states = []
    for item in presented.get("evidence", []):
        if not isinstance(item, dict) or not isinstance(item.get("summary"), dict):
            continue
        # Generated Python summaries have no standardized records contract;
        # a field named records could itself contain exact aggregate facts.
        if not isinstance(item.get("query"), dict) or item["query"].get("aggregate") != "records":
            continue
        records = item["summary"].get("records")
        if not isinstance(records, list):
            continue
        states.append({"item": item, "original_count": len(records), "removed": 0,
                       "previous_presentation": copy.deepcopy(item.get("presentation")),
                       "pins": pins.get(item.get("id"), set())})
    if isinstance(presented.get("window_events"), list):
        # Window records live on the payload itself; a pseudo evidence item
        # lets the same thinning loop shrink them with the same accounting.
        # Records the tools cite are the evidence behind the findings and are
        # kept like peer-cited ones; uncited samples are thinned first.
        tool_cited = {record["id"] for record in presented["window_events"]
                      if isinstance(record, dict) and record.get("cited_by") and isinstance(record.get("id"), str)}
        states.append({"item": _WindowView(presented), "original_count": len(presented["window_events"]),
                       "removed": 0, "previous_presentation": copy.deepcopy(presented.get("window_presentation")),
                       "pins": pinned_events | tool_cited})

    while not assessment["fits"]:
        _require_size_failure(assessment)
        dimension = 0 if assessment["reason_code"] == "max_input_chars" else 1
        excess = (assessment["input_chars"] - assessment["max_input_chars"] if dimension == 0
                  else assessment["reservation_tokens"] - assessment["num_ctx"])
        saved = 0
        removed_in_batch = 0
        # Inspect the complete request after a useful batch, rather than once
        # per example. Fragment sizes include JSON escaping and UTF-8 bytes.
        while saved < excess + 128:
            choices = []
            for state in states:
                records = state["item"]["summary"]["records"]
                # Records are cited by their own IDs, listed in event_ids or not.
                event_ids = set(state["item"].get("event_ids", [])) | {
                    record["id"] for record in records if isinstance(record, dict) and isinstance(record.get("id"), str)}
                eligible = [(index, _sizes(record)[dimension]) for index, record in enumerate(records)
                            if _record_example(record, event_ids) and record["id"] not in state["pins"]]
                if eligible:
                    choices.append((state, eligible, len(records)))
            if not choices:
                # Cohort values go only to meet the provider's real limits,
                # never for peer headroom alone.
                if actual["fits"]:
                    break
                dropped = _drop_least_distinctive(presented, dimension)
                if dropped is None:
                    break
                saved += dropped
                removed_in_batch += 1
                continue
            # Retain at least one example for every tool while possible. Among
            # the rest, trim the largest remaining evidence footprint, dropping
            # its largest example so one enormous row does not starve all tools.
            multi = [choice for choice in choices if choice[2] > 1]
            state, eligible, _ = max(multi or choices, key=lambda choice: sum(size for _, size in choice[1]))
            item = state["item"]
            before_size = _sizes(item)[dimension]
            index = max(eligible, key=lambda pair: pair[1])[0]
            record = item["summary"]["records"].pop(index)
            event_id = record.get("id")
            # A repeated record ID remains citable while any corresponding
            # record is visible. Normalized inputs have unique event IDs.
            if "event_ids" in item and not any(isinstance(row, dict) and row.get("id") == event_id
                                               for row in item["summary"]["records"]):
                item["event_ids"] = [event for event in item["event_ids"] if event != event_id]
            item["truncated"] = True
            state["removed"] += 1
            item["presentation"] = {
                "original_record_count": state["original_count"],
                "shown_record_count": len(item["summary"]["records"]),
                "omitted_record_count": state["removed"],
                "reason": ("Request presentation limit (including peer headroom when configured); "
                           "omitted examples are not evidence of absence."),
            }
            if state["previous_presentation"] is not None:
                item["presentation"]["prior"] = state["previous_presentation"]
            saved += before_size - _sizes(item)[dimension]
            removed_in_batch += 1
        actual = inspect(role, system, presented)
        assessment = _packing_assessment(actual, targets)
        if not assessment["fits"] and not removed_in_batch:
            if actual["fits"]:
                # Peer headroom is useful capacity planning, never a reason to
                # reject immutable facts that fit the real provider limits.
                break
            raise BudgetExceeded(
                "Cannot fit request while preserving exact aggregates, query scope, "
                "and peer-cited evidence. All removable record examples and cohort values have been omitted; "
                + (assessment.get("reason") or
                   f"Presentation target remains exceeded (peer_headroom_fraction={peer_headroom}, "
                   f"max_input_chars={targets['max_input_chars']}, "
                   f"max_reserved_input_tokens={targets['max_reserved_input_tokens']}).")
            )
    return presented, _metadata(payload, presented, first, actual, targets, previous_hash, elided)
