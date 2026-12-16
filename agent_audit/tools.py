"""Validated, deterministic query tools over local logs.

Model-created tool specifications are data, never code or SQL. URLs and command
strings inside logs remain inert values; this module makes no network requests.
All matching events contribute to totals even when evidence examples are capped.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
import threading
from collections import OrderedDict
from datetime import datetime
from typing import Any

from . import jsonio
from .data import DataError, LogStore, _timestamp, is_label_key


class ToolError(ValueError):
    """Invalid tool specification or an evidence result that cannot fit safely."""


_FIELD = re.compile(r"(?:id|timestamp|user|activity|hour|weekday|date|fields\.[A-Za-z_$][A-Za-z0-9_.$-]*)\Z")
# hour (0-23), weekday (0=Monday..6=Sunday) and date (YYYY-MM-DD) are derived
# from the canonical UTC timestamp so after-hours and per-day checks need no
# temporal arithmetic in the specification language.
_DERIVED = frozenset({"hour", "weekday", "date"})
# The engine already scopes every query to one subject. A filter on the
# subject or on an event identifier can only hard-code a sampled example, which
# was the failure mode of the first benchmark runs: tools built for two sampled
# users returned nothing for everyone else.
_SUBJECT_BOUND = frozenset({"id", "user"})
_OPS = frozenset({"eq", "ne", "contains", "not_contains", "contains_any", "not_contains_any",
                  "in", "not_in", "gt", "gte", "lt", "lte", "between", "exists"})
_MISSING = object()


_json = jsonio.dumps


def _field(value: Any, *, filtering: bool = False) -> str:
    if not isinstance(value, str) or not _FIELD.fullmatch(value):
        raise ToolError("Fields must be timestamp, activity, hour, weekday, date, or fields.NAME")
    if value.startswith("fields.") and any(not part or is_label_key(part) for part in value.split(".")[1:]):
        raise ToolError("Empty field path segments and evaluation label fields are not queryable")
    if filtering and value in _SUBJECT_BOUND:
        raise ToolError("Filters on user or id are not allowed: the engine already scopes every "
                        "query to the audited subject, so such a filter can only hard-code a sampled example")
    return value


def normalize_field_names(spec: dict[str, Any], known_fields: set[str] | frozenset[str]) -> dict[str, Any]:
    """Rewrite an attribute name to the known path it can only mean.

    Local models reliably write ``zeek.history`` for ``fields.zeek.history``,
    or ``fields.history`` when the record nests it under ``zeek``; each such
    slip previously cost a full tool-repair round trip. A name is rewritten
    only when it is not itself a known path and exactly one known path ends
    with it, so an ambiguous or genuinely unknown field is left as written.
    """
    query = spec.get("query") if isinstance(spec, dict) else None
    if not isinstance(query, dict):
        return spec
    changed = False

    def prefixed(name: Any) -> Any:
        nonlocal changed
        if not isinstance(name, str) or not name or name in known_fields:
            return name
        if not _FIELD.fullmatch(name) and "fields." + name in known_fields:
            changed = True
            return "fields." + name
        if _FIELD.fullmatch(name) and not name.startswith("fields."):
            return name  # timestamp, activity, hour, weekday, date, user, id
        tail = name[len("fields."):] if name.startswith("fields.") else name
        matches = [path for path in known_fields if path.endswith("." + tail)]
        if len(matches) == 1:
            changed = True
            return matches[0]
        return name

    filters = query.get("filters")
    new_filters = ([{**condition, "field": prefixed(condition.get("field"))} if isinstance(condition, dict) else condition
                    for condition in filters] if isinstance(filters, list) else filters)
    new_query = {**query, "filters": new_filters} if isinstance(filters, list) else dict(query)
    if "group_by" in query:
        new_query["group_by"] = prefixed(query["group_by"])
    return {**spec, "query": new_query} if changed else spec


def field_paths(events: list[dict[str, Any]]) -> set[str]:
    """Every ``fields.``-prefixed attribute path present in the supplied events."""
    paths: set[str] = set()

    def walk(value: Any, prefix: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(key, str) and key:
                    paths.add(prefix + key)
                    walk(item, prefix + key + ".")

    for event in events:
        if isinstance(event, dict) and isinstance(event.get("fields"), dict):
            walk(event["fields"], "fields.")
    return paths


def _scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, bool, int)) or isinstance(value, float) and math.isfinite(value)


# Spellings of the query language that can mean only one thing. The Tool
# Builder prompt does not teach the language, so a query is accepted in the
# forms models write when each has exactly one reading; anything else still
# fails validation, with an error that names the accepted forms.
_KEY_ALIASES = {"field": ("key", "attribute", "path", "column"),
                "op": ("operator", "comparison", "condition", "operation"),
                "value": ("values", "val")}
_OP_ALIASES = {
    "eq": ("==", "=", "equals", "equal", "is", "is_equal"),
    "ne": ("!=", "<>", "not_equals", "not_equal", "neq", "is_not"),
    "gt": (">", "greater_than"), "gte": (">=", "ge", "greater_than_or_equal", "at_least"),
    "lt": ("<", "less_than"), "lte": ("<=", "le", "less_than_or_equal", "at_most"),
    "in": ("one_of", "any_of", "is_in"), "not_in": ("nin", "not_one_of", "none_of", "is_not_in"),
    "contains": ("includes", "has_substring", "substring"),
    "not_contains": ("does_not_contain", "excludes", "not_includes"),
    "between": ("range", "in_range"), "exists": ("present", "is_present", "has_field"),
}
_OP_SPELLINGS = {alias: op for op, aliases in _OP_ALIASES.items() for alias in aliases}
_NOT_EXISTS = frozenset({"not_exists", "missing", "absent", "is_missing", "not_present"})
# An operator meant for one value, given a list, means the list form, and the
# reverse for the substring pair. eq/ne with a list and in/not_in with a single
# string are not swapped the other way: "in" with a string could mean either a
# member or a substring.
_LIST_FORMS = {"eq": "in", "ne": "not_in", "contains": "contains_any", "not_contains": "not_contains_any"}
_SCALAR_FORMS = {"contains_any": "contains", "not_contains_any": "not_contains"}
_AGGREGATES = {"count": ("total", "number"), "records": ("list", "events", "examples", "rows"),
               "group_count": ("group_by", "groupby", "count_by", "count_per", "grouped_count")}
_AGGREGATE_SPELLINGS = {alias: name for name, aliases in _AGGREGATES.items() for alias in (name, *aliases)}
_QUERY_KEYS = ("activity_types", "filters", "aggregate", "group_by", "limit")
_FILTER_FORM = '{"field": "fields.NAME", "op": "eq", "value": "x"}'


def _renamed(item: dict[str, Any], canonical: str, aliases: tuple[str, ...]) -> dict[str, Any]:
    """``item`` with its one alias key renamed; untouched when that is ambiguous."""
    present = [alias for alias in aliases if alias in item]
    if canonical in item or len(present) != 1:
        return item  # validation then reports the conflict rather than picking one
    return {(canonical if key == present[0] else key): value for key, value in item.items()}


def _condition(condition: Any) -> Any:
    if not isinstance(condition, dict):
        return condition
    if len(condition) == 1:
        (field, value), = condition.items()
        if field not in {key for keys in _KEY_ALIASES.items() for key in (keys[0], *keys[1])}:
            # {"fields.method": "GET"} is an equality test, a list a membership test.
            return {"field": field, "op": "in" if isinstance(value, list) else "eq", "value": value}
    for canonical, aliases in _KEY_ALIASES.items():
        condition = _renamed(condition, canonical, aliases)
    op = condition.get("op")
    if not isinstance(op, str):
        return condition
    spelled = op.strip().lower().replace(" ", "_").replace("-", "_")
    if spelled in _NOT_EXISTS:
        value = condition.get("value", True)
        return {**condition, "op": "exists", "value": (not value) if isinstance(value, bool) else value}
    op = _OP_SPELLINGS.get(spelled, spelled)
    condition = {**condition, "op": op}
    if op == "exists" and "value" not in condition:
        condition["value"] = True
    value = condition.get("value")
    if isinstance(value, list) and op in _LIST_FORMS:
        condition["op"] = _LIST_FORMS[op]
    elif isinstance(value, str) and op in _SCALAR_FORMS:
        condition["op"] = _SCALAR_FORMS[op]
    return condition


def normalize_query(spec: Any) -> Any:
    """``spec`` with every unambiguous spelling of the query language made canonical.

    Idempotent, and the caller's specification is not mutated. A filter that
    carries two spellings of one key is left as it is, so validation reports
    the conflict instead of silently preferring one.
    """
    if not isinstance(spec, dict) or not isinstance(spec.get("query"), dict):
        return spec
    spec, query = dict(spec), dict(spec["query"])
    # The Python Tool Builder's schema puts activity_types and params beside the query.
    if "activity_types" in spec and ("activity_types" not in query or query["activity_types"] == spec["activity_types"]):
        query["activity_types"] = spec.pop("activity_types")
    if not spec.get("params", True):
        spec.pop("params")
    if isinstance(query.get("activity_types"), str):
        query["activity_types"] = [query["activity_types"]]
    if "activity_types" not in query and isinstance(query.get("activity_type"), str):
        query["activity_types"] = [query.pop("activity_type")]
    filters = query.get("filters", [])
    if filters is None:
        filters = []
    elif isinstance(filters, dict):
        filters = [{field: value} for field, value in filters.items()]
    if isinstance(filters, list):
        filters = [_condition(condition) for condition in filters]
    query["filters"] = filters
    query = _renamed(query, "group_by", ("groupby", "group"))
    aggregate = query.get("aggregate")
    if isinstance(aggregate, str):
        query["aggregate"] = _AGGREGATE_SPELLINGS.get(aggregate.strip().lower().replace(" ", "_"), aggregate)
    elif aggregate is None and "aggregate" not in query:
        # Records carry the exact count too, so they lose nothing a count gives.
        query["aggregate"] = "group_count" if "group_by" in query else "records"
    spec["query"] = query
    return spec


def validate_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Validate the full schema eagerly and return an independent normalized copy."""
    if not isinstance(spec, dict):
        raise ToolError("Tool specification must be an object")
    spec = normalize_query(spec)
    required = {"name", "task_id", "description", "kind", "query"}
    if set(spec) != required:
        raise ToolError("Tool specification must contain exactly name, task_id, description, kind, and query, "
                        f"not {sorted(set(spec) - required) or 'only ' + str(sorted(spec))}")
    for key in ("name", "task_id", "description"):
        if not isinstance(spec[key], str) or not spec[key].strip():
            raise ToolError(f"{key} must be a nonempty string")
    if len(spec["name"]) > 128 or len(spec["task_id"]) > 128 or len(spec["description"]) > 4000:
        raise ToolError("Tool name/task_id must be <=128 characters and description <=4000")
    if spec["kind"] != "query":
        raise ToolError("The declarative engine supports only kind=query")
    query = spec["query"]
    if not isinstance(query, dict) or set(query) - set(_QUERY_KEYS):
        raise ToolError("query must be an object with only " + ", ".join(_QUERY_KEYS)
                        + (f", not {sorted(set(query) - set(_QUERY_KEYS))}" if isinstance(query, dict) else ""))
    if not isinstance(query.get("aggregate"), str) or query["aggregate"] not in {"count", "records", "group_count"}:
        raise ToolError("aggregate must be count, records, or group_count")
    activities = query.get("activity_types")
    if not isinstance(activities, list) or any(not isinstance(item, str) or not item.strip() for item in activities):
        raise ToolError("activity_types must be a list of nonempty strings (empty means all activities)")
    filters = query.get("filters")
    if not isinstance(filters, list) or len(filters) > 100:
        raise ToolError("filters must be a list with at most 100 conditions")
    for condition in filters:
        if not isinstance(condition, dict) or set(condition) != {"field", "op", "value"}:
            raise ToolError(f"Each filter must contain exactly field, op, and value, like {_FILTER_FORM}")
        _field(condition["field"], filtering=True)
        op, value = condition["op"], condition["value"]
        if not isinstance(op, str) or op not in _OPS:
            raise ToolError(f"Unsupported filter operator {op!r}; use one of " + ", ".join(sorted(_OPS))
                            + " (filters are ANDed; no regular expressions)")
        if op in {"in", "not_in"}:
            if not isinstance(value, list) or len(value) > 10000 or any(not _scalar(item) for item in value):
                raise ToolError(f"{op} requires a list of at most 10000 finite scalar values")
        elif op in {"contains_any", "not_contains_any"}:
            if not isinstance(value, list) or not value or len(value) > 1000 or any(not isinstance(item, str) or not item for item in value):
                raise ToolError(f"{op} requires a nonempty list of nonempty strings")
        elif op == "between":
            if (not isinstance(value, list) or len(value) != 2 or any(not _scalar(item) or item is None or isinstance(item, bool) for item in value)
                    or type(value[0]) is not type(value[1]) and not all(isinstance(item, (int, float)) for item in value)):
                raise ToolError("between requires a two-element [low, high] list of strings or numbers")
        elif not _scalar(value):
            raise ToolError("Filter values must be finite JSON scalars")
        if op in {"gt", "gte", "lt", "lte"} and (value is None or isinstance(value, bool)):
            raise ToolError("Ordered comparisons require a string or number")
        if op in {"contains", "not_contains"} and not isinstance(value, str):
            raise ToolError(f"{op} requires a string")
        if op == "exists" and type(value) is not bool:
            raise ToolError("exists requires a boolean")
        if condition["field"] in _DERIVED and condition["field"] != "date":
            numbers = value if isinstance(value, list) else [value]
            if op == "exists" or any(isinstance(item, bool) or not isinstance(item, int) for item in numbers):
                raise ToolError(f"{condition['field']} filters compare against integers")
    _reject_contradictions(filters)
    limit = query.get("limit", 20)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= 10000:
        raise ToolError("limit must be an integer from 0 through 10000")
    if query["aggregate"] == "group_count":
        _field(query.get("group_by"))
    elif "group_by" in query:
        raise ToolError("group_by is valid only with group_count")
    normalized = copy.deepcopy(spec)
    normalized["query"]["limit"] = limit
    normalized["query"]["activity_types"] = sorted(set(activities))
    for condition in normalized["query"]["filters"]:
        if condition["field"] == "timestamp" and condition["op"] not in {"contains", "not_contains", "contains_any", "not_contains_any", "exists"}:
            try:
                if isinstance(condition["value"], list):
                    condition["value"] = [_timestamp(value) for value in condition["value"]]
                else:
                    condition["value"] = _timestamp(condition["value"])
            except DataError as exc:
                raise ToolError(f"Timestamp filters require timezone-aware ISO values: {exc}") from exc
    return normalized


def _derived(event: dict[str, Any], field: str) -> Any:
    stamp = event.get("timestamp")
    if not isinstance(stamp, str) or len(stamp) < 19:
        return _MISSING
    if field == "date":
        return stamp[:10]
    if field == "hour":
        try:
            return int(stamp[11:13])
        except ValueError:
            return _MISSING
    try:
        return datetime.strptime(stamp[:10], "%Y-%m-%d").weekday()
    except ValueError:
        return _MISSING


def _reject_contradictions(filters: list[dict[str, Any]]) -> None:
    """Refuse filter sets that can never match, the two ways models write them.

    Filters are ANDed. Two substring tests on one field ("contains yahoo AND
    contains gmail") or an empty numeric range ("hour lt 8 AND hour gte 19")
    were meant as alternatives; both silently return nothing. A live run
    produced each of them.
    """
    by_field: dict[str, list[dict[str, Any]]] = {}
    for condition in filters:
        by_field.setdefault(condition["field"], []).append(condition)
    for field, conditions in by_field.items():
        substring = [c for c in conditions if c["op"] in {"contains", "contains_any"}]
        if len(substring) > 1:
            raise ToolError(f"Two substring filters on {field} are ANDed and match only records containing "
                            "both; use one contains_any filter with the alternatives instead")
        # Tightest lower and upper bound, remembering whether either is strict:
        # gte 7 AND lte 7 keeps exactly one value, gt 7 AND lte 7 keeps none.
        lows = [(c["value"], c["op"] == "gt") for c in conditions
                if c["op"] in {"gt", "gte"} and isinstance(c["value"], (int, float))]
        highs = [(c["value"], c["op"] == "lt") for c in conditions
                 if c["op"] in {"lt", "lte"} and isinstance(c["value"], (int, float))]
        if lows and highs:
            low, low_strict = max(lows)
            high, high_strict = min(highs, key=lambda bound: (bound[0], not bound[1]))
            if low > high or (low == high and (low_strict or high_strict)):
                raise ToolError(f"The numeric bounds on {field} exclude every value; for hours outside a range "
                                "use not_in with the excluded hours, or between for a range")


def _value(event: dict[str, Any], field: str) -> Any:
    if field in _DERIVED:
        return _derived(event, field)
    return _resolve(event, field.split("."))


def _resolve(value: Any, parts: list[str]) -> Any:
    """Walk a dotted path, allowing keys that themselves contain dots.

    Zeek records carry keys such as ``id.orig_h``; the greedy join means
    ``fields.zeek.id.orig_h`` reaches them while plain nested paths still work.
    """
    if not parts:
        return value
    if not isinstance(value, dict):
        return _MISSING
    for length in range(1, len(parts) + 1):
        key = ".".join(parts[:length])
        if key in value:
            found = _resolve(value[key], parts[length:])
            if found is not _MISSING:
                return found
    return _MISSING


def _equal(left: Any, right: Any) -> bool:
    # Python's True == 1 is inappropriate for typed JSON log filtering.
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    return left == right


def _matches(event: dict[str, Any], condition: dict[str, Any]) -> bool:
    actual, expected, op = _value(event, condition["field"]), condition["value"], condition["op"]
    if op == "exists":
        return (actual is not _MISSING) == expected
    if actual is _MISSING:
        return False  # A missing attribute is distinct from an explicit JSON null.
    if op == "eq":
        return _equal(actual, expected)
    if op == "ne":
        return not _equal(actual, expected)
    if op in {"contains", "not_contains"}:
        hit = expected in actual if isinstance(actual, str) else any(_equal(item, expected) for item in actual) if isinstance(actual, list) else False
        return hit if op == "contains" else not hit
    if op in {"contains_any", "not_contains_any"}:
        hit = (any(needle in actual for needle in expected) if isinstance(actual, str)
               else any(_equal(item, needle) for item in actual for needle in expected) if isinstance(actual, list) else False)
        return hit if op == "contains_any" else not hit
    if op in {"in", "not_in"}:
        hit = any(_equal(actual, item) for item in expected)
        return hit if op == "in" else not hit
    if op == "between":
        low, high = expected
        compatible = (isinstance(actual, str) and isinstance(low, str)) or (
            isinstance(actual, (int, float)) and not isinstance(actual, bool) and isinstance(low, (int, float)))
        return compatible and low <= actual <= high
    compatible = (isinstance(actual, str) and isinstance(expected, str)) or (
        isinstance(actual, (int, float)) and not isinstance(actual, bool)
        and isinstance(expected, (int, float)) and not isinstance(expected, bool))
    if not compatible:
        return False
    if op == "gt":
        return actual > expected
    if op == "gte":
        return actual >= expected
    if op == "lt":
        return actual < expected
    return actual <= expected


class ToolEngine:
    """Run safe local queries with exact totals and bounded evidence output."""

    def __init__(self, store: LogStore, max_evidence_events: int = 20, max_output_chars: int = 12000):
        for name, value in (("max_evidence_events", max_evidence_events), ("max_output_chars", max_output_chars)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ToolError(f"{name} must be a nonnegative integer")
        if max_output_chars < 128:
            raise ToolError("max_output_chars must be at least 128")
        self.store = store
        self.max_evidence_events = max_evidence_events
        self.max_output_chars = max_output_chars
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._cached_fingerprint: str | None = None
        # Guards the cache and counters; queries run outside it.
        self._lock = threading.Lock()
        self.cache_hits = 0
        self.executions = 0

    def execute(self, spec: dict[str, Any], user: str, start: str | None = None,
                end: str | None = None) -> dict[str, Any]:
        """Run one query over a user's history, or over the [start, end) window of it."""
        normalized = validate_spec(spec)
        if not isinstance(user, str) or not user.strip():
            raise ToolError("user must be a nonempty string")
        fingerprint = self.store.fingerprint()
        key = hashlib.sha256(_json({"data": fingerprint, "spec": normalized, "user": user,
                                   "window": [start, end],
                                   "max_evidence_events": self.max_evidence_events,
                                   "max_output_chars": self.max_output_chars}).encode("utf-8")).hexdigest()
        with self._lock:
            if fingerprint != self._cached_fingerprint:
                self._cache.clear()
                self._cached_fingerprint = fingerprint
            if key in self._cache:
                self.cache_hits += 1
                self._cache.move_to_end(key)
                return copy.deepcopy(self._cache[key])
        query = normalized["query"]
        aggregate, count = query["aggregate"], 0
        limit = min(query["limit"], self.max_evidence_events)
        records: list[dict[str, Any]] = []
        event_ids: list[str] = []
        groups: dict[str, dict[str, Any]] = {}
        try:
            events = self.store.iter_events(user, query["activity_types"] or None, start, end)
        except DataError as exc:
            raise ToolError(f"Invalid window bounds: {exc}") from exc
        for event in events:
            if not all(_matches(event, condition) for condition in query["filters"]):
                continue
            count += 1
            if len(event_ids) < limit:
                event_ids.append(event["id"])
                if aggregate == "records":
                    records.append(event)
            if aggregate == "group_count":
                value = _value(event, query["group_by"])
                if value is _MISSING:
                    value = None
                if not _scalar(value):
                    raise ToolError("group_by must resolve to scalar values, not objects or arrays")
                group_key = _json(value)
                if len(group_key) > self.max_output_chars or len(groups) > self.max_output_chars:
                    raise ToolError("Exact aggregate exceeds max_output_chars; narrow the group query")
                bucket = groups.setdefault(group_key, {"value": value, "count": 0})
                bucket["count"] += 1
        summary: dict[str, Any] = {"count": count}
        if aggregate == "records":
            summary["records"] = records
        elif aggregate == "group_count":
            summary["groups"] = [groups[key] for key in sorted(groups)]
            summary["group_by"] = query["group_by"]
        result = {"id": key, "tool_name": normalized["name"], "task_id": normalized["task_id"],
                  "user": user, "query": query, "summary": summary,
                  "event_ids": event_ids, "truncated": count > len(event_ids)}
        if start is not None or end is not None:
            result["window"] = {"start": start, "end": end}
        # Remove whole examples, never slice serialized JSON or hide count totals.
        while len(_json(result)) > self.max_output_chars and event_ids:
            if aggregate == "records":
                # Drop the largest example so one enormous event cannot crowd
                # out every short, otherwise useful evidence record.
                index = max(range(len(records)), key=lambda item: len(_json(records[item])))
                records.pop(index)
                event_ids.pop(index)
            else:
                event_ids.pop()
            result["truncated"] = True
        if len(_json(result)) > self.max_output_chars:
            raise ToolError("Exact aggregate exceeds max_output_chars even without examples; narrow the query or increase the bound")
        with self._lock:
            self.executions += 1
            self._cache[key] = copy.deepcopy(result)
            if len(self._cache) > 256:
                self._cache.popitem(last=False)
        return result
