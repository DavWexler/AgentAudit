"""Behavioral checks for complete-history evidence and safe log ingestion."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from agent_audit.data import DataError, LogStore
from agent_audit.tools import ToolEngine, ToolError, field_paths, normalize_field_names, validate_spec


def event(index: int, **changes):
    record = {"id": f"event-{index:04d}", "timestamp": f"2024-01-01T12:{index % 60:02d}:00Z",
              "user": "alice", "activity": "http", "fields": {"bytes": index, "domain": "example.org"}}
    record.update(changes)
    return record


def spec(aggregate="count", filters=None, **query):
    return {"name": "inspect_http", "task_id": "task-1", "description": "Inspect the complete HTTP history",
            "kind": "query", "query": {"activity_types": ["http"], "filters": filters or [], "aggregate": aggregate, **query}}


class DataToolsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.store = LogStore(self.root / "events.sqlite")

    def tearDown(self):
        self.store.close()
        self.temporary.cleanup()

    def write(self, name, events):
        path = self.root / name
        path.write_text("".join(json.dumps(record) + "\n" for record in events), encoding="utf-8")
        return path

    def test_normalization_labels_and_provenance(self):
        path = self.write("input.jsonl", [event(1, timestamp="2024-01-01T08:00:00-04:00", label=1,
                                              fields={"malicious": True, "nested": {"ground_truth": "bad", "real": 7}})])
        before = path.read_bytes()
        self.assertEqual(self.store.ingest(path), 1)
        result = self.store.events("alice")[0]
        self.assertEqual(result["timestamp"], "2024-01-01T12:00:00.000000Z")
        self.assertNotIn("label", result)
        self.assertEqual(result["fields"]["nested"], {"real": 7})
        self.assertNotIn("malicious", result["fields"])
        self.assertEqual(result["fields"]["_source"]["line"], 1)
        self.assertEqual(len(result["fields"]["_source"]["sha256"]), 64)
        self.assertEqual(before, path.read_bytes())
        self.assertEqual(self.store.summary()["sources"][0]["event_count"], 1)

    def test_missing_authorization_is_distinct_from_null_or_approval(self):
        self.store.ingest(self.write("missing.jsonl", [event(1, fields={}),
            event(2, fields={"authorized": None}), event(3, fields={"authorized": True})]))
        engine = ToolEngine(self.store)
        missing = engine.execute(spec(filters=[{"field": "fields.authorized", "op": "exists", "value": False}]), "alice")
        explicit_null = engine.execute(spec(filters=[{"field": "fields.authorized", "op": "eq", "value": None}]), "alice")
        self.assertEqual(missing["event_ids"], ["event-0001"])
        self.assertEqual(explicit_null["event_ids"], ["event-0002"])
        with self.assertRaises(ToolError):
            validate_spec(spec(filters=[{"field": "fields.authorized", "op": "exists", "value": "false"}]))

    def test_duplicate_ingest_and_malformed_ingest_are_atomic(self):
        self.store.ingest(self.write("base.jsonl", [event(1)]))
        fingerprint = self.store.fingerprint()
        for name, records in (("duplicate.jsonl", [event(2), event(1)]),
                              ("invalid.jsonl", [event(2), event(3, surprising="attribute")])):
            with self.subTest(name=name), self.assertRaises(DataError):
                self.store.ingest(self.write(name, records))
            self.assertEqual(self.store.summary()["event_count"], 1)
            self.assertEqual(self.store.fingerprint(), fingerprint)
            self.assertEqual(len(self.store.summary()["sources"]), 1)

    def test_duplicate_id_within_file_is_atomic(self):
        with self.assertRaises(DataError):
            self.store.ingest(self.write("duplicate.jsonl", [event(1), event(1)]))
        self.assertEqual(self.store.subjects(), [])

    def test_rejects_noncanonical_inputs_and_spoofed_provenance(self):
        for index, record in enumerate((event(1, timestamp="2024-01-01T12:00:00"),
                                        event(1, fields={"_source": {"sha256": "forged"}}),
                                        event(1, fields={"value": float("nan")}),
                                        event(1, user=12), event(1, fields=[]))):
            with self.subTest(record=index), self.assertRaises(DataError):
                self.store.ingest(self.write(f"invalid-{index}.jsonl", [record]))
        path = self.root / "duplicates.jsonl"
        path.write_text('{"id":"a","id":"b"}\n', encoding="utf-8")
        with self.assertRaises(DataError):
            self.store.ingest(path)

    def test_cert_adapter_preserves_actions_strips_labels_and_requires_activity(self):
        path = self.root / "logon.csv"
        path.write_text('id,date,user,pc,activity,malicious\n1,01/02/2010 08:15:00,alice,PC-1,Logon,1\n', encoding="utf-8")
        self.assertEqual(self.store.ingest(path), 1)
        result = self.store.events("alice")[0]
        self.assertEqual(result["activity"], "logon")
        self.assertEqual(result["timestamp"], "2010-01-02T08:15:00.000000Z")
        self.assertEqual(result["fields"]["action"], "Logon")
        self.assertNotIn("malicious", result["fields"])
        other = self.root / "unknown.csv"
        other.write_text("id,date,user,pc\n2,01/02/2010 08:16:00,bob,PC-2\n", encoding="utf-8")
        with self.assertRaises(DataError):
            self.store.ingest(other)
        self.store.ingest(other, format="cert_csv", activity="device")
        self.assertEqual(self.store.activity_types(), ["device", "logon"])

    def test_canonical_csv_and_csv_shape_validation(self):
        path = self.root / "events.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "timestamp", "user", "activity", "fields", "ground_truth"])
            writer.writeheader()
            writer.writerow({**event(1), "fields": json.dumps({"domain": "example.org"}), "ground_truth": "malicious"})
        self.store.ingest(path)
        self.assertEqual(self.store.events("alice")[0]["fields"]["domain"], "example.org")
        for name, contents in (("bad.csv", "id,timestamp,user,activity\nx,2024-01-01T00:00:00Z,a,http,extra\n"),
                               ("headers.csv", "id,id,user,activity\nx,x,a,http\n")):
            invalid = self.root / name
            invalid.write_text(contents, encoding="utf-8")
            with self.assertRaises(DataError):
                self.store.ingest(invalid)

    def test_ordering_and_deterministic_sampling(self):
        records = [event(index, activity="file" if index % 2 else "http") for index in reversed(range(120))]
        self.store.ingest(self.write("all.jsonl", records))
        events = self.store.events("alice")
        self.assertEqual(events, sorted(events, key=lambda row: (row["timestamp"], row["id"])))
        sample = self.store.sample_by_activity(3, seed=42)
        self.assertEqual(sample, self.store.sample_by_activity(3, seed=42))
        self.assertEqual({key: len(value) for key, value in sample.items()}, {"file": 3, "http": 3})
        self.assertEqual(self.store.sample_by_activity(0), {"file": [], "http": []})
        self.assertEqual(self.store.events("alice", []), [])

    def test_filters_scan_complete_history_and_groups_are_exact(self):
        self.store.ingest(self.write("all.jsonl", [event(index, fields={"bytes": index, "domain": "odd" if index % 2 else "even"}) for index in range(100)]))
        engine = ToolEngine(self.store, max_evidence_events=3)
        query = spec(filters=[{"field": "fields.bytes", "op": "gte", "value": 90}])
        result = engine.execute(query, "alice")
        self.assertEqual(result["summary"]["count"], 10)
        self.assertEqual(len(result["event_ids"]), 3)
        self.assertTrue(result["truncated"])
        grouped = engine.execute(spec("group_count", group_by="fields.domain"), "alice")
        self.assertEqual(grouped["summary"]["count"], 100)
        self.assertEqual(grouped["summary"]["groups"], [{"value": "even", "count": 50}, {"value": "odd", "count": 50}])
        self.assertEqual(engine.execute(query, "unknown")["summary"]["count"], 0)

    def test_normalizes_timestamp_filter_offsets(self):
        self.store.ingest(self.write("all.jsonl", [event(0)]))
        engine = ToolEngine(self.store)
        equal = spec(filters=[{"field": "timestamp", "op": "eq", "value": "2024-01-01T08:00:00-04:00"}])
        self.assertEqual(engine.execute(equal, "alice")["summary"]["count"], 1)

    def test_predicates_do_not_coerce_json_types_or_match_missing_values(self):
        self.store.ingest(self.write("all.jsonl", [event(1, fields={"flag": True, "tags": ["a", "b"]}), event(2, fields={"flag": 1}), event(3)]))
        engine = ToolEngine(self.store)
        for field, op, value, expected in (("fields.flag", "eq", True, 1), ("fields.flag", "in", [1], 1),
                                           ("fields.tags", "contains", "b", 1), ("fields.unknown", "ne", "anything", 0)):
            with self.subTest(op=op, field=field):
                result = engine.execute(spec(filters=[{"field": field, "op": op, "value": value}]), "alice")
                self.assertEqual(result["summary"]["count"], expected)

    def test_large_records_are_wholly_omitted_without_malformed_json(self):
        self.store.ingest(self.write("all.jsonl", [event(1, fields={"payload": "x" * 10000}), event(2)]))
        engine = ToolEngine(self.store, max_output_chars=500)
        result = engine.execute(spec("records"), "alice")
        serialized = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        self.assertLessEqual(len(serialized), 500)
        self.assertEqual(json.loads(serialized), result)
        self.assertEqual(result["summary"]["count"], 2)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["summary"]["records"], [])

    def test_group_totals_that_cannot_fit_fail_instead_of_truncating_counts(self):
        self.store.ingest(self.write("all.jsonl", [event(index, fields={"domain": f"domain-{index}"}) for index in range(100)]))
        engine = ToolEngine(self.store, max_output_chars=500)
        with self.assertRaisesRegex(ToolError, "Exact aggregate exceeds"):
            engine.execute(spec("group_count", group_by="fields.domain"), "alice")

    def test_one_oversized_record_does_not_discard_short_evidence(self):
        self.store.ingest(self.write("all.jsonl", [event(1, fields={"payload": "x" * 10000}), event(2)]))
        result = ToolEngine(self.store, max_output_chars=2000).execute(spec("records"), "alice")
        self.assertEqual(result["event_ids"], ["event-0002"])
        self.assertEqual(result["summary"]["records"][0]["id"], "event-0002")
        self.assertEqual(result["summary"]["count"], 2)
        self.assertTrue(result["truncated"])

    def test_cache_is_copied_and_invalidates_after_ingest(self):
        self.store.ingest(self.write("first.jsonl", [event(1)]))
        engine = ToolEngine(self.store)
        result = engine.execute(spec(), "alice")
        first_id = result["id"]
        result["summary"]["count"] = 999
        self.assertEqual(engine.execute(spec(), "alice")["summary"]["count"], 1)
        self.assertEqual(engine.cache_hits, 1)
        self.assertEqual(engine.executions, 1)
        self.store.ingest(self.write("second.jsonl", [event(2)]))
        updated = engine.execute(spec(), "alice")
        self.assertEqual(updated["summary"]["count"], 2)
        self.assertNotEqual(first_id, updated["id"])
        self.assertEqual(engine.executions, 2)

    def test_fingerprint_detects_changes_from_second_connection(self):
        self.store.ingest(self.write("first.jsonl", [event(1)]))
        engine = ToolEngine(self.store)
        engine.execute(spec(), "alice")
        with LogStore(self.root / "events.sqlite") as other:
            other.ingest(self.write("second.jsonl", [event(2)]))
        self.assertEqual(engine.execute(spec(), "alice")["summary"]["count"], 2)

    def test_tool_schema_validation_is_eager_and_rejects_executable_inputs(self):
        invalid = []
        code = spec()
        code["kind"] = "python"
        invalid.append(code)
        for field in ("__class__", "fields.__class__.__mro__[0]", "fields..domain", "fields.ground_truth"):
            invalid.append(spec(filters=[{"field": field, "op": "eq", "value": "x"}]))
        invalid.extend([spec(filters=[{"field": "fields.bytes", "op": "in", "value": "x"}]),
                        spec(limit=True), spec("group_count"), spec(aggregate=[]),
                        spec(filters=[{"field": "fields.bytes", "op": "eq", "value": float("nan")}])])
        for index, candidate in enumerate(invalid):
            with self.subTest(candidate=index), self.assertRaises(ToolError):
                ToolEngine(self.store).execute(candidate, "unknown")
        original = spec()
        normalized = validate_spec(original)
        normalized["query"]["limit"] = 0
        self.assertNotIn("limit", original["query"])

    def test_filter_operator_is_accepted_as_a_spelling_of_op(self):
        """Models emit "operator" here; rejecting it costs a tool repair call."""
        aliased = spec(filters=[{"field": "fields.domain", "operator": "eq", "value": "example.test"}])
        normalized = validate_spec(aliased)
        self.assertEqual(normalized["query"]["filters"],
                         [{"field": "fields.domain", "op": "eq", "value": "example.test"}])
        # The caller's specification is not mutated.
        self.assertIn("operator", aliased["query"]["filters"][0])
        # Both spellings at once is a real conflict, and the operator value
        # itself is still checked.
        for broken in (spec(filters=[{"field": "fields.domain", "op": "eq", "operator": "ne", "value": "x"}]),
                       spec(filters=[{"field": "fields.domain", "operator": "regex", "value": "x"}])):
            with self.subTest(spec=broken), self.assertRaises(ToolError):
                validate_spec(broken)


    def test_query_spellings_with_one_reading_are_made_canonical(self):
        """The Tool Builder is not taught the query language, so its usual forms are accepted."""
        written = {"name": "inspect_http", "task_id": "task-1", "description": "Inspect HTTP",
                   "kind": "query", "activity_types": ["http"], "params": {},
                   "query": {"filters": [{"key": "fields.method", "operator": "==", "values": "GET"},
                                         {"field": "fields.status", "op": ">=", "value": 400},
                                         {"field": "fields.domain", "op": "contains", "value": ["job", "career"]},
                                         {"field": "fields.referrer", "op": "missing"},
                                         {"fields.port": [80, 443]}],
                             "aggregate": "count by", "groupby": "fields.domain"}}
        normalized = validate_spec(written)
        self.assertEqual(normalized["query"], {
            "activity_types": ["http"], "aggregate": "group_count", "group_by": "fields.domain", "limit": 20,
            "filters": [{"field": "fields.method", "op": "eq", "value": "GET"},
                        {"field": "fields.status", "op": "gte", "value": 400},
                        {"field": "fields.domain", "op": "contains_any", "value": ["job", "career"]},
                        {"field": "fields.referrer", "op": "exists", "value": False},
                        {"field": "fields.port", "op": "in", "value": [80, 443]}]})
        self.assertEqual(validate_spec(normalized), normalized)  # idempotent
        self.assertIn("activity_types", written)  # the caller's specification is not mutated
        records = validate_spec({**spec(), "query": {"activity_types": ["http"], "filters": None}})
        self.assertEqual(records["query"]["aggregate"], "records")

    def test_query_spellings_with_two_readings_still_fail_and_say_what_is_accepted(self):
        for broken, message in (
                # "in" with a single string: a member of a list, or a substring?
                (spec(filters=[{"field": "fields.url", "op": "in", "value": "drop"}]), "requires a list"),
                (spec(filters=[{"field": "fields.url", "op": "eq", "operator": "ne", "value": "x"}]), "exactly field, op"),
                (spec(filters=[{"field": "fields.url", "op": "regex", "value": "x"}]), "use one of between, contains"),
                (spec(filters=[{"field": "fields.url", "op": "eq", "value": "x", "flags": "i"}]), '"op": "eq"'),
                (spec(sort="timestamp"), "only activity_types, filters, aggregate, group_by, limit")):
            with self.subTest(message=message), self.assertRaisesRegex(ToolError, message):
                validate_spec(broken)


class WindowedQueryTests(unittest.TestCase):
    """Paper-style log sets: a window of one user's history, judged against the rest."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.store = LogStore(self.root / "events.sqlite")
        rows = [event(index, timestamp=f"2024-01-{1 + index // 4:02d}T{6 * (index % 4):02d}:30:00Z",
                      fields={"domain": "job-site.example" if index == 5 else "example.org",
                              "zeek": {"id.orig_h": "10.0.0.1", "history": "S" if index % 2 else "ShAD"}})
                for index in range(12)]
        rows.append(event(99, user="bob", activity="device", timestamp="2024-01-02T01:00:00Z", fields={}))
        path = self.root / "events.jsonl"
        path.write_text("".join(json.dumps(record) + "\n" for record in rows), encoding="utf-8")
        self.store.ingest(path)
        self.engine = ToolEngine(self.store)

    def tearDown(self):
        self.store.close()
        self.temporary.cleanup()

    def test_range_queries_and_counts_are_exact_and_end_exclusive(self):
        day_two = self.store.events("alice", None, "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z")
        self.assertEqual([record["id"] for record in day_two], [f"event-{index:04d}" for index in range(4, 8)])
        self.assertEqual(self.store.count_events("alice", ["http"], "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"), 4)
        self.assertEqual(self.store.count_events("alice", ["device"], "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"), 0)
        self.assertEqual(self.store.count_events("alice", [], None, None), 0)
        self.assertEqual(self.store.history_span("alice"), ("2024-01-01T00:30:00.000000Z", "2024-01-03T18:30:00.000000Z"))
        with self.assertRaises(DataError):
            self.store.events("alice", None, "2024-01-02T00:00:00")  # no timezone
        result = self.engine.execute(spec(), "alice", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z")
        self.assertEqual(result["summary"]["count"], 4)
        self.assertEqual(result["window"], {"start": "2024-01-02T00:00:00Z", "end": "2024-01-03T00:00:00Z"})
        self.assertNotEqual(result["id"], self.engine.execute(spec(), "alice")["id"])

    def test_derived_time_fields_and_negated_operators(self):
        after_hours = spec(filters=[{"field": "hour", "op": "not_between", "value": [7, 18]}])
        with self.assertRaises(ToolError):
            validate_spec(after_hours)  # not_between is not an operator; use not_in or between
        business = spec(filters=[{"field": "hour", "op": "between", "value": [7, 18]}])
        self.assertEqual(self.engine.execute(business, "alice")["summary"]["count"], 6)
        night = spec(filters=[{"field": "hour", "op": "not_in", "value": list(range(7, 19))}])
        self.assertEqual(self.engine.execute(night, "alice")["summary"]["count"], 6)
        monday = spec(filters=[{"field": "weekday", "op": "eq", "value": 0}])
        self.assertEqual(self.engine.execute(monday, "alice")["summary"]["count"], 4)  # 2024-01-01
        first_day = spec(filters=[{"field": "date", "op": "eq", "value": "2024-01-01"}])
        self.assertEqual(self.engine.execute(first_day, "alice")["summary"]["count"], 4)
        external = spec(filters=[{"field": "fields.domain", "op": "not_contains", "value": "example.org"}])
        self.assertEqual(self.engine.execute(external, "alice")["event_ids"], ["event-0005"])
        any_hit = spec(filters=[{"field": "fields.domain", "op": "contains_any", "value": ["job", "career"]}])
        self.assertEqual(self.engine.execute(any_hit, "alice")["summary"]["count"], 1)
        none_hit = spec(filters=[{"field": "fields.domain", "op": "not_contains_any", "value": ["job", "career"]}])
        self.assertEqual(self.engine.execute(none_hit, "alice")["summary"]["count"], 11)
        with self.assertRaises(ToolError):
            validate_spec(spec(filters=[{"field": "hour", "op": "eq", "value": "07"}]))

    def test_contradictory_filter_sets_are_rejected_with_guidance(self):
        both = spec(filters=[{"field": "fields.domain", "op": "contains", "value": "yahoo"},
                             {"field": "fields.domain", "op": "contains", "value": "gmail"}])
        with self.assertRaisesRegex(ToolError, "contains_any"):
            validate_spec(both)
        empty_hours = spec(filters=[{"field": "hour", "op": "lt", "value": 8},
                                    {"field": "hour", "op": "gte", "value": 19}])
        with self.assertRaisesRegex(ToolError, "not_in"):
            validate_spec(empty_hours)
        fine = spec(filters=[{"field": "hour", "op": "gte", "value": 8}, {"field": "hour", "op": "lt", "value": 19},
                             {"field": "fields.domain", "op": "contains", "value": "example"},
                             {"field": "fields.url", "op": "contains", "value": "http"}])
        validate_spec(fine)
        # Equal bounds keep exactly one value when both are inclusive, and
        # exclude everything as soon as either side is strict.
        validate_spec(spec(filters=[{"field": "hour", "op": "gte", "value": 7}, {"field": "hour", "op": "lte", "value": 7}]))
        for low, high in (("gt", "lte"), ("gte", "lt"), ("gt", "lt")):
            with self.subTest(low=low, high=high), self.assertRaisesRegex(ToolError, "exclude every value"):
                validate_spec(spec(filters=[{"field": "hour", "op": low, "value": 7}, {"field": "hour", "op": high, "value": 7}]))

    def test_dotted_zeek_keys_resolve_through_the_field_path(self):
        origin = spec(filters=[{"field": "fields.zeek.id.orig_h", "op": "eq", "value": "10.0.0.1"}])
        self.assertEqual(self.engine.execute(origin, "alice")["summary"]["count"], 12)
        syn_only = spec(filters=[{"field": "fields.zeek.history", "op": "eq", "value": "S"}])
        self.assertEqual(self.engine.execute(syn_only, "alice")["summary"]["count"], 6)

    def test_subject_bound_filters_are_rejected_and_bare_fields_are_prefixed(self):
        for field in ("user", "id"):
            with self.subTest(field=field), self.assertRaisesRegex(ToolError, "user or id"):
                validate_spec(spec(filters=[{"field": field, "op": "eq", "value": "alice"}]))
        known = field_paths(self.store.events("alice")[:1])
        self.assertIn("fields.zeek.history", known)
        bare = spec(filters=[{"field": "zeek.history", "op": "eq", "value": "S"}], aggregate="group_count", group_by="domain")
        fixed = normalize_field_names(bare, known)
        self.assertEqual(fixed["query"]["filters"][0]["field"], "fields.zeek.history")
        self.assertEqual(fixed["query"]["group_by"], "fields.domain")
        unknown = spec(filters=[{"field": "nothing.here", "op": "eq", "value": "S"}])
        self.assertIs(normalize_field_names(unknown, known), unknown)
        # A path the samples never show resolves to the one known path ending with it.
        for written in ("fields.history", "history", "fields.id.orig_h"):
            with self.subTest(field=written):
                fixed = normalize_field_names(spec(filters=[{"field": written, "op": "eq", "value": "S"}]), known)
                self.assertEqual(fixed["query"]["filters"][0]["field"], "fields.zeek." + written.split("fields.")[-1])
        # Two known paths end with it: left as written.
        ambiguous = spec(filters=[{"field": "history", "op": "eq", "value": "S"}])
        self.assertIs(normalize_field_names(ambiguous, known | {"fields.other.history"}), ambiguous)


if __name__ == "__main__":
    unittest.main()
