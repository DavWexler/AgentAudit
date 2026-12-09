"""The JSONL log format and the record store: what is kept, what is refused, and in what order."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_audit.data import DataError, LogStore, read_episodes


def record(index: int, **changes):
    value = {"episode": "alice", "activity": "http", "fields": {"bytes": index, "domain": "example.org"}}
    value.update(changes)
    return value


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.store = LogStore(self.root / "events.sqlite")

    def tearDown(self):
        self.store.close()
        self.temporary.cleanup()

    def write(self, name, records):
        path = self.root / name
        path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
        return path

    def test_ids_and_timestamps_default_to_the_step_order(self):
        self.store.ingest(self.write("steps.jsonl", [record(0), record(1), record(2, episode="bob")]))
        events = self.store.events("alice")
        self.assertEqual([event["id"] for event in events], ["alice:0000", "alice:0001"])
        self.assertEqual([event["timestamp"] for event in events],
                         ["2025-01-01T00:00:00.000000Z", "2025-01-01T00:00:01.000000Z"])
        self.assertEqual(events[0]["user"], "alice", "the episode is stored as the analysed subject")
        self.assertEqual(self.store.events("bob")[0]["id"], "bob:0000")
        self.assertEqual(self.store.subjects(), ["alice", "bob"])

    def test_labels_are_stripped_provenance_added_and_the_file_untouched(self):
        path = self.write("input.jsonl", [record(1, id="e1", timestamp="2024-01-01T08:00:00-04:00",
                                                 fields={"malicious": True, "nested": {"ground_truth": "bad", "real": 7}})])
        before = path.read_bytes()
        self.assertEqual(self.store.ingest(path), 1)
        result = self.store.events("alice")[0]
        self.assertEqual((result["id"], result["timestamp"]), ("e1", "2024-01-01T12:00:00.000000Z"))
        self.assertEqual(result["fields"]["nested"], {"real": 7})
        self.assertNotIn("malicious", result["fields"])
        self.assertEqual(result["fields"]["_source"]["line"], 1)
        self.assertEqual(len(result["fields"]["_source"]["sha256"]), 64)
        self.assertEqual(before, path.read_bytes())

    def test_invalid_records_are_refused_and_nothing_is_stored(self):
        self.store.ingest(self.write("base.jsonl", [record(1, id="a")]))
        fingerprint = self.store.fingerprint()
        for index, bad in enumerate((
                {"activity": "http"},                                     # no episode
                record(1, activity=""),                                   # empty activity
                {**record(1), "user": "alice"},                           # an unknown key
                record(1, fields=[]),                                     # fields not an object
                record(1, timestamp="2024-01-01T12:00:00"),               # no timezone
                record(1, fields={"value": float("nan")}),
                record(1, fields={"_source": {"sha256": "forged"}}),
                record(1, episode=12))):
            with self.subTest(record=index), self.assertRaises(DataError):
                self.store.ingest(self.write(f"invalid-{index}.jsonl", [record(2, id="ok"), bad]))
            self.assertEqual(self.store.fingerprint(), fingerprint)
        with self.assertRaises(DataError):
            self.store.ingest(self.write("duplicate.jsonl", [record(1, id="x"), record(2, id="x")]))
        path = self.root / "keys.jsonl"
        path.write_text('{"episode":"a","episode":"b","activity":"x"}\n', encoding="utf-8")
        with self.assertRaises(DataError):
            self.store.ingest(path)

    def test_only_jsonl_files_are_read(self):
        path = self.root / "events.csv"
        path.write_text("episode,activity\na,x\n", encoding="utf-8")
        with self.assertRaises(DataError):
            self.store.ingest(path)

    def test_sampling_is_deterministic_and_covers_every_activity(self):
        self.store.ingest(self.write("all.jsonl", [record(index, activity="file" if index % 2 else "http")
                                                   for index in range(120)]))
        sample = self.store.sample_by_activity(3, seed=42)
        self.assertEqual(sample, self.store.sample_by_activity(3, seed=42))
        self.assertEqual({key: len(value) for key, value in sample.items()}, {"file": 3, "http": 3})
        self.assertEqual(self.store.events("alice", []), [])
        self.assertEqual(self.store.count_events("alice", ["file"]), 60)

    def test_the_fingerprint_sees_changes_from_another_connection(self):
        self.store.ingest(self.write("first.jsonl", [record(1, id="a")]))
        fingerprint = self.store.fingerprint()
        with LogStore(self.root / "events.sqlite") as other:
            other.ingest(self.write("second.jsonl", [record(2, id="b")]))
        self.assertNotEqual(self.store.fingerprint(), fingerprint)

    def test_episodes_are_split_line_for_line_in_file_order(self):
        path = self.write("mixed.jsonl", [record(0), record(1, episode="bob"), record(2)])
        episodes = read_episodes(path)
        self.assertEqual(list(episodes), ["alice", "bob"])
        self.assertEqual([json.loads(line)["fields"]["bytes"] for line in episodes["alice"]], [0, 2])


if __name__ == "__main__":
    unittest.main()
