"""The Decomposer's records: all that fit, else the longest prefix of the ranking."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_audit import prompts, selection
from agent_audit.data import LogStore
from agent_audit.pipeline import AnalysisPipeline
from agent_audit.preparation import SELECTION_CUT, SELECTION_POOL, AnalysisConfig


def record(index, activity="step", **fields):
    return {"id": f"r{index:04d}", "user": "ep", "activity": activity,
            "timestamp": f"2024-01-02T10:{index // 60:02d}:{index % 60:02d}Z", "fields": fields}


class RankTests(unittest.TestCase):
    def setUp(self):
        self.records = [record(index, text=f"listed the files in the project folder {index}") for index in range(40)]
        self.records += [record(40 + index, text=f"opened the configuration file and read section {index}")
                         for index in range(40)]
        self.records.append(record(80, text="deleted production database credentials"))
        self.records.append(record(81, "note", text="listed the files"))

    def test_every_record_is_ranked_once_and_the_same_way_each_time(self):
        order = selection.rank(self.records)
        self.assertEqual(sorted(order), list(range(len(self.records))))
        self.assertEqual(order, selection.rank(self.records))

    def test_a_prefix_holds_every_type_the_typical_and_the_rare(self):
        shown = [self.records[index] for index in selection.rank(self.records)[:5]]
        self.assertEqual({item["activity"] for item in shown}, {"step", "note"})
        texts = " ".join(item["fields"]["text"] for item in shown)
        self.assertIn("deleted production", texts)
        self.assertIn("listed the files in the project", texts)
        self.assertIn("opened the configuration", texts)

    def test_numbers_do_not_make_a_record_rare(self):
        # All 80 repeat one of two wordings, whatever number each carries.
        shown = {self.records[index]["fields"]["text"].rsplit(" ", 1)[0]
                 for index in selection.rank(self.records)[:6]}
        self.assertEqual(len(shown), 4)

    def test_provenance_is_not_a_word(self):
        plain = record(0, text="same words")
        marked = record(1, text="same words", _source={"file": "unusual.jsonl"})
        self.assertEqual(selection._terms(plain), selection._terms(marked))


class Limited:
    """A backend whose requests hold ``limit`` characters of samples."""

    def __init__(self, limit):
        self.limit = limit

    def inspect_request(self, role, system, payload):
        size = len(json.dumps(payload["samples"]))
        return {"fits": size <= self.limit, "reason_code": None if size <= self.limit else "max_input_chars",
                "reason": "too long"}


class FitTests(unittest.TestCase):
    def fit(self, rows, limit):
        with tempfile.TemporaryDirectory() as folder, LogStore(":memory:") as store:
            path = Path(folder) / "log.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            store.ingest(path)
            pipeline = AnalysisPipeline(Limited(limit), store, AnalysisConfig(episodes=True))
            ranked = pipeline.rank_records(store.sample_by_activity(SELECTION_POOL, 42))
            payload = pipeline.fit_records("decompose", prompts.DECOMPOSE,
                                           pipeline.decompose_payload(store.activity_types()), ranked)
            return payload, pipeline.sample_presentation[-1]

    def test_everything_is_shown_uncut_when_it_fits(self):
        rows = [record(index, text="word " * 100) for index in range(10)]
        payload, shown = self.fit(rows, 100_000)
        self.assertEqual(payload["samples_shown"], {"records": 10, "of": 10})
        self.assertEqual(sum(len(bucket) for bucket in payload["samples"].values()), 10)
        self.assertIsNone(shown["sample_field_chars"])

    def test_long_values_are_cut_before_any_record_is_left_out(self):
        rows = [record(index, text="word " * 1000) for index in range(10)]
        payload, shown = self.fit(rows, 25_000)
        self.assertEqual(shown["records_shown"], 10)
        self.assertEqual(shown["sample_field_chars"], 2000)

    def test_a_selection_keeps_every_type_in_log_order(self):
        rows = [record(index, "step" if index % 10 else "rare", text=f"word{chr(97 + index % 26)} " * 400)
                for index in range(100)]
        payload, shown = self.fit(rows, 20_000)
        self.assertLess(shown["records_shown"], 100)
        self.assertEqual(shown["sample_field_chars"], SELECTION_CUT)
        self.assertEqual(set(payload["samples"]), {"step", "rare"})
        for bucket in payload["samples"].values():
            stamps = [item["timestamp"] for item in bucket]
            self.assertEqual(stamps, sorted(stamps))
        self.assertEqual(payload["samples_shown"], {"records": shown["records_shown"], "of": 100})

    def test_values_are_cut_further_only_to_keep_every_type(self):
        rows = [record(index, f"type{chr(97 + index)}", text="word " * 1000) for index in range(4)]
        payload, shown = self.fit(rows, 3_600)
        self.assertEqual(len(payload["samples"]), 4)
        self.assertEqual(shown["sample_field_chars"], 500)


if __name__ == "__main__":
    unittest.main()
