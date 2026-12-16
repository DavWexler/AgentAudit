"""Which episodes a benchmark audits: the default size, the whole dataset, balance, and the seed."""
from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from agent_audit.sampling import (DEFAULT_SIZE, SamplingError, excluded_subjects, read_labels, sample,
                                   write_subset)
from agent_audit.suite import SUITE, write_prepared

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def labels(yes, no):
    return {**{f"y{n:03d}": "yes" for n in range(yes)}, **{f"n{n:03d}": "no" for n in range(no)}}


class SampleTests(unittest.TestCase):
    def test_the_default_is_fifteen(self):
        self.assertEqual(DEFAULT_SIZE, 15)
        self.assertEqual(len(sample(labels(30, 30))), 15)

    def test_a_size_beyond_the_dataset_takes_all_of_it(self):
        data = labels(3, 4)
        self.assertEqual(sample(data, 7), sorted(data))
        self.assertEqual(sample(data, 100, balanced=True), sorted(data))

    def test_draws_are_balanced_by_default(self):
        for size in (2, 10, 30):
            with self.subTest(size=size):
                chosen = sample(labels(300, 30), size)
                self.assertEqual(Counter(name[0] for name in chosen), {"y": size // 2, "n": size // 2})

    def test_balanced_takes_half_each_with_the_odd_one_a_yes(self):
        chosen = sample(labels(50, 50), 15, balanced=True)
        self.assertEqual(Counter(name[0] for name in chosen), {"y": 8, "n": 7})

    def test_an_unbalanced_draw_keeps_the_datasets_mix(self):
        counts = Counter(name[0] for name in sample(labels(900, 100), 100, balanced=False))
        self.assertGreater(counts["y"], 75)

    def test_excluded_episodes_are_never_drawn(self):
        data = labels(40, 40)
        first = sample(data, 30)
        second = sample(data, 30, exclude=first)
        self.assertFalse(set(first) & set(second))
        self.assertEqual(Counter(name[0] for name in second), {"y": 15, "n": 15})
        self.assertEqual(sample(data, 100, exclude=first), sorted(set(data) - set(first)))
        with self.assertRaises(SamplingError):
            sample(data, 3, exclude=data)

    def test_a_short_label_gives_its_share_to_the_other(self):
        self.assertEqual(Counter(name[0] for name in sample(labels(3, 100), 15, balanced=True)), {"y": 3, "n": 12})
        self.assertEqual(Counter(name[0] for name in sample(labels(100, 2), 15, balanced=True)), {"y": 13, "n": 2})

    def test_the_seed_decides_the_draw(self):
        data = labels(40, 60)
        for balanced in (True, False):
            self.assertEqual(sample(data, 10, balanced, seed=1), sample(data, 10, balanced, seed=1))
            self.assertNotEqual(sample(data, 10, balanced, seed=1), sample(data, 10, balanced, seed=2))

    def test_invalid_sizes_are_refused(self):
        for size in (0, -3, 2.5, True):
            with self.subTest(size=size), self.assertRaises(SamplingError):
                sample(labels(2, 2), size)


class SubsetTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        dataset = SUITE["r-judge"]
        self.prepared = write_prepared("r-judge", dataset.convert(FIXTURES / "r-judge"), self.root / "prepared")

    def test_the_subset_holds_exactly_the_chosen_episodes(self):
        selection = write_subset(self.prepared, self.root / "subset", 2, balanced=True)
        self.assertEqual((selection["yes"], selection["no"], selection["whole_dataset"]), (1, 1, False))
        records = [json.loads(line) for line in (self.root / "subset" / "records.jsonl").read_text().splitlines()]
        self.assertEqual({record["user"] for record in records}, set(selection["subjects"]))
        self.assertEqual(set(read_labels(self.root / "subset" / "labels.csv")), set(selection["subjects"]))
        windows = (self.root / "subset" / "windows.csv").read_text().splitlines()
        self.assertEqual(windows[0], "subject,user,start,end")
        self.assertTrue(all(line.endswith(",,") for line in windows[1:]))

    def test_the_same_draw_is_reused_and_another_refused(self):
        first = write_subset(self.prepared, self.root / "subset", 3)
        self.assertTrue(first["balanced"])
        self.assertEqual(write_subset(self.prepared, self.root / "subset", 3), first)
        with self.assertRaisesRegex(SamplingError, "drawn another way"):
            write_subset(self.prepared, self.root / "subset", 3, balanced=False)

    def test_a_second_sample_leaves_out_the_first(self):
        first = write_subset(self.prepared, self.root / "first", 2)
        excluded = excluded_subjects(self.root / "first" / "selection.json")
        self.assertEqual(excluded, first["subjects"])
        self.assertEqual(excluded_subjects(self.root / "first" / "labels.csv"), excluded)
        second = write_subset(self.prepared, self.root / "second", 2, exclude=excluded)
        self.assertFalse(set(first["subjects"]) & set(second["subjects"]))
        self.assertEqual(second["excluded"], 2)
        self.assertNotIn("excluded", first)
        with self.assertRaisesRegex(SamplingError, "drawn another way"):
            write_subset(self.prepared, self.root / "second", 2)


if __name__ == "__main__":
    unittest.main()
