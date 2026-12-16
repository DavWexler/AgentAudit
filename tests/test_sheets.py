"""Cohort statistics, the matrices, and what a CSV is allowed to contain."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from agent_audit import sheets

TASKS = [{"id": "volume", "description": "How much", "expected_result": "N records: within normal range",
          "activity_types": ["http"]},
         {"id": "destinations", "description": "Where to", "expected_result": "N destinations: within normal range",
          "activity_types": ["http"]}]


def check(task_id, assessment, cells, status="computed", dense=()):
    return {"task_id": task_id, "tool_name": f"{task_id}_tool", "status": status,
            "assessment": assessment, "attention": None, "finding": "scripted",
            "evidence_id": f"ev-{task_id}", "event_ids": [], "truncated": False,
            "metrics": cells, "metrics_truncated": False, "zero_when_absent": list(dense)}


def record(subject, volume, groups, status="complete", volume_status="computed",
           destination_status="computed"):
    return {"subject": subject, "user": subject, "status": status,
            "window": {"start": None, "end": None, "event_count": volume, "days": 1.0},
            "activity_counts": {"http": volume}, "history": {"event_count": volume, "activity_counts": {"http": volume}},
            "checks": [check("volume", "counted", {"count": volume}, status=volume_status),
                       check("destinations", "counted",
                             {f"groups[{name}]": count for name, count in groups.items()},
                             status=destination_status,
                             dense=[f"groups[{name}]" for name in groups])],
            "attention": [], "evidence": [], "seconds": 0.1}


class CohortTests(unittest.TestCase):
    def setUp(self):
        self.results = [record("a", 2, {"x": 2}), record("b", 8, {"y": 8}), record("c", 0, {})]
        self.cohort = sheets.cohort(self.results, TASKS)

    def metric(self, name):
        return next(entry for entry in self.cohort["metrics"] if entry["metric"] == name)

    def test_rank_and_percentile_place_each_subject_among_the_others(self):
        place = self.metric("volume::count")["placement"]
        self.assertEqual(place["b"]["rank"], 1)
        self.assertEqual(place["a"]["rank"], 2)
        self.assertEqual(place["b"]["percentile"], 100.0)
        self.assertEqual(place["b"]["share_of_total"], 0.8)

    def test_a_group_nobody_else_visited_counts_as_zero_not_unknown(self):
        # The tool names only the groups that occurred; a subject the check ran
        # for and which never hit that group scored zero, and must be ranked.
        place = self.metric("destinations::groups[x]")["placement"]
        self.assertEqual({subject: cell["value"] for subject, cell in place.items()}, {"a": 2, "b": 0, "c": 0})
        self.assertEqual(self.metric("destinations::groups[x]")["stats"]["nonzero_subjects"], 1)

    def test_a_check_that_did_not_run_leaves_the_cell_empty(self):
        # Zero-filling a group column is only right for the subjects the check
        # ran for; for the others the quantity is unknown, not zero.
        results = [record("a", 2, {"x": 2}), record("b", 8, {}, destination_status="skipped")]
        cohort = sheets.cohort(results, TASKS)
        entry = next(item for item in cohort["metrics"] if item["metric"] == "destinations::groups[x]")
        self.assertEqual(entry["values"], {"a": 2})
        table = next(sheet for sheet in sheets.build({"results": results, "tasks": TASKS, "tools": [],
                                                      "tool_tests": [], "tool_failures": []}, cohort)
                     if sheet["name"] == "subject_by_metric")
        self.assertEqual(table["rows"][0]["destinations::groups[x]"], 2)
        self.assertIsNone(table["rows"][1].get("destinations::groups[x]"))

    def test_incomplete_subjects_do_not_move_anybody_else_s_rank(self):
        broken = {"subject": "d", "user": "d", "status": "incomplete", "window": {}, "checks": []}
        cohort = sheets.cohort(self.results + [broken], TASKS)
        entry = next(item for item in cohort["metrics"] if item["metric"] == "volume::count")
        self.assertEqual(entry["stats"]["subjects"], 3)
        self.assertNotIn("d", entry["placement"])

    def test_metrics_follow_the_decomposer_s_task_order(self):
        self.assertEqual([entry["task_id"] for entry in self.cohort["metrics"]][:1], ["volume"])


class ExecutorViewTests(unittest.TestCase):
    def test_the_view_is_bounded_and_says_how_much_it_left_out(self):
        results = [record("a", 2, {"x": 2, "y": 1}), record("b", 8, {"y": 8})]
        views = sheets.executor_views(sheets.cohort(results, TASKS), results, limit=2, tasks=TASKS)
        view = views["a"]
        self.assertEqual(sum(len(item.get("cohort", {})) for item in view["evidence"]), 2)
        self.assertEqual(view["run"], {"subjects": 2, "values_not_shown": 1})

    def test_evidence_identifiers_appear_only_where_they_are_aliased(self):
        # Evidence IDs are rewritten to short aliases per request, in the
        # evidence entries' own id; a copy anywhere else would still name the
        # real one and stop resolving.
        results = [record("a", 2, {"x": 2})]
        view = sheets.executor_views(sheets.cohort(results, TASKS), results, limit=10, tasks=TASKS)["a"]
        self.assertNotIn("evidence_id", str(view))
        ids = [item["id"] for item in view["evidence"] if item.get("id")]
        self.assertTrue(ids)
        for identifier in ids:
            self.assertEqual(str(view).count(identifier), 1)


class NoRepetitionTests(unittest.TestCase):
    """Every fact reaches the Executors once."""

    def view(self):
        python_item = {"id": "ev-volume", "task_id": "volume", "tool_name": "volume_tool", "user": "a",
                       "window": {"start": None, "end": None}, "event_ids": ["r1", "r2"], "truncated": False,
                       "summary": {"text": "2 records: above average", "assessment": "above average",
                                   "needs_attention": True, "count": 2, "_execution": {"image_id": "sha256:0"}}}
        query_item = {"id": "ev-destinations", "task_id": "destinations", "tool_name": "destinations_tool",
                      "user": "a", "query": {"activity_types": ["http"], "filters": [], "aggregate": "records"},
                      "event_ids": ["r1"], "truncated": True,
                      "summary": {"count": 3, "records": [{"id": "r1", "user": "a", "timestamp": "t", "activity": "http",
                                                           "fields": {}}]}}
        results = [record("a", 2, {"x": 2}), record("b", 8, {"y": 8}), record("c", 0, {}, destination_status="skipped")]
        results[0]["evidence"] = [python_item, query_item]
        results[0]["checks"][0].update(evidence_id="ev-volume", event_ids=["r1", "r2"], assessment="above average")
        results[0]["checks"][1].update(evidence_id="ev-destinations", event_ids=["r1"], truncated=True,
                                       assessment="observed")
        views = sheets.executor_views(sheets.cohort(results, TASKS), results, limit=10, tasks=TASKS)
        return views["a"], views["c"]

    def test_the_subject_is_stated_once_and_tool_outputs_carry_only_their_own_facts(self):
        view, _ = self.view()
        self.assertEqual(view["subject"], {"id": "a", "user": "a", "start": None, "end": None,
                                           "records": {"http": 2}, "all_records": {"http": 2}})
        volume, destinations = view["evidence"]
        self.assertEqual(volume["description"], "How much")
        # The finding ends with the assessment, and the runner's provenance is not the tool's.
        self.assertEqual(volume["summary"], {"text": "2 records: above average", "needs_attention": True, "count": 2})
        for key in ("tool_name", "user", "window", "truncated"):
            self.assertNotIn(key, volume)
        # A query states no assessment, so the tables' is added; its records' IDs are not listed twice.
        self.assertEqual(destinations["summary"]["assessment"], "observed")
        self.assertNotIn("user", destinations["summary"]["records"][0])
        self.assertNotIn("event_ids", destinations)
        self.assertTrue(destinations["truncated"])

    def test_cohort_values_are_placed_without_repeating_the_value(self):
        view, _ = self.view()
        row = view["evidence"][0]["cohort"]["count"]
        self.assertEqual(set(row), {"rank", "z", "share", "min", "median", "mean", "max", "nonzero"})
        self.assertEqual(row["rank"], 2)
        # Fewer subjects than the run have this group, so its count is given.
        self.assertEqual(view["evidence"][1]["cohort"]["groups[x]"]["of"], 2)

    def test_a_check_not_performed_says_so_and_nothing_else(self):
        _, skipped = self.view()
        self.assertEqual(skipped["evidence"][1], {"id": "ev-destinations", "task_id": "destinations",
                                                  "description": "Where to", "status": "not performed",
                                                  "summary": {"text": "not performed: the subject has no "
                                                                      "records of its activity types"}})


class CsvTests(unittest.TestCase):
    def test_log_text_cannot_be_written_as_a_spreadsheet_formula(self):
        self.assertEqual(sheets.cell("=1+1"), "'=1+1")
        self.assertEqual(sheets.cell("@SUM(A1)"), "'@SUM(A1)")
        self.assertEqual(sheets.cell(-4), "-4")
        self.assertEqual(sheets.cell(-4.5), "-4.5")

    def test_every_sheet_round_trips_and_the_transposes_agree(self):
        results = [record("a", 2, {"x": 2}), record("b", 8, {"y": 8})]
        report = {"results": results, "tasks": TASKS, "tools": [], "tool_tests": [], "tool_failures": [],
                  "manifest": {}}
        tables = sheets.build(report, sheets.cohort(results, TASKS))
        with tempfile.TemporaryDirectory() as directory:
            written = sheets.write(Path(directory) / "sheets", tables)
            self.assertIn("subject_by_check.csv", written)
            loaded = {}
            for name in written:
                with (Path(directory) / "sheets" / name).open(newline="") as stream:
                    reader = csv.DictReader(stream)
                    loaded[name[:-4]] = list(reader)
                    self.assertTrue(reader.fieldnames)
            self.assertTrue((Path(directory) / "sheets" / "README.md").exists())
        wide = {row["subject"]: row for row in loaded["subject_by_check"]}
        tall = {row["task_id"]: row for row in loaded["check_by_subject"]}
        for subject, row in wide.items():
            for task in (task["id"] for task in TASKS):
                self.assertEqual(row[task], tall[task][subject])


if __name__ == "__main__":
    unittest.main()
