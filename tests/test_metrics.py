"""Reading a generated tool's output as spreadsheet cells."""
from __future__ import annotations

import unittest

from agent_audit import metrics


def evidence(summary, **extra):
    return {"id": "ev", "tool_name": "tool", "task_id": "check", "summary": summary,
            "event_ids": ["e1"], "truncated": False, **extra}


class AssessmentTests(unittest.TestCase):
    def test_stated_assessment_wins_over_the_sentence(self):
        item = evidence({"text": "3 logons: within normal range.", "assessment": "above average"})
        self.assertEqual(metrics.assessment_of(item), "above average")

    def test_assessment_is_read_from_the_end_of_the_finding(self):
        # The Tool Builder prompt asks the finding to END with its assessment,
        # so a sentence naming two must resolve to the last one.
        item = evidence({"text": "Logons are within normal range for the week, but the window is below average."})
        self.assertEqual(metrics.assessment_of(item), "below average")

    def test_below_average_stands_out_and_a_judgment_word_is_not_an_assessment(self):
        self.assertTrue(metrics.attention("below average"))
        # The paper's "untrusted" is a judgment, not a comparison with history:
        # a tool that still states it is reported as stated and left unclassified.
        item = evidence({"text": "1 visit to an unseen site.", "assessment": "untrusted"})
        self.assertEqual(metrics.assessment_of(item), "untrusted")
        self.assertIsNone(metrics.attention("untrusted"))

    def test_a_tools_own_wording_is_kept_and_left_unclassified(self):
        item = evidence({"text": "n/a", "assessment": "twice the weekday baseline"})
        self.assertEqual(metrics.assessment_of(item), "twice the weekday baseline")
        self.assertIsNone(metrics.attention("twice the weekday baseline"))

    def test_a_measurement_with_no_history_comparison_is_read_from_its_sentence(self):
        item = evidence({"text": "2 sessions in the window; the longest lasted 20 minutes: not compared."})
        self.assertEqual(metrics.assessment_of(item), metrics.NOT_COMPARED)
        self.assertIsNone(metrics.attention(metrics.NOT_COMPARED))

    def test_a_filtered_query_that_matched_is_observed(self):
        item = evidence({"count": 2}, query={"filters": [{"field": "fields.authorized", "op": "eq",
                                                          "value": False}]})
        self.assertEqual(metrics.assessment_of(item), metrics.OBSERVED)
        self.assertTrue(metrics.attention(metrics.assessment_of(item)))

    def test_an_unfiltered_count_is_a_measurement_not_a_finding(self):
        item = evidence({"count": 2}, query={"filters": []})
        self.assertEqual(metrics.assessment_of(item), metrics.COUNTED)
        self.assertIsNone(metrics.attention(metrics.COUNTED))

    def test_skipped_and_unbuilt_checks_report_not_performed(self):
        for item in (evidence({"text": "no records"}, skipped=True),
                     evidence({"text": "no tool"}, skipped=True, tool_name=None)):
            self.assertEqual(metrics.assessment_of(item), metrics.NOT_PERFORMED)
            self.assertIs(metrics.attention(metrics.assessment_of(item)), False)


class GenericLabelTests(unittest.TestCase):
    def test_new_is_read_as_a_whole_word_and_first_time_still_is(self):
        self.assertEqual(metrics.assessment_of(evidence({"text": "3 destinations, 1 absent: new."})), "new")
        self.assertEqual(metrics.assessment_of(evidence({"text": "renewed 2 leases"})), "reported")
        self.assertEqual(metrics.assessment_of(evidence({"text": "x", "assessment": "First time seen"})), "first time")
        self.assertTrue(metrics.attention("new"))
        self.assertTrue(metrics.attention("first time"))


class NeedsAttentionTests(unittest.TestCase):
    """The column reads what the tool stated, whatever its assessment is called."""

    def check(self, summary, **extra):
        return metrics.subject_checks([{"id": "check"}], [evidence(summary, **extra)])[0]

    def test_a_tools_own_label_counts_when_the_tool_says_it_stands_out(self):
        check = self.check({"text": "x: significant shift detected", "assessment": "significant shift detected",
                            "needs_attention": True})
        self.assertEqual((check["assessment"], check["attention"]), ("significant shift detected", True))

    def test_the_tool_overrides_the_label_vocabulary_either_way(self):
        self.assertIs(self.check({"text": "x", "assessment": "first time", "needs_attention": False})["attention"],
                      False)
        self.assertIsNone(self.check({"text": "x", "assessment": "above average", "needs_attention": None})["attention"])

    def test_without_a_statement_the_label_decides(self):
        # Query tools and analyses from before tools stated it.
        self.assertIs(self.check({"text": "x", "assessment": "above average"})["attention"], True)
        self.assertIsNone(self.check({"text": "x", "assessment": "significant shift detected"})["attention"])
        self.assertIs(self.check({"text": "x", "assessment": "first time", "needs_attention": "yes"})["attention"],
                      True)

    def test_a_skipped_check_never_needs_attention(self):
        self.assertIs(self.check({"text": "no records", "needs_attention": True}, skipped=True)["attention"], False)

    def test_the_statement_is_not_a_metric_column(self):
        cells, _, _ = metrics.metric_cells(evidence({"text": "x", "needs_attention": True, "count": 2}))
        self.assertEqual(cells, {"count": 2})


class CellTests(unittest.TestCase):
    def test_summary_numbers_become_cells_and_prose_does_not(self):
        cells, truncated, dense = metrics.metric_cells(evidence(
            {"text": "finding", "assessment": "above average", "window_logons": 4,
             "average_per_day": 1.02, "_execution": {"image_id": "sha256:0"}}))
        self.assertEqual(cells, {"window_logons": 4, "average_per_day": 1.02})
        self.assertFalse(truncated)
        self.assertEqual(dense, set())

    def test_group_aggregates_become_one_column_per_group(self):
        cells, _, dense = metrics.metric_cells(evidence(
            {"count": 5, "groups": [{"value": "a.example", "count": 3}, {"value": "b.example", "count": 2}]}))
        self.assertEqual(cells, {"count": 5, "groups[a.example]": 3, "groups[b.example]": 2})
        self.assertEqual(dense, {"groups[a.example]", "groups[b.example]"})

    def test_lists_keep_both_their_length_and_their_contents(self):
        cells, _, _ = metrics.metric_cells(evidence({"sites": ["a.example", "b.example"]}))
        self.assertEqual(cells, {"sites#count": 2, "sites": "a.example; b.example"})

    def test_nested_summaries_flatten_with_dotted_names(self):
        cells, _, _ = metrics.metric_cells(evidence({"by_hour": {"09": 2, "10": 1}}))
        self.assertEqual(cells, {"by_hour.09": 2, "by_hour.10": 1})

    def test_the_cell_budget_is_reported_rather_than_silently_applied(self):
        cells, truncated, _ = metrics.metric_cells(
            evidence({f"m{index}": index for index in range(10)}), limit=4)
        self.assertEqual(len(cells), 4)
        self.assertTrue(truncated)

    def test_non_finite_numbers_become_empty_cells(self):
        cells, _, _ = metrics.metric_cells(evidence({"rate": float("inf")}))
        self.assertIsNone(cells["rate"])


class CheckTests(unittest.TestCase):
    tasks = [{"id": "a", "description": "first"}, {"id": "b", "description": "second"}]

    def test_every_task_appears_even_without_evidence(self):
        checks = metrics.subject_checks(self.tasks, [evidence({"count": 0}, task_id="a", query={"filters": []})])
        self.assertEqual([check["task_id"] for check in checks], ["a", "b"])
        self.assertEqual(checks[1]["status"], "missing")
        self.assertEqual(checks[1]["assessment"], metrics.NOT_PERFORMED)


if __name__ == "__main__":
    unittest.main()
