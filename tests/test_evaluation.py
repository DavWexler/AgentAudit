"""Scoring against labels, with inconclusive answers exposed rather than dropped."""
from __future__ import annotations

import unittest

from agent_audit.evaluation import compare, comparisons, markdown, mcnemar, score, score_methods, wilson


class ScoreTests(unittest.TestCase):
    LABELS = {"a": "yes", "b": "yes", "c": "yes", "d": "no", "e": "no", "f": "no"}

    def test_a_known_confusion_matrix(self):
        result = score(self.LABELS, {"a": "yes", "b": "yes", "c": "no", "d": "yes", "e": "no", "f": "no"})
        self.assertEqual(result["confusion"], {"tp": 2, "fp": 1, "fn": 1, "tn": 2,
                                               "inconclusive_yes": 0, "inconclusive_no": 0})
        self.assertEqual((result["accuracy"], result["precision"], result["recall"], result["false_positive_rate"]),
                         (0.6667, 0.6667, 0.6667, 0.3333))
        self.assertEqual((result["balanced_accuracy"], result["f1"]), (0.6667, 0.6667))

    def test_inconclusive_answers_are_misses_not_omissions(self):
        result = score(self.LABELS, {"a": "yes", "b": "inconclusive", "d": "no", "e": "no", "f": "no"})
        self.assertEqual((result["answered"], result["inconclusive"]), (4, 2))  # c has no answer at all
        self.assertEqual((result["accuracy"], result["strict_accuracy"]), (1.0, 0.6667))
        self.assertEqual((result["recall"], result["precision"]), (0.3333, 1.0))

    def test_undefined_ratios_are_null(self):
        result = score({"a": "no", "b": "no"}, {"a": "no", "b": "no"})
        self.assertEqual((result["precision"], result["recall"], result["balanced_accuracy"]), (None, None, None))

    def test_answers_for_unlabelled_subjects_are_refused(self):
        with self.assertRaises(ValueError):
            score({"a": "yes"}, {"z": "yes"})

    def test_intervals_and_paired_comparisons(self):
        self.assertEqual(wilson(9, 15), [0.3575, 0.8018])
        self.assertIsNone(wilson(0, 0))
        self.assertEqual((mcnemar(6, 0), mcnemar(5, 1), mcnemar(0, 0)), (0.0312, 0.2188, 1.0))
        labels = {f"s{n}": "yes" for n in range(8)}
        better = compare(labels, dict.fromkeys(labels, "yes"), {**dict.fromkeys(labels, "no"), "s0": "yes"},
                         ("A", "B"))
        self.assertEqual((better["only_first_correct"], better["only_second_correct"], better["verdict"]),
                         (7, 0, "A more accurate"))
        same = compare(labels, {"s0": "yes"}, {"s1": "yes"}, ("A", "B"))
        self.assertEqual(same["verdict"], "no significant difference")
        self.assertEqual(set(comparisons(labels, dict.fromkeys(labels, "yes"), None)), {"always_yes", "majority"})

    def test_reference_methods(self):
        scores = score_methods(self.LABELS | {"g": "no"}, None, {"a": "yes"})
        self.assertIsNone(scores["agentaudit"])
        self.assertEqual(scores["always_yes"]["recall"], 1.0)
        self.assertEqual((scores["majority"]["label"], scores["majority"]["accuracy"]), ("no", 0.5714))
        self.assertEqual(scores["llm_judge"]["inconclusive"], 6)

    def test_markdown_has_a_row_per_dataset_and_method(self):
        scores = score_methods(self.LABELS, {"a": "yes"}, None)
        summary = {"sample_size": 15, "balanced": False, "seed": 42, "model": "m",
                   "datasets": {"r-judge": {"area": "Safety risk", "question": "Q?", "scores": scores, "notes": []}}}
        text = markdown(summary)
        self.assertEqual(text.split("## AgentAudit against")[0].count("| r-judge |"), 4)
        self.assertIn("| r-judge | LLM judge | – | – | not run", text)
        self.assertIn("| r-judge | AgentAudit | 6 | 3 | 1 | 0.17 (0.03–0.56) |", text)
        self.assertIn("### r-judge: Q?", text)
        self.assertNotIn("Scripted", text)
        self.assertIn("Scripted demo backend", markdown({**summary, "scripted": True}))


if __name__ == "__main__":
    unittest.main()
