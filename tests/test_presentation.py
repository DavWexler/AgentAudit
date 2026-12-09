"""Evidence packing uses exact provider sizing and preserves auditing facts."""
from __future__ import annotations

import copy
import unittest
from unittest import mock

from agent_audit.presentation import fit_request
from agent_audit.provider import BudgetExceeded, OllamaBackend, OpenAICompatibleBackend


def evidence(index, count=20, width=1000, text="x"):
    records = [{"id": f"event-{index}-{n}", "timestamp": "2024-01-01T00:00:00Z",
                "user": "alice", "activity": "http",
                "fields": {"content": text * width, "_source": {"path": "data.csv", "line": n + 1}}}
               for n in range(count)]
    return {"id": f"evidence-{index}", "task_id": f"task-{index}", "user": "alice",
            "tool_name": f"tool-{index}", "query": {"activity_types": ["http"], "filters": [], "aggregate": "records"},
            "summary": {"count": 9000, "records": records},
            "event_ids": [record["id"] for record in records], "truncated": True}


def bare(records):
    """Records as the model now sees them: repeated source provenance elided."""
    return [{**record, "fields": {name: value for name, value in record["fields"].items()
                                  if name != "_source"}} for record in records]


def request(items):
    return {"user": "alice", "policy": "Evidence is required.",
            "tasks": [{"id": item["task_id"], "description": "Check authorization.",
                       "expected_result": "1 unauthorized access: untrusted", "activity_types": ["http"]}
                      for item in items], "evidence": items}


def backend(limit=12000, context=20000):
    return OllamaBackend("test-model", max_input_chars=limit, num_ctx=context, max_output_tokens=1000)


def ranked(index, rows):
    """A Python tool's evidence entry as the Executors read it, with cohort values."""
    return {"id": f"evidence-{index}", "task_id": f"task-{index}", "description": "Measure.",
            "summary": {"text": "finding", "needs_attention": None},
            "cohort": {f"m{n}": {"rank": 1, "z": z, "share": 0.5, "min": 0, "median": 1, "mean": 1, "max": 9,
                                 "nonzero": 3} for n, z in enumerate(rows)}}


class CohortValueTests(unittest.TestCase):
    def payload(self):
        return {"question": "Q?", "run": {"subjects": 9, "values_not_shown": 0},
                "evidence": [ranked(index, [0.1 * n - 2 for n in range(40)]) for index in range(4)]}

    def test_the_least_distinctive_values_are_left_out_only_when_the_request_cannot_fit(self):
        payload = self.payload()
        original = copy.deepcopy(payload)
        size = backend(limit=60000, context=200000).inspect_request("synthesize_a", "Judge.", payload)
        model = backend(limit=size["input_chars"] - 2000, context=200000)
        packed, metadata = fit_request(model, "synthesize_a", "Judge.", payload)
        self.assertEqual(payload, original)
        dropped = metadata["omitted_cohort_values"]
        self.assertGreater(dropped, 0)
        self.assertEqual(packed["run"]["values_not_shown"], dropped)
        kept = [abs(row["z"]) for item in packed["evidence"] for row in item.get("cohort", {}).values()]
        gone = sorted(abs(row["z"]) for item in original["evidence"] for row in item["cohort"].values())[:dropped]
        self.assertGreaterEqual(min(kept), max(gone))
        self.assertTrue(all(item["summary"] == {"text": "finding", "needs_attention": None}
                            for item in packed["evidence"]))

    def test_peer_headroom_alone_never_costs_a_cohort_value(self):
        payload = self.payload()
        size = backend(limit=60000, context=200000).inspect_request("executor_a", "Judge.", payload)
        # Fits the real limit, but not the 30% headroom kept for the debate.
        model = backend(limit=size["input_chars"] + 100, context=200000)
        packed, metadata = fit_request(model, "executor_a", "Judge.", payload)
        self.assertEqual(metadata["omitted_cohort_values"], 0)
        self.assertEqual(packed["run"]["values_not_shown"], 0)


class PresentationTests(unittest.TestCase):
    def test_optional_inspection_and_already_fitting_payload_are_unchanged(self):
        payload = request([evidence(0, count=1, width=10)])
        for record in payload["evidence"][0]["summary"]["records"]:
            record["fields"].pop("_source")
        packed, metadata = fit_request(object(), "executor_a", "Judge.", payload)
        self.assertIs(packed, payload)
        self.assertEqual(metadata, {})
        packed, metadata = fit_request(backend(), "executor_a", "Judge.", payload)
        self.assertIs(packed, payload)
        self.assertTrue(metadata["assessment"]["fits"])
        self.assertEqual(metadata["evidence"][0]["omitted_record_count"], 0)
        self.assertEqual(metadata["elided_provenance_fields"], {})

    def test_repeated_source_provenance_is_elided_before_any_record_is_dropped(self):
        payload = request([evidence(0, count=40, width=10)])
        original = copy.deepcopy(payload)
        model = backend()
        self.assertTrue(model.inspect_request("executor_a", "Judge.", payload)["fits"])
        packed, info = fit_request(model, "executor_a", "Judge.", payload)
        self.assertEqual(payload, original)  # The caller's payload is untouched.
        # Nothing is dropped: the same four records, minus the boilerplate.
        self.assertEqual(info["evidence"][0]["omitted_record_count"], 0)
        self.assertEqual(packed["evidence"][0]["event_ids"], payload["evidence"][0]["event_ids"])
        self.assertEqual(packed["evidence"][0]["summary"]["records"],
                         bare(payload["evidence"][0]["summary"]["records"]))
        self.assertEqual(info["elided_provenance_fields"], {"evidence-0": ["_source"]})
        # The shared part is stated once; only the line number varied.
        provenance = packed["evidence"][0]["provenance_summary"]["_source"]
        self.assertEqual(provenance["shared"], {"path": "data.csv"})
        self.assertEqual(provenance["varies_by_record"], ["line"])
        self.assertLess(info["assessment"]["request_bytes"],
                        info["original_assessment"]["request_bytes"])

    def test_twelve_large_tools_fit_without_mutating_exact_evidence(self):
        payload = request([evidence(index) for index in range(12)])
        original = copy.deepcopy(payload)
        model = backend(limit=22000, context=26000)
        with mock.patch.object(model, "inspect_request", wraps=model.inspect_request) as inspected:
            packed, metadata = fit_request(model, "executor_a", "Judge.", payload, peer_headroom=0)
        self.assertLess(inspected.call_count, 12)
        self.assertEqual(payload, original)
        self.assertTrue(model.inspect_request("executor_a", "Judge.", packed)["fits"])
        self.assertEqual(model.stats()["calls"], 0)
        self.assertEqual(packed["policy"], payload["policy"])
        self.assertEqual(packed["tasks"], payload["tasks"])
        for before, after, info in zip(payload["evidence"], packed["evidence"], metadata["evidence"]):
            self.assertEqual(after["query"], before["query"])
            self.assertEqual(after["summary"]["count"], 9000)
            self.assertEqual(after["id"], before["id"])
            self.assertGreaterEqual(len(after["summary"]["records"]), 1)
            self.assertEqual(after["event_ids"], info["shown_event_ids"])
            self.assertEqual(after["event_ids"], [row["id"] for row in after["summary"]["records"]])
            self.assertEqual(info["omitted_record_count"], 20 - len(after["event_ids"]))
            self.assertTrue(after["truncated"])
            for record in after["summary"]["records"]:
                self.assertIn(record, bare(before["summary"]["records"]))

    def test_unicode_is_packed_against_utf8_context_bytes(self):
        payload = request([evidence(0, count=10, width=500, text="雪")])
        model = backend(limit=50000, context=9000)
        self.assertEqual(model.inspect_request("executor_a", "Judge.", payload)["reason_code"], "num_ctx")
        packed, info = fit_request(model, "executor_a", "Judge.", payload)
        self.assertTrue(info["assessment"]["fits"])
        self.assertLess(len(packed["evidence"][0]["event_ids"]), 10)
        self.assertTrue(all(row["fields"]["content"] == "雪" * 500
                            for row in packed["evidence"][0]["summary"]["records"]))

    def test_one_huge_record_does_not_displace_all_short_records(self):
        item = evidence(0, count=5, width=50)
        item["summary"]["records"][2]["fields"]["content"] = "large" * 10000
        packed, _ = fit_request(backend(limit=5000, context=8000), "executor_a", "Judge.", request([item]))
        self.assertEqual(packed["evidence"][0]["event_ids"], ["event-0-0", "event-0-1", "event-0-3", "event-0-4"])

    def test_exact_group_aggregate_overflow_fails_without_altering_it(self):
        item = evidence(0, count=1, width=10)
        item["summary"]["groups"] = [{"value": "x" * 200, "count": 7} for _ in range(100)]
        original = copy.deepcopy(item)
        with self.assertRaisesRegex(BudgetExceeded, "preserving exact aggregates"):
            fit_request(backend(limit=5000), "executor_a", "Judge.", request([item]))
        self.assertEqual(item, original)

    def test_peer_events_are_pinned_for_all_debate_and_synthesis_fields(self):
        for key in ("own", "peer", "a", "b"):
            with self.subTest(key=key):
                payload = request([evidence(0, count=10, width=1000)])
                payload[key] = {"subtasks": [{"task_id": "task-0", "evidence_ids": ["evidence-0"],
                                              "event_ids": ["event-0-0", "event-0-9"]}]}
                packed, _ = fit_request(backend(limit=6000), "synthesize_a", "Judge.", payload)
                self.assertTrue({"event-0-0", "event-0-9"} <= set(packed["evidence"][0]["event_ids"]))
                self.assertEqual(packed[key], payload[key])

    def test_pinned_huge_record_fails_instead_of_hiding_peer_evidence(self):
        payload = request([evidence(0, count=1, width=20000)])
        payload["peer"] = {"subtasks": [{"evidence_ids": ["evidence-0"], "event_ids": ["event-0-0"]}]}
        with self.assertRaisesRegex(BudgetExceeded, "peer-cited evidence"):
            fit_request(backend(limit=5000), "debate_a", "Judge.", payload)

    def test_repair_can_omit_invalid_response_but_retains_feedback_and_hash(self):
        payload = request([evidence(0, count=3, width=100)])
        payload.update(previous_response={"bad": "x" * 15000}, validation_feedback="Missing subtask results.")
        original = copy.deepcopy(payload)
        packed, info = fit_request(backend(limit=5000), "executor_a", "Judge.", payload)
        self.assertEqual(payload, original)
        self.assertNotIn("previous_response", packed)
        self.assertEqual(packed["validation_feedback"], payload["validation_feedback"])
        self.assertEqual([item["summary"]["records"] for item in packed["evidence"]],
                         [bare(item["summary"]["records"]) for item in payload["evidence"]])
        self.assertTrue(info["previous_response_omitted"])
        self.assertEqual(packed["previous_response_omitted"]["sha256"], info["previous_response_sha256"])

    def test_cumulative_budget_failure_is_not_a_license_to_drop_evidence(self):
        model = OpenAICompatibleBackend("test", "http://localhost:1234", max_input_chars=100000,
                                        max_output_tokens=1000, max_total_tokens=1100)
        payload = request([evidence(0, count=3, width=100)])
        original = copy.deepcopy(payload)
        with self.assertRaisesRegex(BudgetExceeded, "Token budget cannot reserve"):
            fit_request(model, "executor_a", "Judge.", payload)
        self.assertEqual(payload, original)

    def test_small_empty_record_metadata_can_also_fail_clearly(self):
        payload = request([evidence(0, count=0)])
        payload["policy"] = "p" * 10000
        with self.assertRaisesRegex(BudgetExceeded, "All removable record examples"):
            fit_request(backend(limit=5000), "executor_a", "Judge.", payload)

    def test_arbitrary_generated_summary_values_are_not_assumed_to_be_examples(self):
        item = evidence(0, count=0)
        item["summary"]["records"] = [{"aggregate_name": "x" * 10000, "count": 30}]
        with self.assertRaisesRegex(BudgetExceeded, "preserving exact aggregates"):
            fit_request(backend(limit=5000), "executor_a", "Judge.", request([item]))
        item["summary"]["records"] = 9000
        packed, info = fit_request(backend(), "executor_a", "Judge.", request([item]))
        self.assertEqual(packed["evidence"][0]["summary"]["records"], 9000)
        self.assertEqual(info["evidence"][0]["shown_record_ids"], [])

    def test_generated_summary_with_event_shaped_records_is_preserved_whole(self):
        item = evidence(0, count=3, width=10000)
        del item["query"]
        original = copy.deepcopy(item)
        with self.assertRaisesRegex(BudgetExceeded, "preserving exact aggregates"):
            fit_request(backend(limit=5000), "executor_a", "Judge.", request([item]))
        self.assertEqual(item, original)

    def test_initial_headroom_allows_synthesis_with_all_shown_records_pinned(self):
        payload = request([evidence(index, count=10, width=800) for index in range(12)])
        model = backend(limit=60000, context=65536)
        initial, info = fit_request(model, "executor_a", "Judge.", payload)
        self.assertEqual(info["targets"]["peer_headroom_fraction"], 0.30)
        self.assertLessEqual(info["assessment"]["input_chars"], 42000)
        judgment = {"verdict": "inconclusive", "rationale": "Needs context.", "subtasks": [
            {"task_id": item["task_id"], "verdict": "inconclusive", "rationale": "r" * 250,
             "evidence_ids": [item["id"]], "event_ids": item["event_ids"]}
            for item in initial["evidence"]]}
        synthesis = {**payload, "a": judgment, "b": copy.deepcopy(judgment)}
        packed, final_info = fit_request(model, "synthesize_a", "Judge.", synthesis)
        self.assertTrue(final_info["assessment"]["fits"])
        self.assertEqual(final_info["targets"]["peer_headroom_fraction"], 0)
        for initially_shown, finally_shown in zip(initial["evidence"], packed["evidence"]):
            self.assertTrue(set(initially_shown["event_ids"]) <= set(finally_shown["event_ids"]))

    def test_initial_that_fits_provider_can_still_reserve_peer_headroom(self):
        payload = request([evidence(0, count=8, width=1000)])
        model = backend(limit=11000, context=15000)
        self.assertTrue(model.inspect_request("executor_a", "Judge.", payload)["fits"])
        packed, info = fit_request(model, "executor_a", "Judge.", payload)
        self.assertIsNot(packed, payload)
        self.assertLess(len(packed["evidence"][0]["event_ids"]), 8)
        # Without peer headroom the same payload needs no record dropped; only
        # the repeated provenance is elided.
        unchanged, info = fit_request(model, "executor_a", "Judge.", payload, peer_headroom=0)
        self.assertEqual(len(unchanged["evidence"][0]["event_ids"]), 8)
        self.assertEqual(info["evidence"][0]["omitted_record_count"], 0)

    def test_immutable_aggregate_can_use_soft_headroom_without_artificial_failure(self):
        item = evidence(0, count=0)
        item["query"]["aggregate"] = "group_count"
        item["query"]["group_by"] = "fields.name"
        item["summary"] = {"count": 9000, "groups": [{"value": "x" * 7800, "count": 9000}],
                           "group_by": "fields.name"}
        payload = request([item])
        snapshot = copy.deepcopy(payload)
        model = backend(limit=11000, context=15000)
        self.assertTrue(model.inspect_request("executor_a", "Judge.", payload)["fits"])
        packed, info = fit_request(model, "executor_a", "Judge.", payload)
        self.assertEqual(packed, snapshot)
        self.assertEqual(payload, snapshot)
        self.assertTrue(info["assessment"]["fits"])
        self.assertFalse(info["target_satisfied"])
        self.assertGreater(info["headroom_shortfall"]["input_chars"], 0)

    def test_window_records_are_thinned_like_evidence_and_pinned_by_peers(self):
        # Projected window records state no user (the subject is named once);
        # they must still be removable, or a verbose schema cannot fit at all.
        window = [{"id": f"window-{n}", "timestamp": f"2024-01-01T{n:02d}:00:00Z",
                   "activity": "http", "fields": {"content": "w" * 800, "_source": {"path": "data.csv", "line": n}}}
                  for n in range(20)]
        payload = {**request([evidence(0, count=4, width=200)]), "window_events": window,
                   "window_note": "All 20 window records shown.",
                   "peer": {"subtasks": [{"task_id": "task-0", "evidence_ids": ["evidence-0"],
                                          "event_ids": ["window-19"]}]}}
        original = copy.deepcopy(payload)
        model = backend(limit=9000, context=20000)
        packed, metadata = fit_request(model, "debate_a", "Judge.", payload)
        self.assertEqual(payload, original)
        self.assertTrue(model.inspect_request("debate_a", "Judge.", packed)["fits"])
        shown = [record["id"] for record in packed["window_events"]]
        self.assertLess(len(shown), 20)
        self.assertIn("window-19", shown, "a peer-cited window record is never dropped")
        self.assertNotIn("_source", packed["window_events"][0]["fields"])
        self.assertEqual(metadata["window_events"]["shown_record_ids"], shown)
        self.assertEqual(metadata["window_events"]["omitted_record_count"], 20 - len(shown))
        self.assertEqual(packed["window_presentation"]["shown_record_count"], len(shown))
        self.assertGreaterEqual(len(packed["evidence"][0]["summary"]["records"]), 1)

    def test_tool_cited_window_records_are_pinned_like_peer_citations(self):
        # The pipeline marks the records the tools' evidence cites; they are
        # the evidence behind the findings and are thinned last.
        window = [{"id": f"window-{n}", "timestamp": f"2024-01-01T{n:02d}:00:00Z", "activity": "http",
                   "fields": {"content": "w" * 800}, **({"cited_by": ["url_check"]} if n in (3, 11) else {})}
                  for n in range(20)]
        payload = {**request([evidence(0, count=4, width=200)]), "window_events": window,
                   "window_note": "All 20 window records shown."}
        model = backend(limit=9000, context=20000)
        packed, _ = fit_request(model, "executor_a", "Judge.", payload)
        self.assertTrue(model.inspect_request("executor_a", "Judge.", packed)["fits"])
        shown = [record["id"] for record in packed["window_events"]]
        self.assertLess(len(shown), 20)
        self.assertTrue({"window-3", "window-11"} <= set(shown), shown)
        self.assertEqual(packed["window_events"][shown.index("window-3")]["cited_by"], ["url_check"])


if __name__ == "__main__":
    unittest.main()
