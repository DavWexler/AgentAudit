"""Short model-facing identifiers must round-trip to the real ones exactly."""
from __future__ import annotations

import copy
import unittest

from agent_audit import aliases

DIGEST_A = "4fa192d8ff64821e35040cc8b3ee3452faec6d9ec5e680670ce9e4a453f34ee9"
DIGEST_B = "5a24b2a9c1f0e7d38b6a45cc9012ef3477aa1bb2cc33dd44ee55ff6600112233"
EVENT_A = "pico:conn:08eb9b1ada0a6ec8cb5c3614810200ce8f32ad6a4cdb52ff763cfcfd6828c42b"
EVENT_B = "pico:dns:19fc0c2beb1b7fd9dc6d4725921311df9043be7b5dec63ff874dfdfe7939d53c"


def item(evidence_id, task_id, event_ids):
    return {"id": evidence_id, "task_id": task_id, "user": "host-1", "tool_name": "t",
            "query": {"activity_types": ["conn"], "filters": [], "aggregate": "records"},
            "summary": {"count": 900, "records": [
                {"id": event_id, "timestamp": "2019-07-19T00:00:00Z", "user": "host-1",
                 "activity": "conn", "fields": {"note": event_id}} for event_id in event_ids]},
            "event_ids": list(event_ids), "truncated": True}


def payload():
    return {"user": "host-1", "policy": "p", "tasks": [{"id": "t1"}, {"id": "t2"}],
            "evidence": [item(DIGEST_A, "t1", [EVENT_A]), item(DIGEST_B, "t2", [EVENT_B])]}


class AliasTests(unittest.TestCase):
    def test_identifier_positions_are_aliased_and_content_is_not(self):
        original = payload()
        source = copy.deepcopy(original)
        aliased, mapping = aliases.apply(original)
        self.assertEqual(original, source)  # The caller's payload is untouched.
        self.assertEqual([entry["id"] for entry in aliased["evidence"]], ["ev01", "ev02"])
        self.assertEqual(aliased["evidence"][0]["event_ids"], ["e01"])
        self.assertEqual(aliased["evidence"][0]["summary"]["records"][0]["id"], "e01")
        # A field value that happens to equal an event ID is observed log
        # content, not a citation handle, so it is left exactly as it was.
        self.assertEqual(aliased["evidence"][0]["summary"]["records"][0]["fields"]["note"], EVENT_A)
        self.assertEqual(mapping.as_dict()["evidence"], {"ev01": DIGEST_A, "ev02": DIGEST_B})
        self.assertEqual(mapping.as_dict()["events"], {"e01": EVENT_A, "e02": EVENT_B})

    def test_a_validated_judgment_restores_to_the_real_identifiers(self):
        _, mapping = aliases.apply(payload())
        answer = {"verdict": "malicious", "rationale": "r", "subtasks": [
            {"task_id": "t1", "verdict": "malicious", "rationale": "r",
             "evidence_ids": ["ev01"], "event_ids": ["e01"]},
            {"task_id": "t2", "verdict": "benign", "rationale": "r",
             "evidence_ids": ["ev02"], "event_ids": []}]}
        restored = mapping.restore(answer)
        self.assertEqual(restored["subtasks"][0]["evidence_ids"], [DIGEST_A])
        self.assertEqual(restored["subtasks"][0]["event_ids"], [EVENT_A])
        self.assertEqual(restored["subtasks"][1]["evidence_ids"], [DIGEST_B])
        self.assertEqual(answer["subtasks"][0]["evidence_ids"], ["ev01"])  # not mutated
        self.assertEqual(restored["verdict"], "malicious")

    def test_peer_and_prior_citations_share_the_evidence_namespace(self):
        for key in ("own", "peer", "a", "b"):
            with self.subTest(key=key):
                request = payload()
                request[key] = {"verdict": "benign", "subtasks": [
                    {"task_id": "t1", "evidence_ids": [DIGEST_A], "event_ids": [EVENT_A]}]}
                aliased, _ = aliases.apply(request)
                self.assertEqual(aliased[key]["subtasks"][0]["evidence_ids"], ["ev01"])
                self.assertEqual(aliased[key]["subtasks"][0]["event_ids"], ["e01"])

    def test_aliases_are_stable_when_a_repair_drops_records(self):
        """A repair reuses the previous response, which cites the first aliases."""
        first, before = aliases.apply(payload())
        repair = payload()
        # Packing may drop a record example before the repair attempt.
        repair["evidence"][0]["summary"]["records"] = []
        repair["previous_response"] = {"subtasks": [{"evidence_ids": ["ev01"]}]}
        _, after = aliases.apply(repair)
        self.assertEqual(before.as_dict(), after.as_dict())

    def test_payload_without_evidence_is_returned_unchanged(self):
        for request in ({"user": "host-1", "tasks": []}, {"user": "host-1", "evidence": []}):
            aliased, mapping = aliases.apply(request)
            self.assertIs(aliased, request)
            self.assertFalse(mapping)
            self.assertEqual(mapping.restore({"subtasks": [{"event_ids": ["x"]}]}),
                             {"subtasks": [{"event_ids": ["x"]}]})

    def test_unmapped_values_pass_through_restore_untouched(self):
        _, mapping = aliases.apply(payload())
        answer = {"subtasks": [{"evidence_ids": ["ev99"], "event_ids": ["not-an-alias"]}]}
        self.assertEqual(mapping.restore(answer), answer)

    def test_aliases_shrink_a_realistic_citation_heavy_payload(self):
        request = {"user": "host-1", "policy": "p", "tasks": [],
                   "evidence": [item(f"{index:064x}", f"t{index}",
                                     [f"pico:conn:{index * 1000 + n:064x}" for n in range(20)])
                                for index in range(12)]}
        import json
        before = len(json.dumps(request, separators=(",", ":")))
        aliased, _ = aliases.apply(request)
        after = len(json.dumps(aliased, separators=(",", ":")))
        self.assertLess(after, before * 0.65)

    def test_window_records_share_the_event_namespace(self):
        original = payload()
        original["window_events"] = [{"id": EVENT_B, "timestamp": "t", "activity": "dns", "fields": {}},
                                     {"id": "window-only-event", "timestamp": "t", "activity": "dns", "fields": {}}]
        aliased, mapping = aliases.apply(original)
        self.assertEqual([record["id"] for record in aliased["window_events"]], ["e02", "e03"])
        judgment = {"subtasks": [{"task_id": "t1", "evidence_ids": ["ev01"], "event_ids": ["e03", "e02"]}]}
        restored = mapping.restore(judgment)
        self.assertEqual(restored["subtasks"][0]["event_ids"], ["window-only-event", EVENT_B])



if __name__ == "__main__":
    unittest.main()
