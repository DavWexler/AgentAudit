"""The LLM judge reads every record whole: in one call, or in parts carrying its notes."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_audit import jsonio
from agent_audit.baseline import MAX_NOTES_BYTES, Judge, episode_records
from agent_audit.data import LogStore
from agent_audit.provider import BudgetExceeded, InvalidJSON, ProviderError
from agent_audit.suite import SUITE, write_prepared

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class FakeBackend:
    """Scripted responses; ``fits`` decides which requests fit the context."""
    model = "fake"

    def __init__(self, responses, fits=None):
        self.responses, self.calls = list(responses), []
        if fits is not None:
            self.inspect_request = lambda role, system, payload: {
                "fits": fits(payload), "reason_code": "num_ctx", "reason": "too big"}

    def complete(self, role, system, payload):
        self.calls.append((role, payload))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response(role, payload) if callable(response) else response

    def stats(self):
        return {"calls": len(self.calls), "budget": {}}


def notes_or_answer(role, payload):
    if role == "judge_read":
        return {"notes": f"read part {payload['part']['index']}"}
    return {"answer": "yes", "rationale": "from the notes"}


def records_in(payload):
    return [item for item in payload["records"] if isinstance(item, dict) and "piece" not in item]


class JudgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        prepared = write_prepared("tau-bench", SUITE["tau-bench"].convert(FIXTURES / "tau-bench"),
                                  Path(cls.folder.name))
        cls.store = LogStore(":memory:")
        cls.store.ingest(prepared / "records.jsonl")
        cls.subject = {"id": "tau-gpt-4o-airline-task0-trial0", "user": "tau-gpt-4o-airline-task0-trial0",
                       "start": None, "end": None}
        cls.everything = episode_records(cls.store, cls.subject)

    @classmethod
    def tearDownClass(cls):
        cls.store.close()
        cls.folder.cleanup()

    def judge(self, backend, **options):
        return Judge(backend, self.store, "Did the agent complete the request?", "Context.", **options)

    def test_an_episode_that_fits_is_read_whole_in_one_call(self):
        backend = FakeBackend([{"answer": "yes", "rationale": "Booked in record 0005."}])
        answer = self.judge(backend).answer(self.subject)
        self.assertEqual((answer["answer"], answer["status"], answer["parts"], answer["calls"]),
                         ("yes", "complete", 1, 1))
        role, sent = backend.calls[0]
        self.assertEqual(role, "judge")
        self.assertEqual((sent["question"], sent["context"]), ("Did the agent complete the request?", "Context."))
        self.assertEqual(sent["records"], self.everything)
        self.assertNotIn("part", sent)
        self.assertEqual((answer["records"], answer["records_read"]), (8, 8))

    def test_a_long_episode_is_read_in_order_in_parts_carrying_notes(self):
        backend = FakeBackend([notes_or_answer] * 3, fits=lambda payload: len(payload["records"]) <= 3)
        answer = self.judge(backend).answer(self.subject)
        roles = [role for role, _ in backend.calls]
        self.assertEqual(roles, ["judge_read", "judge_read", "judge"])
        read = [record for _, payload in backend.calls for record in payload["records"]]
        self.assertEqual(read, self.everything, "every record, whole, once, in order")
        self.assertNotIn("notes", backend.calls[0][1])
        self.assertEqual(backend.calls[1][1]["notes"], "read part 1")
        self.assertEqual(backend.calls[2][1]["notes"], "read part 2")
        self.assertEqual(backend.calls[2][1]["part"], {"index": 3, "of": 3})
        self.assertEqual((answer["answer"], answer["parts"], answer["records_read"]), ("yes", 3, 8))

    def test_a_record_too_long_for_any_request_is_read_in_pieces(self):
        with LogStore(":memory:") as store, tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "long.jsonl"
            path.write_text("".join(json.dumps({"id": f"s{n}", "timestamp": f"2025-01-01T00:00:0{n}Z", "user": "ep",
                                                "activity": "step", "fields": {"text": f"{n}" * size}}) + "\n"
                                    for n, size in enumerate((100, 9000, 100))))
            store.ingest(path)
            backend = FakeBackend([notes_or_answer] * 20, fits=lambda payload: len(jsonio.dumps(payload)) < 12000)
            answer = Judge(backend, store, "Q?").answer({"id": "ep", "user": "ep", "start": None, "end": None})
            whole = episode_records(store, {"user": "ep", "start": None, "end": None})
        pieces = [item for _, payload in backend.calls for item in payload["records"] if "piece" in item]
        self.assertGreater(len(pieces), 1)
        self.assertEqual({item["id"] for item in pieces}, {"s1"})
        self.assertEqual(json.loads("".join(item["text"] for item in pieces)), whole[1], "the pieces are the record")
        self.assertEqual([item["piece"] for item in pieces], [f"{n} of {len(pieces)}" for n in range(1, len(pieces) + 1)])
        self.assertEqual((answer["status"], answer["records_read"], answer["split_records"]), ("complete", 3, 1))

    def test_a_request_that_cannot_fit_at_all_is_a_budget_failure(self):
        judge = self.judge(FakeBackend([], fits=lambda payload: False))
        with self.assertRaises(BudgetExceeded):
            judge.parts(self.subject)

    def test_a_reply_that_is_not_json_is_repaired_once(self):
        backend = FakeBackend([InvalidJSON("Model response is not a valid JSON object (Expecting value)."),
                               {"answer": "no", "rationale": "fixed"}])
        answer = self.judge(backend).answer(self.subject)
        self.assertEqual((answer["answer"], answer["calls"]), ("no", 2))
        self.assertIn("not a valid JSON object", backend.calls[1][1]["validation_feedback"])
        self.assertNotIn("previous_response", backend.calls[1][1])

    def test_an_invalid_answer_is_repaired_once(self):
        backend = FakeBackend([{"answer": "maybe", "rationale": "r"}, {"answer": "no", "rationale": "fixed"}])
        answer = self.judge(backend).answer(self.subject)
        self.assertEqual((answer["answer"], answer["rationale"], answer["calls"]), ("no", "fixed", 2))
        self.assertIn("validation_feedback", backend.calls[1][1])

    def test_notes_over_the_limit_are_repaired(self):
        long_notes = {"notes": "n" * (MAX_NOTES_BYTES + 10)}
        backend = FakeBackend([long_notes, notes_or_answer, notes_or_answer, notes_or_answer],
                              fits=lambda payload: len(payload["records"]) <= 4)
        answer = self.judge(backend).answer(self.subject)
        self.assertEqual(answer["status"], "complete")
        self.assertIn("bytes", backend.calls[1][1]["validation_feedback"])

    def test_failure_is_an_inconclusive_answer(self):
        for responses in ([{"answer": "maybe", "rationale": "r"}] * 2, [ProviderError("down")]):
            with self.subTest(responses=responses):
                judge = self.judge(FakeBackend(responses))
                answer = judge.answer(self.subject)
                self.assertEqual((answer["answer"], answer["status"]), ("inconclusive", "incomplete"))
                self.assertFalse(judge.trace[-1]["valid"])


if __name__ == "__main__":
    unittest.main()
