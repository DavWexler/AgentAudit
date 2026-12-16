"""The benchmark's reference point: one model reads an episode and answers.

Same backend, model, question and context as the Executors; no Decomposer, no
tools, no cohort, no debate. Whether AgentAudit's answers beat these is what
says the hierarchy adds something over simply asking the model.

The judge reads every record of the episode, whole and in order. An episode
that fits one request is read in one call. A longer one -- a TRAIL trace runs
to 1.5 million characters against a 32K-token context -- is read in
consecutive parts: each part's call returns the judge's notes so far, the next
part's call gets those notes with the next records, and the last part's call
answers. A record too long for any request is split into consecutive pieces of
its JSON text. Nothing is cut, summarized by the host, or left out; the only
summary is the judge's own notes. Failure after the repairs is an inconclusive
answer, as for the Executors.
"""
from __future__ import annotations

import json
import time

from . import jsonio, prompts
from .generated import strip_provenance
from .pipeline import ANSWERS, MAX_CONTEXT_CHARS, MAX_QUESTION_CHARS
from .preparation import ValidationError, digest, _object, _text
from .provider import BudgetExceeded, InvalidJSON, ProviderError

ROLE, READ_ROLE = "judge", "judge_read"
# The notes carried from one part to the next, as UTF-8 bytes of their JSON text.
MAX_NOTES_BYTES = 6000
# Room kept in every request for a repair's validation feedback.
_FEEDBACK_RESERVE = "x" * 1000
_SIZE_REASONS = {"max_input_chars", "num_ctx"}


def _encoded(text):
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8"))


def validate_judgment(response):
    _object(response, "judgment")
    if response.get("answer") not in ANSWERS:
        raise ValidationError("invalid answer; use yes or no")
    _text(response.get("rationale"), "rationale", 4000)
    return response


def validate_notes(response):
    _object(response, "notes")
    notes = response.get("notes")
    if not isinstance(notes, str) or not notes.strip():
        raise ValidationError("notes must be nonempty text")
    if _encoded(notes) > MAX_NOTES_BYTES:
        raise ValidationError(f"notes are {_encoded(notes)} bytes; keep them under {MAX_NOTES_BYTES} by dropping "
                              "what does not bear on the question")
    return response


def episode_records(store, subject):
    """The subject's records as the judge reads them: whole, in order, without ingestion provenance."""
    return [{"id": event["id"], "timestamp": event["timestamp"], "activity": event["activity"],
             "fields": strip_provenance(event).get("fields", {})}
            for event in store.events(subject["user"], None, subject["start"], subject["end"])]


class Judge:
    """Reads one subject's records in as many calls as they need, then answers."""

    def __init__(self, backend, store, question, context=None, *, response_repairs=1, progress=None):
        self.backend, self.store = backend, store
        self.question = _text(question, "question", MAX_QUESTION_CHARS)
        self.context = None if context is None else _text(context, "context", MAX_CONTEXT_CHARS)
        if type(response_repairs) is not int or response_repairs < 0:
            raise ValidationError("response_repairs must be a nonnegative integer")
        self.response_repairs = response_repairs
        self.progress = progress or (lambda message: None)
        self.trace = []

    # ---- how an episode is divided --------------------------------------

    def _base(self, subject, count):
        return {"question": self.question, **({"context": self.context} if self.context else {}),
                "subject": {"id": subject["id"], "records": count}}

    def _fits(self, base, records):
        """Whether a part of these records fits as a read and as the answering call, at the largest."""
        inspect = getattr(self.backend, "inspect_request", None)
        if not callable(inspect):
            return True
        payload = {**base, "part": {"index": 9999, "of": 9999}, "notes": "x" * (MAX_NOTES_BYTES - 2),
                   "validation_feedback": _FEEDBACK_RESERVE, "records": records}
        for role, system in ((READ_ROLE, prompts.JUDGE_READ), (ROLE, prompts.JUDGE)):
            assessment = inspect(role, system, payload)
            if not assessment["fits"]:
                if assessment.get("reason_code") not in _SIZE_REASONS:
                    raise BudgetExceeded(assessment.get("reason") or "Provider request budget is exhausted.")
                return False
        return True

    def _pieces(self, base, record):
        """A record too long for any request, as consecutive pieces of its JSON text that each fit."""
        text = jsonio.dumps(record, sort_keys=False)
        pieces, position = [], 0
        while position < len(text):
            low, high = 1, len(text) - position
            if not self._fits(base, [{"id": record["id"], "piece": "9999 of 9999", "text": text[position:position + 1]}]):
                raise BudgetExceeded("The judge's request does not fit even with one character of a record")
            while low < high:
                middle = (low + high + 1) // 2
                piece = {"id": record["id"], "piece": "9999 of 9999", "text": text[position:position + middle]}
                if self._fits(base, [piece]):
                    low = middle
                else:
                    high = middle - 1
            pieces.append(text[position:position + low])
            position += low
        return [{"id": record["id"], "piece": f"{index} of {len(pieces)}", "text": piece}
                for index, piece in enumerate(pieces, 1)]

    def parts(self, subject):
        """The episode's records divided into consecutive parts that each fit one request.

        Records are added to a part while it fits; a record that fits no part
        on its own is split into pieces, each a part of its own except the
        last, which later records may join.
        """
        records = episode_records(self.store, subject)
        base = self._base(subject, len(records))
        parts, current = [], []
        for record in records:
            if self._fits(base, current + [record]):
                current.append(record)
                continue
            if current:
                parts.append(current)
                current = []
            if self._fits(base, [record]):
                current = [record]
                continue
            pieces = self._pieces(base, record)
            parts.extend([piece] for piece in pieces[:-1])
            current = [pieces[-1]]
        if current or not parts:
            parts.append(current)
        return records, parts

    # ---- the calls --------------------------------------------------------

    def _call(self, subject, role, system, payload, validate, part):
        """One call with bounded repair; the trace keeps every attempt."""
        repair = {}
        for attempt in range(self.response_repairs + 1):
            self.progress(f"{subject['id']}: {role} part {part}" + (f" (repair {attempt})" if attempt else ""))
            sent = {**payload, **repair}
            if repair and not self._fits_as_sent(role, system, sent):
                # The rejected answer is the one thing that may go; the feedback
                # says what was wrong with it.
                sent = {**payload, "validation_feedback": repair["validation_feedback"],
                        "previous_response_omitted": True}
            entry = {"role": role, "subject": subject["id"], "part": part, "attempt": attempt,
                     "payload_hash": digest(sent)}
            self.trace.append(entry)
            started = time.monotonic()
            try:
                response = self.backend.complete(role, system, sent)
                entry["response"] = response
            except InvalidJSON as error:
                entry.update(valid=False, error_type="InvalidJSON", error=str(error), reply_excerpt=error.excerpt)
                if attempt == self.response_repairs:
                    raise
                repair = {"validation_feedback": f"{error} Reply with exactly one JSON object.",
                          "previous_response_omitted": True}
                continue
            except ProviderError as error:
                entry.update(valid=False, error_type=type(error).__name__, error=str(error))
                raise
            finally:
                entry["seconds"] = time.monotonic() - started
            try:
                result = validate(response)
            except ValidationError as error:
                entry.update(valid=False, error=str(error))
                if attempt == self.response_repairs:
                    raise ValidationError(f"{role}: {error}") from error
                repair = {"previous_response": response, "validation_feedback": str(error)}
                continue
            entry["valid"] = True
            return result
        raise AssertionError("unreachable")

    def _fits_as_sent(self, role, system, payload):
        inspect = getattr(self.backend, "inspect_request", None)
        return not callable(inspect) or inspect(role, system, payload)["fits"]

    def answer(self, subject):
        started = time.monotonic()
        identity = {"subject": subject["id"], "user": subject["user"], "question": self.question}
        calls_before, records, parts = len(self.trace), [], []
        try:
            records, parts = self.parts(subject)
            base = self._base(subject, len(records))
            notes = None
            for index, part in enumerate(parts, 1):
                payload = {**base, **({"part": {"index": index, "of": len(parts)}} if len(parts) > 1 else {}),
                           **({"notes": notes} if notes is not None else {}), "records": part}
                if index < len(parts):
                    notes = self._call(subject, READ_ROLE, prompts.JUDGE_READ, payload, validate_notes,
                                       index)["notes"]
                else:
                    judgment = self._call(subject, ROLE, prompts.JUDGE, payload, validate_judgment, index)
            return {**identity, "answer": judgment["answer"], "rationale": judgment["rationale"],
                    "status": "complete", **self._reading(records, parts, calls_before),
                    "seconds": time.monotonic() - started}
        except (ProviderError, ValidationError) as error:
            return {**identity, "answer": "inconclusive", "status": "incomplete", "rationale": str(error),
                    "error_type": type(error).__name__, **self._reading(records, parts, calls_before),
                    "seconds": time.monotonic() - started}

    def _reading(self, records, parts, calls_before):
        """What the judge was given: every record, in how many parts and pieces, over how many calls."""
        shown = {item["id"] for part in parts for item in part}
        return {"records": len(records), "records_read": len(shown & {record["id"] for record in records}),
                "parts": len(parts), "split_records": len({item["id"] for part in parts for item in part
                                                           if "piece" in item}),
                "calls": len(self.trace) - calls_before}
