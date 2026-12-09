"""Measured episode -> two Executors -> EMAD debate -> one answer.

The preparation (``preparation.py``) measures the episode with a
question-agnostic toolkit and stops exactly where the paper's Executors would
start. Here every tool's finding is laid out as one evidence entry per check,
and two Executors answer the operator's yes/no question over them, debating
when they disagree (Algorithm 1 of arXiv:2408.08902v1), after which Executor A
synthesizes the final answer. The question is the operator's, not the paper's
fixed benign/malicious one, so the Executor decides the answer and no answer
is refused for the bearings behind it; what is checked is that every check is
answered once and that every citation resolves to evidence actually delivered.
"""
from __future__ import annotations

import re
import time
from . import metrics, prompts
from .generated import ToolError
from .preparation import PreparationPipeline, ValidationError, _object as json_object, _text as text
from .provider import ProviderError

ANSWERS = ("yes", "no")
BEARINGS = ("supports", "contradicts", "neutral", "not_performed")
MAX_QUESTION_CHARS = 1000
MAX_CONTEXT_CHARS = 16000
WITHHELD_RECORD_ID = "[record ID withheld]"


def withhold_record_ids(summary, record_ids):
    """A tool's summary with the given record IDs masked wherever it wrote them.

    For Executors that are not shown the subject's records: an event citation
    names a record delivered to them, and an ID a tool wrote into its finding is
    not one -- it is only an identifier to copy, which the answer check then
    refuses as never delivered. A query's record examples are delivered whole
    and cited by their own IDs, so ``records`` is left as it is. An ID is
    masked only where it stands alone, not inside a longer identifier.
    """
    names = sorted({value for value in record_ids if isinstance(value, str) and value}, key=len, reverse=True)
    if not names or not isinstance(summary, dict):
        return summary
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)")

    def mask(value):
        if isinstance(value, str):
            return pattern.sub(WITHHELD_RECORD_ID, value)
        if isinstance(value, list):
            return [mask(item) for item in value]
        if isinstance(value, dict):
            return {key: mask(item) for key, item in value.items()}
        return value
    return {key: value if key == "records" and isinstance(value, list) else mask(value)
            for key, value in summary.items()}


def validate_answer(response, tasks, evidence, window_event_ids=(), not_performed=()):
    """Check the answer table's referential integrity and internal consistency.

    Not its truth: whether a subject really is taking more than its share is the
    question being asked, and nothing here can settle it. What is checked is
    that every supplied check is answered exactly once; that the checks the run
    could not perform are reported as not performed and no others are; and that
    a check claimed to bear on the question cites evidence that was actually
    delivered. A yes may rest on no single supporting check.

    A check named by its evidence ID (``ev01``) instead of its task ID is the
    check that evidence belongs to: each delivered evidence item is one check's
    output for this subject, so the name is unambiguous. Gemma 4 26B-A4B and
    gpt-oss-20b answered that way on every R-Judge episode, repairs included.
    The returned response carries the task IDs.
    """
    json_object(response, "answer")
    if not isinstance(response.get("answer"), str) or response["answer"] not in ANSWERS:
        raise ValidationError("invalid answer; use yes or no")
    text(response.get("rationale"), "rationale")
    text(response.get("observed_behavior"), "observed_behavior")
    text(response.get("basis_of_judgment"), "basis_of_judgment")
    subtasks = response.get("subtasks")
    if not isinstance(subtasks, list) or len(subtasks) != len(tasks):
        raise ValidationError("every check needs exactly one result")
    required, seen = {task["id"] for task in tasks}, set()
    unperformed = set(not_performed)
    citable = set(window_event_ids)
    for item in evidence.values():
        citable.update(event for event in item.get("event_ids", []) if isinstance(event, str))
        # A query's record examples are cited by their own IDs.
        records = item.get("summary", {}).get("records") if isinstance(item.get("summary"), dict) else None
        citable.update(record["id"] for record in (records if isinstance(records, list) else [])
                       if isinstance(record, dict) and isinstance(record.get("id"), str))
    named = []
    for subtask in subtasks:
        if not isinstance(subtask, dict):
            raise ValidationError("check result must be an object")
        task_id = subtask.get("task_id")
        if (isinstance(task_id, str) and task_id not in required and isinstance(evidence.get(task_id), dict)
                and evidence[task_id].get("task_id") in required):
            task_id = evidence[task_id]["task_id"]
            subtask = {**subtask, "task_id": task_id}
        # A citation list left out cites nothing (Gemma 4 26B-A4B omitted
        # event_ids on every check); a bearing that needs evidence still does.
        subtask = {**subtask, **{key: [] for key in ("evidence_ids", "event_ids") if key not in subtask}}
        named.append(subtask)
        if not isinstance(task_id, str) or task_id not in required or task_id in seen:
            raise ValidationError("unknown or duplicate check result")
        seen.add(task_id)
        bearing = subtask.get("bearing")
        if not isinstance(bearing, str) or bearing not in BEARINGS:
            raise ValidationError(f"invalid bearing for {task_id}; use one of {', '.join(BEARINGS)}")
        text(subtask.get("result"), "check result")
        refs, events = subtask.get("evidence_ids"), subtask.get("event_ids")
        if (not isinstance(refs, list) or not isinstance(events, list)
                or any(not isinstance(value, str) for value in refs + events)):
            raise ValidationError("evidence_ids and event_ids must be lists of strings")
        unknown = sorted(set(refs) - set(evidence))
        if unknown:
            raise ValidationError(f"invented evidence reference: task_id={task_id}; "
                                  f"evidence_id={unknown[0][:96]!r}; cite only evidence delivered for this subject")
        if not set(events) <= citable:
            invalid = sorted(set(events) - citable)
            raise ValidationError("event citation is absent from the delivered evidence and window records: "
                                  f"task_id={task_id}; invalid_event_ids={[event[:96] for event in invalid[:3]]!r}")
        if (bearing == "not_performed") != (task_id in unperformed):
            raise ValidationError(
                f"check {task_id} is reported as {bearing} but its evidence says "
                + ("the check was performed" if bearing == "not_performed" else "the check was not performed")
                + "; report not_performed for exactly the checks that were not performed")
        if bearing in ("supports", "contradicts") and not refs:
            raise ValidationError(f"{bearing} conclusion for {task_id} requires cited evidence")
    return {**response, "subtasks": named}


class AnalysisPipeline(PreparationPipeline):
    """The prepared tables, and the operator's question asked of them.

    Preparation -- decomposition, tool building, the three invocation tests and
    the accuracy review, and the toolkit cache -- is the base class's.
    ``context`` is the operator's optional background for the Executors; the
    preparation never sees it.
    """

    def __init__(self, *args, max_executor_metrics: int = 60,
                 max_metric_cells: int = metrics.MAX_CELLS, context: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.context = None if context is None else text(context, "context", MAX_CONTEXT_CHARS)
        for name, value in (("max_executor_metrics", max_executor_metrics),
                            ("max_metric_cells", max_metric_cells)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValidationError(f"{name} must be a positive integer")
        self.max_executor_metrics = max_executor_metrics
        self.max_metric_cells = max_metric_cells

    # ---- stage one: one subject's prepared analysis -------------------------

    def analyse_subject(self, subject):
        """Run every tool for one subject and tabulate what they reported.

        The inherited runner calls it once per subject. No model call happens
        here: the host invokes the tools, and without a question nothing judges
        the result. ``window`` is always the whole episode (start and end null).
        """
        evidence: dict = {}
        started = time.monotonic()
        self.current_phase = "subject_analysis"
        identity = {"subject": subject["id"], "user": subject["user"], "window": {"start": None, "end": None}}
        try:
            self._collect_evidence(subject, evidence)
            items = list(evidence.values())
            checks = metrics.subject_checks(self.tasks, items, self.max_metric_cells)
            first, last = self.store.history_span(subject["user"])
            activities = self.store.activity_types()
            # An episode's timestamps only order its steps, so it spans no days.
            window = {"start": None, "end": None, "event_count": self.store.count_events(subject["user"]),
                      "days": None}
            return {**identity, "window": window, "status": "complete",
                    "activity_counts": {activity: self.store.count_events(subject["user"], [activity])
                                        for activity in activities},
                    "history": {"event_count": self.store.count_events(subject["user"]),
                                "first_timestamp": first, "last_timestamp": last,
                                "activity_counts": {activity: self.store.count_events(subject["user"], [activity])
                                                    for activity in activities}},
                    "checks": checks,
                    "attention": [check["task_id"] for check in checks if check["attention"]],
                    "evidence": items, "seconds": time.monotonic() - started}
        except (ProviderError, ValidationError, ToolError, KeyboardInterrupt) as error:
            interrupted = isinstance(error, KeyboardInterrupt)
            if interrupted:
                self.interrupted = True
            return {**identity, "status": "incomplete", "checks": [], "evidence": list(evidence.values()),
                    "activity_counts": {}, "attention": [],
                    "rationale": "Analysis interrupted; partial evidence preserved." if interrupted else str(error),
                    "error_type": "AnalysisInterrupted" if interrupted else type(error).__name__,
                    "error_phase": self.current_phase, "seconds": time.monotonic() - started}

    @staticmethod
    def _skipped_result(subject, *, interrupted):
        return {"subject": subject["id"], "user": subject["user"], "window": {"start": None, "end": None},
                "status": "incomplete", "checks": [], "evidence": [], "activity_counts": {},
                "attention": [], "error_phase": "skipped",
                "error_type": "AnalysisInterrupted" if interrupted else "BudgetExceeded",
                "rationale": ("Not analysed because the run was interrupted." if interrupted else
                              "Analysis skipped because the shared model budget is exhausted.")}

    def run(self, checkpoint=None, completed=None):
        """The base class's run, with the manifest describing what this one is."""
        report = super().run(checkpoint=checkpoint, completed=completed)
        report["manifest"].update(
            stage="prepared_analysis", question=None, context=self.context,
            max_executor_metrics=self.max_executor_metrics, max_metric_cells=self.max_metric_cells)
        report["question"] = None
        report["assessments"] = []
        report["limitations"] = [
            "The tables restate what the generated tools computed; a tool that miscomputes a quantity "
            "produces a confident wrong column, and the model-judged accuracy review can miss that.",
            "A tool's assessment describes its measurement. It is not a policy violation, not a finding of "
            "intent, and not a judgment of any kind.",
        ] + report["limitations"]
        return report

    # ---- stage two: the operator's question over the prepared tables --------

    def _ask_question(self, role, system, payload, tasks, not_performed):
        """One Executor call, validated against exactly the evidence delivered.

        The base class's request loop -- aliasing, presentation packing, one
        trace entry per attempt, bounded repair -- with the answer table's own
        referential check, run against the evidence as it was delivered on
        that attempt.
        """
        def cited(response, presented):
            return validate_answer(response, tasks, {item["id"]: item for item in presented["evidence"]},
                                   (), not_performed)
        return self._ask(role, system, payload, cited=cited)

    def _assess_subject(self, question, record, view):
        """Two Executors, the EMAD debate, and A's synthesis, for one subject."""
        started = time.monotonic()
        self.current_phase = "question"
        identity = {"subject": record["subject"], "user": record["user"], "question": question}
        history = []
        try:
            base = {"question": question, **({"context": self.context} if self.context else {}), **view}
            # The Executors read the tools' outputs, not the episode's records.
            # Record IDs whose records they are not shown give them nothing to
            # read, only identifiers to copy; up to twenty per check would cost
            # a 24-check request its fit in 32K tokens. The same IDs written
            # into a tool's finding are masked too: copied into event_ids, each
            # one cost a refused answer.
            withheld = {event["id"] for event in self.store.iter_events(record["user"])}
            withheld.update(event for item in record.get("evidence", []) if isinstance(item, dict)
                            for event in item.get("event_ids", []))
            base["evidence"] = [{key: withhold_record_ids(value, withheld) if key == "summary" else value
                                 for key, value in item.items() if key != "event_ids"}
                                for item in base["evidence"]]
            unperformed = {check["task_id"] for check in record["checks"] if check["status"] != "computed"}
            ask = lambda role, payload: self._ask_question(role, prompts.EXECUTOR_PROMPTS[role], payload,
                                                           self.tasks, unperformed)
            a = ask("executor_a", base)
            history.append({"stage": "initial", "agent": "a", "answer": a})
            if self.config.executors == 1:
                return {**identity, **a, "status": "complete", "consensus": None, "debate_rounds": 0,
                        "review_required": a["answer"] == "yes", "history": history,
                        "seconds": time.monotonic() - started}
            b = ask("executor_b", base)
            history.append({"stage": "initial", "agent": "b", "answer": b})
            rounds = 0
            for index in range(self.config.max_debate_rounds):
                if a["answer"] == b["answer"]:
                    break
                rounds = index + 1
                self.progress(f"{record['subject']}: question debate round {rounds}")
                a = ask("debate_a", {**base, "own": a, "peer": b})
                history.append({"stage": "debate", "round": rounds, "agent": "a", "answer": a})
                # Algorithm 1 line 10: B sees the UPDATED A and its own previous answer.
                b = ask("debate_b", {**base, "own": b, "peer": a})
                history.append({"stage": "debate", "round": rounds, "agent": "b", "answer": b})
            final = ask("synthesize_a", {**base, "a": a, "b": b})
            history.append({"stage": "synthesis", "agent": "a", "answer": final})
            consensus = a["answer"] == b["answer"] == final["answer"]
            return {**identity, **final, "status": "complete", "consensus": consensus,
                    "review_required": not consensus, "debate_rounds": rounds, "history": history,
                    "seconds": time.monotonic() - started}
        except (ProviderError, ValidationError, ToolError, KeyboardInterrupt) as error:
            interrupted = isinstance(error, KeyboardInterrupt)
            if interrupted:
                self.interrupted = True
            return {**identity, "answer": "inconclusive", "status": "incomplete", "consensus": False,
                    "review_required": True, "history": history,
                    "rationale": "Question interrupted; the prepared analysis is unaffected."
                                 if interrupted else str(error),
                    "error_type": "QuestionInterrupted" if interrupted else type(error).__name__,
                    "error_phase": self.current_phase, "seconds": time.monotonic() - started}

    def _skipped_answer(self, record, question, *, interrupted, reason=None):
        return {"subject": record.get("subject"), "user": record.get("user"), "question": question,
                "answer": "inconclusive", "status": "incomplete", "consensus": False,
                "review_required": True, "history": [], "error_phase": "skipped",
                "error_type": ("QuestionInterrupted" if interrupted else
                               "AnalysisIncomplete" if reason else "BudgetExceeded"),
                "rationale": reason or ("Not answered because the run was interrupted." if interrupted else
                                        "Not answered because the shared model budget is exhausted.")}

    def assess(self, question, results, views, checkpoint=None, completed=None):
        """Answer ``question`` for every measured subject, in the results' own order.

        ``views`` maps a subject to what the Executors read about it, and
        ``completed`` supplies answers an earlier attempt already produced for
        the same question.
        """
        question = text(question, "question", MAX_QUESTION_CHARS)
        completed = completed or {}
        total = len(results)
        answers = []
        budget_exhausted = False
        for index, record in enumerate(results, 1):
            subject = record.get("subject")
            if subject in completed:
                answers.append(completed[subject])
                self.progress(f"[{index}/{total}] {subject}: reusing checkpointed answer")
                continue
            if record.get("status") != "complete" or subject not in views:
                answer = self._skipped_answer(record, question, interrupted=False,
                                              reason="The subject has no completed analysis to answer from.")
            elif self.interrupted or budget_exhausted:
                answer = self._skipped_answer(record, question, interrupted=self.interrupted)
            else:
                self.progress(f"[{index}/{total}] Answering for {subject}")
                answer = self._assess_subject(question, record, views[subject])
                if answer.get("error_type") == "BudgetExceeded":
                    budget_exhausted = self._shared_budget_exhausted()
            answers.append(answer)
            self._checkpoint(checkpoint, answer, {"id": subject})
        return answers
