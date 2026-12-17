"""Run ``python -m agent_audit analyze`` and stream what happens as JSON events.

The Pi extension in ``.pi/extensions/agentaudit/`` spawns this script and draws
the events live: the Decomposer's sub-tasks, every generated tool with its
source, its three invocation tests and the accuracy review, every sandboxed
run, the per-subject checks, the Executors, the debate and the verdict.

usage: python3 pi/agentaudit_bridge.py [--events-fd N | --events FILE] analyze|demo|ask <arguments>

`ask` puts a new question to the Executors over an earlier run's analysis:
no decomposition, no tool building and no tool runs, only the Executor calls.

The run is the CLI's own (``cli.main``): same arguments, checks, checkpoints
and outputs. The bridge only observes. It subclasses ``AnalysisPipeline`` to
report each step before and after it happens and patches the ``complete`` /
``run`` methods of the backend and sandbox instances the CLI builds, always
calling the original and returning its result unchanged.

Every event is one JSON object per line: ``{"type", "t", ...}`` where ``t`` is
seconds since the bridge started.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import os
import re
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_audit import cli  # noqa: E402
from agent_audit.tools import ToolError  # noqa: E402
from agent_audit.pipeline import AnalysisPipeline  # noqa: E402

MAX_TEXT = 20000  # Any one string in an event, so a huge payload cannot stall the TUI.


class Emitter:
    """Thread-safe JSONL writer; subjects and invocation tests can run on threads."""

    def __init__(self, stream):
        self._stream = stream
        self._lock = threading.Lock()
        self._started = time.monotonic()

    def __call__(self, event_type: str, /, **fields):
        # Type and time last: a field of the same name in the payload cannot replace them.
        event = {**fields, "type": event_type, "t": round(time.monotonic() - self._started, 3)}
        line = json.dumps(_bounded(event), default=str, ensure_ascii=False)
        with self._lock:
            try:
                self._stream.write(line + "\n")
                self._stream.flush()
            except (BrokenPipeError, ValueError):
                pass  # The viewer went away; the run itself carries on.


def _bounded(value, depth=0):
    if isinstance(value, str):
        return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + f"… [{len(value) - MAX_TEXT} chars cut]"
    if depth > 12:
        return "…"
    if isinstance(value, dict):
        return {str(k): _bounded(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_bounded(v, depth + 1) for v in value]
    return value


def _subject_of(payload: dict):
    named = payload.get("subject") if isinstance(payload.get("subject"), dict) else {}
    return named.get("id") or payload.get("user")


def _call_label(role: str, payload: dict) -> dict:
    """What a model call is about, read from its payload."""
    label = {"subject": _subject_of(payload)}
    task = payload.get("task")
    if isinstance(task, dict):
        label["task_id"] = task.get("id")
    tool = payload.get("tool")
    if isinstance(tool, dict):
        label["tool"] = tool.get("name")
    if "invocation" in payload:
        label["invocation"] = payload["invocation"]
    if role == "build_tool":
        label["repair"] = bool(payload.get("repair_feedback"))
        if payload.get("repair_feedback"):
            label["repair_feedback"] = payload["repair_feedback"]
    if role.startswith(("executor", "debate", "synthesize")):
        label["question"] = payload.get("question")
    return {k: v for k, v in label.items() if v is not None}


def _call_result(role: str, result):
    if role in ("decompose", "decompose_refine") and isinstance(result, tuple):
        tasks, raw, dropped = result
        return {"tasks": tasks, "dropped": dropped,
                "done": raw.get("done") if isinstance(raw, dict) else None}
    return result


_REJECTED = re.compile(r"^(?P<task>[^:\s]+): tool rejected: (?P<reason>.*)$", re.S)
_NO_TOOL = re.compile(r"^(?P<task>[^:\s]+): no tool after (?P<attempts>\d+) attempts; .*?: (?P<reason>.*)$", re.S)


def live_pipeline(emit: Emitter):
    """An ``AnalysisPipeline`` that reports each step to ``emit``."""

    class LivePipeline(AnalysisPipeline):
        def __init__(self, backend, store, config, cache_dir, python_runner, progress, **kwargs):
            self._calls = itertools.count(1)
            self._seen_tools = 0
            self._seen_failures = 0
            self._sync_lock = threading.Lock()
            printer = progress

            def report(message):
                if printer is not None:
                    printer(message)
                self._on_progress(message)

            super().__init__(backend, store, config, cache_dir, python_runner, report, **kwargs)

        # ---- progress lines ------------------------------------------------
        def _on_progress(self, message: str):
            emit("log", message=message)
            text = re.sub(r"^\[[^\]]*\]\s*", "", message)
            match = _REJECTED.match(text)
            if match:
                emit("tool_rejected", task_id=match["task"], reason=match["reason"])
            if message.startswith("Building tool for "):
                self._sync_tools()
                emit("tool_build_start", task_id=message[len("Building tool for "):].strip())
            elif message.startswith("Decomposer pass "):
                emit("decompose_pass", message=message)
            self._sync_tools()

        def _sync_tools(self):
            """Report tools accepted or given up on since the last look."""
            with self._sync_lock:
                tools = list(getattr(self, "tools", []) or [])
                failures = list(getattr(self, "tool_failures", []) or [])
                for spec in tools[self._seen_tools:]:
                    emit("tool_accepted", task_id=spec.get("task_id"), tool=spec)
                for failure in failures[self._seen_failures:]:
                    emit("tool_failed", **failure)
                self._seen_tools, self._seen_failures = len(tools), len(failures)

        # ---- model calls ---------------------------------------------------
        def _ask(self, role, system, payload, *args, **kwargs):
            call = next(self._calls)
            started = time.monotonic()
            label = _call_label(role, payload)
            emit("llm_start", id=call, role=role, **label)
            try:
                result = super()._ask(role, system, payload, *args, **kwargs)
            except BaseException as error:
                emit("llm_end", id=call, role=role, ok=False, seconds=round(time.monotonic() - started, 2),
                     error=f"{type(error).__name__}: {error}", **label)
                raise
            emit("llm_end", id=call, role=role, ok=True, seconds=round(time.monotonic() - started, 2),
                 result=_call_result(role, result), **label)
            return result

        # ---- tool tests ----------------------------------------------------
        def _invocation_test(self, spec, subject, invocation):
            try:
                test = super()._invocation_test(spec, subject, invocation)
            except BaseException as error:
                emit("tool_test", task_id=spec.get("task_id"), tool=spec.get("name"), invocation=invocation + 1,
                     subject=subject.get("id"), ok=False, error=f"{type(error).__name__}: {error}")
                raise
            emit("tool_test", task_id=spec.get("task_id"), ok=True, **test)
            return test

        def _review_tests(self, spec, task, tests):
            try:
                review = super()._review_tests(spec, task, tests)
            except ToolError as error:
                emit("tool_review", task_id=task.get("id"), tool=spec.get("name"), accurate=False,
                     errors=[str(error)])
                raise
            emit("tool_review", task_id=task.get("id"), tool=spec.get("name"), accurate=True, errors=[])
            return review

        # ---- tool runs on real subjects -------------------------------------
        def _tool(self, spec, subject):
            phase = self.current_phase
            started = time.monotonic()
            subject_id = subject.get("id") if isinstance(subject, dict) else subject
            try:
                evidence = super()._tool(spec, subject)
            except BaseException as error:
                emit("tool_exec", task_id=spec.get("task_id"), tool=spec.get("name"), subject=subject_id,
                     phase=phase, ok=False, seconds=round(time.monotonic() - started, 2),
                     error=f"{type(error).__name__}: {error}")
                raise
            emit("tool_exec", task_id=spec.get("task_id"), tool=spec.get("name"), subject=subject_id,
                 phase=phase, ok=True, seconds=round(time.monotonic() - started, 2),
                 summary=evidence.get("summary"), event_ids=evidence.get("event_ids", []),
                 truncated=evidence.get("truncated"))
            return evidence

        # ---- subjects and answers -----------------------------------------
        def analyse_subject(self, subject):
            self._sync_tools()
            emit("subject_start", subject=subject.get("id") if isinstance(subject, dict) else subject)
            record = super().analyse_subject(subject)
            emit("subject_done", subject=record.get("subject"), status=record.get("status"),
                 attention=record.get("attention"), seconds=record.get("seconds"),
                 error=record.get("rationale") if record.get("status") != "complete" else None,
                 checks=[{key: check.get(key) for key in ("task_id", "tool_name", "status", "assessment",
                                                          "attention", "finding", "metrics")}
                         for check in record.get("checks", [])])
            return record

        def _assess_subject(self, question, record, view):
            emit("question_start", subject=record.get("subject"), question=question)
            answer = super()._assess_subject(question, record, view)
            emit("answer", **answer)
            return answer

        def run(self, *args, **kwargs):
            emit("stage", stage="prepare")
            try:
                return super().run(*args, **kwargs)
            finally:
                self._sync_tools()

    return LivePipeline


def install(emit: Emitter):
    """Point the CLI at the observing pipeline, backend and sandbox."""
    cli.AnalysisPipeline = live_pipeline(emit)
    make_model, make_runner = cli._model, cli._runner

    def model(args):
        backend = make_model(args)
        complete = backend.complete
        counter = itertools.count(1)

        def observed(role, system, payload):
            number = next(counter)
            started = time.monotonic()
            try:
                response = complete(role, system, payload)
            except BaseException as error:
                emit("model_call", n=number, role=role, ok=False, seconds=round(time.monotonic() - started, 2),
                     error=f"{type(error).__name__}: {error}")
                raise
            emit("model_call", n=number, role=role, ok=True, seconds=round(time.monotonic() - started, 2))
            return response

        backend.complete = observed  # Instance attribute: isinstance checks still see the real class.
        return backend

    def runner(args):
        sandbox = make_runner(args)
        if sandbox is None:
            return None
        run = sandbox.run

        def observed(spec, records, reference, params):
            started = time.monotonic()
            base = {"tool": spec.get("name"), "task_id": spec.get("task_id"), "records": len(records),
                    "reference": len(reference), "params": params, "sandbox": type(sandbox).__name__}
            try:
                result = run(spec, records, reference, params)
            except BaseException as error:
                emit("sandbox_run", ok=False, seconds=round(time.monotonic() - started, 2),
                     error=f"{type(error).__name__}: {error}", **base)
                raise
            emit("sandbox_run", ok=True, seconds=round(time.monotonic() - started, 2),
                 summary=result.get("summary"), event_ids=result.get("event_ids", []), **base)
            return result

        sandbox.run = observed
        return sandbox

    cli._model, cli._runner = model, runner


def _open_events(options):
    if options.events:
        return open(options.events, "w", encoding="utf-8", buffering=1)
    return os.fdopen(options.events_fd, "w", encoding="utf-8", buffering=1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--events-fd", type=int, default=3, help="file descriptor for events (default 3)")
    where.add_argument("--events", help="write events to this file instead")
    options, rest = parser.parse_known_args(argv)
    if not rest or rest[0] not in ("analyze", "demo", "ask"):
        parser.error("give the agent_audit command after the bridge options: analyze, demo or ask ...")

    # SIGTERM stops the run the way Ctrl+C does: the pipeline finishes what it
    # can, writes its outputs and Docker containers are removed.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with _open_events(options) as stream:
        emit = Emitter(stream)
        install(emit)
        emit("run_start", command=rest[0], argv=rest, pid=os.getpid(), cwd=os.getcwd())
        captured = io.StringIO()
        code = 2
        try:
            with contextlib.redirect_stdout(captured):
                code = cli.main(rest)
        except KeyboardInterrupt:
            emit("log", message="Interrupted before the run could save its outputs.")
            code = 130
        except BaseException as error:  # Reported, then re-raised for the exit status.
            emit("run_end", code=2, error=f"{type(error).__name__}: {error}")
            raise
        printed = captured.getvalue()
        sys.stdout.write(printed)
        summary = None
        start = printed.find("{")
        if start >= 0:
            with contextlib.suppress(ValueError):
                summary = json.loads(printed[start:])
        emit("run_end", code=code, summary=summary)
        return code


if __name__ == "__main__":
    sys.exit(main())
