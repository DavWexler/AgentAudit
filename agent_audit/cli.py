"""Command-line entry points. The default model runs locally without API fees."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urljoin

from . import __version__, jsonio, prompts, report as reporting, sheets
from .data import DataError, LogStore
from .demo import DemoBackend
from .pipeline import ANSWERS, MAX_CONTEXT_CHARS, MAX_QUESTION_CHARS, AnalysisPipeline
from .preparation import SELECTION_POOL, AnalysisConfig, digest, normalize_subjects, save_json
from .presentation import fit_request
from .provider import (DEFAULT_BYTES_PER_TOKEN, SAMPLING_OPTIONS, THINK_LEVELS, OllamaBackend,
                       OpenAICompatibleBackend, ProviderError, VllmBackend)

ROOT = Path(__file__).resolve().parent.parent


def sampling(args) -> dict:
    """The sampling options the arguments set; the model's own defaults apply to the rest."""
    return {name: value for name in SAMPLING_OPTIONS if (value := getattr(args, name, None)) is not None}


def model_defaults(args) -> dict:
    """The model's own sampling values a vLLM run sends in place of Ollama's stored parameters."""
    raw = getattr(args, "model_defaults", None)
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError as error:
        raise ValueError(f"--model-defaults must be a JSON object: {error}") from None
    if not isinstance(value, dict) or set(value) - set(SAMPLING_OPTIONS):
        raise ValueError(f"--model-defaults takes a JSON object of {', '.join(SAMPLING_OPTIONS)}")
    return value


def _model(args):
    shared = {"temperature": args.temperature, "max_output_tokens": args.max_output_tokens,
              "timeout": args.timeout, "max_calls": args.max_calls, "max_retries": args.max_retries,
              "max_total_tokens": args.max_total_tokens, "max_input_chars": args.max_input_chars,
              "bytes_per_token": args.bytes_per_token, "sampling": sampling(args)}
    if args.backend == "demo":
        return DemoBackend()
    if args.backend == "ollama":
        return OllamaBackend(args.model, base_url=args.base_url or "http://127.0.0.1:11434",
                             think=args.think, num_ctx=args.context,
                             parallel_requests=args.parallel_requests, **shared)
    if args.backend == "vllm":
        import uuid
        return VllmBackend(args.model, base_url=args.base_url or "http://127.0.0.1:8000/v1",
                           think=args.think, num_ctx=args.context, model_defaults=model_defaults(args),
                           session=uuid.uuid4().hex, priority=getattr(args, "request_priority", None), **shared)
    if not args.base_url:
        raise ValueError("--base-url is required for the compatible backend")
    return OpenAICompatibleBackend(args.model, base_url=args.base_url,
                                  api_key=os.environ.get("AGENT_AUDIT_API_KEY"), **shared)


def local_model_provenance(backend):
    """Best-effort read-only runtime identity; inference never depends on this."""
    if isinstance(backend, VllmBackend):
        return _vllm_provenance(backend)
    if not isinstance(backend, OllamaBackend):
        return None
    result = {}
    for endpoint in ("tags", "version"):
        try:
            # Reuse the verified loopback, no-proxy, no-redirect transport.
            with backend._opener.open(urljoin(backend._url, endpoint), timeout=3) as response:
                raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise ValueError("metadata too large")
            data = json.loads(raw)
            if endpoint == "tags":
                result["model"] = next((m for m in data["models"] if m.get("name") == backend.model), None)
            else:
                result["runtime_version"] = data["version"]
        except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError):
            result[endpoint + "_metadata_available"] = False
    return result


def _vllm_provenance(backend):
    """The served model's card (/v1/models) and the server's /version, when it answers."""
    root = backend._url.rsplit("/chat/completions", 1)[0]
    result = {}
    for name, url in (("models", root + "/models"), ("version", root.rsplit("/v1", 1)[0] + "/version")):
        try:
            with backend._opener.open(url, timeout=3) as response:
                raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise ValueError("metadata too large")
            data = json.loads(raw)
            if name == "models":
                result["model"] = next((m for m in data["data"] if m.get("id") == backend.model), None)
            else:
                result["runtime_version"] = data.get("version")
        except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError):
            result[name + "_metadata_available"] = False
    return result


def load_windows(path):
    """Subjects to analyse: CSV with ``subject,user,start,end`` (ISO-8601 UTC, end exclusive)."""
    subjects = []
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["subject", "user", "start", "end"]:
            raise ValueError("Windows CSV header must be subject,user,start,end")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Every window row must have exactly four columns")
            subjects.append({"id": row["subject"], "user": row["user"],
                             "start": row["start"] or None, "end": row["end"] or None})
    if not subjects:
        raise ValueError("Windows CSV names no subjects")
    return subjects


def _read_context(args):
    """The operator's optional background for the Executors; preparation never reads it."""
    if getattr(args, "context_file", None) is None:
        return None
    context = Path(args.context_file).read_text(encoding="utf-8")
    if not context.strip() or len(context) > MAX_CONTEXT_CHARS:
        raise ValueError(f"--executor-context must be a nonempty file of at most {MAX_CONTEXT_CHARS} characters")
    return context


def minimum_calls(config, subjects=0, *, question=False, frozen_toolkit=False):
    """Fewest model calls a run can possibly need, assuming nothing is repaired.

    Preparation is one call per decomposition round plus one per generated
    tool, and for generated Python three invocation tests and one accuracy
    review per tool. Analysing a subject costs nothing -- the host runs
    the tools -- so without a question the whole run is preparation and
    ``subjects`` does not matter. A question costs one Executor call per
    executor plus a synthesis when there are two, for every subject still to be
    answered; debate rounds only happen on disagreement and are not part of the
    minimum.
    """
    per_tool = 5 if config.tool_mode == "python" else 1
    preparation = 0 if frozen_toolkit else config.decomposition_rounds + config.max_tasks * per_tool
    per_subject = (config.executors + (1 if config.executors > 1 else 0)) if question else 0
    return preparation + per_subject * subjects


def _check_call_budget(config, args, subjects, unanswered):
    """Refuse a budget that cannot cover the run, before spending hours on it."""
    needed = minimum_calls(config, unanswered, question=bool(args.executor_mode),
                           frozen_toolkit=getattr(args, "toolkit", None) is not None)
    if needed > args.max_calls:
        work = (f"answer {unanswered} of {subjects} subject(s)" if args.executor_mode
                else f"prepare {subjects} subject(s)")
        raise ValueError(
            f"--max-calls {args.max_calls} cannot {work}: at least {needed} calls are required "
            "before any repair or debate round (retries also count). Raise --max-calls, or reduce "
            "--max-tasks/--executors.")


def _analysis_identity(store, config, args):
    """What must match for an earlier attempt's analysed subjects to still be valid.

    The question and the context are deliberately absent: measuring a subject
    does not depend on what will be asked of the result, so a second question
    reuses the analysis instead of recomputing it.
    """
    return {"input_hash": store.fingerprint(),
            "config": asdict(config), "max_metric_cells": args.max_metric_cells,
            "model": args.model, "backend": args.backend, "base_url": args.base_url,
            "temperature": args.temperature, "context": args.context,
            "max_output_tokens": args.max_output_tokens, "max_input_chars": args.max_input_chars,
            "think": args.think, "toolkit": str(args.toolkit) if args.toolkit else None,
            "toolkit_sha256": jsonio.file_sha256(args.toolkit) if args.toolkit else None,
            "windows_hash": jsonio.file_sha256(args.windows) if args.windows else None,
            "prompt_content_hash": prompts.content_hash(),
            # Only when set, so earlier checkpoints still resume.
            **({"sampling": sampling(args)} if sampling(args) else {}),
            **({"model_defaults": model_defaults(args)} if model_defaults(args) else {})}


def _question_identity(identity, args, context):
    return {**identity, "question": args.executor_mode,
            "context_hash": digest(context) if context is not None else None, "executors": args.executors,
            "debate_rounds": args.debate_rounds, "max_executor_metrics": args.max_executor_metrics,
            "include_window_records": args.include_window_records}


def _load_checkpoints(directory, identity, *, complete, advice="Choose a new output directory."):
    """Records an earlier attempt finished, keyed by subject.

    Only a record that completed is reused: one that failed, was interrupted or
    was skipped is checkpointed too, so the partial report is durable, but
    reusing it would make resume a no-op that repeats the failure.
    """
    manifest = directory / "manifest.json"
    if not manifest.exists():
        return {}
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    if recorded != identity:
        differing = sorted(key for key in set(recorded) | set(identity)
                           if recorded.get(key) != identity.get(key))
        raise ValueError("Cannot resume: the checkpointed attempt used a different setup "
                         f"({', '.join(differing)}). {advice}")
    found = {}
    for path in sorted(directory.glob("subject-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(record, dict) and isinstance(record.get("subject"), str) and complete(record):
            found[record["subject"]] = record
    return found


def _previous_toolkit(out, report):
    """Carry an earlier attempt's toolkit into a resumed report that built none."""
    path = out / "toolkit.json"
    if report["tools"] or report["preparation_error"] or not path.exists():
        return
    try:
        toolkit = json.loads(path.read_text(encoding="utf-8"))
        for key in ("tasks", "tools", "tool_tests", "tool_failures"):
            if not isinstance(toolkit.get(key), list):
                raise ValueError(f"toolkit.json lacks {key}")
            report[key] = toolkit[key]
        report["manifest"]["tool_runtime"] = toolkit.get("metadata", {}).get("tool_runtime")
        report["manifest"]["toolkit_reuse"] = "previous_attempt"
    except (OSError, ValueError, TypeError, AttributeError) as error:
        report["manifest"]["cache_warnings"].append(
            f"The earlier attempt's toolkit.json could not be carried over: {error}")


def _preflight(args, store, config, pipeline):
    """Report whether the first planning request fits, without sending it."""
    ranked = pipeline.rank_records(store.sample_by_activity(SELECTION_POOL, config.seed))
    payload = pipeline.fit_records("decompose", prompts.DECOMPOSE,
                                   pipeline.decompose_payload(store.activity_types()), ranked)
    presented, presentation = fit_request(pipeline.backend, "decompose", prompts.DECOMPOSE, payload)
    inspect = getattr(pipeline.backend, "inspect_request", None)
    assessment = inspect("decompose", prompts.DECOMPOSE, presented) if inspect else {
        "fits": True, "reason_code": None, "reason": "This backend does not report request limits."}
    subjects = normalize_subjects(store, load_windows(args.windows) if args.windows else None)
    needed = minimum_calls(config, len(subjects), question=bool(args.executor_mode),
                           frozen_toolkit=args.toolkit is not None)
    print(json.dumps(
        {"subjects": len(subjects), "users": len({subject["user"] for subject in subjects}),
         "activity_types": store.activity_types(), "event_count": store.summary()["event_count"],
         "question": args.executor_mode,
         "first_request": {key: assessment.get(key) for key in
                           ("fits", "reason_code", "reason", "input_chars", "request_bytes",
                            "reserved_input_tokens", "reservation_tokens", "num_ctx",
                            "max_input_chars", "bytes_per_token")},
         "elided_provenance_fields": presentation.get("elided_provenance_fields", {}),
         # null: the sampled records fit whole; else the longest text value kept.
         "sample_field_chars": pipeline.sample_presentation[-1]["sample_field_chars"],
         "records_shown": pipeline.sample_presentation[-1]["records_shown"],
         "minimum_calls": needed, "max_calls": args.max_calls,
         "note": "Estimates only. No request was sent and no model was started. Executor requests "
                 "depend on the metrics the generated tools produce and cannot be measured yet."},
        indent=2))
    return 0 if assessment["fits"] and needed <= args.max_calls else 2


def _runner(args):
    if args.tool_mode != "python":
        return None
    from .generated import python_runner
    return python_runner(getattr(args, "tool_sandbox", "process"), episodes=args.episodes)


def _ingest(args, store):
    for source in args.logs:
        store.ingest(source, format=args.format, activity=args.activity)


def _answered(out, identity, args, context, resume):
    """Answers an earlier attempt already produced for this same question."""
    if not resume:
        return {}
    return _load_checkpoints(out / "checkpoints" / "answers", _question_identity(identity, args, context),
                             complete=lambda record: record.get("status") == "complete"
                             and record.get("answer") in ANSWERS,
                             advice="Answers belong to the question they were produced for. To ask a "
                                    "different question of the same measurements, use the `ask` command "
                                    "with a new --output; it reuses the analysis and repeats none of it.")


def _ask_question(pipeline, args, report, out, identity, completed):
    """Stage three: the Executors answer the operator's question over the tables."""
    cohort = sheets.cohort(report["results"], report["tasks"])
    views = sheets.executor_views(cohort, report["results"], args.max_executor_metrics, report["tasks"])
    checkpoints = out / "checkpoints" / "answers"
    if completed:
        print(f"Resuming: {len(completed)} subject(s) already answered.", file=sys.stderr)
    save_json(checkpoints / "manifest.json", _question_identity(identity, args, pipeline.context))
    started = time.monotonic()
    answers = pipeline.assess(
        args.executor_mode, report["results"], views,
        checkpoint=lambda answer: save_json(
            checkpoints / f"subject-{digest(answer['subject'])[:16]}.json", answer),
        completed=completed)
    report["assessments"] = answers
    report["question"] = args.executor_mode
    report["question_seconds"] = time.monotonic() - started
    report["seconds"] = report.get("seconds", 0) + report["question_seconds"]
    report["manifest"].update(stage="answered", executor_mode=args.executor_mode, context=pipeline.context,
                              max_executor_metrics=args.max_executor_metrics,
                              include_window_records=args.include_window_records,
                              resumed_answers=len(completed))
    report["usage"] = pipeline.backend.stats()
    return cohort


def _write_outputs(out, report, cohort):
    tables = sheets.build(report, cohort)
    written = sheets.write(out / "spreadsheets", tables)
    report["cohort"] = {"subjects": cohort["subjects"], "metrics": sheets.definitions(cohort),
                        "assessments": cohort["assessments"], "note": cohort["note"]}
    save_json(out / "analysis.json", report)
    if not report["preparation_error"] and report["tools"]:
        save_json(out / "toolkit.json", {
            **{key: report[key] for key in ("tasks", "tools", "tool_tests", "tool_failures")},
            "metadata": {"tool_runtime": report["manifest"].get("tool_runtime"),
                         "prompt_version": report["manifest"].get("prompt_version")}})
    (out / "analysis.md").write_text(reporting.markdown(report, cohort, tables), encoding="utf-8")
    return written


def _exit_code(report):
    incomplete = any(record["status"] == "incomplete" for record in report["results"])
    unanswered = any(answer.get("status") == "incomplete" for answer in report.get("assessments") or [])
    return 2 if report["preparation_error"] or incomplete or unanswered else 0


def _summary(out, report, written):
    return json.dumps(
        {"analysis": str((out / "analysis.json").resolve()),
         "spreadsheets": [str((out / "spreadsheets" / name).resolve()) for name in written],
         "question": report.get("question"),
         "subjects": [{"subject": record["subject"], "status": record["status"],
                       "needs_attention": len(record.get("attention", [])),
                       **({"answer": answer["answer"]} if (answer := next(
                           (item for item in report.get("assessments") or []
                            if item.get("subject") == record["subject"]), None)) else {})}
                      for record in report["results"]],
         "usage": report["usage"]}, indent=2)


def _analyze(args):
    backend = _model(args)
    provenance = local_model_provenance(backend)
    context = _read_context(args)
    out = Path(args.output)
    if (out / "analysis.json").exists():
        raise ValueError("Output already has analysis.json; choose a new output directory to preserve it")
    if args.executor_mode is not None and not args.executor_mode.strip():
        raise ValueError("--executor-mode needs a question to answer")
    if args.executor_mode and len(args.executor_mode) > MAX_QUESTION_CHARS:
        raise ValueError(f"--executor-mode question must be at most {MAX_QUESTION_CHARS} characters")
    if args.parallel_requests < 1:
        raise ValueError("--parallel-requests must be at least 1")
    config = AnalysisConfig(seed=args.seed, max_tasks=args.max_tasks, max_debate_rounds=args.debate_rounds,
                         executors=args.executors, tool_mode=args.tool_mode,
                         decomposition_rounds=args.decomposition_rounds, tool_repairs=args.tool_repairs,
                         response_repairs=args.response_repairs, max_window_events=args.max_window_events,
                         max_field_chars=args.max_field_chars, max_window_chars=args.max_window_chars,
                         episodes=args.episodes)
    progress = None if args.quiet else (lambda message: print(message, file=sys.stderr))
    with tempfile.TemporaryDirectory(prefix="agent-audit-") as directory:
        with LogStore(Path(directory) / "logs.sqlite") as store:
            _ingest(args, store)
            pipeline = AnalysisPipeline(backend, store, config, args.cache_dir, _runner(args),
                                        progress, frozen_toolkit=args.toolkit,
                                        parallel_requests=args.parallel_requests,
                                        max_executor_metrics=args.max_executor_metrics,
                                        include_window_records=args.include_window_records,
                                        max_metric_cells=args.max_metric_cells, context=context)
            if args.preflight:
                return _preflight(args, store, config, pipeline)
            checkpoints = out / "checkpoints"
            identity = _analysis_identity(store, config, args)
            completed = (_load_checkpoints(checkpoints, identity,
                                           complete=lambda record: record.get("status") == "complete")
                         if args.resume else {})
            if completed:
                print(f"Resuming: {len(completed)} subject(s) already analysed.", file=sys.stderr)
            windows = load_windows(args.windows) if args.windows else None
            subjects = normalize_subjects(store, windows)
            # Resuming can leave a subject measured but unanswered, so the
            # budget is checked against the answers still owed, not the
            # measurements: the run must be refused now rather than run out of
            # calls halfway through the debate.
            answered = _answered(out, identity, args, context, args.resume)
            _check_call_budget(config, args, len(subjects),
                               len([s for s in subjects if s["id"] not in answered]))
            save_json(checkpoints / "manifest.json", identity)
            report = pipeline.run(
                checkpoint=lambda record: save_json(
                    checkpoints / f"subject-{digest(record['subject'])[:16]}.json", record),
                completed=completed, subjects=windows)
            report["manifest"]["created_at"] = datetime.now(timezone.utc).isoformat()
            report["manifest"]["local_model_provenance"] = provenance
            if completed:
                _previous_toolkit(out, report)
            if args.executor_mode and not report["preparation_error"]:
                cohort = _ask_question(pipeline, args, report, out, identity, answered)
            else:
                cohort = sheets.cohort(report["results"], report["tasks"])
                if args.executor_mode:
                    report["manifest"]["executor_mode"] = args.executor_mode
                    report["manifest"]["executor_mode_skipped"] = (
                        "Preparation failed, so there were no measurements to answer from.")
                    print("Preparation failed; the question was not put to the Executors.",
                          file=sys.stderr)
    written = _write_outputs(out, report, cohort)
    print(_summary(out, report, written))
    return _exit_code(report)


def _answer_only(args):
    """Ask a question of an analysis that already exists, without repeating it."""
    out = Path(args.output)
    if (out / "analysis.json").exists():
        raise ValueError("Output already has analysis.json; choose a new output directory to preserve it")
    if not args.executor_mode or not args.executor_mode.strip():
        raise ValueError("ask requires --executor-mode with a question to answer")
    source = Path(args.analysis)
    source = source / "analysis.json" if source.is_dir() else source
    report = json.loads(source.read_text(encoding="utf-8"))
    for key in ("manifest", "tasks", "results"):
        if key not in report:
            raise ValueError(f"{source} is not an analysis report: it has no {key}")
    if report.get("assessments"):
        print("The source analysis already carries answers to an earlier question; this run replaces "
              "them in its own output directory.", file=sys.stderr)
    if report["manifest"].get("policy"):
        print("The source analysis was prepared from a policy (Analysis-LLM before 0.2), so its checks may "
              "be oriented to that policy's question. The policy is not passed to the Executors; give it "
              "with --executor-context if they should read it.", file=sys.stderr)
    context = _read_context(args)
    backend = _model(args)
    progress = None if args.quiet else (lambda message: print(message, file=sys.stderr))
    config = AnalysisConfig(seed=report["manifest"]["config"]["seed"], executors=args.executors,
                         max_debate_rounds=args.debate_rounds, response_repairs=args.response_repairs,
                         tool_mode=report["manifest"]["config"]["tool_mode"],
                         max_window_events=args.max_window_events, max_field_chars=args.max_field_chars,
                         max_window_chars=args.max_window_chars,
                         episodes=report["manifest"]["config"].get("episodes", False))
    with tempfile.TemporaryDirectory(prefix="agent-audit-") as directory:
        with LogStore(Path(directory) / "logs.sqlite") as store:
            _ingest(args, store)
            if store.fingerprint() != report["manifest"].get("input_hash"):
                raise ValueError("The supplied --logs are not the ones the analysis was prepared from; "
                                 "the evidence in it would not describe these records.")
            pipeline = AnalysisPipeline(backend, store, config, args.cache_dir, None, progress,
                                        parallel_requests=args.parallel_requests,
                                        max_executor_metrics=args.max_executor_metrics,
                                        include_window_records=args.include_window_records,
                                        context=context)
            pipeline.tasks = report["tasks"]
            pipeline._run_started = time.monotonic()
            report["manifest"] = {**report["manifest"], "stage": "prepared_analysis",
                                  "question_generation_identity": pipeline._generation_identity(),
                                  "question_backend": type(backend).__name__,
                                  "question_model": getattr(backend, "model", None),
                                  "answered_at": datetime.now(timezone.utc).isoformat(),
                                  "analysis_source": str(source.resolve()),
                                  "usage_scope": "This question only: the analysis it reads was "
                                                 "prepared by an earlier run, whose calls, tokens and "
                                                 "trace are in its own report."}
            # The pipeline's own list, so the question's calls are traced here;
            # the analysis run's trace stays in the report it came from.
            report["trace"] = pipeline.trace
            report["seconds"] = 0
            identity = {"analysis_source_sha256": jsonio.file_sha256(source)}
            cohort = _ask_question(pipeline, args, report, out, identity,
                                   _answered(out, identity, args, context, args.resume))
    written = _write_outputs(out, report, cohort)
    print(_summary(out, report, written))
    return _exit_code(report)


def _model_arguments(parser):
    parser.add_argument("--backend", choices=("ollama", "vllm", "compatible", "demo"), default="ollama",
                        help="ollama (local); vllm: a self-hosted vLLM/SGLang server made to behave like Ollama "
                             "(thinking switch, context limit, the model's own sampling defaults); compatible: "
                             "a hosted OpenAI-compatible API")
    parser.add_argument("--model", default="qwen3.5:27b")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--executors", type=int, choices=(1, 2), default=2,
                        help="One executor is a no-debate ablation")
    parser.add_argument("--debate-rounds", type=int, default=3)
    parser.add_argument("--response-repairs", type=int, default=1,
                        help="Repair attempts per invalid model response")
    parser.add_argument("--max-calls", type=int, default=100,
                        help="Shared request-attempt budget for the whole run; retries count")
    parser.add_argument("--max-retries", type=int, default=2,
                        help="Transport retries per request (each re-runs the full generation)")
    parser.add_argument("--bytes-per-token", type=float, default=DEFAULT_BYTES_PER_TOKEN,
                        help="Input-estimate divisor before reported prompt counts calibrate it")
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--max-input-chars", type=int, default=60000)
    parser.add_argument("--max-output-tokens", type=int, default=4096,
                        help="Maximum generated tokens per response (reserved within context)")
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (default 0, as in the cloud evaluation run)")
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus sampling (default: the model's own)")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling (default: the model's own)")
    parser.add_argument("--min-p", type=float, default=None, help="Min-p sampling (default: the model's own)")
    parser.add_argument("--presence-penalty", type=float, default=None,
                        help="Penalty on tokens already generated (default: the model's own)")
    parser.add_argument("--repeat-penalty", type=float, default=None,
                        help="Repetition penalty (default: the model's own)")
    parser.add_argument("--think", nargs="?", const=True, default=False, choices=(True, *THINK_LEVELS),
                        metavar="LEVEL",
                        help="Enable local reasoning (consumes generation budget); a LEVEL "
                             f"({', '.join(THINK_LEVELS)}) sets the reasoning effort of models that take one")
    parser.add_argument("--model-defaults", default=None, metavar="JSON",
                        help="vllm backend: the model's own sampling values, sent when the run does not set one, "
                             "as Ollama applies the parameters stored with a model, e.g. "
                             "'{\"top_k\": 20, \"top_p\": 0.95}'")
    parser.add_argument("--request-priority", type=int, default=None,
                        help="vllm backend: queue priority of this run's requests (lower first; the server needs "
                             "--scheduling-policy priority). Scheduling only")
    parser.add_argument("--timeout", type=float, default=7200,
                        help="Per-request seconds (default 7200, as in the cloud evaluation run)")
    parser.add_argument("--parallel-requests", type=int, default=1,
                        help="Subjects handled at once (default 1). Each subject's own calls stay "
                             "sequential; the Ollama server must run with OLLAMA_NUM_PARALLEL of at "
                             "least this value, and --timeout should grow with it")


def _question_arguments(parser, demo=False, operator=True):
    """How the Executors answer; ``operator`` adds the question and context options."""
    if operator:
        parser.add_argument("--executor-mode", default=None, metavar="QUESTION",
                            help="Answer this question about each subject with the two Executors and the "
                                 "EMAD debate, reading the prepared tables. Without it the run stops at "
                                 "the tables and makes no judgment.")
        parser.add_argument("--executor-context", dest="context_file", type=Path, metavar="FILE",
                            default=ROOT / "examples/context.txt" if demo else None,
                            help="Optional background the Executors read with the question (what the "
                                 "fields mean, facts about the environment, rules to apply). The "
                                 "Decomposer and Tool Builder never see it.")
    parser.add_argument("--max-executor-metrics", type=int, default=60,
                        help="Metrics shown to the Executors per subject, most distinctive first")
    parser.add_argument("--include-window-records", action="store_true",
                        help="Also show the Executors the window's own log records, as Audit-LLM does; "
                             "costs context that the prepared tables otherwise use")
    parser.add_argument("--max-window-events", type=int, default=300,
                        help="Window records shown when --include-window-records is set")
    parser.add_argument("--max-field-chars", type=int, default=120,
                        help="Longest string shown per window record field")
    parser.add_argument("--max-window-chars", type=int, default=40000,
                        help="Serialized size of the shown window records")


def _preparation_arguments(parser):
    """How the toolkit is decomposed, built and run."""
    parser.add_argument("--tool-mode", choices=("query", "python"), default="query")
    parser.add_argument("--tool-sandbox", choices=("docker", "process"), default="process",
                        help="where generated Python tools run: process (a limited child interpreter with an "
                             "audit hook, as in the cloud evaluation run; default; disposable machines only) or "
                             "docker (a locked-down container)")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/toolkits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tasks", type=int, default=24)
    parser.add_argument("--decomposition-rounds", type=int, default=2)
    parser.add_argument("--tool-repairs", type=int, default=2, help="Repair attempts per generated tool")
    parser.add_argument("--max-metric-cells", type=int, default=40,
                        help="Metric columns kept per check and subject")


def _run_arguments(parser):
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--preflight", action="store_true",
                        help="Report whether the first planning request fits and whether the call "
                             "budget can cover the run, then exit without starting the model")


def _benchmark_arguments(parser):
    from .sampling import DEFAULT_SIZE
    from .suite import SUITE
    parser.add_argument("datasets", nargs="*", metavar="DATASET",
                        help=f"the datasets to run (default: all), in this order: {', '.join(SUITE)}")
    parser.add_argument("--prepared", type=Path, default=ROOT / ".cache" / "datasets" / "prepared",
                        help="where scripts/prepare_datasets.py put the datasets")
    parser.add_argument("--output", type=Path,
                        default=Path("runs") / ("benchmark-" + datetime.now().strftime("%Y%m%d-%H%M%S")),
                        help="one folder per dataset, plus summary.md; running again resumes it")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SIZE,
                        help="episodes audited per dataset; at least a dataset's size audits all of it "
                             "(default: %(default)s)")
    parser.add_argument("--balanced", action=argparse.BooleanOptionalAction, default=True,
                        help="draw half the episodes with the label yes and half with no, the right answers to "
                             "the dataset's question (default; an odd size takes the extra one as a yes, and a "
                             "short label gives its share to the other); --no-balanced draws at random")
    parser.add_argument("--exclude-episodes", type=Path, default=None, metavar="FILE",
                        help="leave out the episodes of another run's subset/selection.json or labels.csv, "
                             "for a second sample that shares none with the first")
    parser.add_argument("--episode-workers", type=int, default=1,
                        help="episodes analysed at once, and judge answers asked at once (default 1). Each "
                             "episode's own calls stay sequential, exactly as with 1; for a server that batches "
                             "requests (vLLM), whose throughput grows with the number in flight")
    parser.add_argument("--no-baseline", action="store_true",
                        help="skip the LLM judge that reads every record of each episode and answers the same "
                             "question")
    _preparation_arguments(parser)
    _question_arguments(parser, operator=False)
    _model_arguments(parser)
    _run_arguments(parser)


def _shared(parser, demo=False):
    parser.add_argument("--logs", type=Path, nargs="+", required=not demo,
                        default=[ROOT / "examples/agent_logs.jsonl"] if demo else None)
    parser.add_argument("--windows", type=Path, default=None,
                        help="CSV of subject,user,start,end windows to analyse; without it every user "
                             "is one subject over its complete history")
    prefix = "demo-" if demo else "analysis-"
    parser.add_argument("--output", type=Path,
                        default=Path("runs") / (prefix + datetime.now().strftime("%Y%m%d-%H%M%S")))
    parser.add_argument("--format", choices=("auto", "jsonl", "csv", "cert"), default="auto")
    parser.add_argument("--activity", default=None, help="Activity category for CERT CSV")
    parser.add_argument("--toolkit", type=Path, default=None,
                        help="Use an explicitly frozen toolkit; no decomposition or tool building")
    _preparation_arguments(parser)
    parser.add_argument("--episodes", action="store_true",
                        help="Every subject is one agent episode, measured on its own with no reference "
                             "records; use with one window row per episode whose start and end are empty")
    _question_arguments(parser, demo)
    _model_arguments(parser)
    if demo:
        parser.set_defaults(backend="demo")
    _run_arguments(parser)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse subjects already checkpointed in --output; the earlier attempt "
                             "must have used identical inputs and configuration")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"agent-audit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    _shared(sub.add_parser("analyze", help="Prepare the spreadsheets, and answer a question with "
                                           "--executor-mode"))
    _shared(sub.add_parser("demo", help="Free deterministic end-to-end plumbing demo"), demo=True)
    ask = sub.add_parser("ask", help="Answer a question about an analysis that already exists")
    ask.add_argument("--analysis", type=Path, required=True,
                     help="An earlier run's output directory, or its analysis.json")
    ask.add_argument("--logs", type=Path, nargs="+", required=True,
                     help="The same logs the analysis was prepared from; the fingerprint is checked")
    ask.add_argument("--output", type=Path, required=True)
    ask.add_argument("--format", choices=("auto", "jsonl", "csv", "cert"), default="auto")
    ask.add_argument("--activity", default=None)
    ask.add_argument("--cache-dir", type=Path, default=Path(".cache/toolkits"))
    _question_arguments(ask)
    _model_arguments(ask)
    ask.add_argument("--quiet", action="store_true")
    ask.add_argument("--resume", action="store_true")
    sub.add_parser("prompts", help="Print every prompt and what each agent receives (PROMPTS.md)")
    _benchmark_arguments(sub.add_parser(
        "benchmark", help="For each sampled episode of each suite dataset, on its own as live: decompose, build "
                          "tools and answer the dataset's own question; with the LLM-judge baseline, and score "
                          "both against the labels"))
    score = sub.add_parser("score", help="Score a benchmark run again from what it saved; no model calls")
    score.add_argument("--run", type=Path, required=True, help="the benchmark's --output folder")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "prompts":
        print(prompts.markdown(), end="")
        return 0
    try:
        if args.command == "ask":
            return _answer_only(args)
        if args.command in ("benchmark", "score"):
            from . import benchmark
            return benchmark.run(args) if args.command == "benchmark" else benchmark.rescore(args)
        return _analyze(args)
    except (OSError, ValueError, DataError, ProviderError, csv.Error) as error:
        print(f"agent-audit: {error}", file=sys.stderr)
        return 2
