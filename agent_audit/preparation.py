"""Preparation: Decomposer -> tested reusable tools -> every subject measured.

The first two agents of Song et al., arXiv:2408.08902v1 (sections III-B and
III-C), with the paper's mechanisms intact: sub-tasks with result examples, a
Tool Builder prompted by example, three invocation tests on real subjects and
an accuracy review that feeds repair, an isolated Docker runner, and a toolkit
cache. What is generalized is the goal. The paper decomposes one question --
detect users with abnormal behavior -- and its tools answer it; here the
Decomposer and the Tool Builder see only sampled log records and are asked to
measure behavior, so the same toolkit serves any question asked afterwards.

The analysed unit is a *subject*: one agent episode, measured on its own with
no reference records (the Decomposer and Tool Builder are told
``"reference": "none"``). AgentAudit audits one episode per run, as it is used
live. This module ends with every tool's evidence for the episode; ``pipeline``
tabulates it and puts the operator's question to the Executors.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import re
import time
from typing import Callable

from . import __version__, aliases, jsonio, prompts, selection
from .generated import EXTENT, HOST_PARAMS, ToolError
from .provider import BudgetExceeded, OutputLimit, ProviderError
from .presentation import _elide_provenance, fit_request


class ValidationError(ValueError):
    pass


# Task descriptions that only document what the data lacks are not checks a
# tool can compute; Audit-LLM's first benchmark runs produced two per dataset
# and they made every audit undecidable.
_META_TASK = re.compile(
    r"^\s*(acknowledge|document|note|record|state)\b.*\b(absence|lack|gaps?|missing|limitations?|unavailable|cannot)\b"
    r"|\b(baseline gap|lack of (a |an |historical )?baseline|no historical baseline)\b", re.I)
_META_TASK_ID = re.compile(r"(^|[-_])(gap|gaps|missing|limitation|limitations)([-_]|$)", re.I)
_IDENTIFIER_LIKE = re.compile(r"\S*(?:\d|@|://)\S*")
_PROVENANCE_KEYS = frozenset({"_source", "dataset_source"})
# Bounds on the unit-test reviewer's error list (paper III-C2): a live run's
# first review was 4,700 characters of reasoning about a fifteen-hour boundary.
_REVIEW_ERRORS, _REVIEW_ERROR_CHARS = 3, 500
# The repair feedback for a tool attempt cut off at the output limit, by
# whether the tool itself or its review was cut off. CERT r4.2, 2026-10-13: a
# repair ran past 4096 tokens, and the whole preparation was lost with it.
_CUT_OFF_TOOL = ("The previous response was cut off at the output limit before the tool was complete; "
                 "write a shorter tool.")
_CUT_OFF_REVIEW = ("The unit-test review of the previous tool was cut off at the output limit, "
                   "so the tool could not be accepted.")


def digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             allow_nan=False).encode()).hexdigest()


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    # On disk before the rename, so a power loss leaves the old file or the new
    # one, never an empty or partial one (macOS needs F_FULLFSYNC for that).
    with open(temp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        _sync(handle.fileno())
    temp.replace(path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        _sync(directory)
    finally:
        os.close(directory)


def _sync(descriptor: int) -> None:
    try:
        fcntl.fcntl(descriptor, getattr(fcntl, "F_FULLFSYNC"))
    except (AttributeError, OSError):
        os.fsync(descriptor)


def _text(value, name, limit=2000):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValidationError(f"{name} must be nonempty text of at most {limit} characters")
    return value


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", value):
        raise ValidationError("invalid identifier")
    return value


def _object(value, name):
    if not isinstance(value, dict):
        raise ValidationError(f"{name} must be an object")
    return value


def _duration(seconds):
    """Compact h/m/s for progress lines on runs measured in hours."""
    seconds = int(max(0, seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{seconds:02d}s"


_CACHE_STRICT = jsonio.strict_hooks(ValidationError, duplicate="duplicate cached JSON key",
                                    nonfinite="non-finite cached JSON number")


def _identity(record) -> list[str]:
    """A record's subject and id. A bare number is left out: in a task it reads as a count."""
    return [record[key] for key in ("user", "id")
            if isinstance(record.get(key), str) and record[key] and not record[key].isdigit()]


def sample_identifiers(samples) -> set[str]:
    """Sampled values a generic task or tool must never mention.

    Subjects, event IDs, and identifier-looking field values (machine names,
    addresses, URLs -- anything without whitespace that carries a digit or an
    @). Plain words and domains stay allowed: a task may well say "outside the
    corporate domain".
    """
    found: set[str] = set()

    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key not in _PROVENANCE_KEYS:
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str) and 5 <= len(value) <= 256 and _IDENTIFIER_LIKE.fullmatch(value):
            found.add(value)

    records = samples.values() if isinstance(samples, dict) else samples
    for bucket in records if isinstance(records, (list, tuple)) or hasattr(records, "__iter__") else []:
        for record in bucket if isinstance(bucket, list) else [bucket]:
            if not isinstance(record, dict):
                continue
            found.update(_identity(record))
            walk(record.get("fields"))
    return found


def _names(text: str, value: str) -> bool:
    """Whether ``text`` has ``value`` as a whole token: "bob" is not named by "bobcat"."""
    return value in text and re.search(r"(?<![A-Za-z0-9_])" + re.escape(value) + r"(?![A-Za-z0-9_])", text) is not None


def _mentioned(text: str, forbidden) -> list[str]:
    if hasattr(forbidden, "mentioned"):
        return forbidden.mentioned(text)
    return sorted(value for value in forbidden if _names(text, value))


class SampledIdentifiers:
    """Sampled values a generic task or tool must not hard-code.

    Subjects and record IDs are identity by construction. An identifier-like
    field value is identity too, unless the log store shows it in the histories
    of at least ``shared_subjects`` distinct subjects: an RPC operation name such
    as LsarLookupSids3, a cipher suite or a port recurs across subjects and
    cannot single one out, whereas one user's machine name or a personal URL
    can. Spread is looked up only for values a response actually mentions, in
    one scan, and remembered. Without a store every sampled value is identity.

    With fewer subjects than ``shared_subjects``, a value on all of them is
    shared. So a run on one episode, as the benchmark and live use do, forbids
    no field value: there is no other subject to single out, the toolkit runs
    only on that episode, and the Decomposer is shown the values as examples of
    the behavior. Its subject and record IDs stay forbidden, in every run: a
    measurement of behavior never needs to name them. Mentions match whole
    tokens, since the values now come from far more records than three per type.
    """

    def __init__(self, samples, store=None, shared_subjects: int = 3):
        self.identity: set[str] = set()
        buckets = samples.values() if isinstance(samples, dict) else samples
        for bucket in buckets:
            for record in bucket if isinstance(bucket, list) else [bucket]:
                if isinstance(record, dict):
                    self.identity.update(_identity(record))
        self.values = sample_identifiers(samples)
        self._store = store
        self._shared_subjects = min(shared_subjects, len(store.subjects())) if store is not None else shared_subjects
        self._spread: dict[str, int] = {}

    def __iter__(self):
        return iter(self.values)

    def __contains__(self, value):
        return value in self.values

    def mentioned(self, text: str) -> list[str]:
        """Sampled values in ``text`` that would tie a task or tool to sampled subjects."""
        candidates = sorted(value for value in self.values if _names(text, value))
        unresolved = [value for value in candidates
                      if value not in self.identity and value not in self._spread]
        if unresolved and self._store is not None:
            self._spread.update(self._store.subject_spread(unresolved))
        return [value for value in candidates
                if value in self.identity or self._spread.get(value, 0) < self._shared_subjects]


# What each kind of task defect asks of the repair, said once however many
# tasks share it.
_TASK_REMEDIES = {"identifiers": "tasks must be generic checks that apply to any subject",
                  "meta": "every task must be a computable behavioral check",
                  "activity_types": None,
                  "excess": None}


def _named_activities(text: str, activities) -> list[str]:
    """The known activity types ``text`` names as words ("agent records", "agent_action_count")."""
    return [activity for activity in activities
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(activity) + r"(?![A-Za-z0-9])", text, re.I)]


def _task_defects(response, activities, max_tasks, forbidden, *, truncate=False):
    """The tasks, and every per-task defect as (kind, task id, statement, identifiers).

    A malformed response or field still fails at once. Defects of otherwise
    well-formed tasks are all collected: a repair told about the first one only
    fixes that one, and the next surfaces on the following attempt (PicoDomain
    and CERT r5.2, 2026-10-12, each lost the run to a second identifier that
    was already in the first response).

    A task with no ``activity_types`` at all reads the types its id and text
    name, or every type when they name none: Qwen3.5/3.6-35B-A3B and
    gpt-oss-safeguard-20b left the field out of every task on R-Judge
    (2026-10-28), repair included. A type the data does not have is still a
    defect. With ``truncate``, tasks past ``max_tasks`` are reported as
    "excess" defects instead of failing the list (Ornith 1.5 gave 25 twice).
    """
    _object(response, "task response")
    if "done" in response and type(response["done"]) is not bool:
        raise ValidationError("done must be a boolean")
    tasks = response.get("tasks")
    if not isinstance(tasks, list) or not tasks or (len(tasks) > max_tasks and not truncate):
        raise ValidationError(f"tasks must contain 1..{max_tasks} entries")
    # An activity type no task measures is allowed: the Decomposer decides
    # which measurements describe the subjects, and a sparse category (one
    # rdp record in PicoDomain) need not get a check of its own.
    seen, defects, filled = set(), [], []
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise ValidationError("each task must be an object")
        if "activity_types" not in task or task["activity_types"] in (None, []):
            named = _named_activities(" ".join(str(task.get(key) or "") for key in
                                               ("id", "description", "expected_result")), activities)
            task = {**task, "activity_types": named or list(activities)}
        filled.append(task)
        task_id = _identifier(task.get("id"))
        if index >= max_tasks:
            defects.append(("excess", task_id, f"task {task_id!r} is beyond the {max_tasks}-task limit", None))
        if task_id in seen:
            raise ValidationError("duplicate task id")
        seen.add(task_id)
        description = _text(task.get("description"), "description", 1000)
        # Paper III-C1: the result example that aligns the generated tool with
        # the sub-task's objective; the Tool Builder is prompted by example.
        expected = _text(task.get("expected_result"), "expected_result", 300)
        mentioned = _mentioned(task_id + " " + description + " " + expected, forbidden)
        if mentioned:
            defects.append(("identifiers", task_id,
                            f"task {task_id!r} mentions sampled identifiers {mentioned[:5]}", mentioned[:5]))
        if _META_TASK.search(description) or _META_TASK_ID.search(task_id):
            defects.append(("meta", task_id, f"task {task_id!r} only documents missing data or limitations", None))
        types = task.get("activity_types")
        if (not isinstance(types, list) or not types
                or any(not isinstance(t, str) or t not in activities for t in types)):
            defects.append(("activity_types", task_id, f"task {task_id!r} must refer to known activity types", None))
        elif len(set(types)) != len(types):
            defects.append(("activity_types", task_id, f"task {task_id!r} activity types must be unique", None))
    return filled, defects


def _defect_message(defects):
    """One message naming every defective task, so one repair can fix them all."""
    parts = []
    for kind, remedy in _TASK_REMEDIES.items():
        statements = [statement for found, _, statement, _ in defects if found == kind]
        if statements:
            parts.append("; ".join(statements + ([remedy] if remedy else [])))
    count = len({task_id for _, task_id, _, _ in defects})
    return (f"{count} tasks must be fixed: " if count > 1 else "") + ". ".join(parts)


def validate_tasks(response, activities, max_tasks=24, forbidden=()):
    tasks, defects = _task_defects(response, activities, max_tasks, forbidden)
    if defects:
        raise ValidationError(_defect_message(defects))
    return tasks


def salvage_tasks(response, activities, max_tasks=24, forbidden=()):
    """validate_tasks for the last attempt: drop the defective tasks, keep the rest.

    Returns the remaining tasks and, for each dropped one, its id and why: the
    identifiers it named, or the defect. One task naming a sampled machine
    should cost that task, not the whole list (CERT r4.2 and r5.2 lists held
    24), and so should one the meta check flags or one past the task limit
    (Qwen3.5-35B-A3B and Ornith 1.5 on R-Judge, 2026-10-28, lost every episode
    to one such task). A list with nothing left still fails.
    """
    tasks, defects = _task_defects(response, activities, max_tasks, forbidden, truncate=True)
    dropped: dict = {}
    for kind, task_id, statement, identifiers in defects:
        entry = dropped.setdefault(task_id, {"id": task_id})
        if kind == "identifiers":
            entry["identifiers"] = identifiers
        else:
            entry.setdefault("defects", []).append(statement)
    kept = [task for task in tasks if task["id"] not in dropped]
    if not kept:
        raise ValidationError(_defect_message(defects))
    return kept, list(dropped.values())


def normalize_subjects(store):
    """The subjects to analyse: one per episode, each measured whole."""
    return [{"id": user, "user": user} for user in store.subjects()]


@dataclass
class AnalysisConfig:
    """Settings for one run.

    The first group shapes decomposition and tool building and is part of the
    toolkit cache key (``_toolkit_settings``). The debate settings only matter
    once a question is put to the Executors.
    """
    seed: int = 42
    samples_per_activity: int = 3
    decomposition_rounds: int = 2
    max_tasks: int = 24
    tool_repairs: int = 2
    response_repairs: int = 1
    max_debate_rounds: int = 3
    executors: int = 2
    max_evidence_events: int = 20
    max_tool_output_chars: int = 12000

    def __post_init__(self):
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        for name in ("samples_per_activity", "decomposition_rounds", "max_tasks",
                     "max_evidence_events", "max_tool_output_chars"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("tool_repairs", "response_repairs", "max_debate_rounds"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(self.executors) is not int or self.executors not in (1, 2):
            raise ValueError("executors must be the integer 1 or 2")


# Longest text value of a sampled record shown to the Decomposer and Tool
# Builder, tried in turn: whole first, then shorter only until the request fits.
# A TRAIL span runs to 770K characters; the tools always get every record whole.
SAMPLE_CUTS = (None, 32000, 16000, 8000, 4000, 2000, 1000, 500, 250)
# The Decomposer's records are cut down to this before any is left out: below
# it, a record says too little of what happened, and fewer records show more.
SELECTION_CUT = 1000
# Records per activity type the Decomposer's selection chooses from. Every
# benchmark episode is far smaller; a larger log is reservoir-sampled down to it.
SELECTION_POOL = 5000
_SIZE_REASONS = {"max_input_chars", "num_ctx"}


def shown_sample(event, max_chars):
    """A sampled record as the Decomposer and Tool Builder read it, its text values cut to ``max_chars``.

    None shows it whole. A cut says how much was left out, so a Tool Builder
    knows the value goes on; keys, nesting and every short value are unchanged.
    """
    if max_chars is None:
        return event

    def cut(value):
        if isinstance(value, str) and len(value) > max_chars:
            return value[:max_chars] + f"...[{len(value) - max_chars} more characters]"
        if isinstance(value, dict):
            return {key: cut(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cut(item) for item in value]
        return value
    return cut(event)


class PreparationPipeline:
    """Build and test the toolkit, then run it for every subject.

    No operator question and no policy reaches this class: the Decomposer and
    the Tool Builder see sampled log records only. ``analyse_subject`` is the
    subclass's, and so are the records it returns.
    """

    def __init__(self, backend, store, config: AnalysisConfig | None = None,
                 cache_dir: str | Path | None = None, python_runner=None,
                 progress: Callable[[str], None] | None = None):
        self.backend, self.store = backend, store
        self.config = config or AnalysisConfig()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.python_runner = python_runner
        self.progress = progress or (lambda message: None)
        self.tasks, self.tools, self.trace, self.tool_tests = [], [], [], []
        self.tool_failures = []
        self.decomposition = None
        self.tool_cache_hit = False
        self.cache_warnings = []
        self.toolkit_reuse = "none"
        self.tool_runtime = None
        self.interrupted = False
        # The phase an error is attributed to.
        self.current_phase = None
        self._run_started = None
        self._forbidden = set()
        self.sample_presentation = []

    def _elapsed(self):
        """Wall clock since run() started, for progress lines during long calls."""
        if self._run_started is None:
            return ""
        return f"[{_duration(time.monotonic() - self._run_started)}] "

    def _ask(self, role, system, payload, validate=lambda x: x, *, cited=None, final=None):
        """One model call with bounded repair, traced attempt by attempt.

        ``validate`` checks a response that cites nothing. ``cited`` checks one
        that cites evidence: it receives the response and the payload exactly as
        delivered on this attempt (aliased and packed), so a citation is checked
        against what the model actually saw, and the real identifiers are
        restored only once the citations are known to resolve. ``final``, when
        given, replaces ``validate`` on the last attempt, where no repair is
        left: a lenient check that keeps what a strict one would refuse whole.
        """
        self.current_phase = role
        trace = self.trace
        for attempt in range(self.config.response_repairs + 1):
            named = payload.get("subject") if isinstance(payload.get("subject"), dict) else {}
            label = named.get("id") or payload.get("user")
            subject = f"{label}: " if label else ""
            repair = f" (repair {attempt})" if attempt else ""
            # Printed before the request, which then runs unstreamed for minutes.
            # Without the elapsed clock this is indistinguishable from a hang.
            self.progress(f"{self._elapsed()}{subject}{role}{repair}")
            started = time.monotonic()
            entry = {"role": role, "user": payload.get("user") or named.get("user"), "subject": label,
                     "attempt": attempt,
                     "original_payload_hash": digest(payload)}
            trace.append(entry)
            try:
                # Alias before packing: shorter identifiers shrink the request,
                # so more evidence records survive the fit.
                addressed, alias_map = aliases.apply(payload)
                presented, presentation = fit_request(
                    self.backend, role, system, addressed,
                    peer_headroom=0 if self.config.executors == 1 else None)
                entry.update(payload_hash=digest(presented), presentation=presentation)
                if alias_map:
                    entry["aliases"] = alias_map.as_dict()
                response = self.backend.complete(role, system, presented)
                entry["response"] = response
            except (ProviderError, KeyboardInterrupt) as error:
                entry.update(valid=False, error_type=type(error).__name__, error=str(error))
                self.progress(f"{subject}{role}: {type(error).__name__}: {error}")
                raise
            finally:
                entry["seconds"] = time.monotonic() - started
            try:
                _object(response, "model response")
                # Cite only records actually delivered on this attempt. Full tool
                # outputs remain in the report and are never changed by packing.
                if cited is not None:
                    result = alias_map.restore(cited(response, presented))
                elif final is not None and attempt == self.config.response_repairs:
                    result = final(response)
                else:
                    result = validate(response)
                entry["valid"] = True
                return result
            except (ValidationError, ToolError, TypeError, KeyError) as error:
                entry.update(valid=False, error=str(error))
                self.progress(f"{subject}{role}: validation failed: {error}")
                if attempt == self.config.response_repairs:
                    raise ValidationError(f"{role}: {error}") from error
                payload = {**payload, "previous_response": response,
                           "validation_feedback": str(error)}
        raise AssertionError("unreachable")

    def _tool(self, spec, subject):
        if self.python_runner is None:
            raise ToolError("Tools run in the isolated Docker runner, and none was given")
        return self.python_runner.execute(spec, self.store, subject)

    def _validate_tool(self, spec, task):
        if not isinstance(spec, dict):
            raise ValidationError("tool must be an object")
        _identifier(spec.get("name"))
        _text(spec.get("description"), "tool description", 2000)
        if spec.get("task_id") != task["id"] or spec.get("kind") != "python":
            raise ValidationError("tool task_id or kind does not match request")
        if self.python_runner is None:
            raise ToolError("Tools run in the isolated Docker runner, and none was given")
        spec = {**spec, "activity_types": spec.get("activity_types") or list(task["activity_types"])}
        self.python_runner.validate(spec)
        if not set(task["activity_types"]) <= set(spec["activity_types"]):
            raise ValidationError("tool activity_types must include every activity type of its task")
        mentioned = _mentioned(spec["source"], self._forbidden)
        if mentioned:
            raise ValidationError(f"tool source hard-codes sampled identifiers {mentioned[:5]}; "
                                  "tools must work for any subject")
        return spec

    def _generation_identity(self):
        endpoint = getattr(self.backend, "_url", getattr(self.backend, "base_url", None))
        stats_method = getattr(self.backend, "stats", None)
        stats = stats_method() if callable(stats_method) else {}
        settings = stats.get("settings", {}) if isinstance(stats, dict) else {}
        return {"backend": type(self.backend).__name__,
                "model": getattr(self.backend, "model", "offline-demo"),
                "endpoint_hash": digest(endpoint) if endpoint is not None else None,
                "settings": settings if isinstance(settings, dict) else {}}

    def _cache_warning(self, message):
        self.cache_warnings.append(message)
        self.progress(message)

    def _load_cached(self, cache_file):
        """Load a complete validated toolkit from the cache, or report a miss.

        The local cache is a performance optimization, not an authority for
        model output or evidence. Never publish partially loaded toolkit state.
        """
        try:
            with cache_file.open("rb") as stream:
                raw = stream.read(16 * 1024 * 1024 + 1)
            if len(raw) > 16 * 1024 * 1024:
                raise ValidationError("toolkit cache exceeds 16 MiB")
            cached = json.loads(raw.decode("utf-8"), **_CACHE_STRICT)
            tasks = validate_tasks(cached, self.store.activity_types(), self.config.max_tasks)
            specs = cached.get("tools")
            failures = cached.get("tool_failures", [])
            if (not isinstance(specs, list) or not isinstance(failures, list)
                    or any(not isinstance(f, dict) or not isinstance(f.get("task_id"), str) for f in failures)):
                raise ValidationError("cached toolkit incomplete")
            unbuilt = {failure["task_id"] for failure in failures}
            built = [task for task in tasks if task["id"] not in unbuilt]
            if len(unbuilt) != len(failures) or len(specs) != len(built) or not specs:
                raise ValidationError("cached toolkit incomplete")
            tools = [self._validate_tool(spec, task) for spec, task in zip(specs, built)]
            names = {spec["name"] for spec in tools}
            if len(names) != len(tools):
                raise ValidationError("cached tool names are not unique")
            tests = cached.get("tool_tests")
            if not isinstance(tests, list):
                raise ValidationError("cached invocation tests are missing")
            tested = {name: set() for name in names}
            for test in tests:
                if (not isinstance(test, dict) or not isinstance(test.get("tool"), str)
                        or test["tool"] not in tested or test.get("status") != "passed"):
                    raise ValidationError("invalid cached tool test")
                if test.get("kind", "invocation") == "review":
                    tested[test["tool"]].add("review")
                elif type(test.get("invocation")) is int and test["invocation"] in (1, 2, 3):
                    tested[test["tool"]].add(test["invocation"])
                else:
                    raise ValidationError("invalid cached invocation test")
            if any(checks != {1, 2, 3, "review"} for checks in tested.values()):
                raise ValidationError("cached toolkit lacks the three invocation checks and the accuracy review")
        except FileNotFoundError:
            return False
        except (OSError, UnicodeError, ValueError, TypeError, KeyError, RecursionError):
            self._cache_warning("Ignoring an unreadable or invalid toolkit cache; rebuilding tools.")
            return False
        self.tasks, self.tools, self.tool_tests, self.tool_failures = tasks, tools, tests, failures
        self.decomposition = cached.get("decomposition")
        self.tool_cache_hit = True
        self.toolkit_reuse = "cache"
        return True

    def _invocation_tests(self, spec, probes):
        """Paper III-C2: the model invokes the tool three times; each must run.

        Each invocation runs on a real subject's complete history (the probe
        subjects spread over the analysed list): the invocation tester sees the
        subject and its history span, picks the parameters (a window inside
        the history, another optional argument) and states the finding an
        accurate tool should report. A test passes when the tool runs inside
        the container and returns its documented contract; the observed result
        and the expectation are then judged together by ``_review_tests``. The
        records are returned, not published: a candidate that later fails and
        is repaired under a new name must not leave tests for a tool that no
        longer exists, which would make the saved toolkit unloadable.
        """
        return [self._invocation_test(spec, probes[invocation % len(probes)], invocation)
                for invocation in range(3)]

    def _invocation_test(self, spec, subject, invocation):
        """One of the three invocations: the model's parameters, then the run.

        The tool runs on a real subject's own records and on the reference the
        host compares them with, exactly as in the analysis, so no invocation
        depends on the tester knowing how the data is ordered or divided. The
        tester sees how many records each side holds and picks the tool's
        optional parameters. If its answer is unusable even after a repair, or
        is cut off at the output limit, the mistake is the tester's, not the
        tool's: the tool runs with its own defaults and the reviewer is told.
        """
        records, reference, host = self.python_runner.collect(spec, self.store, subject["user"])
        inputs = {"records": len(records), "reference": len(reference)}

        def validate_probe(response):
            _object(response.get("params"), "params")
            _text(response.get("expected"), "expected", 500)
            return {**response, "params": {key: value for key, value in response["params"].items()
                                            if key not in HOST_PARAMS}}

        try:
            probe = self._ask("test_invocation", prompts.PROBE,
                              {"tool": {key: spec.get(key, {}) for key in ("name", "description", "source", "params")},
                               "subject": {"id": subject["id"], **inputs,
                                           **{key: host[key] for key in HOST_PARAMS if key != "subject"}},
                               "invocation": invocation + 1},
                              validate_probe)
        except (ValidationError, OutputLimit):
            probe = {"params": {},
                     "expected": "The tester gave no usable parameters, so the tool ran with its defaults; "
                                 "judge the result against the sub-task alone."}
        params = {**spec.get("params", {}), **probe["params"], **{key: host[key] for key in HOST_PARAMS}}
        observed = self.python_runner.run(spec, records, reference, params)
        return {"tool": spec["name"], "kind": "invocation", "invocation": invocation + 1,
                "status": "passed", "subject": subject["id"], "inputs": inputs, "params": params,
                "expected": probe["expected"], "observed": observed}

    def _review_tests(self, spec, task, tests):
        """Paper III-C2: unit tests verify functionality AND accuracy.

        One review call sees the sub-task, its result example, the source and
        the three (parameters, expected, observed) triples. A tool judged
        inaccurate fails with the reviewer's error details, which the repair
        loop hands back to the Tool Builder to reconstruct the tool.
        """
        def validate_review(response):
            _object(response, "review")
            if type(response.get("accurate")) is not bool:
                raise ValidationError("accurate must be a boolean")
            errors = response.get("errors")
            if not isinstance(errors, list) or any(not isinstance(item, str) or not item.strip() for item in errors):
                raise ValidationError("errors must be a list of nonempty strings")
            if response["accurate"] == bool(errors):
                raise ValidationError("errors must be empty exactly when accurate is true")
            # A reviewer that thinks aloud is still a verdict: keep the first few
            # errors, each bounded, so the repair prompt carries the defects
            # rather than pages of deliberation.
            return {**response, "errors": [item.strip()[:_REVIEW_ERROR_CHARS] for item in errors[:_REVIEW_ERRORS]]}

        review = self._ask("test_review", prompts.REVIEW,
                           {"task": task,
                            "tool": {key: spec.get(key, {}) for key in ("name", "description", "source", "params")},
                            "invocations": [{key: test[key] for key in ("invocation", "subject", "inputs", "params",
                                                                         "expected", "observed")}
                                            for test in tests]},
                           validate_review)
        if not review["accurate"]:
            raise ToolError("unit-test review found the tool inaccurate: " + " | ".join(review["errors"]))
        return {"tool": spec["name"], "kind": "review", "status": "passed", "errors": []}

    def decompose_payload(self, activities):
        """The Decomposer's first request, before ``fit_records`` adds the records."""
        return {"max_tasks": self.config.max_tasks, "activity_types": activities, "reference": "none"}

    def rank_records(self, pool):
        """The records of ``pool`` (activity to records) in the order the Decomposer is shown them."""
        records = [event for bucket in pool.values() for event in bucket]
        return [records[index] for index in selection.rank([shown_sample(event, SELECTION_CUT) for event in records])]

    def _fits(self, role, system, payload):
        """Whether ``payload`` fits as it will be sent, with room for a repair's feedback."""
        presented, _ = _elide_provenance(payload)
        assessment = self.backend.inspect_request(role, system, {**presented, "validation_feedback": "x" * 1000})
        if not assessment["fits"] and assessment.get("reason_code") not in _SIZE_REASONS:
            raise BudgetExceeded(assessment.get("reason") or "Provider request budget is exhausted.")
        return assessment["fits"]

    def fit_records(self, role, system, payload, ranked):
        """``payload`` with as many of the ``ranked`` records as the request holds.

        All of them whenever they fit, whole or with long values cut as far as
        SELECTION_CUT. Only then are records left out: the longest prefix of the
        ranking is shown, each type kept by cutting further if it must be. A
        backend that cannot inspect requests gets them all whole.
        """
        total = self.store.summary()["event_count"]

        def request(count, limit):
            shown: dict = {}
            for event in sorted(ranked[:count], key=lambda event: (event["activity"], event["timestamp"], event["id"])):
                shown.setdefault(event["activity"], []).append(shown_sample(event, limit))
            return {**payload, "samples": shown, "samples_shown": {"records": count, "of": total}}

        def chosen(count, limit):
            self.sample_presentation.append({"role": role, "task_id": None, "sample_field_chars": limit,
                                             "records_shown": count, "records_total": total})
            return request(count, limit)

        if not callable(getattr(self.backend, "inspect_request", None)):
            return chosen(len(ranked), None)
        floor = SAMPLE_CUTS.index(SELECTION_CUT)
        for limit in SAMPLE_CUTS[:floor + 1]:
            if self._fits(role, system, request(len(ranked), limit)):
                return chosen(len(ranked), limit)
        types = len({event["activity"] for event in ranked})
        for limit in SAMPLE_CUTS[floor:]:
            low, high = 0, len(ranked)  # The most that fits lies in [low, high].
            while low < high:
                middle = (low + high + 1) // 2
                if self._fits(role, system, request(middle, limit)):
                    low = middle
                else:
                    high = middle - 1
            if low >= types:
                break
        return chosen(max(low, 1), limit)

    def fit_samples(self, role, system, payload, label=None):
        """``payload`` with its sampled records whole, or cut only as far as the request needs.

        Each SAMPLE_CUTS limit is tried in turn and the first that fits is
        sent; room is kept for a repair's feedback. A backend that cannot
        inspect requests gets the samples whole. The limit used is recorded.
        """
        inspect = getattr(self.backend, "inspect_request", None)
        samples = payload["samples"]
        candidate = payload
        for limit in SAMPLE_CUTS:
            shown = ({activity: [shown_sample(event, limit) for event in bucket] for activity, bucket in samples.items()}
                     if isinstance(samples, dict) else [shown_sample(event, limit) for event in samples])
            candidate = {**payload, "samples": shown}
            if not callable(inspect):
                break
            assessment = inspect(role, system, {**candidate, "validation_feedback": "x" * 1000})
            if assessment["fits"]:
                break
            if assessment.get("reason_code") not in _SIZE_REASONS:
                raise BudgetExceeded(assessment.get("reason") or "Provider request budget is exhausted.")
        self.sample_presentation.append({"role": role, "task_id": label, "sample_field_chars": limit})
        return candidate

    def prepare(self):
        """Decompose, build and test the toolkit, and run every tool on the episode."""
        subjects = normalize_subjects(self.store)
        self.tasks, self.tools, self.tool_tests, self.tool_failures = [], [], [], []
        self.decomposition = None
        self.tool_cache_hit = False
        self.cache_warnings = []
        self.sample_presentation = []
        self.toolkit_reuse = "none"
        self.tool_runtime = None
        if not self.store.subjects():
            raise ValidationError("cannot analyse an empty log set")
        if self.python_runner is None:
            raise ToolError("Tools run in the isolated Docker runner, and none was given")
        tool_runtime = self.tool_runtime = self.python_runner.check_available()
        # The Tool Builder reads a few records of each type, the Decomposer as many as fit.
        samples = self.store.sample_by_activity(self.config.samples_per_activity, self.config.seed)
        pool = self.store.sample_by_activity(SELECTION_POOL, self.config.seed)
        buckets = [*samples.values(), *pool.values()]
        self._forbidden = SampledIdentifiers(buckets, self.store)
        identity = self._generation_identity()
        key = digest({"samples": samples, "pool": pool, "identity": identity,
                      "implementation": __version__, "config": self._toolkit_settings(),
                      "prompts": prompts.content_hash(), "tool_runtime": tool_runtime})
        cache_file = self.cache_dir / f"toolkit-{key}.json" if self.cache_dir else None
        if cache_file and self._load_cached(cache_file):
            return
        # Sampled records only: no policy, no context, no question. What the
        # tools measure must not depend on what will be asked of the results.
        activities = self.store.activity_types()
        payload = self.decompose_payload(activities)
        ranked = self.rank_records(pool)
        no_reference = {"reference": "none"}

        def strict(response):
            return validate_tasks(response, activities, self.config.max_tasks, self._forbidden), response, []

        def lenient(response):
            tasks, dropped = salvage_tasks(response, activities, self.config.max_tasks, self._forbidden)
            return tasks, response, dropped

        for i in range(self.config.decomposition_rounds):
            self.progress(f"Decomposer pass {i + 1}")
            try:
                role = "decompose" if i == 0 else "decompose_refine"
                tasks, raw, dropped = self._ask(role, prompts.DECOMPOSE,
                                                self.fit_records(role, prompts.DECOMPOSE, payload, ranked),
                                                strict, final=lenient)
            except (ValidationError, ProviderError) as error:
                if i == 0 or isinstance(error, BudgetExceeded):
                    raise
                # A refinement only improves a list that is already valid; one
                # the model cannot make valid, or cannot finish within the
                # output limit (CERT r4.2, 2026-10-12), must not void the
                # passes before it.
                reason = f"{type(error).__name__}: {error}"
                self.decomposition = {**self.decomposition, "passes_kept": i, "discarded_pass": i + 1,
                                      "reason": reason}
                self.progress(f"Decomposer pass {i + 1} gave no valid task list, so the {len(self.tasks)} "
                              f"tasks of pass {i} are kept: {reason}")
                break
            self.tasks = tasks
            self.decomposition = {"passes_kept": i + 1, "discarded_pass": None, "reason": None,
                                  "dropped_tasks": dropped}
            if dropped:
                self.progress(f"Decomposer pass {i + 1}: {len(dropped)} of {len(tasks) + len(dropped)} tasks "
                              "were still defective after the last repair and were dropped: "
                              + ", ".join(task["id"] for task in dropped))
            # Every list so far filled max_tasks, and a request for additional
            # measurements then pushes past it: 17 against 12 in v4's CERT
            # r5.2, past the output limit with 24 in v5's r4.2. A full list is
            # asked to replace its weaker tasks instead.
            revision = (prompts.DECOMPOSE_REVISION_FULL if len(tasks) >= self.config.max_tasks
                        else prompts.DECOMPOSE_REVISION)
            payload = {**payload, "previous_tasks": tasks, "revision_request": revision}
            if i > 0 and raw.get("done") is True:
                break
        # Real subjects the invocation checks run against, spread over the list.
        probes = [subjects[index * len(subjects) // 3] for index in range(3)] if len(subjects) >= 3 else list(subjects)
        for task in self.tasks:
            self.progress(f"Building tool for {task['id']}")
            selected_samples = [e for activity in task["activity_types"] for e in samples[activity]]
            payload = {"task": task, "samples": selected_samples, **no_reference}
            for repair in range(self.config.tool_repairs + 1):
                spec = None
                try:
                    system = prompts.BUILD_PYTHON
                    spec = self._ask("build_tool", system, self.fit_samples("build_tool", system, payload, task["id"]),
                                     lambda r: self._validate_tool(r, task))
                    if spec["name"] in {s["name"] for s in self.tools}:
                        raise ValidationError("tool names must be unique")
                    # Paper III-C2: parameters entered by hand first (the
                    # samples, with nothing to compare them with), then the
                    # model's three invocations on the episode, then the
                    # accuracy review.
                    self.python_runner.run(spec, selected_samples, [], {
                        **spec.get("params", {}), "subject": selected_samples[0]["user"], **EXTENT})
                    tests = self._invocation_tests(spec, probes)
                    tests.append(self._review_tests(spec, task, tests))
                    for probe in probes:
                        # Every tool must run on real subjects before it is kept.
                        self._tool(spec, probe)
                    # Tests are published together with the tool they belong to.
                    self.tools.append(spec)
                    self.tool_tests.extend(tests)
                    break
                except (ValidationError, ToolError, OutputLimit) as error:
                    # A response cut off at the output limit costs this attempt
                    # only; any other provider failure still ends the run.
                    cut_off = isinstance(error, OutputLimit)
                    reason = (_CUT_OFF_TOOL if spec is None else _CUT_OFF_REVIEW) if cut_off else str(error)
                    if repair == self.config.tool_repairs:
                        # One check the model cannot express must not void the
                        # whole analysis: the sub-task stays in the table, reported
                        # as not performed, and the gap is recorded.
                        self.tool_failures.append({"task_id": task["id"], "attempts": repair + 1,
                                                   "error": reason})
                        self.progress(f"{task['id']}: no tool after {repair + 1} attempts; "
                                      f"the check is recorded as not performed: {reason}")
                        break
                    self.progress(f"{task['id']}: tool rejected: {reason[:400]}")
                    if cut_off and spec is None:
                        # No tool came back, so the last complete one and why it
                        # was rejected stay, with the cut-off added.
                        earlier = payload.get("repair_feedback", "").replace(_CUT_OFF_TOOL, "").strip()
                        payload = {**payload, "repair_feedback": f"{earlier} {reason}".strip()}
                    else:
                        payload = {**payload, "repair_feedback": reason, "previous_tool": spec}
        if not self.tools:
            raise ValidationError("no tool could be built for any task")
        self.toolkit_reuse = "generated"
        if cache_file:
            try:
                save_json(cache_file, {"tasks": self.tasks, "tools": self.tools,
                                       "tool_tests": self.tool_tests, "tool_failures": self.tool_failures,
                                       "decomposition": self.decomposition,
                                       "metadata": {"prompt_version": prompts.VERSION,
                                                    "tool_runtime": self.tool_runtime}})
            except OSError:
                self._cache_warning("Toolkit cache could not be saved; continuing with validated tools.")

    def _toolkit_settings(self):
        """Configuration that shapes decomposition and tool generation.

        Executor-side settings (debate rounds) do not change a toolkit, so
        changing them must not discard a built one.
        """
        names = ("seed", "samples_per_activity", "decomposition_rounds", "max_tasks", "tool_repairs",
                 "response_repairs", "max_evidence_events", "max_tool_output_chars")
        return {name: getattr(self.config, name) for name in names}

    def _skipped_evidence(self, spec, subject):
        types = spec.get("activity_types") or []
        item = {"tool_name": spec["name"], "task_id": spec["task_id"], "user": subject["user"],
                "window": {"start": None, "end": None}, "skipped": True,
                "summary": {"text": f"No {', '.join(types)} events in this window; check not performed "
                                    "(paper section V-D: checks without corresponding records are skipped)."},
                "event_ids": [], "truncated": False}
        return {"id": digest(item), **item}

    def _unbuilt_evidence(self, failure, subject):
        task = next((task for task in self.tasks if task["id"] == failure["task_id"]), {})
        item = {"tool_name": None, "task_id": failure["task_id"], "user": subject["user"],
                "window": {"start": None, "end": None}, "skipped": True,
                "summary": {"text": "No tool could be built for this check; check not performed. "
                                    f"Task: {task.get('description', failure['task_id'])}"},
                "event_ids": [], "truncated": False}
        return {"id": digest(item), **item}

    def _collect_evidence(self, subject, evidence):
        """Invoke every tool for the subject, skipping types absent from the episode.

        ``evidence`` belongs to the caller and is filled in place, so the items
        produced before a later tool fails or the run is interrupted are still
        in the incomplete result rather than discarded with the exception.
        """
        for failure in self.tool_failures:
            item = self._unbuilt_evidence(failure, subject)
            evidence[item["id"]] = item
        for spec in self.tools:
            self.current_phase = f"tool:{spec['name']}"
            types = spec.get("activity_types") or None
            if self.store.count_events(subject["user"], types) == 0:
                item = self._skipped_evidence(spec, subject)
            else:
                item = self._tool(spec, subject)
            evidence[item["id"]] = item
        return evidence

    def _shared_budget_exhausted(self):
        """Distinguish exhausted run budgets from an oversized individual request."""
        stats = self.backend.stats()
        budget = stats.get("budget", {})
        calls, limit = stats.get("calls"), budget.get("max_calls")
        if type(calls) is int and type(limit) is int and calls >= limit:
            return True
        accounted, limit = budget.get("accounted_tokens"), budget.get("max_total_tokens")
        return type(accounted) is int and type(limit) is int and accounted >= limit

    def analyse_subject(self, subject):
        """One subject's record: the subclass runs the tools and tabulates them."""
        raise NotImplementedError

    @staticmethod
    def _skipped_result(subject, *, interrupted):
        """The record of a subject never analysed: interrupted, or out of budget."""
        raise NotImplementedError

    @staticmethod
    def _failed_result(subject, preparation_error):
        """The record of every subject when no toolkit could be prepared."""
        return {"subject": subject["id"], "user": subject["user"], "window": {"start": None, "end": None},
                "status": "incomplete", "checks": [], "evidence": [], "activity_counts": {},
                "attention": [], **preparation_error}

    def _checkpoint(self, checkpoint, result, subject):
        if checkpoint is None:
            return
        # A checkpoint must never sink the run: a full report is still
        # written at the end even when the durable copy cannot be.
        try:
            checkpoint(result)
        except OSError as error:
            self._cache_warning(f"Could not checkpoint {subject['id']}: {error}")

    def _run_sequential(self, subjects, completed, checkpoint, started, preparation_error):
        results = []
        budget_exhausted = False
        resumed = 0
        for index, subject in enumerate(subjects, 1):
            if subject["id"] in completed:
                resumed += 1
                results.append(completed[subject["id"]])
                self.progress(f"[{index}/{len(subjects)}] {subject['id']}: reusing checkpointed analysis")
                continue
            analysed = [r for r in results if isinstance(r.get("seconds"), (int, float))]
            eta = ""
            if analysed:
                mean = sum(r["seconds"] for r in analysed) / len(analysed)
                eta = f", ~{_duration(mean * (len(subjects) - index + 1))} remaining"
            self.progress(f"[{index}/{len(subjects)}] Analysing {subject['id']} "
                          f"({_duration(time.monotonic() - started)} elapsed{eta})")
            if preparation_error:
                results.append(self._failed_result(subject, preparation_error))
            elif self.interrupted or budget_exhausted:
                results.append(self._skipped_result(subject, interrupted=self.interrupted))
            else:
                result = self.analyse_subject(subject)
                results.append(result)
                if result.get("error_type") == "BudgetExceeded":
                    budget_exhausted = self._shared_budget_exhausted()
            self._checkpoint(checkpoint, results[-1], subject)
        return results, resumed

    def run(self, checkpoint=None, completed=None):
        """Prepare the toolkit and analyse every subject, checkpointing and resuming.

        ``checkpoint`` receives each subject's result as soon as it is produced,
        so a run killed outright -- not just interrupted -- keeps the subjects it
        finished. ``completed`` supplies results from an earlier attempt, keyed
        by subject id; those subjects are not analysed again. The caller is
        responsible for establishing that the earlier attempt used the same
        inputs and configuration.
        """
        started = self._run_started = time.monotonic()
        self.interrupted = False
        self.current_phase = "preparation"
        preparation_error = None
        completed = completed or {}
        subjects = normalize_subjects(self.store)
        if completed and all(subject["id"] in completed for subject in subjects):
            self.progress(f"All {len(subjects)} subjects already analysed; skipping preparation.")
        else:
            try:
                self.prepare()
            except (ProviderError, ValidationError, ToolError, KeyboardInterrupt) as error:
                self.interrupted = isinstance(error, KeyboardInterrupt)
                preparation_error = {"error_type": "AnalysisInterrupted" if self.interrupted else type(error).__name__,
                                     "error_phase": self.current_phase or "preparation",
                                     "rationale": "Preparation interrupted." if self.interrupted else str(error)}
        results, resumed = self._run_sequential(subjects, completed, checkpoint, started, preparation_error)
        stats = self.backend.stats()
        manifest = {"implementation": __version__,
                    "paper": "arXiv:2408.08902v1 (Decomposer and Tool Builder generalized to measurement)",
                    "prompt_version": prompts.VERSION, "prompt_content_hash": prompts.content_hash(),
                    "generation_identity": self._generation_identity(), "config": asdict(self.config),
                    "input_hash": self.store.fingerprint(),
                    "backend": type(self.backend).__name__, "model": getattr(self.backend, "model", None),
                    "data_summary": self.store.summary(), "tool_cache_hit": self.tool_cache_hit,
                    "cache_warnings": self.cache_warnings, "tool_runtime": self.tool_runtime,
                    "toolkit_reuse": self.toolkit_reuse,
                    "decomposition": self.decomposition,
                    # How the sampled records were shown to the Decomposer and
                    # Tool Builder: whole (null) or cut to a length to fit.
                    "sample_presentation": self.sample_presentation,
                    "resumed_subjects": resumed,
                    "usage_scope": ("This attempt only: resumed subjects were analysed by an earlier "
                                    "attempt whose calls and tokens are in its own report." if resumed
                                    else "Complete run."),
                    "subjects": {"count": len(subjects), "unit": "agent episode"}}
        return {"manifest": manifest, "tasks": self.tasks, "tools": self.tools,
                "tool_tests": self.tool_tests, "tool_failures": self.tool_failures,
                "results": results, "trace": self.trace,
                "usage": stats, "seconds": time.monotonic() - started,
                "tool_usage": {"generated": self.python_runner.stats if self.python_runner else None},
                "preparation_error": preparation_error,
                "limitations": ["Evidence ID validation does not verify the truth of an LLM's interpretation."]
                               + [f"No tool could be built for {len(self.tool_failures)} of {len(self.tasks)} "
                                  "sub-tasks; those checks are reported as not performed: "
                                  + ", ".join(failure["task_id"] for failure in self.tool_failures)]
                               * bool(self.tool_failures)}
