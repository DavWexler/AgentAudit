"""Optional generated Python execution in a resource-limited Docker container.

AST checks validate the interface only. They are not a Python sandbox. Source is
never evaluated by the host interpreter; Docker is mandatory and fails closed.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

from . import jsonio
from .data import CANONICAL_KEYS, DataError, LogStore, _clean, _timestamp, after_timestamp
from .tools import ToolError

# Record-level provenance never reaches a generated tool: it repeats the same
# path and digest on every event, which is up to 40% of a serialized history,
# and it says where a record came from rather than what the subject did.
PROVENANCE_FIELDS = ("_source", "dataset_source")
# Host-injected parameters (paper Fig. 3: tools take the audited user as input).
# The host, not the tool, decides what a subject's records are compared with
# and how much data each side covers, so neither a tool nor its reviewer
# chooses the baseline, and the tool assumes nothing about the data's format.
HOST_PARAMS = ("subject", "records_extent", "reference_extent", "extent_unit")
# The store's records carry timestamps, so extents are measured in days. A tool
# reads the unit from extent_unit and is told nothing else about it.
EXTENT_UNIT = "day"
# With episodes each subject is one agent episode, measured on its own: its
# records cover one episode and there is no reference. The timestamps of an
# episode only order its steps, so days would measure nothing.
EPISODE_UNIT = "episode"


def _days(start: str, end: str) -> float:
    """Length of [start, end) in days; zero when it is empty."""
    parse = lambda value: datetime.fromisoformat(value.replace("Z", "+00:00"))
    return max(0.0, (parse(end) - parse(start)).total_seconds() / 86400)


def tool_call(store: LogStore, spec: dict[str, Any], user: str, start: str | None, end: str | None,
              params: dict[str, Any] | None = None,
              max_input_bytes: int | None = None, episodes: bool = False) -> tuple[list, list, dict[str, Any]]:
    """What a generated tool runs on for one subject: (records, reference, params).

    The records are the subject's records of the tool's activity types in
    [start, end), the part analysed; the reference is the subject's records
    before start, which that part is compared with. A bound left out is the
    edge of the subject's records, so a subject analysed whole has no
    reference and a reference_extent of 0. The host's parameters win over the
    tool's own. With ``max_input_bytes`` the size is checked while collecting,
    before an arbitrarily large reference is materialized; the runner
    revalidates the exact payload. With ``episodes`` the subject is one
    episode: the reference is always empty, and the records cover one episode.
    """
    first, last = store.history_span(user)
    start = _timestamp(start) if start else first
    end = _timestamp(end) if end else (after_timestamp(last) if last is not None else None)
    if start is None or end is None:
        raise ToolError(f"subject {user!r} has no records to measure")
    reference_start = first if first is not None and first < start and not episodes else start
    extent = ({"records_extent": 1.0, "reference_extent": 0.0, "extent_unit": EPISODE_UNIT} if episodes else
              {"records_extent": _days(start, end), "reference_extent": _days(reference_start, start),
               "extent_unit": EXTENT_UNIT})
    params = {**(params or {}), "subject": user, **extent}
    types = spec.get("activity_types") or None
    size = len(_json({"source": spec["source"], "records": [], "reference": [], "params": params}).encode("utf-8"))
    if max_input_bytes is not None and size > max_input_bytes:
        raise ToolError("Generated tool input exceeds max_input_bytes")
    parts: dict[str, list] = {"reference": [], "records": []}
    sides = [("records", start, end)] if episodes else [("reference", None, start), ("records", start, end)]
    for name, lower, upper in sides:
        for event in store.iter_events(user, types, lower, upper):
            event = strip_provenance(event)
            size += len(_json(event).encode("utf-8")) + 1
            if max_input_bytes is not None and size > max_input_bytes:
                raise ToolError("Generated tool input exceeds max_input_bytes; the reference cannot fit")
            parts[name].append(event)
    return parts["records"], parts["reference"], params


def strip_provenance(event: dict[str, Any]) -> dict[str, Any]:
    fields = event.get("fields")
    if not isinstance(fields, dict) or not any(name in fields for name in PROVENANCE_FIELDS):
        return event
    return {**event, "fields": {key: value for key, value in fields.items() if key not in PROVENANCE_FIELDS}}


def subject_window(subject: Any) -> dict[str, Any]:
    """Normalize a subject reference: a user string or a window dictionary."""
    if isinstance(subject, str):
        if not subject.strip():
            raise ToolError("user must be nonempty text")
        return {"id": subject, "user": subject, "start": None, "end": None}
    if (not isinstance(subject, dict) or not isinstance(subject.get("user"), str) or not subject["user"].strip()
            or not isinstance(subject.get("id"), str) or not subject["id"].strip()):
        raise ToolError("subject must be a user string or an object with id and user")
    for bound in ("start", "end"):
        if subject.get(bound) is not None and not isinstance(subject[bound], str):
            raise ToolError(f"subject {bound} must be a timestamp string or null")
    return {"id": subject["id"], "user": subject["user"], "start": subject.get("start"), "end": subject.get("end")}


# This fixed bootstrap, including exec(), is supplied only as an argument to
# `docker run ... python -c`. It is never executed in the parent Python process.
_BOOTSTRAP = r'''
import contextlib
import json
import sys

payload = json.load(sys.stdin)
scope = {"__name__": "generated_tool"}
with contextlib.redirect_stdout(sys.stderr):
    exec(compile(payload["source"], "<generated-tool>", "exec"), scope)
    analyze = scope.get("analyze")
    if not callable(analyze):
        raise TypeError("source must define callable analyze")
    result = analyze(payload["records"], payload["reference"], payload["params"])
sys.stdout.write(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
'''


def _json(value: Any) -> str:
    try:
        return jsonio.dumps(value)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ToolError("Tool inputs and outputs must contain only finite JSON data") from exc


def _run_process(argv: list[str], payload: bytes = b"", *, timeout: float = 20,
                 max_stdout: int = 76096, max_stderr: int = 16384,
                 env: dict[str, str] | None = None, cwd: str | None = None,
                 user: int | None = None) -> tuple[int, bytes, bytes]:
    """Bound every pipe independently, including while stdin is still being sent.

    Call sites invoke only the trusted Docker CLI. Generated source is stdin
    data, never an executable, a shell command, or a host-side Python argument.
    """
    try:
        process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, shell=False, env=env, cwd=cwd,
                                   start_new_session=user is not None,
                                   **({"user": user, "group": user, "extra_groups": []} if user is not None else {}))
    except OSError as exc:
        raise ToolError(f"Cannot start Docker CLI: {exc.strerror}") from exc
    stdout, stderr = bytearray(), bytearray()
    overflow = threading.Event()
    errors: list[str] = []

    def read(stream, buffer, maximum, name):
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    return
                available = maximum - len(buffer)
                buffer.extend(chunk[:max(0, available)])
                if len(chunk) > available:
                    errors.append(f"Docker {name} exceeded its bounded output limit")
                    overflow.set()
                    return
        except (OSError, ValueError):
            return

    def write():
        try:
            for start in range(0, len(payload), 65536):
                process.stdin.write(payload[start:start + 65536])
            process.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            return

    workers = [threading.Thread(target=read, args=(process.stdout, stdout, max_stdout, "stdout"), daemon=True),
               threading.Thread(target=read, args=(process.stderr, stderr, max_stderr, "stderr"), daemon=True),
               threading.Thread(target=write, daemon=True)]
    started = time.monotonic()
    for worker in workers:
        worker.start()
    failure = None
    try:
        while process.poll() is None:
            if overflow.wait(0.01):
                failure = errors[0]
                break
            if time.monotonic() - started > timeout:
                failure = f"Docker execution exceeded {timeout:g} seconds"
                break
        if failure is not None and process.poll() is None:
            process.kill()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            raise ToolError("Docker CLI did not exit after termination") from exc
        for worker in workers:
            worker.join(timeout=1)
        if failure is not None:
            raise ToolError(failure)
        if overflow.is_set():
            raise ToolError(errors[0])
        if any(worker.is_alive() for worker in workers):
            raise ToolError("Docker I/O did not close within the execution bound")
        return process.returncode, bytes(stdout), bytes(stderr)
    finally:
        if process.poll() is None:
            process.kill()
        for stream, worker in zip((process.stdout, process.stderr, process.stdin), workers):
            if not worker.is_alive():
                stream.close()


class DockerPythonRunner:
    """Execute documented analyze(records, reference, params) tools; never fall back to host exec."""

    def __init__(self, image: str = "python:3.12-slim", timeout_seconds: float = 120,
                 max_output_chars: int = 12000, max_input_bytes: int = 256 * 1024 * 1024,
                 max_evidence_events: int = 20, memory: str = "2g", cpus: str = "2",
                 episodes: bool = False):
        if not isinstance(image, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/:-]*(?:@sha256:[0-9a-f]{64})?", image):
            raise ToolError("image must be a Docker image name or digest")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not 0 < timeout_seconds <= 3600:
            raise ToolError("timeout_seconds must be positive and at most 3600")
        for name, value, minimum in (("max_output_chars", max_output_chars, 128),
                                     ("max_input_bytes", max_input_bytes, 128),
                                     ("max_evidence_events", max_evidence_events, 0)):
            if type(value) is not int or value < minimum:
                raise ToolError(f"{name} must be an integer >= {minimum}")
        for name, value in (("memory", memory), ("cpus", cpus)):
            if not isinstance(value, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?[kmg]?", value):
                raise ToolError(f"{name} must be a Docker resource quantity such as 2g or 2")
        self.image, self.timeout_seconds = image, timeout_seconds
        self.max_output_chars, self.max_input_bytes = max_output_chars, max_input_bytes
        self.max_evidence_events = max_evidence_events
        self.memory, self.cpus = memory, cpus
        if type(episodes) is not bool:
            raise ToolError("episodes must be a boolean")
        self.episodes = episodes
        self.image_id: str | None = None
        self.docker_path: str | None = None
        self.docker_host: str | None = None
        self._docker_env: dict[str, str] | None = None
        self._blocked_reason: str | None = None
        self.stats: dict[str, Any] = {"executions": 0, "cache_hits": 0, "input_events": 0,
                                      "duplicate_citations": 0, "last_run": None}
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._cache_fingerprint: str | None = None
        # Guards stats, the result cache, and Docker resolution; containers
        # themselves run outside it, so concurrent audits overlap their tools.
        self._lock = threading.Lock()

    @staticmethod
    def validate(spec: dict[str, Any]) -> dict[str, Any]:
        required = {"name", "task_id", "description", "kind", "source"}
        if not isinstance(spec, dict) or not required.issubset(spec) or set(spec) - required - {"params", "activity_types"}:
            raise ToolError("Python spec requires name, task_id, description, kind, source, and optional params/activity_types")
        types = spec.get("activity_types", [])
        if not isinstance(types, list) or any(not isinstance(item, str) or not item.strip() for item in types) or len(set(types)) != len(types):
            raise ToolError("activity_types must be a list of distinct nonempty strings")
        for key, maximum in (("name", 128), ("task_id", 128), ("description", 4000), ("source", 65536)):
            if not isinstance(spec[key], str) or not spec[key].strip() or len(spec[key]) > maximum:
                raise ToolError(f"{key} must be nonempty text of at most {maximum} characters")
        if spec["kind"] != "python":
            raise ToolError("DockerPythonRunner accepts only kind=python")
        if not isinstance(spec.get("params", {}), dict):
            raise ToolError("params must be a JSON object")
        _json(spec.get("params", {}))
        try:
            tree = ast.parse(spec["source"], filename="<generated-tool>")
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise ToolError("Generated Python has invalid syntax") from exc
        candidates = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "analyze"]
        if len(candidates) != 1 or not isinstance(candidates[0], ast.FunctionDef):
            raise ToolError("Source must define exactly one synchronous top-level analyze function")
        function = candidates[0]
        args = function.args
        # Called positionally, so the names are the tool's own choice.
        if (args.posonlyargs or len(args.args) != 3 or args.kwonlyargs
                or args.vararg or args.kwarg or args.defaults or function.decorator_list):
            raise ToolError("Required undecorated signature is analyze(records, reference, params): the "
                            "subject's records, the records they are compared with, and the parameters")
        if not ast.get_docstring(function):
            raise ToolError("analyze must have a docstring describing behavior and parameters")
        return copy.deepcopy(spec)

    def _ensure_usable(self) -> None:
        if self._blocked_reason is not None:
            raise ToolError(self._blocked_reason)

    @staticmethod
    def _local_host(endpoint: str) -> str:
        """Accept only an explicitly local Unix socket, including Docker Desktop."""
        try:
            parsed = urlsplit(endpoint)
        except ValueError as exc:
            raise ToolError("Docker requires a local Unix socket endpoint") from exc
        if (not endpoint.startswith("unix:///") or parsed.scheme != "unix" or parsed.netloc
                or not parsed.path.startswith("/") or parsed.path == "/" or parsed.query or parsed.fragment
                or any(character in endpoint for character in ("\x00", "\n", "\r"))):
            raise ToolError("Generated Python requires a local Unix socket Docker endpoint; SSH/TCP/remote contexts are not permitted")
        return endpoint

    def check_available(self) -> dict[str, str]:
        self._ensure_usable()
        if self.docker_path is not None and self.image_id is not None and self.docker_host is not None:
            return {"image": self.image, "image_id": self.image_id, "docker_host": self.docker_host}
        with self._lock:
            return self._resolve_docker()

    def _resolve_docker(self) -> dict[str, str]:
        if self.docker_path is not None and self.image_id is not None and self.docker_host is not None:
            return {"image": self.image, "image_id": self.image_id, "docker_host": self.docker_host}
        docker = shutil.which("docker")
        if docker is None:
            raise ToolError("Generated Python mode requires Docker; the docker CLI is unavailable. Use query mode or install Docker.")
        env_host, env_context = os.environ.get("DOCKER_HOST", ""), os.environ.get("DOCKER_CONTEXT", "")
        # Resolve configuration locally, then pin --host for every daemon call.
        # Strip routing variables from the child environment so a later change
        # cannot override the validated endpoint or introduce context ambiguity.
        docker_env = {key: value for key, value in os.environ.items()
                      if key not in {"DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_TLS", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"}}
        if env_host:
            endpoint = self._local_host(env_host)
            if env_context:
                raise ToolError("DOCKER_HOST and DOCKER_CONTEXT are both set; clear one before selecting the local Docker socket")
        else:
            context_args = [docker, "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"]
            if env_context:
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", env_context):
                    raise ToolError("DOCKER_CONTEXT has an invalid context name")
                context_args.append(env_context)
            code, stdout, _ = _run_process(context_args, timeout=10, max_stdout=4096, max_stderr=4096, env=docker_env)
            if code != 0:
                raise ToolError("Cannot inspect the selected Docker context to verify its local Unix socket")
            try:
                endpoint = self._local_host(stdout.decode("utf-8").strip())
            except UnicodeError as exc:
                raise ToolError("Docker context returned an invalid endpoint") from exc
        prefix = [docker, "--host", endpoint]
        code, stdout, _ = _run_process(prefix + ["version", "--format", "{{.Server.Version}}"],
                                       timeout=10, max_stdout=4096, max_stderr=4096, env=docker_env)
        if code != 0 or not stdout.strip():
            raise ToolError("Docker daemon is unavailable; start Docker before using generated Python mode")
        code, stdout, _ = _run_process(prefix + ["image", "inspect", "--format", "{{.Id}}", self.image],
                                       timeout=10, max_stdout=4096, max_stderr=4096, env=docker_env)
        image_id = stdout.decode("utf-8", errors="replace").strip()
        if code != 0 or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise ToolError(f"Docker image {self.image} is not available locally; explicitly pull it before running. Automatic pulls are disabled.")
        self.docker_path, self.image_id, self.docker_host = docker, image_id, endpoint
        self._docker_env = docker_env
        return {"image": self.image, "image_id": self.image_id, "docker_host": self.docker_host}

    def _payload(self, source: str, records: list, reference: list, params: dict) -> tuple[bytes, set[str]]:
        if not isinstance(records, list) or not isinstance(reference, list) or not isinstance(params, dict):
            raise ToolError("records and reference must be lists and params must be an object")
        ids: set[str] = set()
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        payload = bytearray()

        def append(raw: bytes) -> None:
            if len(payload) + len(raw) > self.max_input_bytes:
                raise ToolError("Generated tool input exceeds max_input_bytes; use query mode or a deliberately larger bound")
            payload.extend(raw)

        def append_json(value: Any) -> None:
            try:
                for chunk in encoder.iterencode(value):
                    if len(chunk) > self.max_input_bytes - len(payload):
                        raise ToolError("Generated tool input exceeds max_input_bytes")
                    append(chunk.encode("utf-8"))
            except ToolError:
                raise
            except (TypeError, ValueError, RecursionError) as exc:
                raise ToolError("Generated tool input must be finite JSON") from exc

        append(b'{"source":')
        append_json(source)
        append(b',"params":')
        append_json(params)
        for name, events in (("records", records), ("reference", reference)):
            append(f',"{name}":['.encode())
            for index, event in enumerate(events):
                if not isinstance(event, dict) or set(event) - CANONICAL_KEYS:
                    raise ToolError("events must be canonical log objects")
                for key in ("id", "timestamp", "user", "activity"):
                    if not isinstance(event.get(key), str) or not event[key].strip():
                        raise ToolError(f"Input event {key} must be nonempty text")
                if not isinstance(event.get("fields", {}), dict):
                    raise ToolError("Input event fields must be an object")
                if event["id"] in ids:
                    raise ToolError("Input event IDs must be unique")
                try:
                    clean = strip_provenance(_clean(event))
                    clean["timestamp"] = _timestamp(event["timestamp"])
                except (DataError, RecursionError) as exc:
                    raise ToolError("Input event contains invalid or excessively nested JSON") from exc
                if index:
                    append(b",")
                append_json(clean)
                ids.add(event["id"])
            append(b"]")
        append(b"}")
        return bytes(payload), ids

    def _result(self, output: bytes, input_ids: set[str]) -> dict[str, Any]:
        strict = jsonio.strict_hooks(
            ToolError, duplicate="Generated tool output contains duplicate JSON keys",
            nonfinite="Generated tool output contains non-finite numbers")
        try:
            result = json.loads(output.decode("utf-8"), **strict)
        except ToolError:
            raise
        except (UnicodeError, ValueError, RecursionError) as exc:
            raise ToolError("Generated tool must return exactly one valid JSON result") from exc
        if not isinstance(result, dict) or set(result) != {"summary", "event_ids", "truncated"}:
            raise ToolError("Generated tool result requires exactly summary, event_ids, and truncated")
        if not isinstance(result["summary"], dict) or type(result["truncated"]) is not bool:
            raise ToolError("Result summary must be an object and truncated must be a boolean")
        text = result["summary"].get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            raise ToolError("summary.text must be a nonempty natural-language finding of at most 2000 characters")
        # The tool's own statement of whether its measurement stands out, so the
        # needs-attention column reads no vocabulary of assessment labels.
        flag = result["summary"].get("needs_attention", "missing")
        if flag is not None and type(flag) is not bool:
            raise ToolError("summary.needs_attention must be true (the measurement differs from what it was "
                            "compared with), false (it does not) or null (nothing was compared)")
        ids = result["event_ids"]
        if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
            raise ToolError("Result event_ids must be a list of strings")
        if not set(ids).issubset(input_ids):
            raise ToolError("Generated tool cited invented event IDs")
        # A repeated citation is a bookkeeping slip (e.g. one device connect
        # paired with several visits), not a fabrication: keep the first
        # occurrence rather than discarding the whole subject's evidence.
        if len(set(ids)) != len(ids):
            with self._lock:
                self.stats["duplicate_citations"] += len(ids) - len(set(ids))
            ids = result["event_ids"] = list(dict.fromkeys(ids))
        if len(ids) > self.max_evidence_events:
            result["event_ids"] = ids[:self.max_evidence_events]
            result["truncated"] = True
        while len(_json(result)) > self.max_output_chars and result["event_ids"]:
            result["event_ids"].pop()
            result["truncated"] = True
        if len(_json(result)) > self.max_output_chars:
            raise ToolError("Generated summary exceeds max_output_chars; summary metrics cannot be silently truncated")
        return result

    def run(self, spec: dict[str, Any], records: list, reference: list, params: dict) -> dict[str, Any]:
        self._ensure_usable()
        spec = self.validate(spec)
        payload, ids = self._payload(spec["source"], records, reference, params)
        self.check_available()
        container = "agent-audit-" + uuid.uuid4().hex
        argv = [self.docker_path, "--host", self.docker_host, "run", "--name", container, "--rm", "--pull=never", "-i",
                "--network", "none", "--read-only", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--pids-limit", "32",
                "--memory", self.memory, "--memory-swap", self.memory, "--cpus", self.cpus,
                "--user", "65534:65534", "--ulimit", "nofile=64:64", "--log-driver", "none",
                "--entrypoint", "python", self.image_id, "-I", "-B", "-u", "-c", _BOOTSTRAP]
        started = time.monotonic()
        try:
            code, stdout, stderr = _run_process(argv, payload, timeout=self.timeout_seconds,
                                               max_stdout=self.max_output_chars * 6 + 4096, max_stderr=16384, env=self._docker_env)
            if code != 0:
                # Error text may include log content, so retain only a bounded
                # diagnostic for the local tool-repair loop.
                diagnostic = stderr.decode("utf-8", errors="replace")[-1500:]
                raise ToolError(f"Generated tool container exited with status {code}: {diagnostic}")
            result = self._result(stdout, ids)
            with self._lock:
                self.stats["executions"] += 1
                self.stats["input_events"] += len(records) + len(reference)
                self.stats["last_run"] = {"source_sha256": hashlib.sha256(spec["source"].encode()).hexdigest(),
                                          "input_event_count": len(records) + len(reference),
                                          "input_bytes": len(payload),
                                          "image_id": self.image_id, "docker_host": self.docker_host,
                                          "seconds": time.monotonic() - started}
            return result
        finally:
            cleanup_error = None
            try:
                code, _, stderr = _run_process([self.docker_path, "--host", self.docker_host, "rm", "--force", container],
                                               timeout=5, max_stdout=4096, max_stderr=4096, env=self._docker_env)
                if code != 0 and b"No such container" not in stderr:
                    cleanup_error = ToolError("Docker did not confirm container removal")
            except ToolError as exc:
                cleanup_error = exc
            if cleanup_error is not None:
                with self._lock:
                    self.stats["cleanup_unconfirmed"] = container
                    self._blocked_reason = f"Container cleanup could not be confirmed for {container}; this runner is disabled until the container is removed and a new runner is created"
                    self.stats["blocked_reason"] = self._blocked_reason
                    self._cache.clear()
                raise ToolError(self._blocked_reason) from cleanup_error

    def collect(self, spec: dict[str, Any], store: LogStore, user: str, start: str | None, end: str | None,
                params: dict[str, Any] | None = None) -> tuple[list, list, dict[str, Any]]:
        return tool_call(store, spec, user, start, end, params, self.max_input_bytes, self.episodes)

    def execute(self, spec: dict[str, Any], store: LogStore, subject: Any) -> dict[str, Any]:
        """Run a tool for one subject: its records, and the reference they are compared with.

        ``subject`` is a user string (whole history) or ``{"id", "user",
        "start", "end"}``. The tool receives both sets of records already
        separated, with the extent of each (``tool_call``), so it can compare
        the subject with its own baseline, as the paper's tools do, without
        choosing that baseline.
        """
        spec = self.validate(spec)
        window = subject_window(subject)
        user = window["user"]
        self.check_available()
        fingerprint = store.fingerprint()
        identity = {"data": fingerprint, "spec": spec, "user": user, "window": [window["start"], window["end"]],
                    "image_id": self.image_id, "docker_host": self.docker_host,
                    "max_output_chars": self.max_output_chars, "max_evidence_events": self.max_evidence_events,
                    "max_input_bytes": self.max_input_bytes, "episodes": self.episodes}
        key = hashlib.sha256(_json(identity).encode()).hexdigest()
        with self._lock:
            if fingerprint != self._cache_fingerprint:
                self._cache.clear()
                self._cache_fingerprint = fingerprint
            if key in self._cache:
                self._cache.move_to_end(key)
                self.stats["cache_hits"] += 1
                return copy.deepcopy(self._cache[key])
        events, reference, params = self.collect(spec, store, user, window["start"], window["end"],
                                                 spec.get("params", {}))
        result = self.run(spec, events, reference, params)
        summary = result["summary"]
        summary["_execution"] = {"source_sha256": hashlib.sha256(spec["source"].encode()).hexdigest(),
                                 "input_event_count": len(events) + len(reference), "image_id": self.image_id}
        evidence = {"id": key, "tool_name": spec["name"], "task_id": spec["task_id"], "user": user,
                    "window": {"start": window["start"], "end": window["end"]},
                    "summary": summary, "event_ids": result["event_ids"], "truncated": result["truncated"]}
        while len(_json(evidence)) > self.max_output_chars and evidence["event_ids"]:
            evidence["event_ids"].pop()
            evidence["truncated"] = True
        if len(_json(evidence)) > self.max_output_chars:
            raise ToolError("Generated summary plus evidence provenance exceeds max_output_chars")
        with self._lock:
            self._cache[key] = copy.deepcopy(evidence)
            if len(self._cache) > 256:
                self._cache.popitem(last=False)
        return evidence


# ---- Docker-free sandbox ------------------------------------------------------
#
# For hosts that run inside a container and have no Docker (vast.ai's standard
# instances). Every tool still runs in a fresh child interpreter that reads its
# input on stdin and writes its result on stdout, with the same bootstrap, so a
# tool sees exactly what it sees in Docker. What contains it instead of a
# container:
#
# - ``python -I -S -B``: isolated mode, no site-packages (the python:3.12-slim
#   image has none either, so a tool can import exactly the standard library);
# - an empty temporary working directory, an empty environment;
# - when the host runs as root, the uid and gid of ``nobody`` (65534), as in
#   Docker (``--user 65534:65534``);
# - resource limits: address space (the container's memory plus 1 GiB for the
#   interpreter's virtual overhead), CPU seconds, file size 0 (no file can be
#   written), 64 open files (``--ulimit nofile=64:64``), no core dumps;
# - a Python audit hook installed before the tool's source is compiled, which
#   refuses sockets, starting processes (fork, exec, spawn, system, Popen),
#   loading native libraries (ctypes), and opening files for writing or
#   changing the file system. Audit hooks cannot be removed from Python code.
#
# This is containment of a model's mistakes on benchmark data, not of an
# attacker: unlike Docker there is no kernel namespace, so network isolation
# rests on the audit hook. Use it only on a disposable machine that holds
# nothing secret (a rented GPU instance), and Docker wherever it exists.

_GUARD = r'''
import sys

def _guard(memory, cpu_seconds):
    import resource
    for name, value in (("RLIMIT_AS", memory), ("RLIMIT_CPU", cpu_seconds), ("RLIMIT_FSIZE", 0),
                        ("RLIMIT_NOFILE", 64), ("RLIMIT_CORE", 0)):
        try:
            resource.setrlimit(getattr(resource, name), (value, value))
        except (ValueError, OSError):
            if not (name == "RLIMIT_AS" and sys.platform == "darwin"):   # macOS refuses it; tests only
                raise
    blocked = {
        "socket.__new__", "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto",
        "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
        "os.kill", "os.killpg", "pty.spawn", "ctypes.dlopen", "ctypes.dlsym", "ctypes.cdata",
        "os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.link", "os.symlink",
        "os.truncate", "os.utime", "os.chroot", "shutil.rmtree", "shutil.move", "shutil.copyfile",
        "urllib.Request", "http.client.connect", "ftplib.connect", "smtplib.connect", "webbrowser.open",
    }

    def hook(event, args):
        if event in blocked:
            raise PermissionError(f"sandbox: {event} is not permitted")
        if event == "import" and args and args[0] in ("ctypes", "_ctypes"):
            raise PermissionError("sandbox: native code is not permitted")
        if event == "open":
            mode, flags = (list(args) + [None, None, None])[1:3]
            if (isinstance(mode, str) and any(ch in mode for ch in "wax+")) or (
                    isinstance(flags, int) and flags & 0o3):
                raise PermissionError("sandbox: writing files is not permitted")
    sys.addaudithook(hook)

_guard(%(memory)d, %(cpu)d)
del _guard
'''


class ProcessPythonRunner(DockerPythonRunner):
    """DockerPythonRunner's contract, run in a limited child interpreter instead of a container.

    Selected with ``--tool-sandbox process``. Validation, inputs, the result
    checks, the evidence and the result cache are DockerPythonRunner's own;
    only where the bootstrap runs differs.
    """

    def __init__(self, *args, python: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.python = python or os.environ.get("AGENT_AUDIT_SANDBOX_PYTHON") or shutil.which("python3.12") \
            or shutil.which("python3")
        self.memory_bytes = self._bytes(self.memory) + (1 << 30)

    def _source(self) -> str:
        """The guard with this runner's limits, then Docker's own bootstrap."""
        return _GUARD % {"memory": self.memory_bytes, "cpu": int(self.timeout_seconds) + 5} + _BOOTSTRAP

    @staticmethod
    def _bytes(quantity: str) -> int:
        unit = {"k": 1 << 10, "m": 1 << 20, "g": 1 << 30}.get(quantity[-1:].lower(), 1)
        return int(float(quantity.rstrip("kmgKMG")) * unit)

    def _resolve_docker(self) -> dict[str, str]:
        if self.image_id is not None:
            return {"image": self.image, "image_id": self.image_id, "docker_host": self.docker_host}
        if not self.python or not os.path.isfile(self.python):
            raise ToolError("The process sandbox needs a Python 3 interpreter (AGENT_AUDIT_SANDBOX_PYTHON)")
        code, stdout, _ = _run_process([self.python, "-I", "-S", "-c", "import sys; print(sys.version)"],
                                       timeout=10, max_stdout=4096, max_stderr=4096, env={})
        version = stdout.decode("utf-8", errors="replace").strip()
        if code != 0 or not version.startswith("3."):
            raise ToolError("The process sandbox's Python interpreter does not start")
        identity = hashlib.sha256(f"{version}\n{self._source()}".encode()).hexdigest()
        # The same shape as Docker's, so toolkit metadata and the frozen-toolkit check still apply.
        self.image = "process:python-" + version.split()[0]
        self.image_id = "sha256:" + identity
        self.docker_path = self.python
        self.docker_host = "process-sandbox"
        self._docker_env = {}
        return {"image": self.image, "image_id": self.image_id, "docker_host": self.docker_host}

    def run(self, spec: dict[str, Any], records: list, reference: list, params: dict) -> dict[str, Any]:
        self._ensure_usable()
        spec = self.validate(spec)
        payload, ids = self._payload(spec["source"], records, reference, params)
        self.check_available()
        started = time.monotonic()
        import tempfile
        with tempfile.TemporaryDirectory(prefix="agent-audit-tool-") as cwd:
            drop = hasattr(os, "geteuid") and os.geteuid() == 0
            if drop:
                os.chmod(cwd, 0o755)
            argv = [self.python, "-I", "-S", "-B", "-u", "-c", self._source()]
            try:
                code, stdout, stderr = _run_process(
                    argv, payload, timeout=self.timeout_seconds, max_stdout=self.max_output_chars * 6 + 4096,
                    max_stderr=16384, env={"LANG": "C.UTF-8"}, cwd=cwd,
                    user=65534 if drop else None)
            except ToolError as error:
                raise ToolError(str(error).replace("Docker", "Sandboxed tool")) from None
        if code != 0:
            diagnostic = stderr.decode("utf-8", errors="replace")[-1500:]
            raise ToolError(f"Generated tool container exited with status {code}: {diagnostic}")
        result = self._result(stdout, ids)
        with self._lock:
            self.stats["executions"] += 1
            self.stats["input_events"] += len(records) + len(reference)
            self.stats["last_run"] = {"source_sha256": hashlib.sha256(spec["source"].encode()).hexdigest(),
                                      "input_event_count": len(records) + len(reference),
                                      "input_bytes": len(payload), "image_id": self.image_id,
                                      "docker_host": self.docker_host, "seconds": time.monotonic() - started}
        return result


def python_runner(sandbox: str = "docker", **kwargs) -> DockerPythonRunner:
    """The runner of generated tools: ``docker`` (a container) or ``process`` (no Docker needed)."""
    if sandbox == "docker":
        return DockerPythonRunner(**kwargs)
    if sandbox == "process":
        return ProcessPythonRunner(**kwargs)
    raise ToolError("tool sandbox must be docker or process")
