"""Generated Python tools, executed in a resource-limited Docker container.

Every tool the Tool Builder writes is a function ``analyze(records, reference,
params)``. It runs inside a throwaway container with no network, a read-only
filesystem, dropped capabilities and memory/CPU/process limits. AST checks
validate the interface only; they are not a Python sandbox. Source is never
evaluated by the host interpreter: Docker is mandatory and fails closed.

Each episode is measured on its own: ``records`` are the episode's records of
the tool's activity types, ``reference`` is always empty, and ``params`` carries
the host's ``subject``, ``records_extent`` (1), ``reference_extent`` (0) and
``extent_unit`` ("episode"), as the Tool Builder prompt describes.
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
from typing import Any
from urllib.parse import urlsplit

from . import jsonio
from .data import CANONICAL_KEYS, DataError, LogStore, _clean, _timestamp


class ToolError(ValueError):
    """Invalid tool specification, a failed tool run, or a result that cannot fit safely."""


# Record-level provenance never reaches a generated tool: it repeats the same
# path and digest on every event, which is up to 40% of a serialized history,
# and it says where a record came from rather than what the subject did.
PROVENANCE_FIELDS = ("_source", "dataset_source")
# Host-injected parameters (paper Fig. 3: tools take the audited subject as
# input). The host, not the tool, decides what an episode's records are
# compared with and how much data each side covers, so neither a tool nor its
# reviewer chooses the baseline, and the tool assumes nothing about the data.
HOST_PARAMS = ("subject", "records_extent", "reference_extent", "extent_unit")
# Each subject is one agent episode, measured on its own: its records cover one
# episode and there is no reference.
EXTENT = {"records_extent": 1.0, "reference_extent": 0.0, "extent_unit": "episode"}


def tool_call(store: LogStore, spec: dict[str, Any], user: str, params: dict[str, Any] | None = None,
              max_input_bytes: int | None = None) -> tuple[list, list, dict[str, Any]]:
    """What a generated tool runs on for one episode: (records, reference, params).

    The records are the episode's records of the tool's activity types; the
    reference is empty. The host's parameters win over the tool's own. With
    ``max_input_bytes`` the size is checked while collecting; the runner
    revalidates the exact payload.
    """
    if store.count_events(user) == 0:
        raise ToolError(f"subject {user!r} has no records to measure")
    params = {**(params or {}), "subject": user, **EXTENT}
    types = spec.get("activity_types") or None
    size = len(_json({"source": spec["source"], "records": [], "reference": [], "params": params}).encode("utf-8"))
    if max_input_bytes is not None and size > max_input_bytes:
        raise ToolError("Generated tool input exceeds max_input_bytes")
    records = []
    for event in store.iter_events(user, types):
        event = strip_provenance(event)
        size += len(_json(event).encode("utf-8")) + 1
        if max_input_bytes is not None and size > max_input_bytes:
            raise ToolError("Generated tool input exceeds max_input_bytes")
        records.append(event)
    return records, [], params


def strip_provenance(event: dict[str, Any]) -> dict[str, Any]:
    fields = event.get("fields")
    if not isinstance(fields, dict) or not any(name in fields for name in PROVENANCE_FIELDS):
        return event
    return {**event, "fields": {key: value for key, value in fields.items() if key not in PROVENANCE_FIELDS}}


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
                 env: dict[str, str] | None = None) -> tuple[int, bytes, bytes]:
    """Bound every pipe independently, including while stdin is still being sent.

    Call sites invoke only the trusted Docker CLI. Generated source is stdin
    data, never an executable, a shell command, or a host-side Python argument.
    """
    try:
        process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, shell=False, env=env)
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
                 max_evidence_events: int = 20, memory: str = "2g", cpus: str = "2"):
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
                raise ToolError("Generated tool input exceeds max_input_bytes; raise the bound deliberately")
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

    def collect(self, spec: dict[str, Any], store: LogStore, user: str,
                params: dict[str, Any] | None = None) -> tuple[list, list, dict[str, Any]]:
        return tool_call(store, spec, user, params, self.max_input_bytes)

    def execute(self, spec: dict[str, Any], store: LogStore, subject: dict[str, Any]) -> dict[str, Any]:
        """Run a tool on one episode (``subject``: ``{"id", "user"}``); returns its evidence item."""
        spec = self.validate(spec)
        user = subject["user"]
        self.check_available()
        fingerprint = store.fingerprint()
        # The evidence id: a digest of everything the result depends on.
        identity = {"data": fingerprint, "spec": spec, "user": user, "window": [None, None],
                    "image_id": self.image_id, "docker_host": self.docker_host,
                    "max_output_chars": self.max_output_chars, "max_evidence_events": self.max_evidence_events,
                    "max_input_bytes": self.max_input_bytes, "episodes": True}
        key = hashlib.sha256(_json(identity).encode()).hexdigest()
        with self._lock:
            if fingerprint != self._cache_fingerprint:
                self._cache.clear()
                self._cache_fingerprint = fingerprint
            if key in self._cache:
                self._cache.move_to_end(key)
                self.stats["cache_hits"] += 1
                return copy.deepcopy(self._cache[key])
        events, reference, params = self.collect(spec, store, user, spec.get("params", {}))
        result = self.run(spec, events, reference, params)
        summary = result["summary"]
        summary["_execution"] = {"source_sha256": hashlib.sha256(spec["source"].encode()).hexdigest(),
                                 "input_event_count": len(events) + len(reference), "image_id": self.image_id}
        evidence = {"id": key, "tool_name": spec["name"], "task_id": spec["task_id"], "user": user,
                    "window": {"start": None, "end": None},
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
