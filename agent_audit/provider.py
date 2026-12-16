"""Bounded JSON model backends with no third-party Python dependencies.

Token budgets estimate input tokens from UTF-8 request bytes, plus framing
overhead, and add the configured output allowance before *each* HTTP attempt.
The estimate self-calibrates: providers report the true prompt token count for
the same serialized body this module measures, so the observed bytes-per-token
ratio converges on the provider's own tokenizer without shipping one. Until a
count arrives, a conservative static divisor bounds the estimate. Reported usage
replaces the reservation when available; ambiguous failures retain it. These
client-side guards are conservative accounting, not a provider billing guarantee.
No generated responses are cached: independent auditors always make fresh calls.
"""

from __future__ import annotations

from http.client import HTTPException
import ipaddress
import json
import math
import os
import re
import socket
import threading
import time
from typing import Any, Protocol
from urllib import error, parse, request

from . import jsonio, prompts


# Input-token estimation. Reserving one token per request byte, as earlier
# revisions did, over-reserves by 2.6x-4.6x against measured local runs and
# rejects requests that fit comfortably. These bound the estimate instead:
#
#   _FRAMING_TOKENS       fixed allowance for chat framing the body omits
#   _TOKEN_SAFETY_FACTOR  margin above the calibrated estimate
#   _MAX_BYTES_PER_TOKEN  ceiling on measured efficiency, so an unusually
#                         compressible early prompt cannot make every later
#                         reservation optimistic
#   _CALIBRATION_FLOOR    reject nonsense provider counts (e.g. zero tokens)
_FRAMING_TOKENS = 256
_TOKEN_SAFETY_FACTOR = 1.15
_MAX_BYTES_PER_TOKEN = 4.0
_CALIBRATION_FLOOR = 0.5
# Measured against the reported prompt counts of three completed local runs
# (qwen3.5:27b over JSON log evidence): 2.57, 2.85 and 3.03 bytes per token.
# The default sits just below the densest of those, so the pre-calibration
# reservation errs high; reported counts then tighten it per run.
DEFAULT_BYTES_PER_TOKEN = 2.5


class ProviderError(RuntimeError):
    """Safe-to-display model transport, format, or configuration failure."""


class BudgetExceeded(ProviderError):
    """A request would exceed a configured client-side budget."""


class OutputLimit(ProviderError):
    """The model stopped at its output limit before the response was complete.

    Unlike other provider failures this says nothing about the next request,
    so a caller with another attempt left can make it.
    """


class InvalidJSON(ProviderError):
    """The model's reply is not one valid JSON object.

    Grammar-constrained JSON (Ollama's ``format: "json"``, vLLM's
    ``json_object``) still admits a duplicate key, and a runtime may return
    something else: the R-Judge pilot on vLLM, 2026-12-10, lost one episode
    of four to it at its first Decomposer call. Like a reply that fails
    validation, it says nothing about the next attempt, so a caller with a
    repair left asks again with the reason. ``excerpt`` holds the start of the
    reply for the trace.
    """

    def __init__(self, message: str, excerpt: str = ""):
        super().__init__(message)
        self.excerpt = excerpt


class Backend(Protocol):
    def complete(self, role: str, system: str, payload: dict) -> dict:
        """Return one JSON object for the requested auditing role."""
        ...


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Refuse all redirects, including same-host redirects. Credentials and
        # confidential audit inputs must never follow a server-selected URL.
        return None


# Every parse failure here becomes one safe ProviderError below, so these
# hooks raise the plain ValueError that _json_object already catches.
_STRICT = jsonio.strict_hooks(ValueError, duplicate="Duplicate JSON key '{key}'")


def _json_object(raw: str | bytes, *, allow_fence: bool = False, reply: bool = False) -> dict:
    """The JSON object ``raw`` holds; ``reply`` marks a model's own text, whose failure is InvalidJSON."""
    text = raw
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        text = text.strip()
        if allow_fence and text.startswith("```"):
            fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```", text, re.I)
            if fenced is None:
                raise ValueError("Invalid whole-document JSON fence")
            text = fenced.group(1)
        value = json.loads(text, **_STRICT)
        if not isinstance(value, dict):
            raise ValueError("Expected an object")
        return value
    except (ValueError, TypeError, UnicodeError, RecursionError) as error:
        if reply:
            excerpt = text[:2000] if isinstance(text, str) else ""
            reason = str(error)[:300] if isinstance(error, ValueError) else type(error).__name__
            raise InvalidJSON(f"Model response is not a valid JSON object ({reason}).", excerpt) from None
        raise ProviderError("Model response is not a valid JSON object.") from None


def model_json(content: str) -> dict:
    """The JSON object a model's reply holds.

    The reply may wrap it in one whole-document Markdown fence, and may begin
    with its reasoning when the runtime cannot separate it from the answer:
    through Ollama's GGUF chat templates Phi-4-reasoning writes
    ``<think>...</think>`` before every answer. Only what follows the last
    ``</think>`` is the answer.
    """
    if isinstance(content, str) and "</think>" in content:
        content = content.rsplit("</think>", 1)[1]
    return _json_object(content, allow_fence=True, reply=True)


def _integer(name: str, value: Any, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ProviderError(f"{name} must be an integer >= {minimum}.")
    return value


def _number(name: str, value: Any, minimum: float = 0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ProviderError(f"{name} must be a finite number >= {minimum}.")
    return float(value)


# Sampling options a request may set beyond the temperature. Each is left out
# of the request, and the model's own default applies, unless it is given:
# Ollama models carry their publisher's recommended values in their
# parameters, and the ablation study varies them one at a time.
SAMPLING_OPTIONS = ("top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty")
# Reasoning levels some local models accept besides plain on and off (Ollama's
# ThinkValue): gpt-oss always reasons at one of these, Qwen3.8 and Muse
# Glimmer take them as reasoning effort, and true means "medium".
THINK_LEVELS = ("low", "medium", "high", "max")


def sampling_options(top_p=None, top_k=None, min_p=None, presence_penalty=None, repeat_penalty=None) -> dict:
    """The sampling options that are set, validated; an empty dict leaves every one to the model."""
    checks = {"top_p": lambda v: _number("top_p", v) <= 1 and v > 0,
              "top_k": lambda v: _integer("top_k", v, 0) >= 0,
              "min_p": lambda v: _number("min_p", v) <= 1,
              "presence_penalty": lambda v: -2 <= _number("presence_penalty", v, -2) <= 2,
              "repeat_penalty": lambda v: _number("repeat_penalty", v) > 0}
    values = {"top_p": top_p, "top_k": top_k, "min_p": min_p, "presence_penalty": presence_penalty,
              "repeat_penalty": repeat_penalty}
    chosen = {}
    for name in SAMPLING_OPTIONS:
        value = values[name]
        if value is None:
            continue
        if not checks[name](value):
            raise ProviderError(f"{name} is out of range.")
        chosen[name] = value
    return chosen


def _endpoint(base_url: str, suffix: str, *, local_only: bool = False) -> str:
    try:
        if not isinstance(base_url, str) or any(ch.isspace() for ch in base_url):
            raise ValueError
        parts = parse.urlsplit(base_url)
        hostname = parts.hostname
        _ = parts.port  # Validate malformed ports without echoing the URL.
        if not hostname or parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError
        local = hostname.lower() == "localhost"
        try:
            local = local or ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            pass
        if parts.scheme not in {"http", "https"} or (parts.scheme == "http" and not local):
            raise ValueError
        if local_only and not local:
            raise ValueError
        path = parts.path.rstrip("/")
        if not path.endswith(suffix):
            path += suffix
        return parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))
    except (ValueError, TypeError):
        detail = "a loopback HTTP(S) URL" if local_only else "HTTPS, or HTTP on loopback"
        raise ProviderError(f"base_url must use {detail}, without credentials, query, or fragment.") from None


class OpenAICompatibleBackend:
    """Chat Completions transport for endpoints supporting JSON object mode.

    ``base_url`` is the API root (usually ending in ``/v1``), or the complete
    ``/chat/completions`` endpoint. The endpoint must support temperature and
    max_completion_tokens; unsupported-parameter errors are not retried.
    ``cost_usd`` is a rate-based estimate, not a billing statement.
    """

    def __init__(
        self, model: str, base_url: str, api_key: str | None = None,
        temperature: float = 0.0, max_output_tokens: int = 2000,
        timeout: float = 60, max_retries: int = 2, max_calls: int = 100,
        max_input_chars: int = 60000, max_total_tokens: int | None = None,
        bytes_per_token: float = DEFAULT_BYTES_PER_TOKEN,
        input_cost_per_million: float | None = None,
        output_cost_per_million: float | None = None,
        sampling: dict | None = None,
    ):
        if not isinstance(model, str) or not model.strip():
            raise ProviderError("model must be a nonempty string.")
        self.model = model
        self._url = _endpoint(base_url, "/chat/completions")
        self._api_key = api_key if api_key is not None else os.environ.get("AGENT_AUDIT_API_KEY")
        if self._api_key is not None and (not isinstance(self._api_key, str) or any(ord(ch) < 32 or ord(ch) > 126 for ch in self._api_key)):
            raise ProviderError("API key must contain printable ASCII characters only.")
        self.temperature = _number("temperature", temperature)
        self.sampling = sampling_options(**(sampling or {}))
        self.max_output_tokens = _integer("max_output_tokens", max_output_tokens)
        self.timeout = _number("timeout", timeout, 0.001)
        self.max_retries = _integer("max_retries", max_retries, 0)
        self.max_calls = _integer("max_calls", max_calls)
        self.max_input_chars = _integer("max_input_chars", max_input_chars)
        self.max_total_tokens = None if max_total_tokens is None else _integer("max_total_tokens", max_total_tokens)
        self.bytes_per_token = _number("bytes_per_token", bytes_per_token, _CALIBRATION_FLOOR)
        self.input_cost_per_million = None if input_cost_per_million is None else _number("input_cost_per_million", input_cost_per_million)
        self.output_cost_per_million = None if output_cost_per_million is None else _number("output_cost_per_million", output_cost_per_million)
        self._opener = request.build_opener(_NoRedirect())
        self._lock = threading.Lock()
        self._records: list[dict] = []
        # Densest bytes-per-token ratio observed so far, and how many reported
        # counts it summarizes. Guarded by _lock with the accounting records.
        self._observed_bytes_per_token: float | None = None
        self._calibration_samples = 0

    def _body(self, messages: list[dict]) -> dict:
        # top_p and presence_penalty are Chat Completions parameters; top_k,
        # min_p and repeat_penalty are extensions that local servers such as
        # llama.cpp and vLLM accept. None is sent unless it was set.
        return {
            "model": self.model, "messages": messages,
            "temperature": self.temperature, **self.sampling,
            "max_completion_tokens": self.max_output_tokens,
            "response_format": {"type": "json_object"},
            "stream": False,
        }

    def _headers(self) -> dict:
        return {}

    def _usage(self, response: dict) -> tuple[int | None, int | None]:
        usage = response.get("usage")
        if not isinstance(usage, dict):
            return None, None
        return self._token(usage.get("prompt_tokens")), self._token(usage.get("completion_tokens"))

    @staticmethod
    def _token(value: Any) -> int | None:
        return value if type(value) is int and value >= 0 else None

    def _content(self, response: dict) -> str:
        try:
            choice = response["choices"][0]
            if choice.get("finish_reason") == "length":
                raise OutputLimit("Model response reached its output limit before it was complete.")
            if choice.get("finish_reason") in {"content_filter", "tool_calls", "function_call"}:
                raise ProviderError("Model response was filtered or requested a tool instead of JSON.")
            message = choice["message"]
            if message.get("refusal"):
                raise ProviderError("Model declined to return the requested JSON object.")
            content = message["content"]
            if not isinstance(content, str):
                raise TypeError
            return content
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ProviderError("Provider response has no assistant text content.") from None

    def _prepare_request(self, role: str, system: str, payload: dict) -> tuple[bytes, int]:
        """Serialize once using the same framing for inspection and transport."""
        if not isinstance(role, str) or not role.strip() or not isinstance(system, str) or not isinstance(payload, dict):
            raise ProviderError("complete requires a role, system string, and payload object.")
        try:
            # prompts.ENVELOPE and prompts.SUFFIX document this framing in PROMPTS.md.
            user = json.dumps({"analysis_role": role, "input": payload}, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            messages = [
                {"role": "system", "content": system + prompts.SUFFIX},
                {"role": "user", "content": user},
            ]
            body = json.dumps(self._body(messages), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (ValueError, TypeError, UnicodeError, RecursionError):
            raise ProviderError("Request payload must contain JSON-serializable values.") from None
        return body, sum(len(m["content"]) for m in messages)

    def _context_limit(self) -> int | None:
        return None

    def _bytes_per_token_locked(self) -> float:
        """Divisor for the input estimate, tightened by reported prompt counts.

        Both the numerator and the calibration measure the same serialized
        body, so the ratio converges on the provider's own prompt token count
        rather than on a proxy for it. The densest observation wins, capped so
        one compressible prompt cannot make later reservations optimistic.
        """
        if self._observed_bytes_per_token is None:
            return self.bytes_per_token
        return min(self._observed_bytes_per_token, _MAX_BYTES_PER_TOKEN)

    def _calibrate_locked(self, request_bytes: int, prompt_tokens: int | None) -> None:
        """Record one reported prompt count against the bytes actually sent."""
        if type(prompt_tokens) is not int or prompt_tokens <= 0 or request_bytes <= 0:
            return
        ratio = request_bytes / prompt_tokens
        if ratio < _CALIBRATION_FLOOR:
            return  # Implausible count; keep the previous estimate.
        self._calibration_samples += 1
        if self._observed_bytes_per_token is None or ratio < self._observed_bytes_per_token:
            self._observed_bytes_per_token = ratio

    def _assessment_locked(self, input_chars: int, request_bytes: int) -> dict:
        """Read request limits while the caller holds the accounting lock."""
        bytes_per_token = self._bytes_per_token_locked()
        input_reservation = math.ceil(request_bytes / bytes_per_token * _TOKEN_SAFETY_FACTOR) + _FRAMING_TOKENS
        reserve = input_reservation + self.max_output_tokens
        held = sum(r["budget_tokens"] for r in self._records)
        calls = len(self._records)
        context = self._context_limit()
        reason_code = reason = None
        if input_chars > self.max_input_chars:
            reason_code = "max_input_chars"
            reason = (
                f"Input has {input_chars} characters, exceeding max_input_chars={self.max_input_chars} "
                f"(request_bytes={request_bytes}, reserved_input_tokens={input_reservation}); "
                "shorten or split the audit input."
            )
        elif context is not None and reserve > context:
            reason_code = "num_ctx"
            reason = (
                f"Input plus output reservation exceeds num_ctx={context}: "
                f"reserved_input_tokens={input_reservation} + max_output_tokens={self.max_output_tokens} "
                f"= {reserve} (input_chars={input_chars}, request_bytes={request_bytes}); "
                "split the input or increase context."
            )
        elif calls >= self.max_calls:
            reason_code = "max_calls"
            reason = (
                f"Request-attempt budget exhausted: calls_used={calls}, max_calls={self.max_calls} "
                "(retries count as attempts)."
            )
        elif self.max_total_tokens is not None and held + reserve > self.max_total_tokens:
            reason_code = "max_total_tokens"
            reason = (
                f"Token budget cannot reserve the next request and maximum output: "
                f"accounted_tokens={held} + reservation_tokens={reserve} > "
                f"max_total_tokens={self.max_total_tokens} "
                f"(reserved_input_tokens={input_reservation}, max_output_tokens={self.max_output_tokens})."
            )
        return {
            "fits": reason_code is None, "reason_code": reason_code, "reason": reason,
            "input_chars": input_chars, "max_input_chars": self.max_input_chars,
            "request_bytes": request_bytes, "reserved_input_tokens": input_reservation,
            "max_output_tokens": self.max_output_tokens, "reservation_tokens": reserve,
            "num_ctx": context, "calls_used": calls, "max_calls": self.max_calls,
            "accounted_tokens": held, "max_total_tokens": self.max_total_tokens,
            "remaining_tokens": None if self.max_total_tokens is None else max(0, self.max_total_tokens - held),
            "bytes_per_token": bytes_per_token, "calibration_samples": self._calibration_samples,
        }

    def inspect_request(self, role: str, system: str, payload: dict) -> dict:
        """Check the exact request without sending it or charging any budget.

        Sizes include JSON escaping, UTF-8 encoding, backend framing, and the
        same conservative input/output reservation used by ``complete``. A
        false ``fits`` identifies the limiting setting in ``reason_code`` and
        reports a safe diagnostic in ``reason``. Invalid JSON input still raises
        ``ProviderError``. This is a snapshot, not a reservation: another call
        may consume budget before ``complete`` checks the limits atomically.
        """
        body, input_chars = self._prepare_request(role, system, payload)
        with self._lock:
            return self._assessment_locked(input_chars, len(body))

    def _reserve(self, input_chars: int, request_bytes: int, retry: int) -> dict:
        with self._lock:
            assessment = self._assessment_locked(input_chars, request_bytes)
            if not assessment["fits"]:
                raise BudgetExceeded(assessment["reason"])
            record = {
                "retry": retry > 0, "status": "pending",
                "request_bytes": request_bytes,
                "reserved_input_tokens": assessment["reserved_input_tokens"],
                "reserved_output_tokens": self.max_output_tokens,
                "input_tokens": None, "output_tokens": None,
                "budget_tokens": assessment["reservation_tokens"],
            }
            self._records.append(record)
            return record

    def _settle(self, record: dict, status: str, usage: tuple[int | None, int | None] = (None, None)):
        with self._lock:
            record.update(status=status, input_tokens=usage[0], output_tokens=usage[1])
            self._calibrate_locked(record["request_bytes"], usage[0])
            # Each missing dimension retains its own full reservation.
            record["budget_tokens"] = sum(
                record[f"{side}_tokens"] if record[f"{side}_tokens"] is not None
                else record[f"reserved_{side}_tokens"] for side in ("input", "output")
            )

    def complete(self, role: str, system: str, payload: dict) -> dict:
        body, input_chars = self._prepare_request(role, system, payload)
        headers = {"Content-Type": "application/json", "Accept": "application/json", **self._headers()}
        if self._api_key:
            headers["Authorization"] = "Bearer " + self._api_key
        max_response_bytes = min(16 * 1024 * 1024, max(1024 * 1024, self.max_output_tokens * 16 + 65536))
        for retry in range(self.max_retries + 1):
            record = self._reserve(input_chars, len(body), retry)
            usage = (None, None)
            transient = False
            safe_error = "Provider request failed."
            try:
                req = request.Request(self._url, data=body, headers=headers, method="POST")
                with self._opener.open(req, timeout=self.timeout) as response:
                    raw = response.read(max_response_bytes + 1)
                if len(raw) > max_response_bytes:
                    raise ProviderError("Provider response exceeds the response-size limit.")
                envelope = _json_object(raw)
                usage = self._usage(envelope)
                result = model_json(self._content(envelope))
                self._settle(record, "success", usage)
                return result
            except error.HTTPError as exc:
                transient = exc.code == 429 or 500 <= exc.code <= 599
                safe_error = f"Provider returned HTTP {exc.code}."
                exc.close()
            except (TimeoutError, socket.timeout):
                transient = True
                safe_error = "Provider request timed out."
            except error.URLError as exc:
                transient = isinstance(exc.reason, (TimeoutError, socket.timeout))
                safe_error = "Provider request timed out." if transient else "Provider connection failed."
                if isinstance(exc.reason, ConnectionError) and self._wait_for_server():
                    # The server went away (a crash or restart) and came back:
                    # retry rather than end the run on an outage.
                    transient = True
            except ConnectionError:
                safe_error = "Provider connection failed."
                transient = self._wait_for_server()
            except ProviderError as exc:
                self._settle(record, "invalid_response", usage)
                # Re-raised without its chain, but as the same kind: callers
                # treat an output limit differently from other failures.
                raise type(exc)(str(exc)) from None
            except HTTPException:
                # IncompleteRead, RemoteDisconnected and their relatives are not
                # OSErrors: a reply cut off mid-body must still settle its
                # reservation and stay within the bounded retry budget.
                transient = True
                safe_error = "Provider reply was incomplete or malformed."
            except (OSError, ValueError):
                safe_error = "Provider transport failed."
            self._settle(record, "failed", usage)
            if not transient or retry == self.max_retries:
                raise ProviderError(safe_error) from None
            time.sleep(min(0.5 * (2 ** min(retry, 6)), 8.0))
        raise ProviderError("Provider retry limit exhausted.")  # Defensive only.

    # How long a refused or reset connection waits for the server to answer
    # again (e.g. a supervisor restarting Ollama) before it counts as a failure.
    outage_wait = 600.0

    def _wait_for_server(self) -> bool:
        """True once the endpoint accepts connections again, within outage_wait."""
        target = parse.urlsplit(self._url)
        port = target.port or (443 if target.scheme == "https" else 80)
        deadline = time.monotonic() + self.outage_wait
        while time.monotonic() < deadline:
            try:
                socket.create_connection((target.hostname, port), timeout=5).close()
                return True
            except OSError:
                time.sleep(5)
        return False

    def stats(self) -> dict:
        with self._lock:
            records = [dict(record) for record in self._records]
            bytes_per_token = self._bytes_per_token_locked()
            calibration_samples = self._calibration_samples
        known_input = sum(r["input_tokens"] or 0 for r in records)
        known_output = sum(r["output_tokens"] or 0 for r in records)
        missing_input = sum(r["input_tokens"] is None for r in records)
        missing_output = sum(r["output_tokens"] is None for r in records)
        known_rates = self.input_cost_per_million is not None and self.output_cost_per_million is not None
        cost = None
        if known_rates and not missing_input and not missing_output:
            cost = (known_input * self.input_cost_per_million + known_output * self.output_cost_per_million) / 1_000_000
        held = sum(r["budget_tokens"] for r in records)
        return {
            "backend": "openai_compatible", "model": self.model,
            "calls": len(records), "successful_calls": sum(r["status"] == "success" for r in records),
            "failed_calls": sum(r["status"] in {"failed", "invalid_response"} for r in records),
            "retries": sum(r["retry"] for r in records), "cache_hits": 0,
            "input_tokens": None if missing_input else known_input,
            "output_tokens": None if missing_output else known_output,
            "total_tokens": None if missing_input or missing_output else known_input + known_output,
            "reported_input_tokens": known_input, "reported_output_tokens": known_output,
            "usage_is_estimated": bool(missing_input or missing_output),
            "calls_with_unknown_usage": sum(r["input_tokens"] is None or r["output_tokens"] is None for r in records),
            "cost_usd": cost, "cost_is_estimated": cost is not None,
            "budget": {
                "max_calls": self.max_calls, "max_total_tokens": self.max_total_tokens,
                "accounted_tokens": held,
                "remaining_tokens": None if self.max_total_tokens is None else max(0, self.max_total_tokens - held),
                "total_reserved_tokens": sum(r["reserved_input_tokens"] + r["reserved_output_tokens"] for r in records),
                "unknown_input_tokens_reserved": sum(r["reserved_input_tokens"] for r in records if r["input_tokens"] is None),
                "unknown_output_tokens_reserved": sum(r["reserved_output_tokens"] for r in records if r["output_tokens"] is None),
                "reservation_method": (
                    f"UTF-8 request bytes / {bytes_per_token:.3f} bytes-per-token x {_TOKEN_SAFETY_FACTOR} "
                    f"+ {_FRAMING_TOKENS} framing tokens; maximum configured output per attempt"
                ),
                "bytes_per_token": bytes_per_token,
                "bytes_per_token_default": self.bytes_per_token,
                "bytes_per_token_calibrated": calibration_samples > 0,
                "calibration_samples": calibration_samples,
                "billing_guarantee": False,
            },
            # Sampling options appear only when set, so runs that leave them to
            # the model keep the generation identity they always had.
            "settings": {"temperature": self.temperature, "max_output_tokens": self.max_output_tokens,
                         **({"sampling": dict(self.sampling)} if self.sampling else {})},
        }


class VllmBackend(OpenAICompatibleBackend):
    """A vLLM (or SGLang) OpenAI-compatible server, made to behave like OllamaBackend.

    The generic compatible backend is for hosted APIs. Against a self-hosted
    vLLM serving the same model the Ollama runs use, five things must match
    for an arm to mean the same on both, and each is set here:

    - **thinking**: Qwen3.5 reasons by default on vLLM. ``think`` (False by
      default, as with Ollama) goes to the chat template as
      ``chat_template_kwargs.enable_thinking``; reasoning tokens count against
      ``max_output_tokens`` there too. vLLM's reasoning parser returns the
      reasoning apart from the answer; a ``</think>`` left in the content is
      cut by ``model_json`` as before.
    - **context**: ``num_ctx`` bounds input plus reserved output exactly as
      Ollama's does, so requests are fitted (records cut, Executors' views
      trimmed) to the same size and a too-long one is refused before it is
      sent. The server's ``--max-model-len`` must be at least ``num_ctx``.
    - **JSON**: ``response_format: json_object``, vLLM's grammar-constrained
      JSON, as Ollama's ``format: "json"``.
    - **the model's own sampling defaults**: Ollama applies the parameters
      stored with the model whenever a request leaves one out; vLLM applies
      the checkpoint's generation_config instead. ``model_defaults`` holds the
      Ollama model's values, sent whenever the run does not set the option
      (start vLLM with ``--generation-config vllm`` so nothing else is
      applied). The temperature is always sent.
    - **outcome types**: a reply cut at the output limit raises OutputLimit,
      any other unfinished reply ProviderError, as with Ollama.

    ``session`` is sent as an ``X-Session-Id`` header so a router in front of
    several replicas keeps one audit's calls on one server (its prefix cache);
    ``priority`` (vLLM's ``--scheduling-policy priority``, lower first) orders
    queued requests across runs. Neither shapes a response.
    """

    def __init__(self, model: str, base_url: str, *, think: bool = False, num_ctx: int = 16384,
                 model_defaults: dict | None = None, session: str | None = None, priority: int | None = None,
                 timeout: float = 600, **kwargs):
        if think not in (True, False):
            # Qwen3.5's template takes on or off; a reasoning level would be ignored silently.
            raise ProviderError("think must be true or false for the vLLM backend.")
        self.think = bool(think)
        self.num_ctx = _integer("num_ctx", num_ctx)
        self.model_defaults = sampling_options(**(model_defaults or {}))
        if session is not None and not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", session):
            raise ProviderError("session must be a short identifier.")
        self.session = session
        if priority is not None and (type(priority) is not int or abs(priority) > 1_000_000):
            raise ProviderError("priority must be an integer.")
        self.priority = priority
        super().__init__(model, base_url, timeout=timeout, **kwargs)
        if self.max_output_tokens >= self.num_ctx:
            raise ProviderError("max_output_tokens must be smaller than num_ctx.")
        if parse.urlsplit(self._url).scheme == "http":
            # Loopback only (``_endpoint``): a global HTTP_PROXY must not see the evidence.
            self._opener = request.build_opener(request.ProxyHandler({}), _NoRedirect())

    def _body(self, messages: list[dict]) -> dict:
        body = {
            "model": self.model, "messages": messages,
            "temperature": self.temperature, **self.model_defaults, **self.sampling,
            "max_tokens": self.max_output_tokens,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": self.think},
            "stream": False,
        }
        if "repeat_penalty" in body:
            # vLLM's name for the same multiplicative penalty.
            body["repetition_penalty"] = body.pop("repeat_penalty")
        if self.priority is not None:
            body["priority"] = self.priority
        return body

    def _context_limit(self) -> int:
        return self.num_ctx

    def _content(self, response: dict) -> str:
        try:
            reason = response["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ProviderError("Provider response has no assistant text content.") from None
        if reason not in ("stop", "length", None):
            raise ProviderError(f"Model response is incomplete (finish_reason={reason!r}).")
        return super()._content(response)

    def _headers(self) -> dict:
        return {"X-Session-Id": self.session} if self.session else {}

    def stats(self) -> dict:
        result = super().stats()
        result["backend"] = "vllm"
        result["cost_usd"] = None
        result["cost_is_estimated"] = False
        result["cost_scope"] = "Self-hosted: no per-token fee; GPU rental is not priced here."
        # The same keys as Ollama's settings, so the two generation identities
        # differ in the backend and model only; the defaults sent stand in
        # for the parameters Ollama reads from the model.
        result["settings"].update(think=self.think, num_ctx=self.num_ctx, serial_calls=True,
                                  **({"model_defaults": dict(self.model_defaults)} if self.model_defaults else {}))
        return result


class OllamaBackend(OpenAICompatibleBackend):
    """Local-only Ollama native API backend; no key or paid fallback.

    The native API exposes thinking and context limits directly. Defaults disable
    thinking to preserve the output budget for structured auditing results;
    ``think`` is True for the model's default reasoning or one of THINK_LEVELS,
    and thinking tokens count against ``max_output_tokens``. Local API fees are
    zero; electricity, hardware, and elapsed time are not priced.

    Calls are serialized by default. ``parallel_requests`` admits that many
    calls at once for a server started with ``OLLAMA_NUM_PARALLEL`` slots; it
    changes scheduling only, never a request, so it is reported outside
    ``settings`` and does not enter any generation identity.
    """

    def __init__(
        self, model: str, base_url: str = "http://127.0.0.1:11434",
        *, think: bool = False, num_ctx: int = 16384,
        keep_alive: str = "10m", timeout: float = 600,
        parallel_requests: int = 1, **kwargs,
    ):
        if isinstance(model, str) and "cloud" in model.lower():
            raise ProviderError("The local backend does not allow cloud model tags.")
        if type(think) is not bool and think not in THINK_LEVELS:
            raise ProviderError(f"think must be a boolean or one of {', '.join(THINK_LEVELS)}.")
        self.think = think
        self.num_ctx = _integer("num_ctx", num_ctx)
        if not isinstance(keep_alive, str) or not re.fullmatch(r"(?:0|[0-9]+(?:\.[0-9]+)?(?:ms|s|m|h))", keep_alive):
            raise ProviderError("keep_alive must be 0 or a duration such as 10m.")
        self.keep_alive = keep_alive
        native_url = _endpoint(base_url, "/api/chat", local_only=True)
        if "api_key" in kwargs or "input_cost_per_million" in kwargs or "output_cost_per_million" in kwargs:
            raise ProviderError("Local Ollama uses no API key and has no per-token API fee.")
        super().__init__(model, base_url, api_key="", timeout=timeout,
                         input_cost_per_million=0, output_cost_per_million=0, **kwargs)
        self._url = native_url
        # A global HTTP_PROXY must not send local audit evidence elsewhere.
        self._opener = request.build_opener(request.ProxyHandler({}), _NoRedirect())
        self.parallel_requests = _integer("parallel_requests", parallel_requests)
        # A bounded semaphore of one is the previous serial lock.
        self._slots = threading.BoundedSemaphore(self.parallel_requests)
        self._in_flight = 0
        self._max_in_flight = 0
        if self.max_output_tokens >= self.num_ctx:
            raise ProviderError("max_output_tokens must be smaller than num_ctx.")

    def _body(self, messages: list[dict]) -> dict:
        return {
            "model": self.model, "messages": messages, "format": "json",
            "stream": False, "think": self.think, "keep_alive": self.keep_alive,
            "options": {"temperature": self.temperature, **self.sampling, "num_predict": self.max_output_tokens,
                        "num_ctx": self.num_ctx},
        }

    def _usage(self, response: dict) -> tuple[int | None, int | None]:
        return self._token(response.get("prompt_eval_count")), self._token(response.get("eval_count"))

    def _context_limit(self) -> int:
        # Reject conservatively instead of allowing Ollama to silently truncate
        # the evidence. The estimate carries a safety margin over the prompt
        # counts Ollama itself reports, so it still errs toward rejection.
        return self.num_ctx

    def _content(self, response: dict) -> str:
        if response.get("done_reason") == "length":
            raise OutputLimit("Local model response reached its output limit before it was complete.")
        if response.get("done") is not True:
            # Gemma 4 12B on R-Judge, 2026-10-28, ended its preparation here with
            # no output limit reached; Ollama's own reason is all there is to go on.
            raise ProviderError("Local model response is incomplete "
                                f"(done={response.get('done')!r}, done_reason={response.get('done_reason')!r}).")
        message = response.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ProviderError("Local model response has no assistant text content.")
        return message["content"]

    def complete(self, role: str, system: str, payload: dict) -> dict:
        with self._slots:
            with self._lock:
                self._in_flight += 1
                self._max_in_flight = max(self._max_in_flight, self._in_flight)
            try:
                return super().complete(role, system, payload)
            finally:
                with self._lock:
                    self._in_flight -= 1

    def stats(self) -> dict:
        result = super().stats()
        result["backend"] = "ollama"
        result["cost_usd"] = 0.0
        result["cost_is_estimated"] = False
        result["cost_scope"] = "Local API fees only; excludes hardware, electricity, and time."
        # serial_calls describes each audit's own call discipline (every chain
        # of calls is sequential) and is part of the generation identity;
        # run-level concurrency shapes no request and is reported separately.
        result["settings"].update(think=self.think, num_ctx=self.num_ctx, keep_alive=self.keep_alive, serial_calls=True)
        with self._lock:
            result["concurrency"] = {"parallel_requests": self.parallel_requests,
                                     "max_in_flight": self._max_in_flight}
        return result
