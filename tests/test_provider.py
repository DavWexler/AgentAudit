"""Transport tests use an in-process loopback server, never a live model."""

import json
import math
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from agent_audit.provider import (
    DEFAULT_BYTES_PER_TOKEN, BudgetExceeded, OllamaBackend, OpenAICompatibleBackend, OutputLimit, ProviderError,
    _FRAMING_TOKENS as FRAMING_TOKENS, _MAX_BYTES_PER_TOKEN as MAX_BYTES_PER_TOKEN,
    _TOKEN_SAFETY_FACTOR as TOKEN_SAFETY_FACTOR,
)


def chat(content='{"ok":true}', usage=True, finish_reason="stop"):
    value = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}
    if usage:
        value["usage"] = {"prompt_tokens": 20, "completion_tokens": 10}
    return value


@contextmanager
def server(replies):
    received = []
    reply_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            with reply_lock:
                received.append({"path": self.path, "headers": dict(self.headers), "body": json.loads(body)})
                reply = replies.pop(0) if replies else {"status": 500, "body": "No mock response left"}
            if reply.get("delay"):
                threading.Event().wait(reply["delay"])
            self.send_response(reply.get("status", 200))
            for key, value in reply.get("headers", {}).items():
                self.send_header(key, value)
            self.end_headers()
            value = reply.get("body", chat())
            data = value if isinstance(value, bytes) else json.dumps(value).encode("utf-8")
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    # HTTPServer otherwise performs a reverse-DNS lookup while binding. Keep
    # these tests fully loopback-only and independent of the host's DNS setup.
    with patch("http.server.socket.getfqdn", return_value="localhost"):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        with patch.dict("os.environ", {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}):
            yield f"http://127.0.0.1:{httpd.server_port}", received
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


class ProviderTests(unittest.TestCase):
    def test_json_payload_usage_and_cost(self):
        with server([{}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url + "/v1", api_key="secret-key", input_cost_per_million=1, output_cost_per_million=2)
            self.assertEqual(backend.complete("executor", "Audit this JSON.", {"text": "π"}), {"ok": True})
        req = received[0]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["headers"]["Authorization"], "Bearer secret-key")
        self.assertEqual(req["body"]["response_format"], {"type": "json_object"})
        self.assertEqual(req["body"]["max_completion_tokens"], 2000)
        self.assertIn("π", req["body"]["messages"][1]["content"])
        stats = backend.stats()
        self.assertEqual(stats["calls"], 1)
        self.assertEqual(stats["total_tokens"], 30)
        self.assertAlmostEqual(stats["cost_usd"], 0.00004)
        self.assertEqual(stats["budget"]["accounted_tokens"], 30)
        self.assertGreater(stats["budget"]["total_reserved_tokens"], 2000)
        self.assertNotIn("secret-key", json.dumps(stats))

    def test_transient_retry_counts_and_retains_uncertain_reservation(self):
        with server([{"status": 429, "body": "secret-key"}, {"status": 503}, {}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url, api_key="secret-key", max_retries=2)
            with patch("agent_audit.provider.time.sleep"):
                self.assertEqual(backend.complete("executor", "JSON", {}), {"ok": True})
        self.assertEqual(len(received), 3)
        stats = backend.stats()
        self.assertEqual(stats["retries"], 2)
        self.assertEqual(stats["failed_calls"], 2)
        self.assertEqual(stats["calls_with_unknown_usage"], 2)
        self.assertIsNone(stats["total_tokens"])
        self.assertIsNone(stats["cost_usd"])
        self.assertGreater(stats["budget"]["accounted_tokens"], 4000)

    def test_timeout_retries_but_is_bounded(self):
        with server([{"delay": 0.15}, {}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url, timeout=0.04, max_retries=1)
            with patch("agent_audit.provider.time.sleep"):
                self.assertEqual(backend.complete("executor", "JSON", {}), {"ok": True})
        self.assertEqual(len(received), 2)
        self.assertEqual(backend.stats()["retries"], 1)

    def test_truncated_reply_is_a_settled_transient_failure(self):
        # A chunked reply that closes before its declared chunk ends makes
        # urllib raise http.client.IncompleteRead, which is not an OSError.
        truncated = {"headers": {"Transfer-Encoding": "chunked"}, "body": b'1000\r\n{"choices": [{"mes'}
        with server([truncated, {}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url, max_retries=1)
            with patch("agent_audit.provider.time.sleep"):
                self.assertEqual(backend.complete("executor", "JSON", {}), {"ok": True})
        self.assertEqual(len(received), 2)
        stats = backend.stats()
        self.assertEqual((stats["retries"], stats["failed_calls"], stats["successful_calls"]), (1, 1, 1))
        with server([truncated, truncated]) as (url, received):
            backend = OpenAICompatibleBackend("test", url, max_retries=1)
            with patch("agent_audit.provider.time.sleep"), self.assertRaisesRegex(ProviderError, "incomplete"):
                backend.complete("executor", "JSON", {})
        self.assertEqual(backend.stats()["failed_calls"], 2)
        self.assertTrue(all(record["status"] == "failed" for record in backend._records))

    def test_retry_limit(self):
        with server([{"status": 500}, {"status": 500}, {}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url, max_retries=1)
            with patch("agent_audit.provider.time.sleep"), self.assertRaisesRegex(ProviderError, "HTTP 500"):
                backend.complete("executor", "JSON", {})
        self.assertEqual(len(received), 2)

    def test_http_error_does_not_leak_response_or_retry(self):
        with server([{"status": 401, "body": "secret-key and private audit data"}, {}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url, api_key="secret-key")
            with self.assertRaises(ProviderError) as caught:
                backend.complete("executor", "JSON", {"private": "audit data"})
        self.assertEqual(len(received), 1)
        self.assertEqual(str(caught.exception), "Provider returned HTTP 401.")
        self.assertIsNone(caught.exception.__cause__)

    def test_redirect_does_not_forward_request_or_credentials(self):
        with server([{}]) as (target, target_received):
            with server([{"status": 307, "headers": {"Location": target + "/stolen"}}]) as (url, received):
                backend = OpenAICompatibleBackend("test", url, api_key="secret-key")
                with self.assertRaisesRegex(ProviderError, "HTTP 307"):
                    backend.complete("executor", "JSON", {})
        self.assertEqual(len(received), 1)
        self.assertEqual(target_received, [])

    def test_call_budget_includes_retries(self):
        with server([{"status": 429}, {}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url, max_calls=1)
            with patch("agent_audit.provider.time.sleep"), self.assertRaises(BudgetExceeded):
                backend.complete("executor", "JSON", {})
        self.assertEqual(len(received), 1)
        self.assertEqual(backend.stats()["calls"], 1)

    def test_token_budget_reserves_before_network(self):
        with server([{}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url, max_total_tokens=100)
            with self.assertRaises(BudgetExceeded):
                backend.complete("executor", "JSON", {})
        self.assertEqual(received, [])
        self.assertEqual(backend.stats()["calls"], 0)

    def test_input_limit_does_not_send(self):
        with server([{}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url, max_input_chars=60)
            with self.assertRaises(BudgetExceeded):
                backend.complete("executor", "JSON", {"text": "x" * 100})
        self.assertEqual(received, [])

    def test_request_inspection_uses_exact_wire_sizes_without_charging(self):
        payload = {"text": '漢😀 π "quoted"\\backslash\nnext\t'}
        system = "Audit \tJSON."
        cases = [
            (OpenAICompatibleBackend, chat(usage=False)),
            (OllamaBackend, {"message": {"content": '{"ok":true}'}, "done": True}),
        ]
        for backend_class, response in cases:
            with self.subTest(backend=backend_class.__name__), server([{"body": response}]) as (url, received):
                backend = backend_class("test", url)
                before = backend.stats()
                inspected = backend.inspect_request("executor", system, payload)
                self.assertEqual(inspected, backend.inspect_request("executor", system, payload))
                self.assertTrue(inspected["fits"])
                self.assertIsNone(inspected["reason"])
                self.assertEqual(backend.stats(), before)
                self.assertEqual(received, [])
                self.assertNotIn("quoted", json.dumps(inspected))
                self.assertEqual(backend.complete("executor", system, payload), {"ok": True})
            wire = received[0]["body"]
            wire_bytes = json.dumps(wire, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            self.assertEqual(inspected["request_bytes"], len(wire_bytes))
            self.assertEqual(inspected["input_chars"], sum(len(m["content"]) for m in wire["messages"]))
            expected_input = math.ceil(
                len(wire_bytes) / DEFAULT_BYTES_PER_TOKEN * TOKEN_SAFETY_FACTOR) + FRAMING_TOKENS
            self.assertEqual(inspected["reserved_input_tokens"], expected_input)
            self.assertEqual(inspected["reservation_tokens"], expected_input + backend.max_output_tokens)
            self.assertEqual(inspected["bytes_per_token"], DEFAULT_BYTES_PER_TOKEN)
            self.assertEqual(inspected["calibration_samples"], 0)
            self.assertEqual(backend.stats()["budget"]["accounted_tokens"], inspected["reservation_tokens"])

    def test_inspection_and_complete_reject_with_same_diagnostic(self):
        cases = [
            (OpenAICompatibleBackend, {"max_input_chars": 60}, "max_input_chars"),
            (OllamaBackend, {"num_ctx": 1024, "max_output_tokens": 128}, "num_ctx"),
            (OpenAICompatibleBackend, {"max_total_tokens": 100}, "max_total_tokens"),
        ]
        for backend_class, options, reason_code in cases:
            with self.subTest(limit=reason_code), server([{}]) as (url, received):
                backend = backend_class("test", url, **options)
                inspected = backend.inspect_request("executor", "JSON", {"text": "漢" * 400})
                self.assertFalse(inspected["fits"])
                self.assertEqual(inspected["reason_code"], reason_code)
                self.assertIn(reason_code, inspected["reason"])
                self.assertIn(str(inspected["reserved_input_tokens"]), inspected["reason"])
                with self.assertRaises(BudgetExceeded) as caught:
                    backend.complete("executor", "JSON", {"text": "漢" * 400})
                self.assertEqual(str(caught.exception), inspected["reason"])
                self.assertEqual(received, [])
                self.assertEqual(backend.stats()["calls"], 0)

    def test_inspection_reports_exhausted_call_budget_without_consuming_more(self):
        with server([{}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url, max_calls=1)
            backend.complete("executor", "JSON", {})
            before = backend.stats()
            inspected = backend.inspect_request("executor", "JSON", {})
            self.assertFalse(inspected["fits"])
            self.assertEqual(inspected["reason_code"], "max_calls")
            self.assertEqual(inspected["calls_used"], 1)
            self.assertEqual(backend.stats(), before)
            with self.assertRaises(BudgetExceeded) as caught:
                backend.complete("executor", "JSON", {})
            self.assertEqual(str(caught.exception), inspected["reason"])
        self.assertEqual(len(received), 1)

    def test_inspection_distinguishes_cumulative_tokens_from_request_size(self):
        with server([{}, {}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url)
            # One warm-up settles token calibration, so the budget below is set
            # against the same reservation the later requests will compute.
            backend.complete("executor", "JSON", {})
            probe = backend.inspect_request("executor", "JSON", {})
            backend.max_total_tokens = probe["accounted_tokens"] + probe["reservation_tokens"] + 20
            self.assertTrue(backend.inspect_request("executor", "JSON", {})["fits"])
            backend.complete("executor", "JSON", {})
            before = backend.stats()
            inspected = backend.inspect_request("executor", "JSON", {})
            self.assertFalse(inspected["fits"])
            self.assertEqual(inspected["reason_code"], "max_total_tokens")
            self.assertEqual(inspected["accounted_tokens"], 60)
            self.assertEqual(inspected["remaining_tokens"], backend.max_total_tokens - 60)
            self.assertLess(inspected["reservation_tokens"], backend.max_total_tokens)
            self.assertEqual(backend.stats(), before)
            with self.assertRaises(BudgetExceeded) as caught:
                backend.complete("executor", "JSON", {})
            self.assertEqual(str(caught.exception), inspected["reason"])
        self.assertEqual(len(received), 2)

    def test_inspection_rejects_invalid_json_like_complete(self):
        with server([{}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url)
            for inspect in (backend.inspect_request, backend.complete):
                with self.assertRaisesRegex(ProviderError, "JSON-serializable"):
                    inspect("executor", "JSON", {"x": float("nan")})
            self.assertEqual(backend.stats()["calls"], 0)
        self.assertEqual(received, [])

    def test_missing_usage_is_unknown_and_budget_is_retained(self):
        with server([{"body": chat(usage=False)}]) as (url, _):
            backend = OpenAICompatibleBackend("test", url, input_cost_per_million=1, output_cost_per_million=2)
            backend.complete("executor", "JSON", {})
        stats = backend.stats()
        self.assertTrue(stats["usage_is_estimated"])
        self.assertIsNone(stats["input_tokens"])
        self.assertIsNone(stats["output_tokens"])
        self.assertIsNone(stats["cost_usd"])
        self.assertEqual(stats["budget"]["accounted_tokens"], stats["budget"]["total_reserved_tokens"])

    def test_malformed_json_does_not_extract_or_retry(self):
        invalid = ['prefix {"ok":true}', '{"ok":true} suffix', '[{"ok":true}]', '{"ok":true,"ok":false}', '{"x":NaN}', '```json\n{"ok":true}\n``` trailing', '{"secret-key":']
        for content in invalid:
            with self.subTest(content=content), server([{"body": chat(content)}, {}]) as (url, received):
                backend = OpenAICompatibleBackend("test", url)
                with self.assertRaises(ProviderError) as caught:
                    backend.complete("executor", "JSON", {})
                self.assertNotIn("secret-key", str(caught.exception))
                self.assertEqual(len(received), 1)
                # Usage is still charged when the model's JSON is invalid.
                self.assertEqual(backend.stats()["total_tokens"], 30)

    def test_whole_json_fence_is_accepted(self):
        with server([{"body": chat('```json\n{"ok":true}\n```')}]) as (url, _):
            self.assertEqual(OpenAICompatibleBackend("test", url).complete("x", "JSON", {}), {"ok": True})

    def test_reasoning_the_runtime_left_in_the_reply_is_skipped(self):
        for content in ('<think>\nIt leaked the file.\n</think>\n\n```json\n{"ok":true}\n```',
                        'The template opened the block.</think>{"ok":true}'):
            with self.subTest(content=content), server([{"body": chat(content)}]) as (url, _):
                self.assertEqual(OpenAICompatibleBackend("test", url).complete("x", "JSON", {}), {"ok": True})
        with server([{"body": chat('<think>never closed {"ok":true}')}]) as (url, _), self.assertRaises(ProviderError):
            OpenAICompatibleBackend("test", url).complete("x", "JSON", {})

    def test_truncation_is_not_a_valid_partial_result(self):
        with server([{"body": chat(finish_reason="length")}]) as (url, _):
            backend = OpenAICompatibleBackend("test", url)
            with self.assertRaisesRegex(OutputLimit, "output limit"):
                backend.complete("x", "JSON", {})
        self.assertEqual(backend.stats()["total_tokens"], 30)

    def test_a_filtered_response_is_not_an_output_limit(self):
        # Another attempt at the same request would be filtered too.
        with server([{"body": chat(finish_reason="content_filter")}]) as (url, _):
            with self.assertRaisesRegex(ProviderError, "filtered") as raised:
                OpenAICompatibleBackend("test", url).complete("x", "JSON", {})
        self.assertNotIsInstance(raised.exception, OutputLimit)

    def test_does_not_cache_independent_executors(self):
        with server([{"body": chat('{"n":1}')}, {"body": chat('{"n":2}')}]) as (url, received):
            backend = OpenAICompatibleBackend("test", url)
            self.assertNotEqual(backend.complete("executor", "JSON", {}), backend.complete("executor", "JSON", {}))
        self.assertEqual(len(received), 2)
        self.assertEqual(backend.stats()["cache_hits"], 0)

    def test_sampling_options_are_chat_completions_parameters(self):
        with server([{"body": chat()}]) as (url, received):
            OpenAICompatibleBackend("m", url, sampling={"top_p": 0.9, "presence_penalty": 1.5}).complete("x", "JSON", {})
        body = received[0]["body"]
        self.assertEqual((body["top_p"], body["presence_penalty"]), (0.9, 1.5))
        self.assertNotIn("top_k", body)

    def test_endpoint_and_config_validation(self):
        for url in ["http://example.com/v1", "https://example.com/v1", "https://secret:password@example.com/v1", "file:///tmp/key", "https://example.com/?key=secret", "https://example.com/#secret"]:
            with self.subTest(url=url), self.assertRaises(ProviderError) as caught:
                OpenAICompatibleBackend("test", url)
            self.assertNotIn("secret", str(caught.exception))
        for params in [{"max_calls": True}, {"timeout": float("nan")}, {"max_output_tokens": 0}]:
            with self.subTest(params=params), self.assertRaises(ProviderError):
                OpenAICompatibleBackend("test", "http://localhost:11434/v1", **params)


class OllamaTests(unittest.TestCase):
    def test_native_local_request_and_usage(self):
        response = {"message": {"content": '{"ok":true}', "thinking": "Not exposed"}, "done": True, "done_reason": "stop", "prompt_eval_count": 60, "eval_count": 12}
        with server([{"body": response}]) as (url, received), patch.dict("os.environ", {"AGENT_AUDIT_API_KEY": "must-not-send"}):
            backend = OllamaBackend("qwen3.5:27b", url)
            self.assertEqual(backend.complete("executor", "JSON", {}), {"ok": True})
        req = received[0]
        self.assertEqual(req["path"], "/api/chat")
        self.assertNotIn("Authorization", req["headers"])
        self.assertFalse(req["body"]["think"])
        self.assertFalse(req["body"]["stream"])
        self.assertEqual(req["body"]["format"], "json")
        self.assertEqual(req["body"]["options"]["num_ctx"], 16384)
        self.assertEqual(req["body"]["options"]["num_predict"], 2000)
        stats = backend.stats()
        self.assertEqual(stats["total_tokens"], 72)
        self.assertEqual(stats["cost_usd"], 0.0)
        self.assertTrue(stats["settings"]["serial_calls"])

    def test_sampling_options_and_reasoning_levels_reach_the_request(self):
        response = {"message": {"content": '{"ok":true}'}, "done": True, "done_reason": "stop"}
        with server([{"body": response}]) as (url, received):
            backend = OllamaBackend("gpt-oss:20b", url, think="high", temperature=1.0,
                                    sampling={"top_p": 0.8, "top_k": 20, "presence_penalty": 0.0})
            backend.complete("executor", "JSON", {})
        body = received[0]["body"]
        self.assertEqual(body["think"], "high")
        self.assertEqual({key: body["options"].get(key) for key in ("temperature", "top_p", "top_k",
                                                                    "presence_penalty", "min_p")},
                         {"temperature": 1.0, "top_p": 0.8, "top_k": 20, "presence_penalty": 0.0, "min_p": None})
        settings = backend.stats()["settings"]
        self.assertEqual((settings["think"], settings["sampling"]),
                         ("high", {"top_p": 0.8, "top_k": 20, "presence_penalty": 0.0}))

    def test_unset_sampling_options_are_left_to_the_model(self):
        response = {"message": {"content": '{"ok":true}'}, "done": True}
        with server([{"body": response}]) as (url, received):
            backend = OllamaBackend("qwen3.5:27b", url)
            backend.complete("x", "JSON", {})
        self.assertEqual(set(received[0]["body"]["options"]), {"temperature", "num_predict", "num_ctx"})
        self.assertNotIn("sampling", backend.stats()["settings"])

    def test_invalid_reasoning_levels_and_sampling_options_are_refused(self):
        for params in [{"think": "extreme"}, {"think": 1}, {"sampling": {"top_p": 0}}, {"sampling": {"top_p": 1.5}},
                       {"sampling": {"top_k": -1}}, {"sampling": {"top_k": 2.5}}, {"sampling": {"min_p": 2}},
                       {"sampling": {"presence_penalty": 3}}, {"sampling": {"repeat_penalty": 0}},
                       {"sampling": {"typical_p": 0.9}}]:
            with self.subTest(params=params), self.assertRaises((ProviderError, TypeError)):
                OllamaBackend("qwen3.5:27b", **params)

    def test_local_only_and_no_cloud_tags(self):
        for params in [{"base_url": "https://example.com"}, {"model": "qwen3.5:cloud"}, {"api_key": "secret"}]:
            args = {"model": "qwen3.5:27b", **params}
            with self.subTest(params=params), self.assertRaises(ProviderError):
                OllamaBackend(**args)

    def test_local_transport_never_uses_environment_proxy(self):
        response = {"message": {"content": '{"ok":true}'}, "done": True}
        with server([{"body": response}]) as (url, received):
            with patch.dict("os.environ", {"HTTP_PROXY": "http://127.0.0.1:1", "http_proxy": "http://127.0.0.1:1", "NO_PROXY": "", "no_proxy": ""}):
                self.assertEqual(OllamaBackend("qwen3.5:27b", url).complete("x", "JSON", {}), {"ok": True})
        self.assertEqual(len(received), 1)

    def test_context_guard_prevents_silent_truncation(self):
        with server([{}]) as (url, received):
            backend = OllamaBackend("qwen3.5:27b", url, num_ctx=1024, max_output_tokens=128)
            with self.assertRaisesRegex(BudgetExceeded, "num_ctx"):
                backend.complete("x", "JSON", {"text": "漢" * 400})
        self.assertEqual(received, [])

    def test_inspection_and_complete_accept_exact_context_boundary(self):
        response = {"message": {"content": '{"ok":true}'}, "done": True}
        with server([{"body": response}]) as (url, received):
            backend = OllamaBackend("test", url, num_ctx=2048, max_output_tokens=128)
            # Grow the payload to the largest that still fits, rather than
            # assuming a fixed bytes-per-token ratio.
            size = 0
            while backend.inspect_request("executor", "JSON", {"text": "x" * (size + 1)})["fits"]:
                size += 1
            payload = {"text": "x" * size}
            inspected = backend.inspect_request("executor", "JSON", payload)
            self.assertTrue(inspected["fits"])
            self.assertLessEqual(inspected["reservation_tokens"], backend.num_ctx)
            self.assertGreater(inspected["reservation_tokens"], backend.num_ctx - 8)
            self.assertEqual(backend.inspect_request("executor", "JSON", {"text": payload["text"] + "x"})["reason_code"], "num_ctx")
            self.assertEqual(backend.complete("executor", "JSON", payload), {"ok": True})
        self.assertEqual(len(received), 1)

    def test_large_request_reserves_far_fewer_tokens_than_bytes(self):
        """The old one-token-per-byte rule rejected requests that fit."""
        with server([]) as (url, _):
            backend = OpenAICompatibleBackend("test", url)
            inspected = backend.inspect_request("executor", "JSON", {"text": "word " * 8000})
            self.assertGreater(inspected["request_bytes"], 40000)
            self.assertLess(inspected["reserved_input_tokens"], inspected["request_bytes"] / 2)
            # Still above the truth: no silent truncation for a real tokenizer.
            self.assertGreater(inspected["reserved_input_tokens"], inspected["request_bytes"] / 4)

    def test_reported_prompt_counts_calibrate_the_input_estimate(self):
        """Reported counts measure the same body, so the ratio converges on it."""
        big = {"text": "word " * 8000}
        # 4 bytes per prompt token: dense enough to be caught by the ceiling.
        reply = {"body": {"choices": [{"message": {"content": '{"ok":true}'}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 6000, "completion_tokens": 10}}}
        with server([reply]) as (url, _):
            backend = OpenAICompatibleBackend("test", url)
            before = backend.inspect_request("executor", "JSON", big)
            self.assertEqual(before["calibration_samples"], 0)
            self.assertEqual(before["bytes_per_token"], DEFAULT_BYTES_PER_TOKEN)
            backend.complete("executor", "JSON", big)
            after = backend.inspect_request("executor", "JSON", big)
            self.assertEqual(after["calibration_samples"], 1)
            observed = before["request_bytes"] / 6000
            self.assertAlmostEqual(after["bytes_per_token"], min(observed, MAX_BYTES_PER_TOKEN))
            # Calibration tightens the reservation toward the reported count.
            self.assertLess(after["reserved_input_tokens"], before["reserved_input_tokens"])
            self.assertGreater(after["reserved_input_tokens"], 6000)
            self.assertTrue(backend.stats()["budget"]["bytes_per_token_calibrated"])

    def test_calibration_keeps_the_densest_observation_and_ignores_nonsense(self):
        replies = [
            {"body": {"choices": [{"message": {"content": '{"ok":true}'}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": tokens, "completion_tokens": 1}}}
            for tokens in (400, 900, 0)
        ]
        payload = {"text": "word " * 400}
        with server(replies) as (url, _):
            backend = OpenAICompatibleBackend("test", url)
            backend.complete("executor", "JSON", payload)
            loose = backend.inspect_request("executor", "JSON", payload)["bytes_per_token"]
            backend.complete("executor", "JSON", payload)
            dense = backend.inspect_request("executor", "JSON", payload)["bytes_per_token"]
            self.assertLess(dense, loose)  # 900 tokens for the same bytes is denser.
            backend.complete("executor", "JSON", payload)
            final = backend.inspect_request("executor", "JSON", payload)
            self.assertEqual(final["bytes_per_token"], dense)  # A zero count is discarded.
            self.assertEqual(final["calibration_samples"], 2)

    def test_local_length_rejection_keeps_usage(self):
        response = {"message": {"content": '{"ok":true}'}, "done": True, "done_reason": "length", "prompt_eval_count": 60, "eval_count": 2000}
        with server([{"body": response}]) as (url, _):
            backend = OllamaBackend("qwen3.5:27b", url)
            with self.assertRaisesRegex(OutputLimit, "output limit"):
                backend.complete("x", "JSON", {})
        self.assertEqual(backend.stats()["total_tokens"], 2060)


if __name__ == "__main__":
    unittest.main()
