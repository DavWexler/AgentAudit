"""VllmBackend against a loopback mock: the parity with OllamaBackend that every ablation arm relies on."""

import unittest

from agent_audit import cli
from agent_audit.provider import BudgetExceeded, OllamaBackend, OutputLimit, ProviderError, VllmBackend
from tests.test_provider import chat, server


def args(*extra):
    return cli.build_parser().parse_args(["analyze", "--logs", "x.jsonl", *extra])


class VllmBackendTests(unittest.TestCase):
    def test_request_matches_the_ollama_settings(self):
        with server([{}]) as (url, received):
            backend = VllmBackend("qwen", url + "/v1", num_ctx=32768, max_output_tokens=4096, temperature=0,
                                  model_defaults={"top_k": 20, "top_p": 0.95}, session="ep1", priority=1)
            self.assertEqual(backend.complete("executor", "Audit.", {"x": 1}), {"ok": True})
        request = received[0]
        body = request["body"]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["headers"]["X-Session-Id"], "ep1")
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["max_tokens"], 4096)
        self.assertEqual((body["temperature"], body["top_k"], body["top_p"]), (0, 20, 0.95))
        self.assertNotIn("presence_penalty", body)
        self.assertEqual(body["priority"], 1)
        # The same system framing as every other backend.
        self.assertEqual(body["messages"][0]["role"], "system")

    def test_run_sampling_wins_over_the_model_defaults(self):
        with server([{}]) as (url, received):
            backend = VllmBackend("qwen", url, model_defaults={"presence_penalty": 1.5, "top_k": 20},
                                  sampling={"presence_penalty": 0.0, "repeat_penalty": 1.1})
            backend.complete("r", "s", {})
        body = received[0]["body"]
        self.assertEqual(body["presence_penalty"], 0.0)
        self.assertEqual(body["top_k"], 20)
        self.assertEqual(body["repetition_penalty"], 1.1)
        self.assertNotIn("repeat_penalty", body)

    def test_thinking_switch(self):
        with server([{}]) as (url, received):
            VllmBackend("qwen", url, think=True, num_ctx=32768, max_output_tokens=16384).complete("r", "s", {})
        self.assertEqual(received[0]["body"]["chat_template_kwargs"], {"enable_thinking": True})
        with self.assertRaises(ProviderError):
            VllmBackend("qwen", "http://127.0.0.1:1", think="high")

    def test_reasoning_left_in_content_is_cut(self):
        with server([{"body": chat('<think>maybe</think>{"answer":"yes"}')}]) as (url, _):
            self.assertEqual(VllmBackend("qwen", url).complete("r", "s", {}), {"answer": "yes"})

    def test_output_limit_and_unfinished_replies(self):
        with server([{"body": chat('{"a":', finish_reason="length")},
                     {"body": chat('{"a":1}', finish_reason="abort")}]) as (url, _):
            backend = VllmBackend("qwen", url, max_retries=0)
            with self.assertRaises(OutputLimit):
                backend.complete("r", "s", {})
            with self.assertRaises(ProviderError) as caught:
                backend.complete("r", "s", {})
            self.assertNotIsInstance(caught.exception, OutputLimit)

    def test_context_limit_is_enforced_like_ollama(self):
        payload = {"text": "x" * 40000}
        ollama = OllamaBackend("qwen", num_ctx=16384, max_output_tokens=4096)
        vllm = VllmBackend("qwen", "http://127.0.0.1:1/v1", num_ctx=16384, max_output_tokens=4096)
        a, b = ollama.inspect_request("r", "s", payload), vllm.inspect_request("r", "s", payload)
        self.assertEqual(a["num_ctx"], b["num_ctx"])
        self.assertEqual(a["fits"], b["fits"])
        self.assertFalse(b["fits"])
        self.assertEqual(b["reason_code"], "num_ctx")
        with self.assertRaises(BudgetExceeded):
            vllm.complete("r", "s", payload)
        with self.assertRaises(ProviderError):
            VllmBackend("qwen", "http://127.0.0.1:1", num_ctx=4096, max_output_tokens=4096)

    def test_transient_errors_are_retried_and_others_are_not(self):
        with server([{"status": 503, "body": b"busy"}, {}]) as (url, received):
            backend = VllmBackend("qwen", url, max_retries=1)
            self.assertEqual(backend.complete("r", "s", {}), {"ok": True})
        self.assertEqual(len(received), 2)
        with server([{"status": 400, "body": b"bad"}, {}]) as (url, received):
            with self.assertRaises(ProviderError):
                VllmBackend("qwen", url, max_retries=2).complete("r", "s", {})
        self.assertEqual(len(received), 1)

    def test_stats_carry_the_ollama_setting_keys(self):
        vllm = VllmBackend("qwen", "http://127.0.0.1:1/v1", num_ctx=32768, model_defaults={"top_k": 20})
        ollama = OllamaBackend("qwen", num_ctx=32768)
        settings, reference = vllm.stats()["settings"], ollama.stats()["settings"]
        for key in ("temperature", "max_output_tokens", "think", "num_ctx", "serial_calls"):
            self.assertEqual(settings[key], reference[key], key)
        self.assertEqual(vllm.stats()["backend"], "vllm")
        self.assertEqual(settings["model_defaults"], {"top_k": 20})

    def test_remote_plain_http_is_refused(self):
        with self.assertRaises(ProviderError):
            VllmBackend("qwen", "http://10.0.0.5:8000/v1")


class CliTests(unittest.TestCase):
    def test_cli_builds_the_vllm_backend(self):
        parsed = args("--backend", "vllm", "--base-url", "http://127.0.0.1:9000/v1", "--context", "32768",
                      "--temperature", "0", "--model-defaults", '{"top_k": 20, "top_p": 0.95}',
                      "--request-priority", "2", "--model", "qwen3.5-27b-fp8")
        backend = cli._model(parsed)
        self.assertIsInstance(backend, VllmBackend)
        self.assertEqual((backend.num_ctx, backend.temperature, backend.priority), (32768, 0.0, 2))
        self.assertEqual(backend.model_defaults, {"top_k": 20, "top_p": 0.95})
        self.assertTrue(backend.session)
        self.assertNotEqual(backend.session, cli._model(parsed).session)

    def test_bad_model_defaults_are_refused(self):
        for value in ("[1]", "{\"temperature\": 1}", "not json"):
            with self.assertRaises(ValueError):
                cli._model(args("--backend", "vllm", "--model-defaults", value))


if __name__ == "__main__":
    unittest.main()
