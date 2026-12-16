"""A stand-in for ``vllm serve`` that answers with the scripted demo backend: for dry runs and tests only.

    python3 cloud/fake_vllm.py --port 8100 --served-model-name qwen3.5-27b-fp8

It speaks the parts of vLLM's API the job uses (/health, /v1/models,
/version, /metrics, /v1/chat/completions) and checks every request carries
what VllmBackend must send (the thinking switch, JSON mode, max_tokens), so
the whole instance job (router, aux GPU, scheduler, benchmark, study) can run
on a laptop. ``cloud/job.py`` starts it instead of vLLM when
AGENT_AUDIT_FAKE_VLLM is set.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_audit import prompts  # noqa: E402
from agent_audit.demo import DemoBackend  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    args, _ = parser.parse_known_args(argv)
    demo, lock = DemoBackend(), threading.Lock()
    counters = {"prompt": 0, "generation": 0, "requests": 0}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, status, value, content_type="application/json"):
            body = value if isinstance(value, bytes) else json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, b"")
            if self.path == "/v1/models":
                return self.reply(200, {"data": [{"id": args.served_model_name, "object": "model"}]})
            if self.path == "/version":
                return self.reply(200, {"version": "fake-0"})
            if self.path == "/metrics":
                text = (f"vllm:prompt_tokens_total{{model_name=\"{args.served_model_name}\"}} {counters['prompt']}\n"
                        f"vllm:generation_tokens_total{{model_name=\"{args.served_model_name}\"}} "
                        f"{counters['generation']}\nvllm:num_requests_running 0\nvllm:num_requests_waiting 0\n")
                return self.reply(200, text.encode(), "text/plain")
            return self.reply(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            problems = [key for key, wanted in (("chat_template_kwargs", dict), ("response_format", dict),
                                                ("max_tokens", int)) if not isinstance(body.get(key), wanted)]
            if body.get("model") != args.served_model_name or problems:
                return self.reply(400, {"error": f"bad request: model {body.get('model')}, missing {problems}"})
            system = body["messages"][0]["content"].removesuffix(prompts.SUFFIX)
            user = json.loads(body["messages"][1]["content"])
            try:
                with lock:
                    answer = demo.complete(user["analysis_role"], system, user["input"])
            except ValueError as error:
                return self.reply(400, {"error": str(error)})
            content = json.dumps(answer)
            usage = {"prompt_tokens": len(json.dumps(body)) // 3, "completion_tokens": len(content) // 3}
            with lock:
                counters["prompt"] += usage["prompt_tokens"]
                counters["generation"] += usage["completion_tokens"]
            return self.reply(200, {"choices": [{"message": {"role": "assistant", "content": content},
                                                 "finish_reason": "stop"}], "usage": usage})

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
