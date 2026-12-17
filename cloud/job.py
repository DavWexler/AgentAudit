"""The work on one cloud instance: one dataset's benchmark, its judge, and every ablation arm.

    python3 cloud/job.py serve  --job /workspace/job.json   # vLLM per GPU + the router, kept alive
    python3 cloud/job.py work   --job /workspace/job.json   # the benchmark and the study, to the end
    python3 cloud/job.py status --job /workspace/job.json   # progress as JSON (the launcher reads it)

``cloud/start.sh`` runs ``serve`` and ``work`` each under a restart loop.
Everything is written under ``run`` (job.json), laid out as on the Mac:

    <run>/benchmark/<dataset>/...           agent_audit benchmark --output <run>/benchmark
    <run>/ablations/arms/<arm>/<dataset>/   Ablations/ablate.py run --root <run>/ablations
    <run>/logs/                             servers, router, work, metrics.jsonl, DONE / FAILED

``work`` starts the benchmark (every episode at once, then the judge) and the
whole study (every arm at once, the baseline's requests first; arms wait for
the baseline episodes they build on) side by side, restarting either after a
crash (both resume), and walks the aux GPU through the models of the arms
that need another one. It samples every server's /metrics each minute.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
AGENT_AUDIT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(AGENT_AUDIT))

import config  # noqa: E402

PY = sys.executable
RESTARTS = 20
# Seconds between the work loop's checks (shorter in tests).
TICK = float(os.environ.get("AGENT_AUDIT_JOB_TICK", "10"))


def say(log: Path, message: str) -> None:
    line = f"{datetime.now():%m-%d %H:%M:%S} {message}"
    print(line, file=sys.stderr, flush=True)
    with (log / "job.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def load(path: Path) -> dict:
    job = json.loads(path.read_text(encoding="utf-8"))
    job["run"], job["path"] = Path(job["run"]), str(path)
    return job


def up(url: str, path: str = "/health") -> bool:
    try:
        with urlopen(url + path, timeout=5) as response:
            return response.status == 200
    except OSError:
        return False


def served(url: str) -> set[str]:
    try:
        with urlopen(url + "/v1/models", timeout=5) as response:
            return {item["id"] for item in json.loads(response.read())["data"]}
    except (OSError, ValueError, KeyError):
        return set()


# ---- serve ------------------------------------------------------------------

def vllm_command(model: str, port: int, args: list[str]) -> list[str]:
    if os.environ.get("AGENT_AUDIT_FAKE_VLLM"):
        # Dry runs and tests: the demo backend behind vLLM's API (cloud/fake_vllm.py).
        return [PY, str(HERE / "fake_vllm.py"), "--served-model-name", model, "--port", str(port)]
    revision = config.MODEL_REVISIONS[model]
    return ["vllm", "serve", config.MODELS[model], "--revision", revision, "--tokenizer-revision", revision,
            "--served-model-name", model, "--host", "127.0.0.1", "--port", str(port), *args]


def start_server(job: dict, gpu: int, model: str, port: int, args: list[str]) -> subprocess.Popen:
    log = job["run"] / "logs" / f"vllm-gpu{gpu}.log"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    stream = log.open("a", encoding="utf-8")
    stream.write(f"\n==== {datetime.now():%F %T} {model} on GPU {gpu}, port {port}\n")
    stream.flush()
    return subprocess.Popen(vllm_command(model, port, args), env=env, stdout=stream, stderr=subprocess.STDOUT,
                            start_new_session=True)


def stop(process: subprocess.Popen | None, seconds: float = 60) -> None:
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def drop_speculative(job: dict) -> bool:
    """Take --speculative-config out of the job (in memory and in job.json, so work records it); False if absent."""
    def strip(args: list[str]) -> list[str]:
        out, skip = [], False
        for arg in args:
            if skip:
                skip = False
            elif arg == "--speculative-config":
                skip = True
            else:
                out.append(arg)
        return out
    if "--speculative-config" not in job["vllm_args"]:
        return False
    job["vllm_args"], job["aux_vllm_args"] = strip(job["vllm_args"]), strip(job.get("aux_vllm_args", []))
    job["speculative_dropped"] = datetime.now(timezone.utc).isoformat()
    if job.get("path"):
        saved = json.loads(Path(job["path"]).read_text(encoding="utf-8"))
        saved.update(vllm_args=job["vllm_args"], aux_vllm_args=job["aux_vllm_args"],
                     speculative_dropped=job["speculative_dropped"])
        Path(job["path"]).write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return True


def serve(job: dict) -> int:
    """The main model on every main GPU, and the router; whatever stops is started again."""
    # A TERM (the restart loop being stopped, a test) stops the servers too: they run in their own sessions.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))
    logs = job["run"] / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    gpus = job["main_gpus"]
    backends = [f"http://127.0.0.1:{config.FIRST_PORT + gpu}" for gpu in gpus]
    if job.get("aux_gpu") is not None:
        backends.append(f"http://127.0.0.1:{config.AUX_PORT}")
    router = subprocess.Popen([PY, str(HERE / "router.py"), "--port", str(config.ROUTER_PORT),
                               *[item for url in backends for item in ("--backend", url)]],
                              stdout=(logs / "router.log").open("a"), stderr=subprocess.STDOUT,
                              start_new_session=True)
    servers = {gpu: start_server(job, gpu, config.MAIN_MODEL, config.FIRST_PORT + gpu, job["vllm_args"])
               for gpu in gpus}
    say(logs, f"serving {config.MAIN_MODEL} on GPUs {gpus}; router on {config.ROUTER_PORT}")
    healthy, failed_starts = set(), 0
    try:
        while True:
            time.sleep(1.5 * TICK)
            for gpu, process in servers.items():
                if process.poll() is None:
                    if gpu not in healthy and up(f"http://127.0.0.1:{config.FIRST_PORT + gpu}"):
                        healthy.add(gpu)
                    continue
                say(logs, f"vLLM on GPU {gpu} exited with {process.returncode}; starting it again")
                if gpu not in healthy:
                    failed_starts += 1
                healthy.discard(gpu)
                if failed_starts >= 2 and not healthy and drop_speculative(job):
                    say(logs, "vLLM failed to start twice with speculative decoding; serving without it "
                              "(recorded in job.json as speculative_dropped)")
                servers[gpu] = start_server(job, gpu, config.MAIN_MODEL, config.FIRST_PORT + gpu,
                                            job["vllm_args"])
            if router.poll() is not None:
                say(logs, "router exited; starting it again")
                router = subprocess.Popen(router.args, stdout=(logs / "router.log").open("a"),
                                          stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        for process in [*servers.values(), router]:
            stop(process, 20)


# ---- work -------------------------------------------------------------------

def common(job: dict) -> list[str]:
    """The model options of every AgentAudit call on the instance."""
    return ["--backend", "vllm", "--base-url", config.BASE_URL,
            "--model-defaults", json.dumps(job["model_defaults"], separators=(",", ":"))]


def benchmark_command(job: dict) -> list[str]:
    dataset = job["dataset"]
    return [PY, "-m", "agent_audit", "benchmark", dataset, *config.COMMON, "--tool-sandbox", "process",
            *tool_mode(job),
            "--sample-size", str(job["sample_size"]), "--balanced", "--model", config.MAIN_MODEL,
            "--temperature", str(job["benchmark_temperature"]), *common(job),
            "--episode-workers", str(job["sample_size"]), "--request-priority", "1",
            "--prepared", str(job["prepared"]), "--output", str(job["run"] / "benchmark"),
            "--cache-dir", str(job["run"] / "benchmark" / "toolkits")]


def ablation_command(job: dict) -> list[str]:
    arms = job.get("arms") or []
    return [PY, str(AGENT_AUDIT / "Ablations" / "ablate.py"), "run", *arms, "--dataset", job["dataset"],
            "--root", str(job["run"] / "ablations"), "--prepared", str(job["prepared"]),
            "--subset-size", str(job["subset_size"]), "--workers", "100",
            "--episode-workers", str(job["subset_size"]), "--prioritize-baseline",
            "--model-map", json.dumps(config.MODEL_MAP),
            "--wait-for-models", str(12 * 3600 if job.get("aux_gpu") is not None else 0),
            "--reference-run", str(job["run"] / "benchmark"),
            *(["--include-optional"] if job.get("include_optional", True) and not arms else []),
            # ablate.py splits --extra on whitespace: common() writes its JSON without spaces.
            "--extra", " ".join(common(job)),
            "--extra-benchmark", " ".join(["--tool-sandbox", "process", *tool_mode(job)])]


def tool_mode(job: dict) -> list[str]:
    """Generated Python tools, as on the Mac; a dry run with the demo backend overrides it with query tools."""
    return ["--tool-mode", job["tool_mode"]] if job.get("tool_mode") else []


class Task:
    """A command restarted after a crash (both commands resume), until it ends on its own."""
    def __init__(self, name: str, command: list[str], logs: Path):
        self.name, self.command, self.logs = name, command, logs
        self.process, self.attempts, self.code = None, 0, None

    def start(self) -> None:
        self.attempts += 1
        stream = (self.logs / f"{self.name}.log").open("a", encoding="utf-8")
        stream.write(f"\n==== {datetime.now():%F %T} attempt {self.attempts}: {' '.join(self.command)}\n")
        stream.flush()
        self.process = subprocess.Popen(self.command, cwd=AGENT_AUDIT, stdout=stream, stderr=subprocess.STDOUT,
                                        start_new_session=True)

    def poll(self) -> bool:
        """True when finished for good."""
        if self.code is not None:
            return True
        code = self.process.poll()
        if code is None:
            return False
        say(self.logs, f"{self.name} exited with {code} (attempt {self.attempts})")
        # 0: done; 2: done, something failed (recorded in its results). Anything else is a crash or an
        # outage (75: the server did not answer): run it again, it resumes.
        if code in (0, 2) or self.attempts >= RESTARTS:
            self.code = code
            return True
        time.sleep(3 * TICK)
        self.start()
        return False


def wait_for_router(job: dict, model: str, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if model in served(f"http://127.0.0.1:{config.ROUTER_PORT}"):
            return True
        time.sleep(TICK)
    return False


class Aux:
    """The aux GPU: each extra model in turn while its arm runs, then one more main-model replica."""
    def __init__(self, job: dict):
        self.job, self.logs = job, job["run"] / "logs"
        arms = set(job.get("arms") or ()) or {arm for arm, _ in config.AUX_ARMS}
        self.steps = [(arm, model) for arm, model in config.AUX_ARMS if arm in arms]
        self.process, self.current = None, None

    def tick(self) -> None:
        sys.path.insert(0, str(AGENT_AUDIT / "Ablations"))
        from summary import arm_done
        root = self.job["run"] / "ablations"
        while self.steps and arm_done(root, self.steps[0][0], [self.job["dataset"]]):
            say(self.logs, f"aux: {self.steps[0][0]} finished")
            self.steps.pop(0)
            stop(self.process)
            self.process, self.current = None, None
        wanted = self.steps[0][1] if self.steps else config.MAIN_MODEL
        if self.current != wanted or self.process is None or self.process.poll() is not None:
            stop(self.process)
            args = self.job["aux_vllm_args"] if wanted != config.MAIN_MODEL else self.job["vllm_args"]
            say(self.logs, f"aux: serving {wanted} on GPU {self.job['aux_gpu']}")
            self.process = start_server(self.job, self.job["aux_gpu"], wanted, config.AUX_PORT, args)
            self.current = wanted

    def close(self) -> None:
        stop(self.process)


def metrics(job: dict) -> dict:
    """The sum over the servers of the counters that measure throughput."""
    names = {"vllm:prompt_tokens_total": "prompt_tokens", "vllm:generation_tokens_total": "generation_tokens",
             "vllm:num_requests_running": "running", "vllm:num_requests_waiting": "waiting",
             "vllm:prefix_cache_queries_total": "prefix_queries", "vllm:prefix_cache_hits_total": "prefix_hits",
             "vllm:num_preemptions_total": "preemptions"}
    total = {value: 0.0 for value in names.values()}
    ports = [config.FIRST_PORT + gpu for gpu in job["main_gpus"]] + (
        [config.AUX_PORT] if job.get("aux_gpu") is not None else [])
    answered = 0
    for port in ports:
        try:
            with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
                text = response.read().decode("utf-8", errors="replace")
        except OSError:
            continue
        answered += 1
        for line in text.splitlines():
            match = re.match(r"^(vllm:[a-z_]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
            if match and match.group(1) in names:
                total[names[match.group(1)]] += float(match.group(2))
    return {"time": time.time(), "servers": answered, **total}


def reap(job: dict) -> None:
    """Stop what an earlier attempt of ``work`` left running (its children have sessions of their own).

    An interrupt first, so the study's arms checkpoint; then a kill. Matched by this run's own paths.
    """
    patterns = [str(job["run"] / "ablations"), str(job["run"] / "benchmark")]
    for signal_name, pause in (("INT", 60), ("KILL", 2)):
        found = False
        for pattern in patterns:
            found |= subprocess.run(["pkill", f"-{signal_name}", "-f", pattern]).returncode == 0
        if not found:
            return
        time.sleep(pause)


def work(job: dict) -> int:
    logs = job["run"] / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))
    for marker in ("DONE", "FAILED"):
        if (logs / marker).exists():
            say(logs, f"already finished ({marker})")
            return 0
    say(logs, "waiting for the main model behind the router")
    if not wait_for_router(job, config.MAIN_MODEL, 3 * 3600):
        (logs / "FAILED").write_text("the main model never came up; see vllm-gpu*.log\n")
        return 1
    version = None
    try:
        with urlopen(f"http://127.0.0.1:{config.FIRST_PORT + job['main_gpus'][0]}/version", timeout=5) as r:
            version = json.loads(r.read()).get("version")
    except (OSError, ValueError):
        pass
    # serve may have dropped speculative decoding (drop_speculative) while the servers came up.
    saved = json.loads(Path(job["path"]).read_text(encoding="utf-8")) if job.get("path") else {}
    job.update({key: saved[key] for key in ("vllm_args", "aux_vllm_args", "speculative_dropped") if key in saved})
    (job["run"] / "cloud-run.json").write_text(json.dumps({
        **job, "vllm_version": version, "started": datetime.now(timezone.utc).isoformat()}, indent=2, default=str))
    reap(job)
    tasks = [Task("benchmark", benchmark_command(job), logs)] if job.get("benchmark", True) else []
    if job.get("ablations", True):
        tasks.append(Task("ablations", ablation_command(job), logs))
    for task in tasks:
        task.start()
    aux = Aux(job) if job.get("aux_gpu") is not None else None
    last = 0.0
    try:
        while not all(task.poll() for task in tasks):
            if aux:
                aux.tick()
            if time.monotonic() - last > 6 * TICK:
                last = time.monotonic()
                with (logs / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(metrics(job)) + "\n")
            time.sleep(TICK)
    finally:
        if aux:
            aux.close()
        if not all(task.code is not None for task in tasks):
            reap(job)
    with (logs / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(metrics(job)) + "\n")
    codes = {task.name: task.code for task in tasks}
    ok = all(code in (0, 2) for code in codes.values())
    (logs / ("DONE" if ok else "FAILED")).write_text(json.dumps(codes) + "\n")
    say(logs, f"finished: {codes}")
    return 0 if ok else 1


# ---- status -------------------------------------------------------------------

def status(job: dict) -> dict:
    run, dataset = job["run"], job["dataset"]
    logs = run / "logs"
    bench = run / "benchmark" / dataset
    episodes = list((bench / "analysis" / "episodes").glob("*/analysis.json"))
    judged = list((bench / "baseline" / "checkpoints").glob("subject-*.json"))
    arms = {}
    for folder in sorted((run / "ablations" / "arms").glob("*")):
        done = len(list((folder / dataset / "analysis" / "episodes").glob("*/analysis.json")))
        record = {}
        try:
            record = json.loads((folder / "arm.json").read_text())
        except (OSError, ValueError):
            pass
        arms[folder.name] = {"episodes": done, "status": record.get("status")}
    samples = []
    try:
        samples = [json.loads(line) for line in (logs / "metrics.jsonl").read_text().splitlines()[-16:]]
    except (OSError, ValueError):
        pass
    rate = None
    if len(samples) >= 2 and samples[-1]["time"] > samples[0]["time"]:
        span = samples[-1]["time"] - samples[0]["time"]
        rate = {"generation_tok_s": round((samples[-1]["generation_tokens"] - samples[0]["generation_tokens"]) / span),
                "prompt_tok_s": round((samples[-1]["prompt_tokens"] - samples[0]["prompt_tokens"]) / span),
                "running": samples[-1]["running"], "waiting": samples[-1]["waiting"]}
    started = None
    try:
        started = json.loads((run / "cloud-run.json").read_text())["started"]
    except (OSError, ValueError, KeyError):
        pass
    return {"dataset": dataset, "started": started,
            # HOLD: work is being finished by hand (a task rerun after its restarts ran out); not finished yet.
            "finished": None if (logs / "HOLD").exists() else next(
                (marker for marker in ("DONE", "FAILED") if (logs / marker).exists()), None),
            "benchmark": {"episodes": len(episodes), "of": job["sample_size"], "judged": len(judged),
                          "done": (bench / "score.json").exists() and (bench / "baseline" / "baseline.json").exists()},
            "arms_done": sum(1 for value in arms.values() if value["status"] == "done"), "arms": arms,
            "subset_size": job["subset_size"], "rate": rate}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("serve", "work", "status"))
    parser.add_argument("--job", type=Path, default=Path("/workspace/job.json"))
    args = parser.parse_args(argv)
    job = load(args.job)
    if args.command == "serve":
        return serve(job)
    if args.command == "work":
        return work(job)
    print(json.dumps(status(job), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
