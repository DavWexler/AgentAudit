"""AgentAudit ablation study: every design choice changed one at a time, on the same 40 episodes.

    python3 Ablations/ablate.py plan                 # the arms, their stage and estimated hours
    python3 Ablations/ablate.py run [ARM ...] [--tier N ...] [--include-optional]
    python3 Ablations/ablate.py summary              # rebuild summary.md from what has finished

(``./run.sh ablations`` starts it locally; ``cloud/launch.py run`` runs it on
rented GPUs, one dataset per instance, beside the benchmark.)

The episodes: for each of the four suite datasets, 10 (5 labelled yes, 5 no)
drawn with a seed from the 50 the q8 n50 benchmark audits, so its answers and
its LLM judge's are there to compare with. They are written once, into
``<root>/subset``, and every arm reads the same copy.

``run`` runs the baseline first and then every selected arm, each in its own
process (``ablate.py arm ID``) so that one arm's patches never reach another.
An arm that finished is skipped; an interrupted one resumes where it stopped
(finished episodes are kept, the interrupted episode continues from its
checkpoints). After each arm, ``<root>/summary.md`` is rebuilt. Nothing here
downloads a model: an arm whose model is not in Ollama is skipped with a note.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_AUDIT = HERE.parent
sys.path.insert(0, str(AGENT_AUDIT))
sys.path.insert(0, str(HERE))

from agent_audit import benchmark, cli, prompts, sampling  # noqa: E402
from agent_audit.preparation import save_json  # noqa: E402
from agent_audit.provider import ProviderError  # noqa: E402
from agent_audit.suite import SUITE  # noqa: E402

import arms as arms_module  # noqa: E402
from arms import BASELINE, BENCHMARK_ARGS, BY_ID, MODEL_ARGS, NOT_ABLATED  # noqa: E402
from summary import REFERENCE_RUN, arm_done, stage_hours, write_summary  # noqa: E402

PREPARED = AGENT_AUDIT / ".cache" / "datasets" / "prepared"
DEFAULT_ROOT = AGENT_AUDIT / "runs" / f"ablations-27b-q8-t0-v{prompts.VERSION}"
PARENT_SIZE, PARENT_SEED = 50, 42   # how the q8 n50 run drew its episodes (balanced)
SUBSET_SIZE, SUBSET_SEED = 10, 42   # the ablation's draw from those
SUBSET_FILES = ("selection.json", "records.jsonl", "windows.csv", "labels.csv")
INTERRUPTED = 130
# Ollama did not answer: a passing condition, so a supervisor (cloud/job.py) tries again (0 and 2 end it).
UNAVAILABLE = 75
# How long an arm's episode waits for the baseline to analyse that episode, when the two run at once.
BASELINE_WAIT_SECONDS = 12 * 3600
# How often an arm waiting for its model asks the server again.
MODEL_POLL_SECONDS = float(os.environ.get("ABLATE_MODEL_POLL", "30"))


class Unavailable(RuntimeError):
    pass


def say(message: str) -> None:
    print(f"[ablate {datetime.now():%m-%d %H:%M}] {message}", file=sys.stderr, flush=True)


# ---- the episodes -------------------------------------------------------------

def prepare_subsets(root: Path, prepared: Path, datasets=None, size: int = SUBSET_SIZE) -> dict:
    """Draw (once) the 10 episodes of each dataset, from the 50 the q8 n50 run audits.

    ``datasets`` limits the draw (a cloud instance runs one dataset); ``size``
    other than 10 is for a pilot, in a root of its own.
    """
    selections = {}
    drawn = root / "subset" / "drawn.json"
    earlier = json.loads(drawn.read_text(encoding="utf-8")).get("datasets", {}) if drawn.exists() else {}
    for name in [name for name in SUITE if not datasets or name in datasets]:
        manifest = benchmark._manifest(prepared, name)
        if not manifest.get("complete_records"):
            raise ValueError(f"{name} was prepared before records were kept whole; run "
                             f"scripts/prepare_datasets.py {name} again")
        labels = sampling.read_labels(prepared / name / "labels.csv")
        parent = sampling.sample(labels, PARENT_SIZE, True, PARENT_SEED)
        excluded = sorted(set(labels) - set(parent))
        out = root / "subset" / name
        selection = sampling.write_subset(prepared / name, out, size, True, SUBSET_SEED, excluded)
        (out / "context.txt").write_text(manifest["context"], encoding="utf-8")
        save_json(out / "dataset.json", {key: manifest[key] for key in (
            "dataset", "area", "title", "source", "subject", "label", "question", "records_sha256", "details",
            "not_ingested")})
        selections[name] = selection
    save_json(drawn, {
        "how": f"for each dataset, the {PARENT_SIZE} episodes of a balanced draw with seed {PARENT_SEED} (the q8 "
               f"n50 benchmark's sample), then a balanced {size} of those with seed {SUBSET_SEED}",
        "datasets": {**earlier, **selections}})
    return selections


def arm_folder(root: Path, arm_id: str, name: str) -> Path:
    """An arm's dataset folder, laid out as a benchmark's: subset/, context.txt, dataset.json."""
    folder = root / "arms" / arm_id / name
    source = root / "subset" / name
    (folder / "subset").mkdir(parents=True, exist_ok=True)
    for file in SUBSET_FILES:
        target = folder / "subset" / file
        if not target.exists():
            shutil.copyfile(source / file, target)
        elif target.read_bytes() != (source / file).read_bytes():
            raise ValueError(f"{target} differs from the study's subset; this root was drawn differently")
    for file in ("context.txt", "dataset.json"):
        shutil.copyfile(source / file, folder / file)
    return folder


# ---- one arm, in its own process -------------------------------------------

def _git() -> dict:
    def git(*argv):
        try:
            return subprocess.run(["git", *argv], cwd=AGENT_AUDIT, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "."))}


def mapped(argv, model_map: dict) -> list[str]:
    """The arguments with every ``--model NAME`` replaced by the name ``model_map`` gives it."""
    argv = list(argv)
    for index, value in enumerate(argv[:-1]):
        if value == "--model" and argv[index + 1] in model_map:
            argv[index + 1] = model_map[argv[index + 1]]
    return argv


def _model_args(arm, extra: list[str], model_map: dict, priority: int | None) -> list[str]:
    """How the arm's model calls are made: the shared settings, the arm's own, then the run's."""
    argv = mapped([*MODEL_ARGS, *arm.args], model_map)
    if priority is not None:
        argv += ["--request-priority", str(priority)]
    return [*argv, *extra]


def _benchmark_args(arm, root: Path, prepared: Path, extra: list[str], extra_benchmark: list[str],
                    model_map: dict | None = None, priority: int | None = None, episode_workers: int = 1):
    out = root / "arms" / arm.id
    model = _model_args(arm, extra, model_map or {}, priority)
    return cli.build_parser().parse_args(
        ["benchmark", *BENCHMARK_ARGS, *model, *extra_benchmark,
         "--output", str(out), "--prepared", str(prepared), "--cache-dir", str(out / "toolkits"),
         "--episode-workers", str(episode_workers)])


def _ask_args(arm, root: Path, baseline: Path, episode: Path, out: Path, context_file: Path, question: str,
              model: list[str]):
    """The `ask` of one episode. Its logs are the baseline's own copy of the episode: the analysis is
    checked against the records it was prepared from, and their file path is part of every record."""
    context = ["--executor-context", str(context_file)] if arm.executor_context else []
    return cli.build_parser().parse_args(
        ["ask", "--analysis", str(baseline), "--logs", str(episode / "records.jsonl"), "--format", "jsonl",
         "--output", str(out), "--executor-mode", question, *context,
         "--cache-dir", str(root / "arms" / arm.id / "toolkits"), "--resume", *model])


def _reuse(out: Path, baseline_report: dict, reason: str) -> None:
    """The baseline's result for an episode this arm cannot change, marked as reused."""
    report = {**baseline_report, "manifest": {**baseline_report.get("manifest", {}), "ablation_reuse": reason}}
    save_json(out / "ablation-reuse.json", {"reason": reason})
    save_json(out / "analysis.json", report)


def _baseline_running(root: Path) -> bool:
    record_path = root / "arms" / BASELINE.id / "arm.json"
    try:
        return json.loads(record_path.read_text(encoding="utf-8")).get("status") == "running"
    except (OSError, ValueError):
        return False


def wait_for_baseline(root: Path, report: Path, subject: str, timeout: float = None, poll: float = None) -> bool:
    """Wait while the baseline, running alongside, has not yet analysed this episode.

    True once its analysis exists; False at once when the baseline is not
    running (the caller then reports the missing baseline), or after the
    timeout.
    """
    deadline = time.monotonic() + (BASELINE_WAIT_SECONDS if timeout is None else timeout)
    poll = MODEL_POLL_SECONDS if poll is None else poll
    announced = False
    while not report.exists():
        if not _baseline_running(root) or time.monotonic() > deadline:
            return report.exists()
        if not announced:
            benchmark.say(f"{subject}: waiting for the baseline to analyse this episode")
            announced = True
        time.sleep(poll)
    return True


def _episode_runner(arm, root: Path, model: list[str]):
    """benchmark.run_episode with the arm's stage isolation in front of it."""
    from patches import SAME_AS_BASELINE
    original = benchmark.run_episode

    def run_episode(args, folder, subject, episode, context_file, question):
        out = folder / "analysis" / "episodes" / episode.name
        if arm is not BASELINE and not (out / "analysis.json").exists():
            baseline_dir = root / "arms" / BASELINE.id / folder.name / "analysis" / "episodes" / episode.name
            baseline_episode = root / "arms" / BASELINE.id / folder.name / "subset" / "episodes" / episode.name
            # Executor and tool stages start from the baseline's own episode, and so do arms that may
            # take its result: each waits for that one episode when the baseline runs at the same time.
            needs_baseline = arm.stage in ("executor", "tools") or arm.same_as_baseline
            if needs_baseline and not wait_for_baseline(root, baseline_dir / "analysis.json", subject):
                raise ValueError(f"the baseline has not analysed {subject} yet; the baseline arm runs first")
            baseline_report = (json.loads((baseline_dir / "analysis.json").read_text(encoding="utf-8"))
                               if needs_baseline else None)
            if arm.same_as_baseline and SAME_AS_BASELINE[arm.same_as_baseline](baseline_report):
                benchmark.say(f"{folder.name}: {subject}: this arm's change cannot reach the episode "
                              f"({arm.same_as_baseline}); the baseline's result is reused")
                _reuse(out, baseline_report, f"inputs identical to the baseline's ({arm.same_as_baseline})")
            elif arm.stage == "executor":
                if not any(result.get("status") == "complete" for result in baseline_report.get("results") or []):
                    # Nothing was measured, so nothing can be asked: the baseline's failure stands.
                    _reuse(out, baseline_report, "inherited: the baseline measured nothing for this episode")
                else:
                    started = time.monotonic()
                    with benchmark.quiet_stdout():
                        code = cli._answer_only(_ask_args(
                            arm, root, baseline_dir, baseline_episode, out, context_file, question, model))
                    benchmark.say(f"{folder.name}: {subject}: Executors exited with {code} after "
                                  f"{(time.monotonic() - started) / 60:.1f} min")
        return original(args, folder, subject, episode, context_file, question)
    return run_episode


def run_arm(arm_id: str, root: Path, prepared: Path, extra: list[str], extra_benchmark: list[str],
            datasets=None, model_map: dict | None = None, priority: int | None = None,
            episode_workers: int = 1) -> int:
    from patches import AblationPipeline, baseline_tasks_from, install
    arm = BY_ID[arm_id]
    patches = list(arm.patches) + (["reuse_decomposition"] if arm.stage == "tools" else [])
    install(patches)
    names = [name for name in SUITE if (not datasets or name in datasets) and (root / "subset" / name).exists()]
    arm_root = root / "arms" / arm.id
    record_path = arm_root / "arm.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}
    record.update(arm=asdict(arm), patches_applied=patches, prompt_content_hash=prompts.content_hash(),
                  code=_git(), status="running", last_started=datetime.now(timezone.utc).isoformat(),
                  extra_args=extra + extra_benchmark, model_map=model_map or {}, episode_workers=episode_workers)
    record.setdefault("first_started", record["last_started"])
    record.setdefault("datasets", {})
    save_json(record_path, record)
    args = _benchmark_args(arm, root, prepared, extra, extra_benchmark, model_map, priority, episode_workers)
    benchmark.run_episode = _episode_runner(arm, root, _model_args(arm, extra, model_map or {}, priority))
    codes = []
    for name in names:
        folder = arm_folder(root, arm.id, name)
        manifest = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
        AblationPipeline.question = manifest["question"]
        AblationPipeline.dataset_context = (folder / "context.txt").read_text(encoding="utf-8")
        AblationPipeline.baseline_tasks = baseline_tasks_from(root / "arms" / BASELINE.id / name)
        say(f"{arm.id}: {name}")
        started = time.monotonic()
        try:
            report = benchmark.run_analysis(args, folder, folder / "context.txt", manifest["question"])
            failed = bool(report.get("preparation_failures")) or any(
                answer.get("status") == "incomplete" for answer in report.get("assessments") or [])
            record["datasets"][name] = {"status": "done", "some_episodes_failed": failed}
            codes.append(0)
        except KeyboardInterrupt:
            say(f"{arm.id}: {name}: interrupted; running again resumes it")
            record.update(status="interrupted")
            save_json(record_path, record)
            return INTERRUPTED
        except (OSError, ValueError, ProviderError, csv.Error) as error:
            say(f"{arm.id}: {name}: {type(error).__name__}: {error}")
            record["datasets"][name] = {"status": "error", "error": f"{type(error).__name__}: {error}"}
            codes.append(2)
        record["datasets"][name]["seconds_this_attempt"] = round(time.monotonic() - started)
        benchmark.score_dataset(folder)
        save_json(record_path, record)
    every = [name for name in SUITE if (root / "subset" / name).exists()]
    finished = all((record["datasets"].get(name) or {}).get("status") == "done" for name in every)
    record.update(status="done" if finished else "incomplete" if any(codes) else "partial",
                  last_finished=datetime.now(timezone.utc).isoformat())
    save_json(record_path, record)
    return 0 if not any(codes) else 2


# ---- the study ----------------------------------------------------------------

def _option(argv: list[str], name: str, default=None):
    return argv[argv.index(name) + 1] if name in argv[:-1] else default


def installed_models(extra: list[str]) -> set[str] | None:
    """The models the server holds, or None when the run uses no server (or the backend cannot list them)."""
    backend = _option(extra, "--backend", "ollama")
    from urllib.request import urlopen
    if backend == "vllm":
        url = _option(extra, "--base-url", "http://127.0.0.1:8000/v1").rstrip("/")
        try:
            with urlopen(url + "/models", timeout=10) as response:
                return {model["id"] for model in json.loads(response.read())["data"]}
        except (OSError, ValueError, KeyError) as error:
            raise Unavailable(f"the vLLM server at {url} did not answer ({error}); is it running?") from error
    if backend != "ollama":
        return None
    url = _option(extra, "--base-url", "http://127.0.0.1:11434")
    try:
        with urlopen(url.rstrip("/") + "/api/tags", timeout=10) as response:
            return {model["name"] for model in json.loads(response.read())["models"]}
    except (OSError, ValueError, KeyError) as error:
        raise Unavailable(f"Ollama at {url} did not answer ({error}); is it running? "
                          "(./run.sh ablations starts it)") from error


def run_child(command: list[str]) -> int:
    """Run one arm's process. An interrupt of this process reaches the arm exactly once.

    The arm runs in its own session, so a Ctrl-C in the terminal reaches only
    this process, which passes it on and waits: the arm then checkpoints the
    episode it was on and exits by itself.
    """
    process = subprocess.Popen(command, start_new_session=True)
    forwarded = False
    while True:
        try:
            return process.wait()
        except KeyboardInterrupt:
            if not forwarded:
                process.send_signal(signal.SIGINT)
                forwarded = True


# The order arms start in when several run at once: the baseline (everything else waits on its
# episodes), then the arms whose episodes take longest, then those that only need the baseline's.
START_ORDER = {"full": 1, "tools": 2, "executor": 3}
SLOW_ARMS = ("reasoning", "bf16-model", "max-tasks-36", "three-decomposition-rounds", "context-64k")


def start_order(chosen: list) -> list:
    rest = [arm for arm in chosen if arm is not BASELINE]
    rest.sort(key=lambda arm: (arm.id not in SLOW_ARMS, START_ORDER[arm.stage], arm.tier))
    return [arm for arm in chosen if arm is BASELINE] + rest


def _arm_command(arm, args, priority) -> list[str]:
    return [sys.executable, str(Path(__file__).resolve()), "arm", arm.id, "--root", str(args.root),
            "--prepared", str(args.prepared), *(["--extra", " ".join(args.extra)] if args.extra else []),
            *(["--extra-benchmark", " ".join(args.extra_benchmark)] if args.extra_benchmark else []),
            *[item for name in args.dataset for item in ("--dataset", name)],
            *(["--model-map", json.dumps(args.model_map)] if args.model_map else []),
            *(["--priority", str(priority)] if priority is not None else []),
            "--episode-workers", str(args.episode_workers)]


def run(args) -> int:
    root, prepared = Path(args.root), Path(args.prepared)
    chosen = arms_module.selected(args.arms, args.tier, args.include_optional)
    prepare_subsets(root, prepared, args.dataset, args.subset_size)
    datasets = [name for name in SUITE if (not args.dataset or name in args.dataset)]
    models = installed_models(args.extra)
    say(f"{len(chosen)} arm(s) -> {root}" + (f" ({', '.join(datasets)})" if args.dataset else ""))
    if args.workers > 1:
        return run_concurrent(args, root, chosen, datasets, models)
    codes = []
    for index, arm in enumerate(chosen, 1):
        if arm_done(root, arm.id, datasets):
            say(f"[{index}/{len(chosen)}] {arm.id}: finished earlier")
            continue
        if arm is not BASELINE and not arm_done(root, BASELINE.id, datasets):
            say("the baseline is not finished, so no other arm can run")
            return 2
        missing = _missing(arm, models, args.model_map)
        if missing:
            say(f"[{index}/{len(chosen)}] {arm.id}: skipped: the server does not have {', '.join(missing)} "
                "(nothing is downloaded automatically; pull it into the runtime's model store to run this arm)")
            codes.append(2)
            continue
        say(f"[{index}/{len(chosen)}] {arm.id} ({arm.stage} stage, tier {arm.tier}): {arm.change}")
        started = time.monotonic()
        code = run_child(_arm_command(arm, args, _priority(arm, args)))
        say(f"{arm.id}: exited with {code} after {(time.monotonic() - started) / 3600:.2f} h")
        write_summary(root, args.reference_run)
        if code in (INTERRUPTED, -2):
            say("interrupted; running the same command again resumes the study")
            return INTERRUPTED
        codes.append(code)
    write_summary(root, args.reference_run)
    say(f"Summary: {root / 'summary.md'}")
    return 2 if any(codes) else 0


def _missing(arm, models, model_map) -> list[str]:
    wanted = [model_map.get(model, model) for model in arm.models]
    return [model for model in wanted if models is not None and model not in models]


def _priority(arm, args) -> int | None:
    """With --prioritize-baseline, the baseline's requests go first: every other arm waits on its episodes."""
    if not args.prioritize_baseline:
        return None
    return 0 if arm is BASELINE else 1


def run_concurrent(args, root: Path, chosen: list, datasets: list, models) -> int:
    """Up to --workers arms at once, each in its own process (patches stay process-local).

    Nothing waits for a whole arm: the baseline starts first, and an arm that
    builds on the baseline's episodes waits, episode by episode, for the one
    it needs (``wait_for_baseline``). Full-stage arms start at once. A finished
    arm is skipped, and an interrupted or crashed one resumes on the next run
    like a serial one. The summary is rebuilt as each arm ends.
    """
    queue, running, codes, waiting = [], {}, [], []
    for arm in start_order(chosen):
        if arm_done(root, arm.id, datasets):
            say(f"{arm.id}: finished earlier")
            continue
        missing = _missing(arm, models, args.model_map)
        if missing and args.wait_for_models:
            say(f"{arm.id}: waits until the server has {', '.join(missing)}")
            waiting.append(arm)
            continue
        if missing:
            say(f"{arm.id}: skipped: the server does not have {', '.join(missing)}")
            codes.append(2)
            continue
        queue.append(arm)
    if queue and queue[0] is not BASELINE and not arm_done(root, BASELINE.id, datasets):
        # A rerun naming only some arms still needs the baseline's episodes.
        queue.insert(0, BASELINE)
    say(f"{len(queue)} arm(s) to run, {args.workers} at a time")
    interrupted = False
    wait_until, checked = time.monotonic() + args.wait_for_models, 0.0
    try:
        while queue or running or waiting:
            if waiting and time.monotonic() - checked > MODEL_POLL_SECONDS:
                # Another server (the aux GPU) may have started serving a model an arm waits for.
                checked = time.monotonic()
                with contextlib.suppress(Unavailable):
                    models = installed_models(args.extra)
                for arm in list(waiting):
                    if not _missing(arm, models, args.model_map):
                        waiting.remove(arm)
                        queue.append(arm)
                    elif time.monotonic() > wait_until:
                        waiting.remove(arm)
                        say(f"{arm.id}: skipped: its model never appeared on the server")
                        codes.append(2)
            while queue and len(running) < args.workers and not interrupted:
                arm = queue.pop(0)
                say(f"start {arm.id} ({arm.stage} stage, tier {arm.tier}): {arm.change}")
                running[arm.id] = (subprocess.Popen(_arm_command(arm, args, _priority(arm, args)),
                                                    start_new_session=True), time.monotonic())
                if arm is BASELINE:
                    # Its arm.json says "running" before anything waits on it.
                    _wait_for_status(root, BASELINE.id, 60)
            for arm_id, (process, started) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                del running[arm_id]
                say(f"{arm_id}: exited with {code} after {(time.monotonic() - started) / 3600:.2f} h")
                codes.append(code)
                with contextlib.suppress(OSError, ValueError):
                    write_summary(root, args.reference_run)
            time.sleep(1)
    except KeyboardInterrupt:
        interrupted = True
        say(f"interrupted; stopping {len(running)} arm(s) (each checkpoints its episodes)")
        for process, _ in running.values():
            with contextlib.suppress(OSError):
                process.send_signal(signal.SIGINT)
        for process, _ in running.values():
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=120)
            if process.poll() is None:
                process.kill()
        return INTERRUPTED
    write_summary(root, args.reference_run)
    say(f"Summary: {root / 'summary.md'}")
    if any(code in (INTERRUPTED, -2, -9, -15) for code in codes):
        return INTERRUPTED
    return 2 if any(codes) else 0


def _wait_for_status(root: Path, arm_id: str, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if _baseline_running(root):
            return
        time.sleep(0.2)


def plan(args) -> int:
    root = Path(args.root)
    chosen = arms_module.selected(args.arms, args.tier, args.include_optional)
    hours, measured = stage_hours(root)
    datasets = [name for name in SUITE if not args.dataset or name in args.dataset]
    episodes = SUBSET_SIZE * len(datasets)
    total, by_tier = 0.0, {}
    print(f"Per-episode hours by stage ({'measured on the baseline' if measured else 'estimated from the q8 run'}): "
          + ", ".join(f"{stage} {value:.2f}" for stage, value in hours.items()))
    print(f"{'arm':30} {'tier':>4} {'stage':9} {'hours':>6}  {'done':4}  change")
    for arm in chosen:
        done = arm_done(root, arm.id, datasets)
        estimate = 0.0 if done else hours[arm.stage] * episodes * (3.5 if arm.id == "bf16-model" else 1)
        total += estimate
        by_tier[arm.tier] = by_tier.get(arm.tier, 0) + estimate
        print(f"{arm.id:30} {arm.tier:>4} {arm.stage:9} {estimate:6.0f}  {'yes' if done else '':4}  {arm.change}")
    print(f"\nRemaining: about {total:.0f} h ({total / 24:.1f} days) of model time; by tier: "
          + ", ".join(f"tier {tier} {value:.0f} h" for tier, value in sorted(by_tier.items())))
    print("Arms whose change cannot reach an episode reuse the baseline's result for it, so they may take less.")
    print("\nNot ablated:")
    for name, reason in NOT_ABLATED.items():
        print(f"- {name}: {reason}")
    return 0


def parse(argv):
    parser = argparse.ArgumentParser(prog="ablate.py", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "summary", "arm"):
        command = sub.add_parser(name)
        command.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                             help="the study's folder (default: %(default)s)")
        command.add_argument("--prepared", type=Path, default=PREPARED)
        if name == "arm":
            command.add_argument("arm", choices=sorted(BY_ID))
        if name in ("plan", "run"):
            command.add_argument("arms", nargs="*", metavar="ARM",
                                 help="only these arms (the baseline always runs first)")
            command.add_argument("--tier", type=int, action="append", default=[],
                                 help="only arms of this tier (repeatable); tier 1 holds the main questions")
            command.add_argument("--include-optional", action="store_true",
                                 help="also the optional arms (the unquantized model)")
        if name in ("plan", "run", "arm"):
            command.add_argument("--dataset", action="append", default=[], choices=SUITE,
                                 help="only this dataset (repeatable): a cloud instance runs one")
        if name in ("run", "summary"):
            command.add_argument("--reference-run", type=Path, default=REFERENCE_RUN,
                                 help="the n50 benchmark whose answers are shown for reference "
                                      "(default: the Mac q8 run)")
        if name == "run":
            command.add_argument("--workers", type=int, default=1,
                                 help="arms run at once, each in its own process (default 1: one after "
                                      "another, the baseline finished first). With more, the baseline starts "
                                      "first and other arms wait for each of its episodes they need")
            command.add_argument("--subset-size", type=int, default=SUBSET_SIZE,
                                 help="episodes per dataset (default %(default)s; fewer for a pilot, in its "
                                      "own --root)")
            command.add_argument("--wait-for-models", type=float, default=0, metavar="SECONDS",
                                 help="with --workers, an arm whose model the server lacks waits up to this "
                                      "long for it (another GPU may start serving it) instead of being skipped")
            command.add_argument("--prioritize-baseline", action="store_true",
                                 help="vLLM: send the baseline's requests at a higher priority than the "
                                      "others' (the server needs --scheduling-policy priority)")
        if name in ("run", "arm"):
            command.add_argument("--episode-workers", type=int, default=1,
                                 help="episodes of one arm analysed at once (default 1)")
            command.add_argument("--model-map", type=json.loads, default={},
                                 help="JSON object from the study's Ollama model names to the names the server "
                                      "uses, e.g. for vLLM '{\"qwen3.5:27b-q8_0\": \"qwen3.5-27b-fp8\"}'")
        if name == "arm":
            command.add_argument("--priority", type=int, default=None)
        if name in ("run", "arm"):
            command.add_argument("--extra", default="",
                                 help="options added to every model call's settings, e.g. '--base-url URL' "
                                      "(tests: '--backend demo')")
            command.add_argument("--extra-benchmark", default="",
                                 help="options added to the benchmark stage only (tests: '--tool-mode query')")
    args = parser.parse_args(argv)
    for key in ("extra", "extra_benchmark"):
        if hasattr(args, key):
            setattr(args, key, getattr(args, key).split())
    return args


def main(argv=None) -> int:
    # A background job of a non-interactive shell starts with
    # SIGINT ignored, which would make the supervisor's interrupt do nothing.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    args = parse(sys.argv[1:] if argv is None else argv)
    if args.command == "plan":
        return plan(args)
    if args.command == "summary":
        write_summary(Path(args.root), args.reference_run)
        print((Path(args.root) / "summary.md").read_text(encoding="utf-8"), end="")
        return 0
    if args.command == "arm":
        return run_arm(args.arm, Path(args.root), Path(args.prepared), args.extra, args.extra_benchmark,
                       args.dataset, args.model_map, args.priority, args.episode_workers)
    try:
        return run(args)
    except Unavailable as error:
        say(str(error))
        return UNAVAILABLE
    except (OSError, ValueError) as error:
        say(f"{type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
