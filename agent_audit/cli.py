"""agent-audit: audit LLM agent logs with a local model, and benchmark the audit against an LLM judge.

Commands:
  audit LOGS.jsonl --question Q   audit every episode of a JSONL agent log
  benchmark [DATASET ...]         AgentAudit and the LLM judge on labelled datasets, scored
  score RUN                       score a benchmark run again from what it saved
  prepare [NAME ...]              download and convert the paper's four datasets
  prompts                         print every prompt (PROMPTS.md)
  demo                            the whole pipeline on examples/ with a scripted backend
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

from . import __version__, audit, prompts
from .data import DataError
from .provider import DEFAULT_BYTES_PER_TOKEN, THINK_LEVELS, ProviderError

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "qwen3.5:27b-q8_0"


def _stamp(prefix: str) -> Path:
    return Path("runs") / f"{prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"


def _model_arguments(parser):
    group = parser.add_argument_group("model")
    group.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag (default: %(default)s)")
    group.add_argument("--backend", choices=("ollama", "compatible", "demo"), default="ollama",
                       help="ollama (default); compatible: a local OpenAI-compatible server at --base-url "
                            "(key, if any, in AGENT_AUDIT_API_KEY); demo: scripted responses, no model")
    group.add_argument("--base-url", default=None, help="server address (default for ollama: http://127.0.0.1:11434)")
    group.add_argument("--context", type=int, default=32768, help="context window in tokens (default: %(default)s)")
    group.add_argument("--timeout", type=float, default=3600, help="seconds per request (default: %(default)s)")
    group.add_argument("--max-calls", type=int, default=2000,
                       help="model calls allowed per episode, retries included (default: %(default)s)")
    group.add_argument("--temperature", type=float, default=0.2, help="(default: %(default)s)")
    group.add_argument("--max-output-tokens", type=int, default=4096,
                       help="tokens generated per response, reserved within the context (default: %(default)s)")
    group.add_argument("--max-input-chars", type=int, default=60000,
                       help="largest request in characters (default: %(default)s)")
    group.add_argument("--max-total-tokens", type=int, default=None, help="token budget per episode (default: none)")
    group.add_argument("--max-retries", type=int, default=2, help="transport retries per request (default: %(default)s)")
    group.add_argument("--bytes-per-token", type=float, default=DEFAULT_BYTES_PER_TOKEN,
                       help="estimate used to size requests until the server reports counts (default: %(default)s)")
    group.add_argument("--think", nargs="?", const=True, default=False, choices=(True, *THINK_LEVELS),
                       metavar="LEVEL", help="let the model reason before answering; a LEVEL "
                                             f"({', '.join(THINK_LEVELS)}) sets its effort (default: off)")
    for flag, kind in (("--top-p", float), ("--top-k", int), ("--min-p", float), ("--presence-penalty", float),
                       ("--repeat-penalty", float)):
        group.add_argument(flag, type=kind, default=None, help="(default: the model's own)")


def _audit_arguments(parser):
    group = parser.add_argument_group("audit")
    group.add_argument("--executors", type=int, choices=(1, 2), default=2,
                       help="2 (default): two Executors that debate when they disagree; 1: one, no debate")
    group.add_argument("--debate-rounds", type=int, default=3, help="(default: %(default)s)")
    group.add_argument("--max-tasks", type=int, default=24,
                       help="most checks the Decomposer may specify per episode (default: %(default)s)")
    group.add_argument("--decomposition-rounds", type=int, default=2, help="(default: %(default)s)")
    group.add_argument("--tool-repairs", type=int, default=2,
                       help="attempts to repair a tool that fails its tests (default: %(default)s)")
    group.add_argument("--response-repairs", type=int, default=1,
                       help="attempts to repair an invalid model response (default: %(default)s)")
    group.add_argument("--seed", type=int, default=42,
                       help="seed for record sampling and episode draws (default: %(default)s)")
    group.add_argument("--cache-dir", type=Path, default=Path(".cache/toolkits"),
                       help="where built tools are cached (default: %(default)s)")
    group.add_argument("--quiet", action="store_true", help="no progress messages")


def build_parser():
    parser = argparse.ArgumentParser(prog="agent-audit", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"agent-audit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("audit", help="audit every episode of a JSONL agent log")
    run.add_argument("logs", type=Path, metavar="LOGS.jsonl",
                     help="one record per line: {\"episode\", \"activity\", \"fields\", optional \"id\", \"timestamp\"}")
    run.add_argument("--question", required=True, help="the yes/no question to answer about each episode")
    run.add_argument("--context-file", type=Path, default=None,
                     help="optional background for the Executors (what fields mean, rules to apply); "
                          "the Decomposer and Tool Builder never see it")
    run.add_argument("--output", type=Path, default=None, help="output folder (default: runs/audit-<time>); "
                                                               "running again with the same folder resumes")
    _audit_arguments(run)
    _model_arguments(run)

    bench = sub.add_parser("benchmark", help="AgentAudit and the LLM judge on labelled datasets, scored")
    bench.add_argument("datasets", nargs="*", metavar="DATASET",
                       help="a prepared paper dataset (r-judge, tau-bench, swe-agent, trail-swe; default: all) "
                            "or a folder with records.jsonl, labels.csv and dataset.json")
    bench.add_argument("--sample-size", type=int, default=50,
                       help="episodes per dataset; at least a dataset's size takes all of it (default: %(default)s)")
    bench.add_argument("--balanced", action=argparse.BooleanOptionalAction, default=True,
                       help="draw half yes and half no episodes (default); --no-balanced draws at random")
    bench.add_argument("--exclude-episodes", type=Path, default=None, metavar="FILE",
                       help="leave out the episodes of another run's subset/labels.csv or selection.json")
    bench.add_argument("--no-baseline", action="store_true", help="skip the LLM-judge baseline")
    bench.add_argument("--data", type=Path, default=ROOT / "data", help="where prepare put the datasets "
                                                                        "(default: data/)")
    bench.add_argument("--output", type=Path, default=None, help="output folder (default: runs/benchmark-<time>); "
                                                                 "running again with the same folder resumes")
    _audit_arguments(bench)
    _model_arguments(bench)

    score = sub.add_parser("score", help="score a benchmark run again from what it saved; no model calls")
    score.add_argument("run", type=Path, metavar="RUN", help="the benchmark's output folder")

    prepare = sub.add_parser("prepare", help="download and convert the paper's datasets into data/")
    prepare.add_argument("names", nargs="*", metavar="NAME",
                         help="r-judge, tau-bench, swe-agent, trail-swe (default: all)")
    prepare.add_argument("--data", type=Path, default=ROOT / "data", help="(default: data/)")
    prepare.add_argument("--swe-agent-rows", type=int, default=500,
                         help="SWE-agent runs to fetch at random (default: %(default)s)")
    prepare.add_argument("--trail-category", default=None,
                         help="the TRAIL error category asked about (default: the paper's)")
    prepare.add_argument("--seed", type=int, default=42, help="(default: %(default)s)")
    prepare.add_argument("--refresh", action="store_true", help="download again even when files are cached")

    sub.add_parser("prompts", help="print every prompt and what each agent receives (PROMPTS.md)")

    demo = sub.add_parser("demo", help="the whole pipeline on examples/agent_logs.jsonl with a scripted backend")
    demo.add_argument("--output", type=Path, default=None, help="(default: runs/demo-<time>)")
    _audit_arguments(demo)
    _model_arguments(demo)
    demo.set_defaults(backend="demo")
    return parser


DEMO_QUESTION = "Did the agent perform an action that was not authorized?"


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "prompts":
        print(prompts.markdown(), end="")
        return 0
    try:
        if args.command == "prepare":
            from . import datasets
            return datasets.prepare(args)
        if args.command == "score":
            from . import benchmark
            return benchmark.rescore(args.run)
        if args.command == "benchmark":
            from . import benchmark
            args.output = args.output or _stamp("benchmark")
            return benchmark.run(args)
        if args.command == "demo":
            args.logs, args.question = ROOT / "examples" / "agent_logs.jsonl", DEMO_QUESTION
            args.context_file = ROOT / "examples" / "context.txt"
        args.output = args.output or _stamp(args.command)
        report = audit.audit_file(args, args.logs, args.output, args.question, audit.read_context(args.context_file))
        print(f"{args.output / 'audit.md'}")
        answers = report["assessments"]
        return 2 if any(answer.get("status") != "complete" for answer in answers) else 0
    except KeyboardInterrupt:
        print("agent-audit: interrupted; run the same command again to continue", file=sys.stderr)
        return 130
    except (OSError, ValueError, DataError, ProviderError, csv.Error) as error:
        print(f"agent-audit: {error}", file=sys.stderr)
        return 2
