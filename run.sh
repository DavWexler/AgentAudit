#!/usr/bin/env bash
# AgentAudit runner: checks what a run needs (Python, Docker, Ollama, the model,
# the datasets), sets up what is missing, then runs agent-audit.
#
#   ./run.sh setup                                    check and install everything a run needs
#   ./run.sh demo                                     the pipeline on examples/, no model needed
#   ./run.sh audit LOGS.jsonl --question "..."        audit every episode of an agent log
#   ./run.sh benchmark [DATASET ...] [options]        AgentAudit vs the LLM judge, scored
#   ./run.sh prepare [NAME ...]                       download and convert the paper's datasets
#   ./run.sh score RUN                                score a benchmark run again
#   ./run.sh prompts                                  print every prompt
#   ./run.sh test                                     run the test suite
#
# Every option after the command goes to agent-audit; see ./run.sh <command> --help
# and README.md. Options of run.sh itself, before the command:
#
#   --no-setup     do not check or set up anything; just run
#   --python PATH  the Python interpreter (default: python3)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="python3"
SETUP=1
DEFAULT_MODEL="qwen3.5:27b-q8_0"
TOOL_IMAGE="python:3.12-slim"
OLLAMA_URL="http://127.0.0.1:11434"
SUITE="r-judge tau-bench swe-agent trail-swe"

say() { printf '[run.sh] %s\n' "$*" >&2; }
die() { printf '[run.sh] error: %s\n' "$*" >&2; exit 1; }

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --no-setup) SETUP=0; shift ;;
    --python) [ $# -ge 2 ] || die "--python needs a path"; PYTHON="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { usage; exit 1; }
COMMAND="$1"; shift

# ---- what the command's options ask for ---------------------------------------

MODEL="$DEFAULT_MODEL"; BACKEND="ollama"; BASE_URL=""; DATA_DIR="$ROOT/data"; DATASETS=""; HELP=0
previous=""
for argument in "$@"; do
  case "$previous" in
    --model) MODEL="$argument" ;;
    --backend) BACKEND="$argument" ;;
    --base-url) BASE_URL="$argument" ;;
    --data) DATA_DIR="$argument" ;;
  esac
  case "$argument" in
    --model=*) MODEL="${argument#*=}" ;;
    --backend=*) BACKEND="${argument#*=}" ;;
    --base-url=*) BASE_URL="${argument#*=}" ;;
    --data=*) DATA_DIR="${argument#*=}" ;;
    -h|--help) HELP=1 ;;
  esac
  # Positional dataset names for benchmark (anything not an option or an option's value).
  if [ "$COMMAND" = "benchmark" ] && [ "${argument#-}" = "$argument" ]; then
    case "$previous" in
      --model|--backend|--base-url|--data|--output|--sample-size|--exclude-episodes|--seed|--cache-dir|\
      --executors|--debate-rounds|--max-tasks|--decomposition-rounds|--tool-repairs|--response-repairs|\
      --context|--timeout|--max-calls|--temperature|--max-output-tokens|--max-input-chars|--max-total-tokens|\
      --max-retries|--bytes-per-token|--think|--top-p|--top-k|--min-p|--presence-penalty|--repeat-penalty) ;;
      *) DATASETS="$DATASETS $argument" ;;
    esac
  fi
  previous="$argument"
done
[ "$COMMAND" = "demo" ] && BACKEND="demo"
[ -n "$BASE_URL" ] && OLLAMA_URL="$BASE_URL"

# ---- checks ----------------------------------------------------------------------

check_python() {
  command -v "$PYTHON" >/dev/null 2>&1 || die "$PYTHON not found; install Python 3.10 or newer"
  "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
    || die "Python 3.10 or newer is required ($("$PYTHON" --version 2>&1))"
}

check_docker() {
  command -v docker >/dev/null 2>&1 \
    || die "Docker is required: the generated tools run in a locked-down container. Install Docker Desktop (or Docker Engine) and start it"
  docker info >/dev/null 2>&1 || die "Docker is installed but not running; start Docker Desktop (or the Docker daemon) and try again"
  if ! docker image inspect "$TOOL_IMAGE" >/dev/null 2>&1; then
    say "pulling the tool sandbox image $TOOL_IMAGE (once)"
    docker pull "$TOOL_IMAGE" >&2
  fi
}

ollama_up() { curl -fsS --max-time 3 "$OLLAMA_URL/api/version" >/dev/null 2>&1; }

check_ollama() {
  if ! ollama_up; then
    command -v ollama >/dev/null 2>&1 || die "Ollama is not running at $OLLAMA_URL and not installed; install it from https://ollama.com"
    say "starting the Ollama server (log: $ROOT/.cache/ollama.log)"
    mkdir -p "$ROOT/.cache"
    nohup ollama serve >"$ROOT/.cache/ollama.log" 2>&1 &
    for _ in $(seq 1 30); do ollama_up && break; sleep 1; done
    ollama_up || die "Ollama did not start; see $ROOT/.cache/ollama.log"
  fi
  if ! curl -fsS --max-time 10 "$OLLAMA_URL/api/tags" | MODEL="$MODEL" "$PYTHON" -c '
import json, os, sys
names = {m.get("name") for m in json.load(sys.stdin).get("models", [])}
sys.exit(os.environ["MODEL"] not in names)'; then
    command -v ollama >/dev/null 2>&1 || die "model $MODEL is not in Ollama; pull it with: ollama pull $MODEL"
    say "pulling the model $MODEL (once; this can take a while)"
    ollama pull "$MODEL" >&2
  fi
}

check_datasets() {
  local missing=""
  local wanted="${DATASETS:-$SUITE}"
  for name in $wanted; do
    case " $SUITE " in
      *" $name "*) [ -f "$DATA_DIR/prepared/$name/dataset.json" ] || missing="$missing $name" ;;
    esac
  done
  if [ -n "$missing" ]; then
    say "preparing datasets:$missing (downloads once into $DATA_DIR/)"
    "$PYTHON" -m agent_audit prepare $missing --data "$DATA_DIR"
  fi
}

needs_model() { [ "$BACKEND" = "ollama" ]; }

setup() {
  check_python
  case "$COMMAND" in
    setup) check_docker; check_ollama; say "ready: Python, Docker ($TOOL_IMAGE) and Ollama ($MODEL)" ;;
    audit|demo) check_docker; needs_model && check_ollama ;;
    benchmark) check_docker; needs_model && check_ollama; check_datasets ;;
  esac
  return 0
}

# ---- run -------------------------------------------------------------------------

cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [ "$SETUP" = 1 ] && [ "$HELP" = 0 ]; then setup; else check_python; fi

case "$COMMAND" in
  setup) ;;
  test) exec "$PYTHON" -m unittest discover -s tests -t tests "$@" ;;
  audit|demo|benchmark|prepare|score|prompts) exec "$PYTHON" -m agent_audit "$COMMAND" "$@" ;;
  *) usage; die "unknown command: $COMMAND" ;;
esac
