#!/usr/bin/env bash
# AgentAudit runner. Checks what a command needs, sets up what is missing, then runs it.
#
#   ./run.sh setup                       check Python, the vast.ai CLI and your SSH key (cloud), Docker and Ollama (local)
#   ./run.sh prepare [NAME ...]          download and convert the paper's datasets (once)
#   ./run.sh verify                      check (offline) that this checkout and its data repeat the paper's run
#   ./run.sh reproduce [options]         the paper's run on vast.ai: prepare, verify, rent, run, pull, destroy, merge
#
#   ./run.sh cloud offers   [options]    what is for rent now (rents nothing)
#   ./run.sh cloud pilot    [options]    1 GPU, 4 episodes of one dataset, a cost and time estimate
#   ./run.sh cloud run      [options]    the full run (the paper's GPUs unless --gpus); waits for GPUs if needed
#   ./run.sh cloud watch|status|pull|merge --run runs/cloud-<date>
#   ./run.sh cloud down --run runs/cloud-<date> [DATASET ...]
#
#   ./run.sh benchmark [DATASET ...] [options]   AgentAudit vs the LLM judge on this machine (Ollama + Docker)
#   ./run.sh ablations [ARM ...] [options]       the ablation study on this machine
#   ./run.sh score RUN                           score a benchmark run again (no model calls)
#   ./run.sh demo                                the whole pipeline on examples/ with a scripted model
#   ./run.sh pi [PI OPTIONS]                     AgentAudit live inside Pi (pi.dev): /audit, /audit-ask, ...
#   ./run.sh chat-episode SESSION.jsonl OUT [TEXT]   a Claude Code transcript as one episode to audit
#   ./run.sh prompts                             print every prompt (PROMPTS.md)
#   ./run.sh test                                run the test suite
#
# Options after the command go to the underlying program: cloud/launch.py for `reproduce` and
# `cloud`, Pi for `pi`, `python -m agent_audit` for the others, Ablations/ablate.py for `ablations`.
# See ./run.sh <command> --help and README.md. Options of run.sh itself, before the command:
#
#   --no-setup     check nothing, set up nothing; just run
#   --python PATH  the Python interpreter (default: python3)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="python3"
SETUP=1
SUITE="r-judge tau-bench swe-agent trail-swe"
PREPARED="$ROOT/.cache/datasets/prepared"
# Local runs: the model and settings closest to the paper's cloud run (see README, "Local runs").
LOCAL_MODEL="qwen3.5:27b-q8_0"
# Local runs keep generated tools in Docker (the CLI's default sandbox is the paper's process sandbox).
LOCAL_SETTINGS=(--tool-mode python --tool-sandbox docker --context 32768 --timeout 3600 --max-calls 2000 --temperature 0)
TOOL_IMAGE="python:3.12-slim"
OLLAMA_URL="http://127.0.0.1:11434"

say() { printf '[run.sh] %s\n' "$*" >&2; }
die() { printf '[run.sh] error: %s\n' "$*" >&2; exit 1; }
usage() { sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; }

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
SUBCOMMAND=""
if [ "$COMMAND" = "cloud" ]; then
  [ $# -gt 0 ] || die "cloud needs a subcommand: offers, pilot, run, watch, status, pull, down or merge"
  SUBCOMMAND="$1"; shift
fi

# ---- what the options ask for --------------------------------------------------

MODEL="$LOCAL_MODEL"; DATASETS=""; HELP=0; previous=""
for argument in "$@"; do
  case "$previous" in
    --model) MODEL="$argument" ;;
    --base-url) OLLAMA_URL="$argument" ;;
    --dataset) DATASETS="$DATASETS $argument" ;;
    --datasets) DATASETS="$DATASETS $argument" ;;
  esac
  case "$argument" in
    --model=*) MODEL="${argument#*=}" ;;
    -h|--help) [ "$COMMAND" = pi ] || HELP=1 ;;
  esac
  # benchmark's positional dataset names; `cloud run --datasets A B` lists them after the option.
  if [ "${argument#-}" = "$argument" ]; then
    case "$COMMAND:$previous" in
      benchmark:--*) ;;
      benchmark:*) case " $SUITE " in *" $argument "*) DATASETS="$DATASETS $argument" ;; esac ;;
      cloud:*|reproduce:*) case " $SUITE " in *" $argument "*) DATASETS="$DATASETS $argument" ;; esac ;;
    esac
  fi
  previous="$argument"
done

# ---- checks ----------------------------------------------------------------------

check_python() {
  command -v "$PYTHON" >/dev/null 2>&1 || die "$PYTHON not found; install Python 3.10 or newer"
  "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
    || die "Python 3.10 or newer is required ($("$PYTHON" --version 2>&1))"
}

check_vastai() {
  if ! command -v vastai >/dev/null 2>&1 && [ -z "${VASTAI:-}" ]; then
    say "installing the vast.ai CLI (pip install vastai)"
    "$PYTHON" -m pip install --quiet vastai || die "could not install the vast.ai CLI; run: pip install vastai"
    command -v vastai >/dev/null 2>&1 \
      || die "vastai was installed but is not on PATH; add pip's script folder to PATH, or set VASTAI=/path/to/vastai"
  fi
  local vastai="${VASTAI:-vastai}"
  "$vastai" show user --raw >/dev/null 2>&1 \
    || die "the vast.ai CLI has no working API key: create one at https://cloud.vast.ai/account/ and run: vastai set api-key <key>"
  command -v rsync >/dev/null 2>&1 || die "rsync is required to copy results back"
  ls "$HOME"/.ssh/*.pub >/dev/null 2>&1 \
    || die "no SSH key in ~/.ssh: make one (ssh-keygen -t ed25519) and add it: vastai create ssh-key \"\$(cat ~/.ssh/id_ed25519.pub)\""
}

check_docker() {
  command -v docker >/dev/null 2>&1 \
    || die "Docker is required for local runs: the generated tools run in a locked-down container. Install and start Docker"
  docker info >/dev/null 2>&1 || die "Docker is installed but not running; start it and try again"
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
    say "pulling the model $MODEL (once; this can take a while)"
    ollama pull "$MODEL" >&2
  fi
}

# The Pi extension's settings (.pi/agentaudit.json holds only what differs from its defaults).
pi_setting() {
  "$PYTHON" - "$ROOT/.pi/agentaudit.json" "$1" "$2" <<'PY'
import json, sys
try:
    settings = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    settings = {}
print(settings.get(sys.argv[2]) or sys.argv[3])
PY
}

check_pi() {
  command -v pi >/dev/null 2>&1 \
    || die "Pi is not installed. Install it with: curl -fsSL https://pi.dev/install.sh | sh   (then open a new terminal)"
  # The model the extension will use, if it is an Ollama model (other backends are checked by /audit itself).
  if [ "$(pi_setting backend ollama)" = ollama ]; then
    MODEL="$(pi_setting model qwen3.5:27b)"
    OLLAMA_URL="$(pi_setting baseUrl "$OLLAMA_URL")"
    check_ollama
  fi
  [ "$(pi_setting toolSandbox process)" != docker ] || check_docker
  # Benchmark episodes for /audit to offer: the paper's 50 per prepared dataset, drawn
  # exactly as the benchmark draws them. A preflight only: no model call is made.
  local prepared="" name
  for name in $SUITE; do
    [ -f "$PREPARED/$name/manifest.json" ] && [ ! -d "$ROOT/runs/pi-episodes/$name/subset/episodes" ] \
      && prepared="$prepared $name"
  done
  if [ -n "$prepared" ]; then
    say "writing the benchmark episodes for /audit into runs/pi-episodes:$prepared (no model calls)"
    "$PYTHON" -m agent_audit benchmark --preflight --no-baseline --sample-size 50 --model "$MODEL" \
      --output "$ROOT/runs/pi-episodes" $prepared >/dev/null
  elif [ ! -d "$ROOT/runs/pi-episodes" ]; then
    say "no prepared datasets, so /audit offers no benchmark episodes (./run.sh prepare adds them); examples/ and your own logs work"
  fi
}

check_datasets() {
  local missing=""
  for name in ${DATASETS:-$SUITE}; do
    [ -f "$PREPARED/$name/manifest.json" ] || missing="$missing $name"
  done
  if [ -n "$missing" ]; then
    say "preparing datasets:$missing (downloaded once into .cache/datasets/)"
    "$PYTHON" scripts/prepare_datasets.py $missing
  fi
}

setup() {
  check_python
  case "$COMMAND" in
    setup)
      if (check_vastai); then say "cloud: ready (vast.ai CLI, API key, SSH key)"; else say "cloud: not ready (see above)"; fi
      if (check_docker && check_ollama); then say "local: ready (Docker with $TOOL_IMAGE, Ollama with $MODEL)"
      else say "local: not ready (see above); only needed for local runs"; fi ;;
    reproduce) check_vastai; check_datasets ;;
    verify) check_datasets ;;
    cloud) case "$SUBCOMMAND" in offers|pilot|run|watch|status|pull|down) check_vastai ;; esac
           case "$SUBCOMMAND" in pilot|run) check_datasets ;; esac ;;
    benchmark|ablations) check_docker; check_ollama; check_datasets ;;
    pi) check_pi ;;
  esac
  return 0
}

# ---- run -------------------------------------------------------------------------

cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [ "$SETUP" = 1 ] && [ "$HELP" = 0 ]; then setup; else check_python; fi

case "$COMMAND" in
  setup) ;;
  prepare) exec "$PYTHON" scripts/prepare_datasets.py "$@" ;;
  verify) exec "$PYTHON" scripts/verify_reproduction.py ;;
  reproduce)
    # Nothing is rented unless the data, the draws and the job are the paper's.
    if [ "$HELP" = 0 ]; then
      "$PYTHON" scripts/verify_reproduction.py \
        || die "this checkout would not repeat the paper's run (see above); ./run.sh cloud run runs it anyway"
    fi
    exec "$PYTHON" cloud/launch.py run "$@" ;;
  cloud) exec "$PYTHON" cloud/launch.py "$SUBCOMMAND" "$@" ;;
  benchmark)
    # The paper's settings first; any option given after the command overrides them (the last one wins).
    exec "$PYTHON" -m agent_audit benchmark --model "$LOCAL_MODEL" "${LOCAL_SETTINGS[@]}" --sample-size 50 "$@" ;;
  ablations)
    # Docker for the tools, as for the local benchmark; a later --extra-benchmark replaces this.
    exec "$PYTHON" Ablations/ablate.py run --extra-benchmark "--tool-sandbox docker" "$@" ;;
  score) [ $# -gt 0 ] || die "score needs a run folder: ./run.sh score runs/<run>"
         case "$1" in -*) exec "$PYTHON" -m agent_audit score "$@" ;; *) run="$1"; shift; exec "$PYTHON" -m agent_audit score --run "$run" "$@" ;; esac ;;
  demo) exec "$PYTHON" -m agent_audit demo --windows examples/windows.csv \
          --executor-mode "Is this agent sending more data out than the others?" "$@" ;;
  prompts) exec "$PYTHON" -m agent_audit prompts "$@" ;;
  pi) exec pi "$@" ;;
  chat-episode) exec "$PYTHON" scripts/export_claude_code_session.py "$@" ;;
  test) exec "$PYTHON" -m unittest discover -s tests "$@" ;;
  *) usage; die "unknown command: $COMMAND" ;;
esac
