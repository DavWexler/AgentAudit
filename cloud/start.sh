#!/bin/bash
# Starts the job on a cloud instance; launch.py runs it over ssh after uploading the code and data.
# It returns at once: the servers and the work run on, detached, each under a restart loop, and
# survive the ssh session. Running it again starts nothing that is already running.
set -u
cd "$(dirname "$0")/.." || exit 1
JOB=${JOB:-/workspace/job.json}
RUN=$(python3 -c "import json; print(json.load(open('$JOB'))['run'])")
LOGS=$RUN/logs
mkdir -p "$LOGS"
say() { echo "$(date '+%F %T') $*" >>"$LOGS/start.log"; }

if pgrep -f "cloud/job.py work" >/dev/null; then say "already running"; exit 0; fi
# launch.py copies your Hugging Face token here when you have one (faster, unthrottled downloads).
if [ -s /workspace/hf_token ]; then export HF_TOKEN=$(cat /workspace/hf_token); fi
say "starting; vllm $(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null)"

# The weights, once, before any server starts (several servers would otherwise all fetch them).
# The aux models download in the background meanwhile; vllm serve finds them in the cache.
fetch() {
  python3 - "$@" >>"$LOGS/download.log" 2>&1 <<'PY'
import json, sys, time
sys.path.insert(0, "cloud")
import config
from huggingface_hub import snapshot_download
for name in sys.argv[1:]:
    started = time.time()
    path = snapshot_download(config.MODELS[name], revision=config.MODEL_REVISIONS[name],
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py",
                                             "*.tiktoken"])
    print(f"{name}: {path} in {time.time() - started:.0f} s", flush=True)
PY
}
AUX=$(python3 -c "import json; j=json.load(open('$JOB')); print('yes' if j.get('aux_gpu') is not None else '')")
fetch qwen3.5-27b-fp8 || { say "download of the main model failed; see download.log"; echo download > "$LOGS/FAILED"; exit 1; }
say "main model downloaded"
[ -n "$AUX" ] && (fetch qwen3.5-27b-bf16 qwen3.5-27b-gptq-int4 && say "aux models downloaded") &

setsid nohup bash -c "while true; do python3 cloud/job.py serve --job '$JOB' >>'$LOGS/serve.log' 2>&1; sleep 10; done" \
  >/dev/null 2>&1 < /dev/null &
setsid nohup bash -c "until [ -f '$LOGS/DONE' ] || [ -f '$LOGS/FAILED' ]; do
    python3 cloud/job.py work --job '$JOB' >>'$LOGS/work.log' 2>&1; sleep 30; done" \
  >/dev/null 2>&1 < /dev/null &
say "serve and work started"
