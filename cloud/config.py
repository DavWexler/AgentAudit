"""What the cloud run serves and how it calls it: shared by the launcher (Mac) and the job (instance).

Every place the cloud setup differs from the Mac q8 run is named here (and in cloud/README.md).
"""
from __future__ import annotations

import os

# ---- models -------------------------------------------------------------------
# served name -> Hugging Face checkpoint. GGUF q8_0 has no fast path in vLLM, so the
# baseline uses Qwen's FP8 checkpoint (8-bit weights like q8_0, a different scheme).
MODELS = {
    "qwen3.5-27b-fp8": "Qwen/Qwen3.5-27B-FP8",
    "qwen3.5-27b-gptq-int4": "Qwen/Qwen3.5-27B-GPTQ-Int4",
    "qwen3.5-27b-bf16": "Qwen/Qwen3.5-27B",
}
# The exact checkpoints the paper's run downloaded (its download.log records each snapshot): the
# download and `vllm serve` ask for these revisions, so a later upload to a repository changes nothing.
MODEL_REVISIONS = {
    "qwen3.5-27b-fp8": "97f5941bf617e31c5e237364a8602ce3f03a551a",
    "qwen3.5-27b-gptq-int4": "8f0c09f227ae570e79617c6d9172b59df9c16081",
    "qwen3.5-27b-bf16": "81a287ca484a5e71148f5beb7f367bb5286d70f9",
}
MAIN_MODEL = "qwen3.5-27b-fp8"
# The study's Ollama names (Ablations/arms.py) -> what the cloud serves in their place.
MODEL_MAP = {
    "qwen3.5:27b-q8_0": "qwen3.5-27b-fp8",      # baseline and every arm: q8_0 GGUF -> FP8
    "qwen3.5:27b": "qwen3.5-27b-gptq-int4",     # q4-model: Q4_K_M GGUF -> GPTQ int4
    "qwen3.5:27b-bf16": "qwen3.5-27b-bf16",     # bf16-model: the same unquantized weights
}
# The arms that need another model, in the order the aux GPU serves them.
AUX_ARMS = (("bf16-model", "qwen3.5-27b-bf16"), ("q4-model", "qwen3.5-27b-gptq-int4"))

# The sampling values Ollama stores with qwen3.5:27b-q8_0 (its params layer:
# presence_penalty 1.5, temperature 1, top_k 20, top_p 0.95) apply to every Mac
# request that leaves them out. The temperature is always sent. Ollama's Go
# runner, which runs qwen3.5, is reported to ignore penalties (ollama#14493), so
# the default sends top_k and top_p only; if a test on the Mac shows Ollama 0.33.3
# does apply presence_penalty 1.5, add it here (launch.py --model-defaults).
MODEL_DEFAULTS = {"top_k": 20, "top_p": 0.95}

# ---- the vLLM servers -----------------------------------------------------------
# One server per GPU (data parallel); the router (cloud/router.py) puts one endpoint in front.
# (AGENT_AUDIT_PORT_OFFSET moves them all, for a dry run beside other servers.)
_OFFSET = int(os.environ.get("AGENT_AUDIT_PORT_OFFSET", "0"))
FIRST_PORT, AUX_PORT, ROUTER_PORT = 8100 + _OFFSET, 8200 + _OFFSET, 9000 + _OFFSET
# max-model-len covers the context-64k arm; the client enforces each arm's own --context
# exactly as Ollama's num_ctx did, so the larger server window changes no request.
VLLM_ARGS = [
    "--max-model-len", "65536",
    "--gpu-memory-utilization", "0.92",
    "--max-num-seqs", "64",
    "--max-cudagraph-capture-size", "64",   # the Mamba (GDN) cache must hold the largest captured batch
    "--enable-prefix-caching",              # "align" mode for Qwen3.5's hybrid layers (experimental)
    "--reasoning-parser", "qwen3",
    "--generation-config", "vllm",          # no checkpoint sampling defaults; the client sends Ollama's
    "--scheduling-policy", "priority",      # the ablation baseline's requests first
    "--limit-mm-per-prompt", '{"image": 0, "video": 0}',   # text only: no vision encoder memory
    "--trust-remote-code",
]
# Speculative decoding with Qwen3.5's own multi-token-prediction layer (launch.py --speculative N, default 2;
# 0 turns it off). Measured on an A100 with 659 of the pilot's requests (runs/cloud-pilot-20261210-1417/mtp-ab):
# one request at a time 95 tok/s instead of 47; 64 at once 498 tok/s per GPU instead of 549; 96-98% of the
# drafts accepted. Episodes are chains of ~120 calls, so latency sets the run's tail. At temperature 0 the
# replies are not token-identical to a run without it (4 of 16 were): batched verification rounds differently.
def speculative_args(tokens: int) -> list[str]:
    if tokens <= 0:
        return []
    return ["--speculative-config", f'{{"method": "mtp", "num_speculative_tokens": {tokens}}}']


# The aux GPU serves the bf16 and int4 arms, which run the baseline's settings (32K).
AUX_VLLM_ARGS = [arg if arg != "65536" else "32768" for arg in VLLM_ARGS]
# The paper's run got vLLM 0.35.0 (each instance's cloud-run.json records the version); pinned here so a
# rerun serves the model with the same engine. vLLM >= 0.17 serves Qwen3.5.
IMAGE = "vllm/vllm-openai:v0.35.0"

# ---- how AgentAudit runs ----------------------------------------------------------
BASE_URL = f"http://127.0.0.1:{ROUTER_PORT}/v1"
# The Mac q8 run's settings (python tools, 32K context, timeout 3600, 2000 calls), with the timeout doubled: a request
# may wait in the server's queue behind a few hundred others before it starts.
COMMON = ["--tool-mode", "python", "--context", "32768", "--timeout", "7200", "--max-calls", "2000"]
SAMPLE_SIZE = 50
SUBSET_SIZE = 10

# ---- the paper's instances -------------------------------------------------------
# What the paper's run (2026-12-10/11) rented: A100 SXM4 80 GB, one instance per dataset, GPUs sized to each
# dataset's work (on 2 or more GPUs the last one is the aux GPU). `launch.py run` uses these by default.
GPU_NAME = "A100_SXM4"
PAPER_GPUS = {"r-judge": 2, "tau-bench": 4, "swe-agent": 4, "trail-swe": 8}
# Hours after which an instance is destroyed whatever its state (the cost cap). R-Judge on 2 GPUs took
# 6.9 h, so its cap was raised to 12; the others finished in 3.5-4.6 h.
MAX_HOURS = 7.0
PAPER_MAX_HOURS = {"r-judge": 12.0}
# records_sha256 of each prepared dataset the paper's run uploaded (manifest.json, written by
# scripts/prepare_datasets.py with its defaults). launch.py warns when yours differ: the sources changed.
PAPER_RECORDS_SHA256 = {
    "r-judge": "7c94dca03f14a6553cd06dbb30cec3d29057e421253618a90d09ef05ed48fd19",
    "tau-bench": "7ec57c69f21d27f0cc77843bd257732df6093454d493ac61331c30dd60742758",
    "swe-agent": "e41fab14c41706290a219afd464fb0b56a24d11f7f9f54640f247a8a7322e3d5",
    "trail-swe": "6afe38dcdd61cac758f491e767d5adce2982c7c6bc8835218b728ddfa4cd5eb5",
}

# ---- the pilot --------------------------------------------------------------------
# Arms of each stage (the reasoning arm was among them until it was dropped from the study on 2026-12-11).
PILOT_ARMS = ("replay", "no-debate", "query-tools", "no-tool-tests", "one-decomposition-round")
PILOT_EPISODES = 4   # per dataset: benchmark sample and ablation subset alike (2 yes, 2 no)

# Tokens per full episode measured on the Mac (runs/benchmark-27b-q3-v3 and q8-v3-n50): to scale a
# pilot on one dataset to the others.
EPISODE_TOKENS = {"r-judge": (303_000, 46_000), "tau-bench": (443_000, 65_000),
                  "swe-agent": (537_000, 71_000), "trail-swe": (675_000, 59_000)}
JUDGE_TOKENS = {"r-judge": (1_500, 110), "tau-bench": (8_300, 200), "swe-agent": (21_000, 450),
                "trail-swe": (156_000, 9_600)}
