# AgentAudit on vast.ai

`./run.sh reproduce` (or `./run.sh cloud <command>`) runs everything below through `cloud/launch.py`; the
commands here call it directly. Runs the benchmark (50 balanced episodes per dataset, plus the LLM-judge baseline) and the
ablation study (every arm, 10 episodes per dataset) on rented GPUs. Each dataset gets its own
instance:

- vLLM runs one copy per GPU, with `cloud/router.py` putting one sticky endpoint in front.
- Optionally, one GPU of each instance (the "aux" GPU) serves the bf16 and int4 arms, then joins as another replica.
- Episodes run concurrently. Each request is still one call at a time, as on the Mac.

**These results are a separate run.** They are not a continuation of the Mac q8 run; see
[How the cloud run differs](#how-the-cloud-run-differs-from-the-mac-q8-run).

## Setup (once)

`./run.sh setup` does the first step and checks the others.

```bash
pip install vastai
```

```bash
vastai set api-key <key from https://cloud.vast.ai/account/>
```

```bash
vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)"
```

If the key has a passphrase, load it into the agent (`ssh-add ~/.ssh/id_ed25519`): the launcher's ssh
runs with `BatchMode=yes` and cannot ask for it. `launch.py` stops before renting when none of
`~/.ssh/*.pub` is on your vast.ai account.

Optional: a Hugging Face read token (`export HF_TOKEN=hf_...` or `huggingface-cli login`) makes the
weight downloads faster; anonymous, the pilot's 30 GB took 14 minutes. The launcher copies it over
ssh into `/workspace/hf_token` (readable by root only) and never into the instance's settings.

`launch.py` only calls the `vastai` CLI (from `PATH`, or `$VASTAI`), and the CLI reads its own
key file. The key never appears in this repository or on the command line. The prepared datasets
must exist under `.cache/datasets/prepared/` (`./run.sh prepare`). The launcher warns when one differs from
the paper's (`config.PAPER_RECORDS_SHA256`); `./run.sh verify` checks the data, the episode draws, the
jobs, the vLLM image and the model snapshots against `paper_run.json`, and `./run.sh reproduce` runs
nothing unless all of them match. The weights are downloaded and served at the snapshots the paper's
run used (`config.MODEL_REVISIONS`).

## Look at the market (free, rents nothing)

```bash
python3 cloud/launch.py offers --gpus 1,2,4
```

## Pilot

The pilot runs one dataset on 1 GPU with 4 episodes (2 yes, 2 no), the benchmark and judge, and
two arms per ablation stage. It then measures throughput and extrapolates the full run's time
and cost:

```bash
python3 cloud/launch.py pilot --dataset r-judge --gpus 1 --gpu-name A100_SXM4
```

What happens:

1. It prints the chosen offer and the estimated cost, then waits for you to type `yes`.
2. It rents the instance and uploads the code and the dataset.
3. The instance downloads the FP8 weights and starts vLLM and the job.
4. `launch.py` stays in the foreground and pulls results every 5 minutes.
5. When the job finishes it pulls everything, destroys the instance, and runs `estimate.py`.

`--max-hours 4` destroys the instance whatever its state (the cost cap). To keep a failed
instance for inspection, add `--keep-on-failure`. Run the estimate again at any time:

```bash
python3 cloud/estimate.py runs/cloud-<date> --gpus 2 4 8 --dph-per-gpu 1.1
```

## Full run

```bash
python3 cloud/launch.py run
```

The defaults are the paper's run: A100 SXM4 (`--gpu-name A100_SXM4`), `--gpus
r-judge=2,tau-bench=4,swe-agent=4,trail-swe=8`, and caps of 12 h for R-Judge and 7 h for the others. The vLLM
image is pinned to the version that run got (`vllm/vllm-openai:v0.35.0`).

**Waiting for GPUs.** When no fitting offer is for rent, the dataset waits and the others start. Each check
(every `--interval`, 5 min) searches again and rents the cheapest fitting offer as soon as one appears. That
offer must keep the total within `--max-cost`. Waiting lasts up to `--wait-hours` (72; 0 fails at once).
`watch` does the waiting too, so a stopped launcher that is started again with `watch --run` keeps waiting. An
instance that never becomes reachable, or fails its upload, is destroyed and replaced, up to three times.

To size differently, pick the GPU counts from the pilot's estimate. On an instance with 2 or more GPUs, the last GPU
is the aux GPU (so `4` means 3 FP8 replicas plus the aux GPU); `--no-aux` makes it a replica too
and skips the bf16 and int4 arms. The pilot never has an aux GPU. Other flags:

- `--split`: two instances per dataset, one for its benchmark and judge and one for its study. vast.ai
  has few 8-GPU machines; with `--split` smaller ones do. `--gpus` then names jobs, for example
  `r-judge-benchmark=2,r-judge-ablations=4`, and each job's results go to `runs/cloud-<date>/<job>/`
  (`merge` joins them). The aux GPU belongs to the study's instance.
- `--speculative 2`: MTP draft tokens on the main model's servers (the default; `0` turns it off).
  If vLLM fails to start twice with it, `job.py serve` drops it and records `speculative_dropped`.
- `--no-benchmark`: run the ablation study only.
- `--arms A B ...`: run only those arms.
- `--datasets D ...`: run only those datasets.
- `--max-hours H`: the cost cap for every instance (default: 12 for R-Judge, 7 for the others).
- `--cap NAME=HOURS`: a different cap for one instance (also on `watch`).
- `--wait-hours H`: how long a dataset waits for its GPUs.
- `--max-cost DOLLARS`: rent nothing that could cost more in total.

## Monitor, pull, stop

```bash
python3 cloud/launch.py status --run runs/cloud-<date>
```

```bash
python3 cloud/launch.py watch --run runs/cloud-<date>
```

```bash
python3 cloud/launch.py pull --run runs/cloud-<date>
```

```bash
python3 cloud/launch.py down --run runs/cloud-<date> trail-swe
```

```bash
python3 cloud/launch.py merge --run runs/cloud-<date>
```

What each command does:

- `status`: progress per dataset (episodes done, arms done, server load) and the money spent so far.
- `watch`: resumes watching, for example after the Mac slept or the terminal closed.
- `pull`: copies the results now.
- `down`: pulls, then destroys the instance. With no dataset named, it does this for all of them.
- `merge`: builds `runs/cloud-<date>/benchmark/` and `runs/cloud-<date>/ablations/` from the
  per-dataset folders, then writes `summary.md` in each.

Each instance's logs are in `runs/cloud-<date>/<dataset>/logs/` (vLLM, router, benchmark,
ablations) and its server load is in `metrics.jsonl`. A finished instance writes `DONE`; a
failed one writes `FAILED`. The job restarts a crashed task, and both AgentAudit and the ablation
scheduler resume from what is on disk.

## How the cloud run differs from the Mac q8 run

Report it as its own run (for example "cloud FP8, vLLM"), never pooled with
`runs/benchmark-27b-q8-v3-n50`. `cloud-run.json` in each dataset folder records the job's
settings and the vLLM version.

| | Mac q8 run | Cloud run | Effect |
|---|---|---|---|
| Weights | `qwen3.5:27b-q8_0` (GGUF Q8_0) | `Qwen/Qwen3.5-27B-FP8` | Both are 8-bit, but the schemes differ, so the logits differ slightly |
| q4 arm | `qwen3.5:27b` (Q4_K_M GGUF) | `Qwen/Qwen3.5-27B-GPTQ-Int4` | A different 4-bit method |
| bf16 arm | `qwen3.5:27b-bf16` | `Qwen/Qwen3.5-27B` | The same weights |
| Server | Ollama 0.33.3 (llama.cpp), one request at a time | vLLM, many requests batched together | Different kernels and numerics |
| Temperature 0 | Close to deterministic | Not bit-exact: batch composition changes floating-point sums | Two cloud runs can differ from each other too |
| Benchmark temperature | 0.2 (the command left out `--temperature`) | 0 (`--benchmark-temperature`) | Pass `--benchmark-temperature 0.2` to match the Mac |
| Sampling defaults | Ollama's model params: top_k 20, top_p 0.95, presence_penalty 1.5 (possibly ignored by Ollama's runner) | top_k 20, top_p 0.95 sent explicitly, no presence penalty | See `config.MODEL_DEFAULTS`; change it with `--model-defaults` |
| Thinking off | Ollama `think: false` | `chat_template_kwargs.enable_thinking: false` | Same intent; the reasoning arm sets it to true |
| JSON | Ollama `format: json` | `response_format: json_object` (xgrammar) | Different constrained decoders |
| A reply that is not valid JSON | Ended the episode (or judge answer) at once | Repaired once with the parse error as feedback, like a reply that fails validation (`provider.InvalidJSON`, since 2026-12-10, on both backends) | The pilot lost 1 of 4 R-Judge episodes to it; the trace now keeps the start of the bad reply |
| Context | `num_ctx` 32768 | Server window 65536 (for the context-64k arm); the client enforces each arm's `--context` exactly | No request differs |
| Request timeout | 3600 s | 7200 s | A request can wait in vLLM's queue first |
| Tool sandbox | Docker (`python:3.12-slim`) | Process sandbox (`--tool-sandbox process`): isolated Python 3.12, no network, no writes, no processes, rlimits, user `nobody` | 581 of 583 saved tool runs were identical; the other 2 also differ between two Docker runs (set order) |
| Speculative decoding | None | Qwen3.5's MTP layer drafts 2 tokens (`--speculative 2`), main model only; the bf16 and int4 arms run without it | Same output distribution; at temperature 0 not token-identical to a run without it (4 of 16 replayed replies were identical). One request at a time it doubled tokens/s (47 → 95); 64 at once it cost 9% of throughput (549 → 498 tok/s per A100) |
| Concurrency | One episode at a time | All episodes at once; the ablation baseline is scheduled first | Same per-episode call order; only timing differs |

Things that are the same: prompts, arms, episode draws (the same seeds and balanced sampling),
the judge, scoring, and `parallel_requests` 1 inside each episode.

## Files

- `launch.py`: the Mac side (offers, rent, upload, watch, pull, destroy, merge).
- `job.py`: the instance side (`serve` for vLLM and the router, `work` for the tasks, `status`).
- `start.sh`: the instance's entry point.
- `config.py`: models, server flags and run settings, with every cloud difference named.
- `router.py`: a sticky, least-loaded router across the vLLM servers.
- `estimate.py`: extrapolates the pilot.
- `check_sandbox.py`: compares the process sandbox with Docker on saved toolkits.
- `fake_vllm.py`: the demo backend behind vLLM's API, for tests and dry runs.
- `test_sandbox_linux.sh`: runs the sandbox tests on Linux as root.
