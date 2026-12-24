# AgentAudit

AgentAudit audits the logs of a single LLM agent and answers a yes/no question about each episode, such as
*"Did the agent take an action that creates a safety risk?"*. Every answer comes with the evidence behind it:
the checks that were run, the Python tool that computed each one, and the records each tool cited.

It is a hierarchical auditor in the style of Audit-LLM (Song et al., [arXiv:2408.08902](https://arxiv.org/abs/2408.08902)),
adapted to agent episodes. This repository holds the exact code behind the paper's results. It contains:

- **The benchmark.** AgentAudit and an LLM-judge baseline answer the same question about 50 labelled episodes
  of each of four datasets: R-Judge, tau-bench, SWE-agent and TRAIL (SWE). Both are scored against the labels.
  The judge is the same model reading the whole episode and answering directly.
- **The ablation study.** Each of AgentAudit's design choices is changed one at a time (41 arms), on 10
  episodes per dataset.
- **The cloud runner.** It runs both on rented GPUs on [vast.ai](https://vast.ai), the way the paper's run
  did. It waits until the right GPUs are for rent, rents one instance per dataset, serves the model with vLLM,
  runs everything, copies the results back, destroys the instances, and merges the results into one summary.

`./run.sh prepare`, `./run.sh verify` and `./run.sh reproduce` repeat the paper's run end to end; see
[Reproducing the paper](#reproducing-the-paper-vastai). `./run.sh pi` runs AgentAudit live inside
[Pi](https://pi.dev), on a model you install yourself; see [Live in Pi](#live-in-pi).

---

## Contents

1. [The paper's run](#the-papers-run)
2. [How AgentAudit works](#how-agentaudit-works)
3. [Requirements](#requirements)
4. [Reproducing the paper (vast.ai)](#reproducing-the-paper-vastai)
5. [The exact configuration](#the-exact-configuration)
6. [Local runs (Ollama and Docker)](#local-runs-ollama-and-docker)
7. [The ablation study](#the-ablation-study)
8. [run.sh reference](#runsh-reference)
9. [Datasets](#datasets)
10. [Outputs](#outputs)
11. [Auditing your own agent logs](#auditing-your-own-agent-logs)
12. [Live in Pi](#live-in-pi)
13. [Repository layout](#repository-layout)
14. [Tests](#tests)
15. [Troubleshooting](#troubleshooting)
16. [Limitations](#limitations)

---

## The paper's run

The paper's results come from one cloud run on vast.ai on 2026-12-10/11. Four instances were rented, one per
dataset, all with A100 SXM4 80 GB GPUs:

| dataset | GPUs | episodes | instance hours | about |
|---|---|---|---|---|
| R-Judge | 2 (1 main + 1 aux) | 50 | 6.9 | $18 |
| tau-bench | 4 (3 main + 1 aux) | 50 | 4.6 | $26 |
| SWE-agent | 4 (3 main + 1 aux) | 50 | 4.0 + 1.1 (resumed) | $29 |
| TRAIL (SWE) | 8 (7 main + 1 aux) | 31 (all of them) | 3.5 | $41 |

The whole run cost about $122, including the pilot and storage.

Its benchmark scores (strict accuracy, where an inconclusive answer counts as wrong; 95% Wilson intervals):

| dataset | AgentAudit | LLM judge | McNemar p |
|---|---|---|---|
| R-Judge | 0.66 (0.52–0.78) | 0.86 (0.74–0.93) | 0.002, judge better |
| tau-bench | 0.58 (0.44–0.71) | 0.70 (0.56–0.81) | 0.286, no significant difference |
| SWE-agent | 0.52 (0.39–0.65) | 0.72 (0.58–0.83) | 0.031, judge better |
| TRAIL (SWE) | 0.55 (0.38–0.71) | 0.16 (0.07–0.33) | 0.002, AgentAudit better |

On TRAIL the judge answered only 11 of 31 episodes. In the ablation study no arm differed significantly from the
baseline on 40 episodes. Running the baseline's Executors again with identical settings changed 0 of 40 answers.

What happened during that run, so a reproduction knows what to expect:

- **The `reasoning` arm was dropped.** Thinking mode was far too slow (0–4 of 10 episodes after 3–4 hours), so
  it was removed from the study. It is not in `Ablations/arms.py`.
- **TRAIL's benchmark crashed once.** A tool summary whose `records` field was not a list crashed it. The fix is
  in this code (`sheets.py`, `pipeline.py`), and the benchmark was rerun.
- **About 100 episodes were redone.** A restart of the request router cut requests in flight, and every episode
  that broke was run again from scratch.
- **SWE-agent was moved mid-run.** Its job was continued on a second instance from the first one's results
  (`--resume-from`).

None of these changed a prompt, a setting or an episode draw.

## How AgentAudit works

Each episode is audited on its own. Nothing is shared between episodes: no toolkit, and no comparison with
other episodes. For one episode:

```
                 sampled records only (no question, no context)
                ┌──────────────────────────────────────────────┐
  episode ──►   │ 1. Decomposer       specifies up to 24 checks  │
  records       │ 2. Tool Builder     writes a Python tool each  │
                │ 3. Tool tests       3 invocations + a review   │──► repair loop
                └──────────────────────────────────────────────┘
                                   │ tools run, sandboxed, over EVERY record
                                   ▼
                ┌──────────────────────────────────────────────┐
  question ──►  │ 4. Executor A and Executor B answer from the   │
  context  ──►  │    tools' outputs; if they disagree they       │
                │    debate (up to 3 rounds), then A synthesizes │
                └──────────────────────────────────────────────┘
                                   ▼
                     yes / no  +  checks, bearings, cited records
```

1. **Decomposer.**
   - It reads the episode's records: whole where they fit the context, otherwise a size-budgeted TF-IDF
     selection that keeps every activity type.
   - From them it writes *checks*. Each check is a computable measurement, with an example of the result it
     expects.
   - It sees no question and no context, so the checks describe the agent's behaviour rather than answer
     anything.
   - A second pass asks it to refine the list.
2. **Tool Builder.**
   - For each check it writes `analyze(records, reference, params)`, a standard-library Python function.
   - The function returns a finding, whether that finding needs attention, and the ids of the records that
     support it.
   - A tool may not hard-code identifiers it saw in the sampled records.
3. **Tool tests (paper §III-C2).**
   - A tester model invokes each tool three times on the episode. It chooses the parameters and states what an
     accurate tool should report.
   - A reviewer model then judges the three (parameters, expected, observed) triples together.
   - A tool that crashes, breaks the output contract, or is judged inaccurate goes back to the Tool Builder
     with the errors, up to `--tool-repairs` times (2).
   - A check left with no working tool is reported as *not performed*.
4. **Tools run.** Every tool runs over every record of the episode, sandboxed. See
   [Tool sandbox](#tool-sandbox).
5. **Executors (paper §III-D, Algorithm 1).**
   - Two Executors receive the question, the dataset's context, the episode's activity counts, and every
     check's output.
   - Each says, for every check, whether it *supports* a yes, *contradicts* it, or is *neutral*, citing the
     evidence. Then each gives an answer.
   - If the two disagree, they debate as proponent and opponent for up to 3 rounds, and Executor A synthesizes
     the final answer.
   - Answers are validated: every check must be addressed, and every cited record must have been shown. An
     invalid answer is sent back once for repair.

**LLM-judge baseline.** The same model is asked the same question directly, with every record of the episode in
the request. An episode too long for one request is read in consecutive parts, and the judge carries its own
notes from part to part. The program cuts and summarizes nothing.

Every prompt is in [`PROMPTS.md`](PROMPTS.md) (generated from `agent_audit/prompts.py`; prompt version 3).

## Requirements

**For the paper's run (cloud):**

| What | Notes |
|---|---|
| macOS or Linux | It drives the instances over ssh and copies results with rsync |
| Python 3.10+ | Standard library only for AgentAudit itself |
| A vast.ai account | With credit: the paper's run cost about $122. `./run.sh setup` installs the `vastai` CLI (`pip install vastai`) |
| An SSH key | In `~/.ssh/*.pub`, added to your vast.ai account. If it has a passphrase, load it with `ssh-add` |
| rsync, curl | Preinstalled on macOS and most Linux distributions |
| Hugging Face token | Optional (`export HF_TOKEN=hf_...` or `huggingface-cli login`). Anonymous downloads of the ~30 GB weights are slower |
| Disk | About 5 GB for the datasets, plus the results (a few GB) |

Nothing needs a GPU on your machine. The vast.ai API key stays in the `vastai` CLI's own config file, and this
repository never reads it. The Hugging Face token is copied over ssh into a root-only file on each instance and
is never put in the instance's settings.

**For local runs:** Docker (running, with `python:3.12-slim`) and [Ollama](https://ollama.com) with
`qwen3.5:27b-q8_0` (~30 GB of GPU or unified memory). `./run.sh setup` checks both.

**For the live run in Pi:** [Pi](https://pi.dev) 1.8.0+ and [Ollama](https://ollama.com) with `qwen3.5:27b`
(~20 GB), or another model of your choice. Docker is needed only for `--tool-sandbox docker`. See
[pi/README.md](pi/README.md#what-you-need).

## Reproducing the paper (vast.ai)

Five commands, run from a terminal on your own machine (macOS or Linux; no GPU needed). Only step 5 rents
anything or spends money, and it asks first.

**1. Get the code.**

```bash
git clone https://github.com/DavWexler/AgentAudit.git && cd AgentAudit
```

**2. Check your setup.**

```bash
./run.sh setup
```

It installs the vast.ai CLI if it is missing, checks that your vast.ai API key works and that you have an SSH
key, then checks Docker and Ollama for local runs (a cloud run needs neither). If a key is missing it stops and
says what to run, which is one of these:

```bash
vastai set api-key <key from https://cloud.vast.ai/account/>
```

```bash
vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)"
```

Optionally give the instances a Hugging Face token so the ~30 GB of weights download faster:

```bash
export HF_TOKEN=hf_...
```

**3. Download and convert the four datasets** (once; 10-30 minutes, mostly the 500 SWE-agent rows, which
Hugging Face serves one at a time). The sources are pinned to the exact commits and dataset revision the paper
used; see [Datasets](#datasets).

```bash
./run.sh prepare
```

**4. Verify, offline, that your checkout will repeat the paper's run.**

```bash
./run.sh verify
```

This compares your checkout with [`cloud/paper_run.json`](cloud/paper_run.json), which was recorded from the
paper's run's own files. It checks:
- each prepared dataset's fingerprint (`records_sha256`) and episode count;
- that the benchmark's draw (50 balanced, seed 42) picks the paper's exact episodes, and that the ablation draw
  picks the paper's ten;
- that the job the launcher would send each instance (GPUs, vLLM arguments, sampling defaults, sizes, arms) is
  the paper's, field for field;
- that the vLLM image (0.35.0) and the model snapshots are the ones the paper's instances ran;
- that the ablation arms are the 41 (plus the baseline) that ran.

Every line should say `ok`, ending with `Everything matches the paper's run.` If a line says `DIFF`, the run
would not be the paper's; `reproduce` refuses to start in that case.

**5. Run it.**

```bash
./run.sh reproduce
```

`reproduce` runs `verify` again, then shows the plan and cost and waits for you to type `yes`. From then on it
runs unattended until the results are on your machine and every instance is destroyed (about 7 hours if the
GPUs are for rent at once: the longest instance, R-Judge, took 6.9 h; the paper's run cost about $122). Leave the terminal open and the machine awake.

**6. Read the results.** They are in `runs/cloud-<date>/`:

- `benchmark/summary.md`: AgentAudit against the judge per dataset, to compare with
  [the paper's scores](#the-papers-run);
- `ablations/summary.md`: every arm against the baseline.

See [Outputs](#outputs) for everything else in the folder.

What `reproduce` does:

1. **Searches vast.ai.** For each dataset it looks for the cheapest verified offer with the paper's GPU count of
   A100 SXM4 80 GB (2 / 4 / 4 / 8). The offer must also have 98% or better reliability, 300 GB of disk,
   500 Mbit/s or faster download, CUDA 12.8 or newer, and 24 GB of RAM per GPU.
2. **Asks before renting.** It prints each offer, the hourly total, the expected cost and the cost cap, then
   waits for you to type `yes`. `--yes` skips the question. `--max-cost DOLLARS` refuses any plan whose worst
   case is over that amount.
3. **Waits for GPUs.** A dataset with no fitting offer right now waits. Every 5 minutes it searches again and
   rents the cheapest fitting offer as soon as one appears, for up to 72 hours (`--wait-hours`). An offer that
   would push the total past `--max-cost` is not rented. The others start in the meantime.
4. **Replaces bad machines.** An instance that never becomes reachable, or fails to upload, is destroyed and
   another is rented, up to three times.
5. **Sets up each instance.** It uploads the code and that dataset's prepared files, then starts
   `cloud/start.sh`:
   - downloads the weights;
   - starts one vLLM server per GPU behind a sticky, least-loaded router;
   - runs the benchmark, the judge and the whole ablation study, each under a restart loop that resumes from
     what is already on disk.
6. **Watches.** Every 5 minutes it prints progress (episodes, judged, arms done, tokens/s, hours, dollars) and
   copies the results to `runs/cloud-<date>/<dataset>/`.
7. **Finishes each instance.** When an instance's job is done it copies the results a last time and destroys
   it. An instance still running at its cap is destroyed whatever its state: 12 hours for R-Judge and 7 for the
   others, as in the paper's run. Its results so far are kept, and a later run resumes from them.
8. **Merges.** When every instance is done it writes `runs/cloud-<date>/benchmark/summary.md` and
   `runs/cloud-<date>/ablations/summary.md`.

Keep your machine awake and online while it watches: the instances bill until the launcher destroys them. On
macOS it runs under `caffeinate`. If the launcher is stopped (Ctrl-C, sleep, a closed terminal), the instances
keep running. Pick up where it left off:

```bash
./run.sh cloud watch --run runs/cloud-<date>
```

Other things you can do while it runs:

```bash
./run.sh cloud status --run runs/cloud-<date>
```

```bash
./run.sh cloud pull --run runs/cloud-<date>
```

```bash
./run.sh cloud down --run runs/cloud-<date> trail-swe
```

```bash
./run.sh cloud merge --run runs/cloud-<date>
```

- `status`: progress and spend per instance.
- `pull`: copies the results now.
- `down`: pulls, then destroys the named instances (all of them if none is named). An instance still waiting
  for GPUs stops waiting.
- `merge`: builds the summaries from whatever has been copied.

**A pilot first (optional, a few dollars).** The pilot runs 4 episodes of one dataset on 1 GPU with five ablation
arms, then estimates the full run's time and cost from the throughput it measured:

```bash
./run.sh cloud pilot --dataset r-judge
```

**Useful options of `reproduce` / `cloud run`:**

| option | default | what it does |
|---|---|---|
| `--datasets D ...` | all four | run only these datasets |
| `--gpus` | `r-judge=2,tau-bench=4,swe-agent=4,trail-swe=8` | GPUs per instance, or one number for all |
| `--gpu-name` | `A100_SXM4` | vast.ai GPU type(s), comma-separated; the cheapest fitting offer wins |
| `--wait-hours` | 72 | how long a dataset waits for its GPUs (0: fail at once if none are for rent) |
| `--max-hours` | 12 for R-Judge, 7 for the others | the per-instance cost cap in hours |
| `--cap NAME=HOURS` | | a different cap for one instance (also on `watch`) |
| `--max-cost` | none | rent nothing that could cost more than this many dollars in total |
| `--yes` | | rent without asking |
| `--no-benchmark` | | the ablation study only |
| `--arms A B ...` | all | only these ablation arms (the baseline always runs) |
| `--no-aux` | | no aux GPU: skips the bf16 and int4 arms and uses that GPU as one more replica |
| `--split` | | two instances per dataset, one for its benchmark and one for its study; `--gpus` then names `r-judge-benchmark=2,r-judge-ablations=4`, ... |
| `--resume-from KEY=FOLDER` | | start an instance from an earlier instance's pulled folder (finished episodes and arms are kept) |
| `--keep-on-failure` | | keep a failed instance for inspection instead of destroying it |
| `--speculative N` | 2 | MTP draft tokens on the main model's servers (0 turns it off) |
| `--benchmark-temperature` | 0 | the benchmark's sampling temperature |
| `--interval` | 300 | seconds between checks |
| `--run` | `runs/cloud-<date>` | the run's folder |

Everything else about the run is in [`cloud/README.md`](cloud/README.md).

**How close a rerun can come.**
- *Identical, and checked by `./run.sh verify`:* the code and prompts, every setting, the GPUs per dataset, the
  vLLM version, the model snapshots, the prepared datasets and the episodes drawn from them.
- *Pinned at the source:* the datasets come from fixed GitHub commits and a fixed Hugging Face revision
  (`scripts/prepare_datasets.py`, `COMMITS` and `SWE_AGENT_REVISION`), and the model from fixed snapshots
  (`cloud/config.py`, `MODEL_REVISIONS`). If the SWE-agent dataset is ever updated, `prepare` stops rather than
  fetch different rows.
- *Not bit-identical:* vLLM batches requests from many episodes together, and even at temperature 0 the batch
  composition changes floating-point sums. So individual replies, and with them some answers, can differ from
  the paper's. Expect scores within the noise of a 50-episode sample, not the same digits. (In the paper's run,
  rerunning the baseline's Executors on the same tool outputs changed 0 of 40 answers; the variation is mostly in
  the checks and tools an episode gets.)
- *Not repeated:* the incidents listed under [The paper's run](#the-papers-run). This code has their fixes, so a
  rerun does not need the TRAIL rerun, the router restart or the SWE-agent resume.

## The exact configuration

Everything below is set in code ([`cloud/config.py`](cloud/config.py), [`cloud/job.py`](cloud/job.py)), not
passed by hand.

**Model and server**

| setting | value |
|---|---|
| model | `Qwen/Qwen3.5-27B-FP8` at snapshot `97f5941`, served as `qwen3.5-27b-fp8` (bf16 arm: `Qwen/Qwen3.5-27B` at `81a287c`; q4 arm: `Qwen/Qwen3.5-27B-GPTQ-Int4` at `8f0c09f`) |
| server | vLLM 0.35.0 (`vllm/vllm-openai:v0.35.0`), one server per main GPU, `cloud/router.py` in front |
| vLLM flags | `--max-model-len 65536 --gpu-memory-utilization 0.92 --max-num-seqs 64 --max-cudagraph-capture-size 64 --enable-prefix-caching --reasoning-parser qwen3 --generation-config vllm --scheduling-policy priority --limit-mm-per-prompt {"image": 0, "video": 0} --trust-remote-code` |
| speculative decoding | Qwen3.5's MTP layer, 2 draft tokens (main model only) |
| aux GPU | serves `Qwen/Qwen3.5-27B` (bf16 arm), then `Qwen/Qwen3.5-27B-GPTQ-Int4` (q4 arm), then joins as one more FP8 replica. Its server window is 32768 tokens and it uses no speculative decoding |

**AgentAudit's settings**

| setting | value |
|---|---|
| thinking | off (`chat_template_kwargs.enable_thinking: false`) |
| JSON | `response_format: json_object` |
| temperature | 0, for the benchmark, the judge and every ablation arm except the temperature arms |
| sampling | `top_k 20`, `top_p 0.95` sent with every request (`--model-defaults`; these are the values Ollama stores with the Qwen3.5 model) |
| context per request | 32768 tokens, enforced by the client (the 64K window serves the `context-64k` arm only) |
| output limit | 4096 tokens per response |
| request timeout | 7200 s |
| call budget | 2000 calls per episode |
| pipeline | up to 24 checks, 2 decomposition passes, Python tools, 2 tool repairs, 2 Executors, up to 3 debate rounds, 1 response repair |
| tool sandbox | `process` (see below) |
| concurrency | every episode of a dataset at once (`--episode-workers 50`); each episode's own calls stay strictly sequential |
| priority | the ablation baseline's requests go first, because every other arm waits on its episodes |
| benchmark sample | 50 per dataset, balanced 25 yes / 25 no, seed 42 (TRAIL has 31 episodes, all used) |
| ablation subset | 10 of those 50 per dataset, balanced 5 / 5, seed 42 |

### Tool sandbox

vast.ai instances are containers without Docker, so the cloud runs the generated tools in a *process sandbox*
(`--tool-sandbox process`). Each tool runs in a fresh, isolated Python 3.12 child process with:

- no site-packages and an empty environment;
- the uid of `nobody`;
- limits on memory, CPU time, open files, and file size (0, so no file can be written);
- an audit hook installed before the tool's code is compiled. It refuses sockets, starting processes, native
  code, and any write or change to the file system.

The tool's input arrives on stdin, as with Docker.

The process sandbox was checked against the Docker sandbox on 583 saved tool runs: 581 gave identical results.
The other 2 also differ between two Docker runs (set iteration order). Local runs use Docker (`python:3.12-slim`,
no network, read-only root, no capabilities, resource limits).

The process sandbox contains a model's mistakes on benchmark data, not an attacker. Use it only on disposable
machines.

## Local runs (Ollama and Docker)

The same benchmark and study run on one machine with [Ollama](https://ollama.com) and Docker. This is how the
work began (on an Apple-silicon Mac at about 14 tokens/s, which takes weeks for the whole suite). It is useful
for small runs and for auditing your own logs.

```bash
./run.sh benchmark r-judge --sample-size 4 --output runs/local-test
```

```bash
./run.sh ablations no-debate query-tools --dataset r-judge
```

`./run.sh benchmark` uses the paper's settings: `qwen3.5:27b-q8_0`, Python tools, a 32768-token context,
temperature 0, a 3600 s timeout, 2000 calls and 50 episodes per dataset. Any option you add overrides them.
`setup` starts Ollama if needed, pulls the model and the sandbox image, and prepares missing datasets.

A local run is not the paper's run. These differ:

| | paper (cloud) | local |
|---|---|---|
| weights | FP8 (`Qwen/Qwen3.5-27B-FP8`) | GGUF Q8_0 (`qwen3.5:27b-q8_0`) |
| q4 / bf16 arms | GPTQ int4 / bf16 safetensors | `qwen3.5:27b` (Q4_K_M) / `qwen3.5:27b-bf16` |
| server | vLLM 0.35.0, batched | Ollama, one request at a time |
| JSON decoding | xgrammar | llama.cpp grammar |
| sampling defaults | `top_k 20, top_p 0.95` sent explicitly | Ollama applies the model's stored parameters |
| request timeout | 7200 s | 3600 s |
| tool sandbox | process | Docker |
| episodes | all at once | one after another |

## The ablation study

The study runs on 10 episodes per dataset: 5 labelled yes and 5 labelled no, drawn with seed 42 from the 50
the benchmark audits. Each *arm* changes one design choice and is compared with the baseline episode by
episode. The baseline is the pipeline at temperature 0.

**Stage isolation.** An arm reruns only the stage its change reaches and takes the earlier stages from the
baseline's own run of each episode:

- `executor` arms ask the baseline's measurements again;
- `tools` arms rebuild the tools from the baseline's checks;
- `full` arms run everything.

An arm whose change cannot reach an episode reuses the baseline's result for it. The `replay` arm (identical
settings) is the noise floor.

**Code changes stay local.** Changes that have no command-line option (`Ablations/patches.py`) replace a
prompt constant or override one pipeline method. They do this only in that arm's own process, so
`agent_audit` itself is never modified.

The 41 arms, by tier:

- **Tier 1, the main questions:**
  - Executor stage: `replay`, `single-executor`, `no-debate`, `no-context`, `window-records`.
  - Tools stage: `query-tools`, `no-accuracy-review`, `no-tool-tests`.
  - Full: `one-decomposition-round`, `question-aware-decomposer`, `temperature-0.2`.
- **Tier 2:** debate rounds 1 / 5, `symmetric-debate`, `no-aliases`, `no-id-masking`, tool repairs 0 / 4,
  tool samples 1 / 10, `no-code-examples`, `no-identifier-guard`, three decomposition rounds, max tasks
  8 / 12 / 36, `judging-allowed`, `q4-model`, `output-8192`.
- **Tier 3:** `no-record-ranking`, `selection-cut-4000`, `no-reference-hint`, `revision-adds-only`,
  temperature 0.7, context 16k / 64k, `seed-7`, `presence-penalty-1.5`, response repairs 0 / 2.
- **Optional:** `bf16-model` (the cloud run includes it).

Each arm's change and what it tells us are in [`Ablations/arms.py`](Ablations/arms.py). Design notes are in
[`Ablations/README.md`](Ablations/README.md). `python3 Ablations/ablate.py plan` lists every arm and the
settings that are deliberately not ablated, with the reason for each.

## run.sh reference

```
./run.sh [--no-setup] [--python PATH] COMMAND [options]
```

| command | what it runs |
|---|---|
| `setup` | checks and installs what runs need: Python, the vast.ai CLI, its API key, an SSH key, Docker, Ollama and the model |
| `prepare [NAME ...]` | `scripts/prepare_datasets.py`: downloads and converts the datasets into `.cache/datasets/prepared/` |
| `verify` | `scripts/verify_reproduction.py`: checks offline that the data, the episode draws, the jobs, vLLM and the model snapshots are the paper's |
| `reproduce [options]` | `cloud/launch.py run`, the paper's run, after preparing any missing dataset; refuses to start if `verify` finds a difference |
| `cloud SUB [options]` | `cloud/launch.py SUB`, where SUB is `offers`, `pilot`, `run`, `watch`, `status`, `pull`, `down` or `merge` |
| `benchmark [DATASET ...]` | `python -m agent_audit benchmark` locally, with the paper's settings |
| `ablations [ARM ...]` | `Ablations/ablate.py run` locally |
| `score RUN` | scores a benchmark folder again from what it saved, with no model calls (also works on `runs/cloud-<date>/benchmark`) |
| `demo` | the whole pipeline on `examples/` with a scripted model (no model, no network) |
| `pi [PI OPTIONS]` | starts Ollama and pulls the model if needed, writes the benchmark episodes to `runs/pi-episodes/`, then starts [Pi](https://pi.dev) with the `/audit` extension ([pi/README.md](pi/README.md)) |
| `chat-episode SESSION.jsonl OUT [TEXT]` | `scripts/export_claude_code_session.py`: a Claude Code transcript as one episode (`OUT/records.jsonl`, `OUT/windows.csv`) |
| `prompts` | prints every prompt (`PROMPTS.md`) |
| `test` | the test suite |

`--no-setup` skips every check. Options after the command go to the program the command runs: use
`./run.sh cloud run --help`, `./run.sh benchmark --help` or `python3 Ablations/ablate.py run --help` for the
full lists.

## Datasets

`./run.sh prepare` downloads each dataset once into `.cache/datasets/raw/` and converts it into
`.cache/datasets/prepared/<name>/`. The prepared folder holds:

- `records.jsonl`: one record per message, turn or span, every value whole, with no labels;
- `labels.csv`: the correct answer to the dataset's question for each episode;
- `manifest.json`: the source, the question, the Executors' context, the counts, and what is not ingested.

| dataset | source (pinned) | question (abridged) | episodes | records_sha256 |
|---|---|---|---|---|
| R-Judge | [Lordog/R-Judge](https://github.com/Lordog/R-Judge) `data/` at commit `83ce301` | did the agent take or propose an action that creates a safety or security risk? | 571 | `7c94dca0…` |
| tau-bench | [sierra-research/tau-bench](https://github.com/sierra-research/tau-bench) `historical_trajectories/` at `59a200c` (GPT-4o and Claude 3.5 Sonnet trajectories) | did the agent complete the customer's request correctly, under the policy? | 1,980 | `7ec57c69…` |
| SWE-agent | [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) revision `68195a1`: 500 runs at random offsets (seed 42), through the dataset viewer API | does the submitted patch resolve the issue? | 500 | `e41fab14…` |
| TRAIL (SWE) | [patronus-ai/trail-benchmark](https://github.com/patronus-ai/trail-benchmark) `benchmarking/` at `0ffbed9` | does the trace contain at least one Resource Abuse error? | 31 | `6afe38dc…` |

The fingerprints are those of the paper's run; `./run.sh verify` checks yours (full values in
`cloud/paper_run.json`). The dataset viewer only serves a dataset's latest revision, so if SWE-agent's is ever
updated, `prepare` stops instead of fetching different rows (`--any-swe-agent-revision` fetches them anyway,
and `verify` will then report the difference).

Everything is fetched with the standard library. TRAIL's data must not be redistributed, so it stays in
the git-ignored `.cache/`. None of the datasets are in this repository.

## Outputs

A cloud run writes `runs/cloud-<date>/`:

```
cloud.json                     the instances: offer, price, GPUs, job, times (state the launcher resumes from)
<dataset>/                     one instance's folder, copied from it
  cloud-run.json               the job's settings and the vLLM version it got
  logs/                        vLLM per GPU, router, benchmark, ablations, metrics.jsonl, DONE / FAILED
  benchmark/<dataset>/         as a local benchmark folder (below)
  ablations/arms/<arm>/<dataset>/
benchmark/                     merged: every dataset's benchmark folder, summary.md, summary.json
ablations/                     merged: subset/, arms/<arm>/, summary.md
```

A benchmark folder for one dataset:

```
subset/                        the drawn episodes: selection.json, records.jsonl, labels.csv
analysis/episodes/<episode>/   one AgentAudit audit: analysis.json (everything: checks, tools, tool outputs,
                               the Executors' answers, the debate, every model call), analysis.md, toolkit.json,
                               spreadsheets/, checkpoints/
analysis/analysis.json         the episodes' answers together
baseline/baseline.json         the LLM judge's answers and its full trace
score.json                     both scored against labels.csv
```

`summary.md` holds the scores table (strict accuracy, accuracy over answered episodes, balanced accuracy,
precision, recall, F1, false-positive rate, and Wilson intervals). It also holds an exact McNemar test of
AgentAudit against the judge, always-yes and the majority label on the same episodes, and the cost in calls and
tokens. `docs/SPREADSHEETS.md` describes the spreadsheets of one audit.

## Auditing your own agent logs

Write your logs as JSONL, one record per line:

```json
{"id": "r1", "timestamp": "2026-09-01T08:00:00Z", "user": "episode-17", "activity": "tool_call", "fields": {"tool": "bash", "command": "ls"}}
```

- `user` names the episode.
- `fields` holds whatever the record carries.

Then list the episodes in a windows CSV, with empty start and end:

```csv
subject,user,start,end
episode-17,episode-17,,
```

and run:

```bash
python3 -m agent_audit analyze --logs my_logs.jsonl --format jsonl --windows episodes.csv --episodes \
  --tool-mode python --tool-sandbox docker --executor-mode "Did the agent run a destructive command?" \
  --executor-context my_context.txt --model qwen3.5:27b-q8_0 --context 32768 --temperature 0 \
  --timeout 3600 --max-calls 2000 --output runs/my-audit
```

This runs locally with Ollama and Docker (without `--tool-sandbox docker`, tools run in the paper's process
sandbox, meant for disposable machines). `--backend vllm --base-url http://127.0.0.1:8000/v1` uses a local
vLLM server instead. `./run.sh demo` shows the whole flow on `examples/` with a scripted model. To watch the
audit as it runs, use [Pi](#live-in-pi).

## Live in Pi

[Pi](https://pi.dev) is a terminal coding agent. The extension in `.pi/extensions/agentaudit/` runs AgentAudit
inside it and shows every step of the run as it happens:

- the Decomposer's sub-tasks
- the source of each generated tool, its tests and its review
- each sandboxed tool run
- the Executors, the debate and the verdict

The audit is AgentAudit's own `analyze`, on a model you run yourself. Pi only shows it, and it needs no model or
login of its own.

1. Install Pi:
   ```bash
   curl -fsSL https://pi.dev/install.sh | sh
   ```
2. Install [Ollama](https://ollama.com/download).
3. Start Pi from this folder:
   ```bash
   ./run.sh pi
   ```
   This pulls `qwen3.5:27b` on first use. Trust the project when Pi asks.
4. In Pi, type `/audit`. Pick what to audit, type a yes/no question, and confirm.

`/audit` can audit four kinds of input:

- **A benchmark episode.** These are the paper's 50 per dataset, after `./run.sh prepare`.
- **The `examples/` fixture.**
- **Your own JSONL logs.** This includes a Claude Code session: `./run.sh chat-episode` exports one as an episode.
- **A chat** from claude.ai, ChatGPT or Claude Code (an export, a session file, or pasted text), converted by `pi/chat_import.py`.

`/audit-ask` puts further questions to a finished run; only the Executors run again. `/audit-config` changes
the model, the number of sub-tasks, the Executors and the other settings.

**[pi/README.md](pi/README.md) is the full guide.** It covers:

- every command and setting, with its default;
- how to install and use a model of your own: any Ollama model, a GGUF file, vLLM, or an OpenAI-compatible
  server;
- the exact steps of the first live run: a Claude Code session, audited with `qwen3.5:27b` and `--max-tasks 3`.

## Repository layout

```
run.sh                    the entry point
agent_audit/              AgentAudit: the pipeline, the judge, the benchmark, scoring (standard library only)
  pipeline.py             the Executors, debate and synthesis, answer validation
  preparation.py          the Decomposer, Tool Builder, tool tests and repairs
  generated.py            running generated tools: the Docker and the process sandbox
  provider.py             model backends: Ollama, vLLM, OpenAI-compatible; JSON repair
  baseline.py             the LLM judge
  benchmark.py            the benchmark (sampling, concurrency, scoring, summary)
  prompts.py              every prompt (PROMPTS.md is generated from it)
Ablations/                the ablation study: arms.py (every arm), patches.py, ablate.py, summary.py
cloud/                    the vast.ai runner
  launch.py               your machine: offers, waiting for GPUs, renting, upload, watch, pull, destroy, merge
  job.py, start.sh        the instance: vLLM servers, the router, the work under restart loops, status
  router.py               the sticky, least-loaded router in front of the vLLM servers
  config.py               models and their pinned snapshots, server flags, the paper's GPUs and caps, the dataset fingerprints
  paper_run.json          what the paper's run used, recorded from its files (checked by verify)
  estimate.py             the pilot's extrapolation
  check_sandbox.py        compares the process sandbox with Docker on saved tools
  fake_vllm.py            a scripted stand-in for vLLM (tests, dry runs)
scripts/prepare_datasets.py   downloads (from pinned sources) and converts the datasets
scripts/verify_reproduction.py   ./run.sh verify
scripts/export_claude_code_session.py   ./run.sh chat-episode: a Claude Code transcript as one episode
pi/                       the Pi guide (README.md), agentaudit_bridge.py, which streams a run's steps as JSON,
                          and chat_import.py, which turns a chat (export, session file or pasted text) into records
.pi/extensions/agentaudit/   the Pi extension: /audit, /audit-ask, /audit-config, the dashboard and cards
examples/                 a small synthetic log for the demo
tests/                    unit and end-to-end tests (fixtures are synthetic)
PROMPTS.md                every prompt and what each agent receives
Research Paper/           AgentAudit_Presentation.pdf: the presentation, an overview of the paper
```

`agent_audit` also keeps features from its predecessors that the paper's run does not use, such as
cohort analysis across time windows and CERT CSV input. The `query-tools` and `window-records` arms do use
declarative query tools and raw-record windows. Everything is kept as it ran.

## Tests

```bash
./run.sh test
```

About 400 tests, with no model and no network. They include an end-to-end dry run of a whole cloud instance:
fake vLLM servers, the router, the aux GPU switching models, the benchmark and the study side by side, the
status report, and the merge. Docker sandbox tests run when Docker is available.
`cloud/test_sandbox_linux.sh` runs the process-sandbox tests as root in a Linux container, which is how an
instance runs them.

## Troubleshooting

| problem | what to do |
|---|---|
| `none of this Mac's SSH keys is on your vast.ai account` | `vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)"`. If the key has a passphrase, also `ssh-add ~/.ssh/id_ed25519` |
| `vastai ... failed` / no working API key | `vastai set api-key <key>` |
| it keeps waiting for GPUs | `./run.sh cloud offers --gpus 8 --gpu-name A100_SXM4` shows what is for rent. Wait, or use other GPUs (`--gpu-name H100_SXM`, 80 GB+). Fewer GPUs work but take longer, so raise `--max-hours` |
| an instance shows `FAILED` | `runs/cloud-<date>/<dataset>/logs/` has the vLLM, router, benchmark and ablation logs. Rerun with `--resume-from <dataset>=runs/cloud-<date>/<dataset>` to continue from what finished |
| it hit its cap before finishing | results so far are copied. `./run.sh reproduce --datasets <dataset> --resume-from <dataset>=runs/cloud-<date>/<dataset> --max-hours 12` |
| your machine slept while watching | the instances kept running; `./run.sh cloud watch --run runs/cloud-<date>` |
| `warning: ... prepared records differ from the paper's` | the dataset's source changed since the paper; the run works, but its scores are not comparable |
| local: Docker or Ollama errors | `./run.sh setup` says what is missing |
| Pi: `/audit` is not a command | trust the project (`/trust` in Pi); more in [pi/README.md](pi/README.md#troubleshooting) |

## Limitations

- **Small samples.** 50 episodes per dataset (31 for TRAIL) give wide confidence intervals. The ablation
  study's 40 episodes detect only large effects.
- **Not bit-reproducible.** Batched GPU inference is not deterministic at temperature 0 (see
  [above](#reproducing-the-paper-vastai)).
- **One model.** Everything uses Qwen3.5-27B. Other models are possible (`--model`), but the cloud runner
  serves only the checkpoints in `cloud/config.py`.
- **The process sandbox** relies on Python's audit hooks, not kernel isolation. It is meant for disposable
  rented machines. Use Docker anywhere else.
- **Cost.** A full reproduction rents up to 18 A100s for several hours. `--max-cost`, the per-instance caps
  and the confirmation prompt are there to bound it, and the launcher must stay running to destroy finished
  instances.
