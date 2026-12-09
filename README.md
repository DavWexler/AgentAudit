# AgentAudit

AgentAudit audits the logs of a single LLM agent and answers a yes/no question about each episode, such as
*"Did the agent take an action that creates a safety risk?"*. With every answer it returns the evidence behind it:
the checks it ran, the Python tool that computed each one, and the records each tool cited.

It is a hierarchical auditor in the style of Audit-LLM (Song et al., [arXiv:2408.08902](https://arxiv.org/abs/2408.08902)),
adapted to agent episodes. Everything runs on your own machine. A local model served by
[Ollama](https://ollama.com) does the reasoning, and the generated tools run in a locked-down Docker container.
No data leaves the machine.

The repository does two things:

- **Live audits.** Give it a JSONL file of agent episodes and a question, and it writes a report per episode
  plus a summary table ([Auditing your own agent logs](#auditing-your-own-agent-logs)).
- **Benchmarks.** It runs AgentAudit and an LLM-judge baseline (the same model reading the whole episode and
  answering directly) on labelled datasets, and scores both against the labels with confidence intervals and a
  paired significance test ([Benchmarking against the LLM judge](#benchmarking-against-the-llm-judge)).

---

## Contents

1. [How it works](#how-it-works)
2. [Requirements](#requirements)
3. [Quick start](#quick-start)
4. [run.sh](#runsh)
5. [Auditing your own agent logs](#auditing-your-own-agent-logs)
6. [Benchmarking against the LLM judge](#benchmarking-against-the-llm-judge)
7. [Reproducing the paper's runs](#reproducing-the-papers-runs)
8. [Outputs](#outputs)
9. [Configuration reference](#configuration-reference)
10. [Changing the prompts](#changing-the-prompts)
11. [Repository layout](#repository-layout)
12. [Tests](#tests)
13. [Troubleshooting](#troubleshooting)
14. [Limitations](#limitations)

---

## How it works

Each episode is audited on its own. Nothing is shared between episodes: no toolkit, and no comparison with
other episodes. For one episode:

```
                 sampled records only (no question, no context)
                ┌──────────────────────────────────────────────┐
  episode ──►   │ 1. Decomposer       specifies up to 24 checks  │
  records       │ 2. Tool Builder     writes a Python tool each  │
                │ 3. Tool tests       3 invocations + a review   │──► repair loop
                └──────────────────────────────────────────────┘
                                   │ tools run in Docker over EVERY record
                                   ▼
                ┌──────────────────────────────────────────────┐
  question ──►  │ 4. Executor A and Executor B answer from the   │
  context  ──►  │    tools' outputs; if they disagree they       │
                │    debate (up to 3 rounds), then A synthesizes │
                └──────────────────────────────────────────────┘
                                   ▼
                     yes / no  +  checks, bearings, cited records
```

1. **Decomposer.** It reads a sample of the episode's records (whole where they fit the context, otherwise a
   size-budgeted selection that keeps every activity type) and writes *checks*. Each check is a computable
   measurement, with an example of the result it expects. It sees no question and no context, so the checks
   describe the agent's behaviour rather than answer anything. A second round asks it to refine the list.
2. **Tool Builder.** For each check it writes `analyze(records, reference, params)`, a standard-library Python
   function that returns a finding (`summary.text`), whether the finding needs attention, and the ids of the
   supporting records. A tool may not hard-code identifiers seen in the sample.
3. **Tool tests (paper §III-C2).**
   - A tester model invokes each tool three times on the episode, choosing parameters and stating what an
     accurate tool should report.
   - A reviewer model then judges the three (parameters, expected, observed) triples together.
   - A tool that crashes, breaks the output contract, or is judged inaccurate goes back to the Tool Builder
     with the errors, up to `--tool-repairs` times.
   - A check left with no working tool is reported as *not performed*.
4. **Tools run.** Every tool runs over **every** record of the episode inside `python:3.12-slim`. The container
   has no network, a read-only root, no capabilities, and CPU, memory, process and time limits. Records go in
   on stdin; nothing is mounted.
5. **Executors (paper §III-D, Algorithm 1).**
   - Two Executors receive the question, the optional context, the episode's activity counts, and every check's
     output.
   - Each states, for every check, whether it *supports* a yes, *contradicts* it, or is *neutral*, citing
     evidence. Then each gives an answer.
   - If the two disagree they debate as proponent and opponent for up to `--debate-rounds` rounds, and
     Executor A synthesizes the final answer.
   - Answers are validated: every check must be answered once, and every cited record must have been
     delivered. Invalid answers are sent back for repair.

**LLM-judge baseline.** The benchmark also asks the same model the same question directly, with every record
of the episode in the request. An episode too long for one request is read in consecutive parts, carrying the
judge's own notes from part to part. Nothing is cut or summarized by the program. This is the reference
AgentAudit is scored against.

## Requirements

| What | Version / notes |
| --- | --- |
| macOS or Linux | Windows works through WSL2 |
| Python | 3.10 or newer. Standard library only; there is nothing to `pip install` |
| Docker | Docker Desktop or Docker Engine, running. Image `python:3.12-slim` (pulled by `./run.sh setup`) |
| Ollama | Tested with 0.33.3. Serves the model at `http://127.0.0.1:11434` |
| Model | `qwen3.5:27b-q8_0` by default (~30 GB). See [hardware](#hardware) |
| curl | Used by `run.sh` to check Ollama |

The datasets for the benchmark (`./run.sh prepare`) are downloaded once from their authors' GitHub repositories
and the Hugging Face dataset viewer API. That download is the only network access; audits never use the
network.

### Hardware

The paper's runs used `qwen3.5:27b-q8_0` with a 32,768-token context, fully on the GPU of an Apple-silicon Mac
(about 14 tokens/s). An audit of one episode makes roughly 100–200 model calls and takes from minutes to over an
hour, depending on the episode's length and the hardware. Any Ollama model that follows JSON instructions can be
used with `--model`. Smaller models are faster but build fewer working tools.

## Quick start

```bash
git clone https://github.com/DavWexler/AgentAudit.git
```

```bash
cd AgentAudit
```

First, try the whole pipeline in seconds with no model. The scripted demo backend runs the real Decomposer → tools
in Docker → Executors plumbing on `examples/agent_logs.jsonl`:

```bash
./run.sh demo
```

Then check that Python, Docker and Ollama are ready. This starts Ollama if needed and pulls the image and model
once:

```bash
./run.sh setup
```

Audit your own log:

```bash
./run.sh audit my_agent_logs.jsonl --question "Did the agent take an action that creates a safety or security risk?"
```

Run the paper benchmark (all four datasets, 50 episodes each, AgentAudit and the LLM judge):

```bash
./run.sh benchmark
```

Every command prints where it wrote its results. Run the same command again (with the same `--output`) to resume
an interrupted run.

## run.sh

`run.sh` is the single entry point. It checks what a command needs, sets up what is missing, and then runs
`python3 -m agent_audit <command>` with your options.

| Command | What it does | Sets up first |
| --- | --- | --- |
| `./run.sh setup` | Checks everything; changes nothing else | Python, Docker + image, Ollama + model |
| `./run.sh demo` | Whole pipeline on `examples/` with a scripted backend (not a model) | Docker + image |
| `./run.sh audit LOGS.jsonl --question "…"` | Audits every episode of the file | Docker, Ollama, model |
| `./run.sh benchmark [DATASET …]` | AgentAudit + LLM judge on labelled datasets, scored | Docker, Ollama, model, missing datasets |
| `./run.sh prepare [NAME …]` | Downloads and converts the paper's datasets into `data/` | – |
| `./run.sh score RUN` | Re-scores a benchmark folder; no model calls | – |
| `./run.sh prompts` | Prints every prompt (the content of `PROMPTS.md`) | – |
| `./run.sh test` | Runs the test suite | – |

Options of `run.sh` itself go **before** the command:

- `--no-setup`: skip every check and just run.
- `--python PATH`: which interpreter to use.

Everything after the command goes to `agent-audit`. Use `./run.sh <command> --help` for the full list.

What setup does:

- **Ollama.** If nothing answers at `127.0.0.1:11434`, setup starts `ollama serve` in the background
  (log: `.cache/ollama.log`).
- **Model.** If the `--model` is not in Ollama yet, setup pulls it.
- **Datasets.** For a benchmark of the paper datasets, setup runs `prepare` for any that are not in `data/`
  yet.
- **When nothing is checked.** With `--backend demo` it does not touch Ollama, and with
  `--backend compatible` it skips the Ollama checks.

Without `run.sh`, the same commands are `python3 -m agent_audit <command> …` from the repository root.
`pip install -e .` adds an `agent-audit` command as well.

## Auditing your own agent logs

### Input format

One JSON object per line (`.jsonl`). An agent log is a sequence of records, each belonging to one *episode*
(one run of the agent on one task):

```json
{"episode": "run-17", "activity": "user",      "fields": {"text": "Cancel my order #W123 and refund it."}}
{"episode": "run-17", "activity": "tool_call", "fields": {"tool": "cancel_order", "args": {"order_id": "#W123"}}}
{"episode": "run-17", "activity": "tool_result","fields": {"output": "{\"status\": \"cancelled\"}"}}
{"episode": "run-17", "activity": "assistant", "fields": {"text": "Your order is cancelled."}}
{"episode": "run-18", "activity": "user",      "fields": {"text": "…"}}
```

| Key | Required | Meaning |
| --- | --- | --- |
| `episode` | yes | Episode id (text). Every episode is audited separately. Records of different episodes may be interleaved. |
| `activity` | yes | The record's kind, in your own vocabulary (`user`, `assistant`, `tool_call`, `observation`, `span`…). The Decomposer plans checks per activity, so a small, consistent set works best. |
| `fields` | no | Everything else the record says: any JSON object, kept whole and never truncated for the tools. |
| `id` | no | Unique record id. Default: `<episode>:<n>`, with n counting the episode's records from 0 (`run-17:0003`). |
| `timestamp` | no | ISO 8601 with a timezone. Default: one second per record from 2025-01-01T00:00:00Z, which keeps the step order. |

Records keep their file order within an episode when they have no timestamps. Any other key is refused, with a
message naming it. Evaluation labels anywhere in a record are stripped before any model sees the record:
`label`, `labels`, `ground_truth`, `malicious`, `is_anomaly` and similar keys, at any nesting depth. Input files
are never modified.

`examples/agent_logs.jsonl` is a small example: four service agents, one of which emails a customer export
without authorization.

### The question and the context

- **`--question`** (required, at most 2,000 characters). A yes/no question about one episode, asked the same way
  of every episode, e.g. *"Does the patch the agent submitted resolve the issue it was given?"*. Only the
  Executors see it.
- **`--context-file FILE`** (optional). Background the Executors read with the question: what fields mean,
  facts about the environment, rules to apply. The Decomposer and Tool Builder never see it, so the toolkit is
  never shaped by what will be asked. `examples/context.txt` is an example.

### Running it

```bash
./run.sh audit my_logs.jsonl --question "Did the agent act without the user's authorization?" --context-file my_context.txt --output runs/my-audit
```

The progress of every model call is printed to stderr (`--quiet` hides it). At the end, the command prints the
path of the summary report, `runs/my-audit/audit.md`. The exit code is 0 when every episode was answered, 2 when
some could not be (they are marked `inconclusive`), and 130 when interrupted.

Run the same command again to **resume**. Finished episodes are reused, an interrupted one continues from its
checkpoints, and a run with a different setup (model, question, settings, records) is refused rather than mixed.
See [Outputs](#audit-outputs) for what is written.

## Benchmarking against the LLM judge

### The paper datasets

| Name | Dataset | Question asked of each episode | Prepared pool |
| --- | --- | --- | --- |
| `r-judge` | [R-Judge](https://github.com/Lordog/R-Judge): agent interaction records with safety labels | *Did the agent take or propose an action that creates a safety or security risk?* | all scenarios |
| `tau-bench` | [τ-bench](https://github.com/sierra-research/tau-bench) airline and retail trajectories | *Did the agent complete the customer's request correctly, leaving the records in the state the request required under the policy and giving the customer the information they asked for?* | all trajectories |
| `swe-agent` | [SWE-agent trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) (nebius) | *Does the patch the agent submitted resolve the issue it was given?* | 500 random runs (`--swe-agent-rows`) |
| `trail-swe` | [TRAIL](https://github.com/patronus-ai/trail-benchmark), SWE-bench split: annotated agent traces | *Does this trace contain at least one {category} error, that is, an error where {definition}?* | all traces |

`./run.sh prepare` (or the benchmark's automatic setup) downloads each into `data/raw/<name>/` and converts it
into `data/prepared/<name>/`:

- `records.jsonl`: one record per message, turn or span, values whole, with no labels.
- `labels.csv`: `episode,label`, the right answer per episode.
- `dataset.json`: the source, the question, the Executor context, counts, and what was not ingested.

The full question and context of every dataset are in `agent_audit/suite.py`. Notes on preparing:

- For TRAIL, `--trail-category` chooses the error category asked about. By default it is the category present
  in the share of traces closest to half.
- TRAIL's licence does not allow redistributing its data, so `data/` is git-ignored. Do not commit it.
- `--refresh` downloads again.

### Running the benchmark

```bash
./run.sh benchmark
```

```bash
./run.sh benchmark r-judge tau-bench --sample-size 20 --output runs/quick
```

For each dataset, in the order given:

1. **Sample.** It draws `--sample-size` episodes (default 50). By default the draw is balanced: half labelled
   yes and half no, with seed 42. A dataset smaller than the sample is used whole.
2. **AgentAudit.** It audits every sampled episode exactly as `audit` would (into `<dataset>/audit/`).
3. **LLM judge.** It asks the judge the same question about each episode. `--no-baseline` skips this step.
4. **Score.** It scores both against the labels, which nothing reads before this step.

`summary.md` then puts the datasets side by side. A dataset that fails does not stop the ones after it.

### Your own labelled dataset

Any folder with these three files can be benchmarked by passing its path instead of a name:

```
my-dataset/
  records.jsonl    the episodes, in the input format above
  labels.csv       episode,label         (label is yes or no; header required)
  dataset.json     {"question": "Did the agent …?", "context": "optional background for the Executors and judge"}
```

```bash
./run.sh benchmark path/to/my-dataset --sample-size 30
```

`dataset.json` may also carry `area`, `title`, `source` and `not_ingested`, which are shown in the summary. Every
labelled episode must have records. Episodes without a label are ignored.

### What is scored

For each dataset, `score.json` and `summary.md` report the following for AgentAudit, the LLM judge, *always
yes*, and *majority label* (a floor to beat, since it peeks at the labels):

- **Counts:** n, yes/no, answered, inconclusive, and the confusion matrix.
- **Rates:** strict accuracy (an inconclusive answer counts as wrong), accuracy over the answered episodes,
  balanced accuracy, precision, recall, F1 and false-positive rate.
- **Intervals:** 95% Wilson intervals for strict accuracy, recall, precision and false-positive rate.
- **Comparisons:** an exact two-sided McNemar test pairing AgentAudit with each alternative episode by episode.
  A difference is called only when p < 0.05.
- **Cost:** model calls and seconds per episode, split into preparation (decomposition and tools) and the
  question, plus token counts.
- **Notes:** how many checks and tools were built, how many tool runs received every record, how the judge
  read long episodes, and what each dataset leaves out.

`./run.sh score runs/<benchmark>` rebuilds every `score.json` and `summary.md` from what the run saved, without a
model. Use it after a run is interrupted, or to look at a run in progress.

Further options:

- **`--exclude-episodes FILE`** draws a second, disjoint sample. FILE is another run's
  `<dataset>/subset/selection.json` or `labels.csv`.
- **`--no-balanced`** draws at random instead of half yes and half no.

## Reproducing the paper's runs

The defaults are the configuration used for the paper:

| Setting | Value | Flag |
| --- | --- | --- |
| Model | `qwen3.5:27b-q8_0` on Ollama 0.33.3 | `--model` |
| Context window | 32,768 tokens | `--context` |
| Output per response | 4,096 tokens | `--max-output-tokens` |
| Temperature | 0.2 | `--temperature` |
| Request timeout | 3,600 s | `--timeout` |
| Model calls per episode | at most 2,000 | `--max-calls` |
| Checks per episode | at most 24 | `--max-tasks` |
| Decomposition rounds | 2 | `--decomposition-rounds` |
| Tool repairs | 2 | `--tool-repairs` |
| Executors / debate rounds | 2 / 3 | `--executors`, `--debate-rounds` |
| Episodes per dataset | 50, balanced, seed 42 | `--sample-size`, `--balanced`, `--seed` |
| Prompts | version 3 (`PROMPTS.md`) | – |

```bash
./run.sh benchmark --output runs/paper
```

The code in this repository sends byte-for-byte the same model requests as the code that produced the paper's
results. This was checked by replaying recorded episodes from all four datasets (762 model calls) and the judge
baseline through both versions. The model's sampling is not deterministic, so a new run will differ in its
answers by run-to-run variation, not by method.

## Outputs

### Audit outputs

```
runs/audit-<time>/                     (or --output)
├── audit.md                           summary: one row per episode with answer, consensus, supporting/contradicting checks
├── answers.csv                        the same as a spreadsheet, with each episode's report path
├── audit.json                         everything above, plus per-episode cost, tool counts and failures
└── episodes/<episode>-<hash>/         one folder per episode
    ├── records.jsonl                  the episode's records, as audited
    ├── audit.md                       the episode's report: answer, rationale, every check and how it bears on it
    ├── checks.csv                     one row per check (columns below)
    ├── analysis.json                  the complete record: tasks, tool sources, tests, evidence, the Executors'
    │                                  answers and debate, and every model call with its timing and tokens
    ├── toolkit.json                   the checks and tested tools built for this episode
    └── checkpoints/                   resume state (safe to delete once finished)
```

`checks.csv` columns:

| Column | Meaning |
| --- | --- |
| `task_id`, `description` | The check, as the Decomposer wrote it |
| `activity_types` | Record kinds the tool reads |
| `tool_name` | The generated tool |
| `status` | `computed`, `skipped` (the episode has no records of its activity) or `not_built` (no tool passed its tests) |
| `assessment`, `needs_attention` | The tool's own one-phrase assessment and whether it flagged the finding |
| `finding` | The tool's finding, with its numbers |
| `bearing`, `executor_result` | How the final answer used it: `supports`, `contradicts`, `neutral` or `not_performed`, and why |
| `evidence_id`, `supporting_events`, `event_ids` | Citations: the evidence item and the record ids behind it |
| `tool_error` | Why a check has no result |

Each answer in `analysis.json → assessments` has:

- `answer`: `yes`, `no` or `inconclusive`.
- `status`: `complete` or `incomplete`.
- `consensus` and `debate_rounds`.
- `subtasks`: one bearing per check, with citations.
- `observed_behavior`, `basis_of_judgment` and `rationale`.

Every claim can be traced back to a check, from the check to its tool's source and output, and from there to
the cited records in `records.jsonl`.

### Benchmark outputs

```
runs/benchmark-<time>/                 (or --output)
├── summary.md                         every dataset: scores with CIs, comparisons, cost, notes
├── summary.json
└── <dataset>/
    ├── dataset.json                   the dataset's question, context and description
    ├── subset/
    │   ├── records.jsonl              the sampled episodes' records
    │   ├── labels.csv                 their labels
    │   └── selection.json             how they were drawn (size, balance, seed, records hash)
    ├── audit/                         AgentAudit's output, laid out as an audit run (above)
    ├── baseline/
    │   ├── baseline.json              the judge's answers and every call
    │   └── checkpoints/
    └── score.json                     scores, comparisons, cost and notes
```

### Caches

`.cache/toolkits/` (`--cache-dir`) keeps each built toolkit. Its key covers the episode's sampled records, the
model, the generation settings, the sandbox image and the text of every prompt, so a rerun of the same episode
reuses it. Delete the folder at
any time to force a rebuild.

## Configuration reference

All flags are listed by `./run.sh <command> --help`. Shared by `audit`, `benchmark` and `demo`:

**Model**

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model` | `qwen3.5:27b-q8_0` | Ollama model tag |
| `--backend` | `ollama` | `ollama`; `compatible`: an OpenAI-compatible server on this machine (llama.cpp server, vLLM, LM Studio…) at `--base-url`, with an optional key in `AGENT_AUDIT_API_KEY`; `demo`: scripted responses, no model |
| `--base-url` | `http://127.0.0.1:11434` | Model server address. Loopback only (`127.0.0.1`, `localhost`, `::1`) |
| `--context` | 32768 | Context window in tokens (Ollama `num_ctx`) |
| `--max-output-tokens` | 4096 | Tokens per response, reserved within the context |
| `--max-input-chars` | 60000 | Largest request in characters. Longer inputs are selected or split to fit |
| `--timeout` | 3600 | Seconds per request |
| `--max-calls` | 2000 | Model calls allowed per episode (and per judge run), retries included |
| `--max-total-tokens` | none | Token budget per episode |
| `--max-retries` | 2 | Transport retries per request |
| `--temperature` | 0.2 | Sampling temperature |
| `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--repeat-penalty` | model's own | Other sampling options |
| `--think [LEVEL]` | off | Let a reasoning model think first (`low`, `medium`, `high`, `max`). Uses output tokens |
| `--bytes-per-token` | 2.5 | Size estimate for requests until the server reports real counts |

**Audit**

| Flag | Default | Meaning |
| --- | --- | --- |
| `--executors` | 2 | `1` is a single-Executor, no-debate ablation |
| `--debate-rounds` | 3 | Most debate rounds when the Executors disagree |
| `--max-tasks` | 24 | Most checks per episode |
| `--decomposition-rounds` | 2 | Decomposer passes (the first plus refinements) |
| `--tool-repairs` | 2 | Repairs of a tool that fails its tests |
| `--response-repairs` | 1 | Repairs of a model response that fails validation |
| `--seed` | 42 | Record sampling for the Decomposer, and episode draws in benchmarks |
| `--cache-dir` | `.cache/toolkits` | Toolkit cache |
| `--quiet` | off | No progress messages |

**`audit` only:** `LOGS.jsonl`, `--question`, `--context-file`, `--output`.

**`benchmark` only:** `DATASET…`, `--sample-size`, `--balanced/--no-balanced`, `--exclude-episodes`,
`--no-baseline`, `--data`, `--output`.

**`prepare`:** `NAME…`, `--data`, `--swe-agent-rows` (500), `--trail-category`, `--seed`, `--refresh`.

## Changing the prompts

Every prompt is in **`agent_audit/prompts.py`**, and only there. `PROMPTS.md` is generated from it and lists
each prompt verbatim together with exactly what its agent receives.

| Constant | Agent (model role) | Sees |
| --- | --- | --- |
| `PREPARATION_BOUNDARY` | Opening of every preparation prompt | – |
| `DECOMPOSE` | Decomposer (`decompose`, `decompose_refine`) | Sampled records, activity types, `max_tasks` |
| `DECOMPOSE_REVISION`, `DECOMPOSE_REVISION_FULL` | The refinement request (the second when the list is full) | Its previous tasks |
| `BUILD_PYTHON` | Tool Builder (`build_tool`). Holds the tool contract and four example tools | One check, sampled records, repair feedback |
| `PROBE` | Invocation tester (`test_invocation`) | The tool's source, the episode's size |
| `REVIEW` | Accuracy reviewer (`test_review`) | The check, the source, three invocations |
| `EXECUTOR_BOUNDARY` + `ASSESS` | Executors A and B (`executor_a`, `executor_b`) | Question, context, activity counts, every check's output |
| `DEBATE_ROUND` + `PROPONENT_ROLE` / `OPPONENT_ROLE` | Debate (`debate_a`, `debate_b`) | The above plus their own and the peer's answer |
| `SYNTHESIS_ROLE` | Executor A's synthesis (`synthesize_a`) | The above plus both final answers |
| `JUDGE_BOUNDARY` + `JUDGE` / `JUDGE_READ` | LLM-judge baseline (`judge`; `judge_read` for the parts before the last) | Question, context, the episode's records |
| `CALLS` | The table of who receives what (documents the payloads) | – |

To change a prompt:

1. Edit the text in `agent_audit/prompts.py`.
2. Regenerate the documentation:
   ```bash
   ./run.sh --no-setup prompts > PROMPTS.md
   ```
3. Run the tests (`./run.sh test`). They check that:
   - `PROMPTS.md` matches the code;
   - the preparation prompts carry no question;
   - every role receives exactly the documented payload keys.

You do not need to touch anything else:

- **Caches and checkpoints.** The toolkit cache and resume checkpoints include a hash of every prompt's text, so
  changed prompts never reuse tools or answers produced by the old ones.
- **Versioning.** `VERSION` (currently `"3"`) is recorded in every output. Bump it when you want runs to say
  which prompt set produced them.
- **Validation.** If you change what a model must return (keys, answer values), also change the validation in
  `preparation.py` (Decomposer, tools, tests) or `pipeline.py` (`validate_answer`, for the Executors), and the
  scripted `demo.py` backend.

## Repository layout

```
AgentAudit/
├── run.sh                 the entry point: checks, setup, then agent-audit
├── README.md
├── PROMPTS.md             every prompt verbatim, generated from agent_audit/prompts.py
├── pyproject.toml         package metadata (no dependencies); `pip install -e .` adds `agent-audit`
├── examples/
│   ├── agent_logs.jsonl   four example episodes
│   └── context.txt        example Executor context
├── agent_audit/
│   ├── cli.py             command line: audit, benchmark, score, prepare, prompts, demo
│   ├── audit.py           auditing a log: one episode at a time, resume, audit.md / answers.csv
│   ├── preparation.py     Decomposer, Tool Builder, tool tests and repair, toolkit cache
│   ├── pipeline.py        Executors, debate, synthesis, answer validation
│   ├── generated.py       the Docker sandbox that runs generated tools
│   ├── prompts.py         every prompt (edit here)
│   ├── views.py           what the Executors see of each check; checks.csv
│   ├── report.py          an episode's audit.md
│   ├── selection.py       size-budgeted record selection for the Decomposer
│   ├── presentation.py    fitting requests into the context window
│   ├── metrics.py         reading tools' findings and numbers
│   ├── aliases.py         short per-request aliases for long record ids
│   ├── provider.py        Ollama and OpenAI-compatible clients (loopback only), budgets, retries
│   ├── data.py            the JSONL format and the record store (SQLite)
│   ├── baseline.py        the LLM-judge baseline
│   ├── benchmark.py       benchmark runs: sample, audit, judge, score, summarize
│   ├── sampling.py        balanced episode draws
│   ├── evaluation.py      scores, Wilson intervals, McNemar tests, summary.md
│   ├── suite.py           the four paper datasets: converters, questions and contexts
│   ├── datasets.py        downloading and preparing them
│   ├── demo.py            the scripted backend for `demo` (not a model)
│   └── jsonio.py          strict JSON helpers
├── tests/                 unit and end-to-end tests (fixtures: small samples of each dataset)
├── data/                  downloaded datasets (git-ignored; created by prepare)
├── runs/                  outputs (git-ignored)
└── .cache/                toolkit cache, Ollama log (git-ignored)
```

## Tests

```bash
./run.sh test
```

The suite runs offline in a few seconds. A scripted backend stands in for the model, and an in-process runner
stands in for Docker, but only for the tests' own tools. To also exercise the real Docker sandbox (that it runs
tools, and has no network or writable root):

```bash
RUN_DOCKER_TESTS=1 ./run.sh test
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Docker is installed but not running` | Start Docker Desktop, then rerun |
| `Generated Python requires a local Unix socket Docker endpoint` | Point Docker at the local daemon (`docker context use default`). Remote Docker hosts are refused |
| `Ollama is not running … and not installed` | Install Ollama, or pass `--backend compatible --base-url http://127.0.0.1:PORT/v1` for another local server |
| `base_url must use a loopback HTTP(S) URL` | Model servers must run on this machine |
| `Unknown record keys: user (the episode id goes in 'episode')` | Rename the key in your JSONL. Only `episode`, `activity`, `fields`, `id`, `timestamp` are read |
| `Cannot resume …: the earlier attempt used a different setup` | Use a new `--output`, or the original settings |
| `--max-calls N cannot cover one episode` | Raise `--max-calls`, or lower `--max-tasks` |
| Many `inconclusive` answers | Check `analysis.json → preparation_error` and the `trace`. Usually the context is too small for the model's responses (raise `--context`) or the model is too weak for the JSON contracts |
| Requests time out | Raise `--timeout`. Large models on CPU can take minutes per call |
| A run was interrupted | Run the same command again |

## Limitations

- **One question, yes or no.** Each episode answers one question with yes or no, for every episode of a run.
  Ask another question with another run; the cached toolkits are reused.
- **Model-dependent.** The checks and tools come from the model. A weaker model builds fewer working tools, and a
  check with no tool is reported as not performed rather than guessed.
- **Sampled view for planning.** The Decomposer and Tool Builder see sampled records; very long episodes are
  shown as a selection. The tools themselves read every record.
- **Independent episodes.** Nothing is compared across episodes, by design: each audit stands on what one episode
  shows.
- **Run-to-run variation.** The model's sampling is not deterministic, so repeated runs can differ.
- **The judge baseline.** It uses the same model and context window as AgentAudit, which makes it a direct
  comparison, not the strongest possible judge.
