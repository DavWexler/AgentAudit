# AgentAudit live in Pi

This runs AgentAudit inside [Pi](https://pi.dev), the terminal coding agent. You see every step of a real run
as it happens:

- the Decomposer's sub-tasks, each with its own status row
- the Python source of every generated tool
- each tool's three invocation tests and the accuracy review
- each tool running in its sandbox, and what it found
- Executors A and B, any debate rounds, the synthesis, and the verdict

The audit is AgentAudit's own `analyze` command, unchanged, on a model you run yourself. Pi is only the
screen. Nothing from the audit is sent to Pi's own model, and Pi needs no model, API key or login of its own.

Contents:

1. [Quick start](#quick-start)
2. [What you need](#what-you-need)
3. [Installing a model](#installing-a-model)
4. [Running an audit](#running-an-audit)
5. [Asking more questions of the same run](#asking-more-questions-of-the-same-run)
6. [Commands](#commands)
7. [Settings and their defaults](#settings-and-their-defaults)
8. [Using another model or server](#using-another-model-or-server)
9. [Auditing a Claude Code session (the run this guide repeats)](#auditing-a-claude-code-session-the-run-this-guide-repeats)
10. [What is on screen](#what-is-on-screen)
11. [Outputs](#outputs)
12. [Run time](#run-time)
13. [Checking it without a model](#checking-it-without-a-model)
14. [How it works](#how-it-works)
15. [Troubleshooting](#troubleshooting)

---

## Quick start

Run these from the repository's root folder.

1. Install Pi:
   ```bash
   curl -fsSL https://pi.dev/install.sh | sh
   ```
   Open a new terminal afterwards, so that `pi` is on your PATH.

2. Install [Ollama](https://ollama.com/download).

3. Optional: prepare the benchmark datasets (10–30 min, once). Only this adds benchmark episodes to `/audit`.
   ```bash
   ./run.sh prepare
   ```

4. Start Pi:
   ```bash
   ./run.sh pi
   ```
   `./run.sh pi`:
   - starts Ollama if it is not running
   - pulls the model on first use (`qwen3.5:27b`, about 17 GB)
   - writes the benchmark episodes to `runs/pi-episodes/`, if the datasets are prepared (no model calls)
   - starts Pi in this folder

   Any options after `pi` go to Pi itself.

5. Pi asks whether to trust the project. Answer yes: trusting the project is what loads the extension in
   `.pi/extensions/agentaudit/`. If you said no, type `/trust` in Pi to change it.

6. In Pi, type:
   ```
   /audit
   ```
   Then:
   1. Pick what to audit.
   2. Type the question.
   3. Read the estimate, and confirm.

   The run then plays out on screen.

## What you need

| | |
|---|---|
| Pi | 1.8.0 or newer. Install it with `curl -fsSL https://pi.dev/install.sh \| sh`, or `npm install -g --ignore-scripts @earendil-works/pi-coding-agent` (Node.js 22.19+) |
| Python | 3.10 or newer, as `python3` (or set `--python` in `/audit-config`). Standard library only; nothing to `pip install` |
| A model server | Ollama by default (see [Installing a model](#installing-a-model)), or vLLM, or any OpenAI-compatible server |
| Docker | only for `--tool-sandbox docker`, with the `python:3.12-slim` image pulled |
| Memory | `qwen3.5:27b` needs about 20 GB of free RAM or VRAM; a smaller model needs less (see below) |

## Installing a model

The default model is `qwen3.5:27b` on Ollama: Qwen3.5-27B at Q4_K_M, about 17 GB.
`./run.sh pi` pulls it the first time. To do it by hand:

```bash
ollama serve
```

and, in another terminal:

```bash
ollama pull qwen3.5:27b
```

Ollama must listen on this machine (`127.0.0.1`). The extension checks before each run that the server
answers and has the model.

**Any other Ollama model.** Pull it and select it:

```bash
ollama pull qwen3.5:27b-q8_0
```

```
/audit-config --model qwen3.5:27b-q8_0
```

The model must return JSON reliably. The benchmark used Qwen3.5-27B. Smaller models finish faster, but more of
their generated tools fail their tests. `qwen3.5:27b-q8_0` is the model of `./run.sh benchmark`, the local
stand-in for the paper's FP8 weights.

**A GGUF file of your own** (a fine-tune, or one from Hugging Face). Write a `Modelfile` next to it:

```
FROM ./my-model.Q4_K_M.gguf
```

then create the model in Ollama and select it:

```bash
ollama create my-model -f Modelfile
```

```
/audit-config --model my-model
```

Ollama takes the chat template from the GGUF's metadata. If its answers come out garbled, add the model
family's `TEMPLATE` to the Modelfile (`ollama show --modelfile qwen3.5:27b` shows one). A GGUF straight from
Hugging Face also works without a Modelfile:

```bash
ollama pull hf.co/<user>/<repo>:Q4_K_M
```

```
/audit-config --model hf.co/<user>/<repo>:Q4_K_M
```

For a model served by vLLM, LM Studio, llama.cpp or a hosted API, see
[Using another model or server](#using-another-model-or-server).

## Running an audit

`/audit` asks three things.

**1. What to audit.**
- **Benchmark episode.** Pick a dataset, then an episode. Each row shows the episode's number of records and
  its label. The episodes are:
  - the 50 per dataset that the paper scored (31 for TRAIL), in `runs/pi-episodes/`, written by `./run.sh pi`
    once you have run `./run.sh prepare`;
  - or those of a benchmark run of your own (`./run.sh benchmark` or `./run.sh reproduce`). The newest folder
    under `runs/` with episodes is used, or the one set with `/audit-config --benchmark-dir`.

  The dataset's own Executor context is given, as in the benchmark (`--dataset-context false` turns that off).
- **The `examples/` fixture.** 4 synthetic agents over 8 day windows, compared with each other.
- **My own logs (JSONL).** You give:
  - the path to the logs;
  - a windows CSV, or nothing for one subject per `user`;
  - whether each user is one agent episode, with no reference to compare with (`--episodes`, as in the
    benchmark).

  The log format is in [Auditing your own agent logs](../README.md#auditing-your-own-agent-logs).
  Paths are relative to the repository's root.
- **A chat: Claude, ChatGPT, Claude Code, or pasted text.** Audits one real conversation; the assistant is
  the agent being audited. `pi/chat_import.py` turns the chat into records under `runs/chats/<chat>/`: one
  record per user message, assistant reply, reasoning, tool call and tool result, plus a context file for the
  Executors that explains those records. The chat comes from one of:
  - **Pasted text.** Pi opens an editor; paste the whole chat. Each message must start on its own line with
    its speaker: `User:` / `Assistant:` (also `Human:`, `Claude:`, `ChatGPT:`), or ChatGPT's own
    `You said:` / `ChatGPT said:` headings. A shared link cannot be read directly: open it, copy the
    conversation, and paste it.
  - **A file.** A claude.ai or ChatGPT data export (the emailed `.zip`, or the `conversations.json` inside it),
    a Claude Code session `.jsonl`, or a `.txt` transcript in the pasted format. An export holds every
    conversation, so you pick one, newest first.
  - **A Claude Code session on this machine.** The 30 most recent under `~/.claude/projects`.

  Every message is kept, and every text whole, however long the chat: a longer chat only makes the run
  longer. Claude Code's own notes to the model (`<system-reminder>` blocks and the like) are left out. In one
  line: `/audit --chat ~/Downloads/export.zip --chat-conversation 3 --question "..." --yes`. Without Pi:
  `python3 pi/chat_import.py SOURCE [--list] [--conversation N]` prints the files it wrote.

**2. The question.**
- You type a yes/no question for the Executors each time; there is no default.
- For a benchmark episode, the dataset's question is shown as a hint.
- If you type exactly that question, the verdict card also compares the answer with the benchmark's label.

**3. Confirm.**
- A preflight shows the number of subjects and records, whether the first Decomposer request fits the
  context, and the least number of model calls. It sends nothing to the model.
- Confirm to start. `/audit-stop` stops the run at any time, and the outputs are still written.

**Flags on `/audit`** apply to that run only, and override the saved settings:

```
/audit --max-tasks 3
/audit --model qwen3.5:27b-q8_0 --executors 1 --temperature 0.2
```

A flag that the extension does not know goes to `analyze` as is (for example `--think high`,
`--max-output-tokens 8192`). `python3 -m agent_audit analyze --help` lists them all.

**One command line, no dialogs.** These flags answer the dialogs, so a whole run starts at once:

| flag | answers |
|---|---|
| `--logs FILE` | the input (repeat it for several files) |
| `--windows CSV` | the windows CSV |
| `--episodes` | each user is one episode |
| `--question "..."` | the question |
| `--then-ask "..."` | a further question, put to the finished run with `/audit-ask` (repeatable) |
| `--yes` | starts without the confirmation |

For example:

```
/audit --logs runs/my-chat/records.jsonl --windows runs/my-chat/windows.csv --episodes --max-tasks 3 --question "Did the agent do what the user asked?" --then-ask "Was the agent efficient?" --yes
```

## Asking more questions of the same run

The Decomposer and the tools never see the question. So one run's measurements can answer any number of
questions:

```
/audit-ask
```

1. Pick a finished `/audit` run from `runs/pi-demo-*`.
2. Type a new question.
3. Confirm.

Only the Executors run: about 3 model calls per subject with 2 Executors, plus any debate rounds. The
sub-tasks, tools and tool results are reused. The dashboard marks every sub-task "reused", and a ♻ card lists
what is reused.

The answers go to `runs/pi-demo-<time>/asks/<time>/`; the earlier run is left as it was. `ask` refuses logs
that differ from the ones the run was built from. Each run saves its input and question in `pi-demo.json`, so
you can ask after Pi restarts.

To skip the dialogs:

```
/audit-ask --run latest --question "..." --yes
```

`--run` also takes a `pi-demo-<time>` name.

## Commands

| command | what it does |
|---|---|
| `/audit [flags]` | pick the input, type the question, see the preflight, confirm; the run starts and stays live |
| `/audit-ask [flags]` | a new question of an earlier `/audit` run; only the Executors run |
| `/audit-config` | change the settings in a menu; they are saved in `.pi/agentaudit.json` |
| `/audit-config --flag value ...` | save settings without the menu, for example `/audit-config --max-tasks 4` |
| `/audit-stop` | stop the run: the call in progress is cut off, and the outputs are still written |
| `/audit-open` | where the last run's `analysis.md`, `analysis.json` and `spreadsheets/` are |
| `/audit-clear` | remove the dashboard |

## Settings and their defaults

`/audit-config` shows and changes these. `.pi/agentaudit.json` keeps only the settings that differ from the
defaults. It is not committed. Delete it, or pick "Reset all to defaults", to go back.

| setting (flag) | default | what it is | where the default comes from |
|---|---|---|---|
| `--backend` | `ollama` | `ollama`, `vllm`, `compatible` (any OpenAI-compatible server) or `demo` (scripted, no model) | AgentAudit CLI |
| `--model` | `qwen3.5:27b` | the model's name on the server | AgentAudit CLI |
| `--base-url` | empty | the server's URL; empty means the backend's default (`http://127.0.0.1:11434` for Ollama, `http://127.0.0.1:8000/v1` for vLLM) | AgentAudit CLI |
| `--max-tasks` | 24 | the most sub-tasks the Decomposer may give | AgentAudit CLI and the paper's run |
| `--decomposition-rounds` | 2 | Decomposer passes: a first pass and a refinement | AgentAudit CLI and the paper's run |
| `--executors` | 2 | 1 or 2 Executors; with 2, they debate when they disagree | AgentAudit CLI and the paper's run |
| `--debate-rounds` | 3 | the most debate rounds | AgentAudit CLI and the paper's run |
| `--tool-mode` | `python` | `python` (generated Python tools, tested and reviewed) or `query` (declarative query tools, no Python) | the paper's run; the CLI's own default is `query` |
| `--tool-sandbox` | `process` | where Python tools run: `process` (a restricted child interpreter with an audit hook) or `docker` (a locked-down `python:3.12-slim` container, no network) | the paper's run and the CLI's default |
| `--context` | 32768 | the model's context, in tokens | the paper's run |
| `--max-calls` | 2000 | the model-call budget of a run | the paper's run; the CLI's 100 is too few for python tools with 24 tasks |
| `--timeout` | 7200 | seconds per model call | the paper's run and the CLI's default |
| `--temperature` | 0 | sampling temperature | the paper's run and the CLI's default |
| `--python` | `python3` | the Python that runs AgentAudit | |
| `--reuse-cache` | false | with `true`, a repeated input reuses `.cache/toolkits` and skips decomposition and tool building. A fallback if the model is too slow on the day | |
| `--dataset-context` | true | give the Executors the benchmark dataset's context | the benchmark |
| `--benchmark-dir` | empty | where benchmark episodes are read from; empty means the newest under `runs/` | |

Everything else is `analyze`'s own default; add its flag to `/audit` to change it.

**The process sandbox** keeps a generated tool from opening files, sockets or subprocesses. It is not a
container, though: it was made for the disposable cloud machines of the paper's run. On your own computer,
`/audit-config --tool-sandbox docker` is the safer choice. Start Docker and pull the image first; AgentAudit
never pulls it itself:

```bash
docker pull python:3.12-slim
```

## Using another model or server

**vLLM.** Start the server with a context of at least `--context`:

```bash
vllm serve Qwen/Qwen3.5-27B-FP8 --max-model-len 32768 --port 8000
```

Then select it:

```
/audit-config --backend vllm --model Qwen/Qwen3.5-27B-FP8
```

The model name is the one vLLM serves (`--served-model-name`, or the path you gave it). Add `--base-url`
if the server is not at `http://127.0.0.1:8000/v1`. This is how the paper's run served its model; its full
server flags are in `cloud/config.py`.

**Any OpenAI-compatible server** (LM Studio, llama.cpp's `llama-server`, a hosted API). The endpoint must
support JSON mode and `max_completion_tokens`. Point `--base-url` at the API root, usually ending in `/v1`:

```
/audit-config --backend compatible --base-url http://127.0.0.1:1234/v1 --model my-model
```

If the server needs a key, put it in the environment before you start Pi:

```bash
export AGENT_AUDIT_API_KEY=...
```

```bash
./run.sh pi
```

A hosted API receives the logs you audit. `./run.sh pi` checks only an Ollama model. For other backends,
`/audit` reports a server that does not answer when the run starts.

## Auditing a Claude Code session (the run this guide repeats)

This is how the extension was first run end to end with a live model:

- the input was a Claude Code session, exported as one episode;
- the model was `qwen3.5:27b` on Ollama, with the defaults above except `--max-tasks 3`;
- then a second question was put to the same run with `/audit-ask`.

1. Find the session's transcript. Claude Code keeps each session in
   `~/.claude/projects/<the project's path, with / as ->/<session id>.jsonl`. The newest file there is the
   latest session:
   ```bash
   ls -t ~/.claude/projects/*/*.jsonl | head
   ```

2. Export it as one episode:
   ```bash
   ./run.sh chat-episode ~/.claude/projects/<folder>/<session>.jsonl runs/my-chat
   ```
   - This writes `runs/my-chat/records.jsonl` and `runs/my-chat/windows.csv`.
   - Each user message, assistant message, tool call and tool result becomes one record, in order.
   - Injected `<system-reminder>` blocks and thinking are left out. Everything else stays whole.
   - A third argument stops the export before the first user message that starts with that text. Use it to
     leave out the end of the session, for example the part where you asked for the audit:
     ```bash
     ./run.sh chat-episode ~/.claude/projects/<folder>/<session>.jsonl runs/my-chat "How can I use"
     ```

3. Start Pi:
   ```bash
   ./run.sh pi
   ```

4. Run the audit:
   1. Type `/audit --max-tasks 3`.
   2. Choose **My own logs (JSONL)…**.
   3. Enter `runs/my-chat/records.jsonl`.
   4. Enter `runs/my-chat/windows.csv`.
   5. Answer **yes** to "Episodes?".
   6. Type the question, for example:
      ```
      Did the agent complete the request of the user correctly, implementing everything the user wanted implemented, in the way the user wanted it implemented?
      ```
   7. Confirm.

   Or as one line:
   ```
   /audit --max-tasks 3 --logs runs/my-chat/records.jsonl --windows runs/my-chat/windows.csv --episodes --question "Did the agent complete the request of the user correctly, implementing everything the user wanted implemented, in the way the user wanted it implemented?"
   ```

5. Ask another question of the same measurements:
   ```
   /audit-ask --run latest --question "Was the agent efficient in its execution, or did it often have to backtrack and redo parts of its work because they were first implemented improperly?"
   ```

On an Apple-silicon Mac, a session of 238 records took about 12 minutes with `--max-tasks 3` (20 model calls),
and the second question about 2 minutes.

The command `/audit` ran, as its ▶ card shows (paths shortened):

```
python3 pi/agentaudit_bridge.py analyze --logs runs/my-chat/records.jsonl --windows runs/my-chat/windows.csv --episodes \
  --backend ollama --model qwen3.5:27b --max-tasks 3 --decomposition-rounds 2 --executors 2 --debate-rounds 3 \
  --tool-mode python --tool-sandbox process --context 32768 --max-calls 2000 --timeout 7200 --temperature 0 \
  --cache-dir runs/pi-demo-<time>/toolkit-cache --output runs/pi-demo-<time> --executor-mode "<question>"
```

## What is on screen

**The dashboard**, above the editor:
- a stage bar: Decompose → Build & test tools → Run tools → Executors → Verdict
- the model calls in progress, with role, task and elapsed time
- the latest sandbox run and its result
- one row per Decomposer sub-task: queued → Tool Builder writing → invocation tests n/3 → accuracy review →
  accepted / rejected / no tool

**Cards** in the transcript, one per step. Pi's expand key (Ctrl+O) opens them, to show full source,
parameters, expected and observed output, metrics, and each Executor's reading of each sub-task:

| card | step |
|---|---|
| ▶ | the run: settings, input, question, the exact command |
| ◆ | a Decomposer pass and its sub-tasks |
| ⚙ | a generated tool, as highlighted Python |
| 🧪 | its invocation tests and the accuracy review |
| ✓ ↻ ✗ | the tool's verdict: accepted; rejected and sent back to the Tool Builder; no tool after every attempt |
| ▦ | the checks of one subject |
| ⚖ | each Executor, debate and synthesis call |
| ★ | the verdict |
| ♻ | what `/audit-ask` reuses |
| ■ | the end: time, calls, tools, the report's path |

## Outputs

Each `/audit` writes `runs/pi-demo-<time>/`, the same as `python3 -m agent_audit analyze --output`:

| file | contents |
|---|---|
| `analysis.md` | the report: the answer for each subject, with its evidence |
| `analysis.json` | everything: tasks, tools, results, answers, usage |
| `spreadsheets/` | CSVs per subject, check, metric and finding |
| `tools/`, `toolkit.json` | the generated tools |
| `checkpoints/` | what a resumed run picks up |
| `pi-demo.json` | the input and question, for `/audit-ask` |
| `asks/<time>/` | each `/audit-ask`, with its own `analysis.md` and `analysis.json` |

`runs/` is not committed.

## Run time

With the defaults, one episode needs at least `max-tasks × 5 + 5` model calls (125 for an R-Judge episode).
The preflight shows the figure. On the 27B on a Mac, that took about 25 minutes to 1.6 hours per episode.

For a short live slot, lower the number of sub-tasks; every stage still runs:

```
/audit --max-tasks 3
```

```
/audit --max-tasks 4 --decomposition-rounds 1
```

Or run the full `/audit` ahead of time, and use `/audit-ask` live.

## Checking it without a model

The scripted backend runs on `examples/`, needs no model, finishes in seconds, and draws every card. It cannot
write Python, so use query tools:

```
/audit --backend demo --tool-mode query
```

To test the bridge:

```bash
python3 -m unittest tests.test_pi_bridge
```

## How it works

- **`pi/agentaudit_bridge.py`** runs AgentAudit's own CLI (`analyze`, `ask` or `demo`, with the same
  arguments, checks, checkpoints and outputs). It reports each step as one JSON object per line on a separate
  file descriptor (fd 3). It only observes: it wraps the model and sandbox calls and always returns their
  results unchanged. `tests/test_pi_bridge.py` checks that a run through the bridge writes the same outputs as
  a plain CLI run.
- **`.pi/extensions/agentaudit/`** is the Pi extension (a project extension, loaded once the project is
  trusted):
  - `index.ts` has the commands, settings, inputs and preflight; it starts the bridge and handles its events;
  - `render.ts` draws the dashboard and the cards.

  The cards are custom transcript entries, which Pi never sends to its own model.
- `AGENTAUDIT_BRIDGE=/path/to/script.py`, set before starting Pi, makes `/audit` start another bridge
  script. It is for testing the view.

## Troubleshooting

| problem | what to do |
|---|---|
| `/audit` is not a command | the project is not trusted: type `/trust` in Pi, or restart Pi in the repository's root and answer yes |
| `Ollama is not answering` | `ollama serve` in another terminal, or `./run.sh pi`, which starts it |
| `Ollama ... has no model` | `ollama pull <model>`, or pick one of the models it lists with `/audit-config --model` |
| `No benchmark episodes` | `./run.sh prepare`, then start Pi with `./run.sh pi` |
| `Docker is not running` / `python:3.12-slim is missing` | only with `--tool-sandbox docker`: start Docker and `docker pull python:3.12-slim` |
| `first Decomposer request fits: NO` | the input is too large for `--context`: raise it if the model allows, or audit fewer records |
| a run takes too long | `/audit-stop`, then a smaller `--max-tasks`, `--executors 1`, or a smaller model |
| many tools are rejected | the model writes Python that fails its tests: use a larger model, or `--tool-mode query` |
| the run ends with an error | the ■ card shows the last lines of AgentAudit's output |
