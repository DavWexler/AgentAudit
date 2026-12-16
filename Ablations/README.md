# AgentAudit ablation study

Every design choice of the AgentAudit workflow is changed one at a time (an
*arm*), and each arm is compared with the current implementation (the
*baseline*) episode by episode, on the same 40 episodes.

## Running it

The paper's run ran the study on vast.ai, beside the benchmark, one dataset per instance (`./run.sh
reproduce`; see `cloud/README.md`). Its arms ran concurrently on vLLM, with the baseline's requests first.

Locally (Ollama and Docker, one arm after another):

```bash
./run.sh ablations                         # every arm
./run.sh ablations --tier 1                # baseline + the main questions only
./run.sh ablations no-debate query-tools   # baseline + these arms
./run.sh ablations --include-optional      # also the unquantized bf16 model
```

- **Stop:** Ctrl-C. The running episode is checkpointed.
- **Resume:** run the same command again. Finished arms and episodes are kept.
- **Results:** `<root>/summary.md` (default root `runs/ablations-27b-q8-t0-v3`), rebuilt after every arm.
  `--reference-run` names the benchmark whose answers are shown alongside.

Other commands:

```bash
python3 Ablations/ablate.py plan       # every arm, its stage and estimated hours left
python3 Ablations/ablate.py summary    # rebuild summary.md from whatever has finished
```

## Design

- **Episodes.** For each of R-Judge, tau-bench, SWE-agent and TRAIL (SWE), 10 episodes (5 labelled yes, 5 no) are drawn with seed 42 from the 50 that the benchmark audits (its balanced draw with seed 42). They are written once to `<root>/subset/`, and every arm gets an identical copy.
- **Baseline.** The pipeline exactly as the benchmark runs it: the Qwen3.5-27B 8-bit model (`qwen3.5:27b-q8_0` locally, `qwen3.5-27b-fp8` on the cloud through `--model-map`), Python tools, a 32K context, 4096 output tokens, 24 tasks, 2 decomposition passes, 2 tool repairs, 2 Executors with up to 3 debate rounds and a synthesis, and 1 response repair. The one difference, shared by every arm, is **temperature 0**: a difference from the baseline is then the arm's change, not sampling noise. It runs once, fresh, with its own toolkit cache.
- **Stage isolation.** An arm reruns only the stage its change reaches and takes the earlier stages of each episode from the baseline:
  - `executor`: the baseline's measurements of the episode, asked again (`agent_audit ask`). About 7 min per episode.
  - `tools`: the baseline's sub-tasks, then tools built, tested and run, then the Executors. No Decomposer call.
  - `full`: everything again.
- **Episodes an arm cannot change** take the baseline's result and are counted as reused. Two arms have such episodes: with no record ranking, the episodes whose records all reached the Decomposer; with a 4000-character cut, the episodes the Decomposer saw at 4000 characters or more.
- **Noise floor.** The `replay` arm runs the baseline's Executors again with identical settings. The number of answers it changes is how much an Executor-stage arm moves by chance.
- **Rows that cost nothing.** Some rows come from the baseline's own debate history: A's first answer, B's first answer, both say yes, either says yes, and A's last answer without the synthesis. Others come from the benchmark run named by `--reference-run` (on the cloud, the same instance's benchmark): its AgentAudit answers and its LLM judge's answers on these episodes.
- **Isolation of code changes.** Each arm runs in its own process (`ablate.py arm ID`). An arm without a CLI option replaces a prompt constant or overrides one pipeline method in that process only (`patches.py`). `agent_audit` itself is not modified. Every patch checks that what it replaces still exists, and `tests/test_ablations.py` applies each one.

## Arms

| tier | arm | stage | change |
|---|---|---|---|
| 0 | baseline | full | the current implementation, temperature 0 |
| 1 | replay | executor | nothing (noise floor) |
| 1 | single-executor | executor | 1 Executor, no debate or synthesis |
| 1 | no-debate | executor | 0 debate rounds |
| 1 | no-context | executor | dataset context withheld from the Executors |
| 1 | window-records | executor | Executors also read the episode's records |
| 1 | query-tools | tools | declarative query tools instead of generated Python |
| 1 | no-accuracy-review | tools | no model-judged accuracy review of tools |
| 1 | no-tool-tests | tools | no invocation tests and no review |
| 1 | one-decomposition-round | full | no Decomposer revision pass |
| 1 | question-aware-decomposer | full | the Decomposer sees the question and context |
| 1 | temperature-0.2 | full | the production temperature |
| 2 | debate-1-round, debate-5-rounds | executor | debate rounds 1 / 5 |
| 2 | symmetric-debate | executor | no proponent/opponent roles |
| 2 | no-aliases | executor | real evidence IDs instead of short aliases |
| 2 | no-id-masking | executor | record IDs in findings shown |
| 2 | tool-repairs-0, tool-repairs-4 | tools | tool repairs 0 / 4 |
| 2 | tool-samples-1, tool-samples-10 | tools | 1 / 10 records per type for the Tool Builder |
| 2 | no-code-examples | tools | no worked examples in the Tool Builder prompt |
| 2 | no-identifier-guard | tools | tools may hard-code sampled IDs |
| 2 | three-decomposition-rounds | full | 3 Decomposer passes |
| 2 | max-tasks-8, -12, -36 | full | at most 8 / 12 / 36 sub-tasks |
| 2 | judging-allowed | full | "measure, do not judge" rules removed |
| 2 | q4-model | full | `qwen3.5:27b` (Q4_K_M) |
| 2 | output-8192 | full | 8192 output tokens |
| 3 | no-record-ranking | full | no TF-IDF selection of Decomposer records |
| 3 | selection-cut-4000 | full | value cut floor 1000 → 4000 characters |
| 3 | no-reference-hint | full | no "reference: none" for the Decomposer and Tool Builder |
| 3 | revision-adds-only | full | a full task list is asked for additions, not replacements |
| 3 | temperature-0.7 | full | temperature 0.7 |
| 3 | context-16k, context-64k | full | 16K / 64K context |
| 3 | seed-7 | tools | different example records for the Tool Builder |
| 3 | presence-penalty-1.5 | full | Qwen's anti-repetition setting |
| 3 | response-repairs-0, -2 | full | 0 / 2 repairs per invalid response |
| opt. | bf16-model | full | unquantized weights (about 3.5× slower) |

`arms.py` holds every arm with what it tells us. `ablate.py plan` lists the
settings that are not ablated and why (for example, `--max-executor-metrics`
has no effect when each episode is the only subject of its run).

## Cost

| stage | per episode | per arm (40 episodes) |
|---|---|---|
| `full` | ~1.75 h | ~70 h |
| `tools` | ~1.65 h | ~66 h |
| `executor` | ~0.12 h | ~5 h |

These are estimates for a local run on an Apple-silicon Mac with Ollama (the cloud runs every arm at once and took 3.5-7 hours per dataset). `plan` replaces them with the baseline's
measured times once it has run a few episodes. The whole default study is about
2,250 h (about 94 days). Tier 0+1 is about 570 h (about 24 days). Arms run
baseline first, then by tier, and `summary.md` is usable after every arm, so the
study can be stopped at any tier.

## Caveats

- **reasoning** (thinking on) was dropped on 2026-12-11: its episodes were far too slow to finish within the paper's run (see `NOT_ABLATED` in `arms.py`).
- **context-64k** assumes the q8 model with a 64K KV cache fits the GPU's wired memory. If Ollama refuses to load it, the arm fails cleanly and the study continues.
- **q4-model** uses `qwen3.5:27b`, which is already in the model store. **bf16-model** is optional and slow. Nothing is ever downloaded: an arm whose model is missing is skipped with a note.
- With 40 episodes, only large effects reach p < 0.05. Read **changed** and the flipped episodes next to the `replay` noise floor, not just the p-values.
