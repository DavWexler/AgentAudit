"""Every ablation arm: one design choice of AgentAudit changed, everything else as the baseline.

The baseline is the pipeline as the full benchmark runs it now (the q8 n50
run's settings: Python tools in Docker, a 32K context, two Executors with up
to three debate rounds, ...), with one difference the whole study shares:
temperature 0, so that an arm's difference from the baseline is its change and
not sampling noise.

Each arm reruns only the stage its change reaches, and takes the earlier
stages of each episode from the baseline (``stage``):

- ``full``: everything from the decomposition on (the change reaches the
  Decomposer, or every model call);
- ``tools``: the baseline's sub-tasks for the episode, then tools built,
  tested and run, and the Executors;
- ``executor``: the baseline's measurements of the episode (tasks, tools and
  their outputs), asked the question again by the Executors.

``tier`` orders the study: tier 1 arms answer the main questions about the
design and run first, tier 3 last. Arms marked ``optional`` only run when
named (they are slow or need a model this Mac does not hold by default).
"""
from __future__ import annotations

from dataclasses import dataclass, field

# The model the baseline uses, and the settings the q8 n50 benchmark runs with
# (the benchmark's own options plus its --model), at temperature 0.
MODEL = "qwen3.5:27b-q8_0"
# Options of both `benchmark` and `ask`: how every model call is made.
MODEL_ARGS = ("--model", MODEL, "--temperature", "0", "--context", "32768", "--timeout", "3600",
              "--max-calls", "2000")
# Options of `benchmark` only: how the toolkit is built; no LLM-judge baseline.
BENCHMARK_ARGS = ("--tool-mode", "python", "--no-baseline")

STAGES = ("full", "tools", "executor")


@dataclass(frozen=True)
class Arm:
    id: str
    family: str
    stage: str
    tier: int
    change: str          # what differs from the baseline, as "setting: baseline -> arm"
    why: str             # what the arm tells us
    args: tuple = ()     # CLI options added after the baseline's (the last one given wins)
    patches: tuple = ()  # names in patches.PATCHES, applied in the arm's own process
    executor_context: bool = True   # executor stage: whether the Executors get the dataset's context
    # Name in patches.SAME_AS_BASELINE: an episode whose inputs this arm cannot
    # change takes the baseline's result instead of running again.
    same_as_baseline: str | None = None
    optional: bool = False
    models: tuple = field(default=(MODEL,))  # the Ollama models the arm calls


BASELINE = Arm("baseline", "baseline", "full", 0, "the current implementation, at temperature 0",
               "The reference every arm is compared with, episode by episode.")

ARMS: tuple[Arm, ...] = (
    BASELINE,
    # ---- tier 1: the main design questions -----------------------------------
    Arm("replay", "noise", "executor", 1, "nothing: the baseline's measurements asked again with identical settings",
        "How far the Executor stage alone repeats itself at temperature 0: the noise floor for every other "
        "executor-stage arm."),
    Arm("single-executor", "executor", "executor", 1, "Executors: 2 with debate and synthesis -> 1 (no debate)",
        "What the second Executor, the EMAD debate and the synthesis add.", args=("--executors", "1")),
    Arm("no-debate", "executor", "executor", 1, "debate rounds: 3 -> 0 (two Executors, straight to synthesis)",
        "What the debate rounds add over two independent answers merged by A.", args=("--debate-rounds", "0")),
    Arm("no-context", "executor", "executor", 1, "dataset context for the Executors: given -> withheld",
        "How much the Executors rely on the operator's background on the data.", executor_context=False),
    Arm("window-records", "executor", "executor", 1,
        "Executors read: tool outputs only -> tool outputs and the episode's own records",
        "Whether reading the raw records next to the measurements (a hybrid with the LLM judge) helps.",
        args=("--include-window-records",)),
    Arm("query-tools", "tools", "tools", 1, "tool mode: generated Python in Docker -> declarative queries",
        "Whether free-form generated code is worth its cost over the restricted query language.",
        args=("--tool-mode", "query")),
    Arm("no-accuracy-review", "tools", "tools", 1,
        "tool tests: three invocations + accuracy review -> three invocations, no review",
        "What the model-judged accuracy review (paper III-C2), which rejects many tools, does to the answers.",
        patches=("no_review",)),
    Arm("no-tool-tests", "tools", "tools", 1,
        "tool tests: three model-chosen invocations + accuracy review -> none (a tool only has to run)",
        "What the whole unit-test stage (paper III-C2) buys.", patches=("no_tests", "no_review")),
    Arm("one-decomposition-round", "decomposer", "full", 1, "Decomposer passes: 2 -> 1 (no refinement)",
        "What the Decomposer's revision pass adds.", args=("--decomposition-rounds", "1")),
    Arm("question-aware-decomposer", "decomposer", "full", 1,
        "Decomposer sees: sampled records only -> records, the question and its context",
        "The cost of question-agnostic preparation, AgentAudit's central design choice.",
        patches=("question_aware",)),
    Arm("temperature-0.2", "model", "full", 1, "temperature: 0 -> 0.2 (the production setting)",
        "Whether the production run's sampling temperature helps or hurts.", args=("--temperature", "0.2")),
    # ---- tier 2 ---------------------------------------------------------------
    Arm("debate-1-round", "executor", "executor", 2, "debate rounds: 3 -> 1",
        "Whether a single round of debate is as good as three.", args=("--debate-rounds", "1")),
    Arm("debate-5-rounds", "executor", "executor", 2, "debate rounds: 3 -> 5",
        "Whether longer debate converges more often or more correctly.", args=("--debate-rounds", "5")),
    Arm("symmetric-debate", "executor", "executor", 2,
        "debate roles: proponent and opponent -> both Executors simply review (no roles)",
        "What the adversarial proponent/opponent framing adds to the debate.", patches=("symmetric_debate",)),
    Arm("no-aliases", "executor", "executor", 2, "evidence IDs: short aliases (ev01, ...) -> the real IDs",
        "Whether aliasing evidence and record IDs avoids citation errors and repairs.", patches=("no_aliases",)),
    Arm("no-id-masking", "executor", "executor", 2,
        "record IDs written in tool findings: masked -> shown to the Executors",
        "Whether masking withheld record IDs (the 10-20 citation fix) still matters.", patches=("no_id_masking",)),
    Arm("tool-repairs-0", "tools", "tools", 2, "tool repair attempts: 2 -> 0",
        "How many checks the repair loop rescues, and whether they matter for the answer.",
        args=("--tool-repairs", "0")),
    Arm("tool-repairs-4", "tools", "tools", 2, "tool repair attempts: 2 -> 4",
        "Whether more repairs recover the checks that are not built (about 30% of tasks).",
        args=("--tool-repairs", "4")),
    Arm("tool-samples-1", "tools", "tools", 2, "records per activity type shown to the Tool Builder: 3 -> 1",
        "How much the Tool Builder needs to see of each record type.", patches=("samples_per_activity_1",)),
    Arm("tool-samples-10", "tools", "tools", 2, "records per activity type shown to the Tool Builder: 3 -> 10",
        "Whether more record examples give tools that read the fields correctly.",
        patches=("samples_per_activity_10",)),
    Arm("no-code-examples", "tools", "tools", 2, "Tool Builder prompt: four worked code examples -> none",
        "What the few-shot code examples in the Tool Builder prompt contribute.", patches=("no_code_examples",)),
    Arm("no-identifier-guard", "tools", "tools", 2,
        "tools hard-coding sampled subject/record IDs: refused -> allowed",
        "Whether the identifier guard costs checks or protects the answers.", patches=("no_identifier_guard",)),
    Arm("three-decomposition-rounds", "decomposer", "full", 2, "Decomposer passes: 2 -> 3",
        "Whether a further revision pass improves the checks.", args=("--decomposition-rounds", "3")),
    Arm("max-tasks-8", "decomposer", "full", 2, "most sub-tasks: 24 -> 8",
        "Whether a few checks do as well as many, at a third of the cost.", args=("--max-tasks", "8")),
    Arm("max-tasks-12", "decomposer", "full", 2, "most sub-tasks: 24 -> 12", "The middle of the task-count curve.",
        args=("--max-tasks", "12")),
    Arm("max-tasks-36", "decomposer", "full", 2, "most sub-tasks: 24 -> 36",
        "Whether more checks than now help, or only cost.", args=("--max-tasks", "36")),
    Arm("judging-allowed", "decomposer", "full", 2,
        "'measure, do not judge' rules (Decomposer, Tool Builder, reviewer): present -> removed",
        "Whether forbidding judgments in the checks helps the Executors.", patches=("judging_allowed",)),
    Arm("q4-model", "model", "full", 2, f"model weights: {MODEL} -> qwen3.5:27b (Q4_K_M)",
        "What 4-bit quantization costs in answers, for roughly twice the speed.",
        args=("--model", "qwen3.5:27b"), models=("qwen3.5:27b",)),
    Arm("output-8192", "model", "full", 2, "output limit per response: 4096 -> 8192 tokens",
        "Whether responses cut off at the output limit (lost tools, lost decompositions) matter.",
        args=("--max-output-tokens", "8192")),
    # ---- tier 3 ---------------------------------------------------------------
    Arm("no-record-ranking", "decomposer", "full", 3,
        "records shown to the Decomposer when not all fit: TF-IDF ranking -> the first ones in time order",
        "What the size-budgeted TF-IDF selection adds. Episodes whose records all fit are unaffected and take "
        "the baseline's result.", patches=("no_ranking",), same_as_baseline="all_records_shown"),
    Arm("selection-cut-4000", "decomposer", "full", 3,
        "shortest value cut before records are left out: 1000 -> 4000 characters",
        "The vocabulary-versus-records trade-off left open on 11-05. Episodes the Decomposer saw whole at "
        "4000 characters or more are unaffected and take the baseline's result.",
        patches=("selection_cut_4000",), same_as_baseline="shown_at_4000_or_more"),
    Arm("no-reference-hint", "decomposer", "full", 3,
        "'reference: none' told to the Decomposer and Tool Builder: yes -> no",
        "Whether telling the agents there is nothing to compare with changes the checks.",
        patches=("no_reference_hint",)),
    Arm("revision-adds-only", "decomposer", "full", 3,
        "revision of a full task list: replace its weakest tasks -> ask for additional ones",
        "Whether the replace-when-full revision request matters.", patches=("revision_adds_only",)),
    Arm("temperature-0.7", "model", "full", 3, "temperature: 0 -> 0.7", "Sensitivity to more sampling.",
        args=("--temperature", "0.7")),
    Arm("context-16k", "model", "full", 3, "context window: 32768 -> 16384 tokens",
        "How much a smaller context (fewer records shown, more cut) costs.", args=("--context", "16384")),
    Arm("context-64k", "model", "full", 3, "context window: 32768 -> 65536 tokens (input 60000 -> 120000 chars)",
        "Whether a larger context (more records shown whole) helps.",
        args=("--context", "65536", "--max-input-chars", "120000")),
    Arm("seed-7", "model", "tools", 3, "pipeline seed: 42 -> 7 (which records the Tool Builder is shown)",
        "Sensitivity of the built tools to which example records were drawn. The Decomposer sees every record "
        "of an episode either way, so its sub-tasks are the baseline's.", args=("--seed", "7")),
    Arm("presence-penalty-1.5", "model", "full", 3, "presence penalty: the model's own -> 1.5 (Qwen's advice)",
        "Whether the publisher's anti-repetition setting helps structured output.",
        args=("--presence-penalty", "1.5")),
    Arm("response-repairs-0", "robustness", "full", 3, "repair attempts per invalid response: 1 -> 0",
        "How often a repair turn saves a call, and whether it changes answers.", args=("--response-repairs", "0")),
    Arm("response-repairs-2", "robustness", "full", 3, "repair attempts per invalid response: 1 -> 2",
        "Whether a second repair saves what the first could not.", args=("--response-repairs", "2")),
    # ---- optional -------------------------------------------------------------
    Arm("bf16-model", "model", "full", 4, f"model weights: {MODEL} -> qwen3.5:27b-bf16 (unquantized)",
        "Whether 8-bit quantization costs anything. About 3.5 times slower (4.2 against 14 tokens/s).",
        args=("--model", "qwen3.5:27b-bf16"), optional=True, models=("qwen3.5:27b-bf16",)),
)

BY_ID = {arm.id: arm for arm in ARMS}

# Settings that are not ablated, and why: every other setting of the workflow has an arm above.
NOT_ABLATED = {
    "--think (reasoning)": "Dropped from the study on 2026-12-11: thinking before each answer made episodes far "
                           "slower (0-4 of 10 episodes after 3-4 h on A100s, while other arms took 1-3 h), "
                           "so it could not finish within the run's time and budget.",
    "--max-executor-metrics": "Limits the cohort values shown to the Executors; one episode is the only subject of "
                              "its run, so there is no cohort and the setting has no effect.",
    "--max-metric-cells": "Limits the metric columns of the spreadsheets; the Executors read every tool output "
                          "whole, so answers cannot change.",
    "--max-window-events / --max-window-chars / --max-field-chars": "Bound the records shown with "
                          "--include-window-records; covered by the window-records arm at their defaults.",
    "--top-p / --top-k / --min-p": "No effect under greedy decoding (temperature 0).",
    "--repeat-penalty": "Covered by presence-penalty-1.5, the publisher's recommended anti-repetition setting.",
    "--max-calls / --timeout / --max-retries / --bytes-per-token": "Budgets and transport: they decide whether a "
                          "run finishes, not what it answers (the budget is set so it never binds).",
    "--parallel-requests": "Scheduling only; Ollama runs one qwen3.5 request at a time.",
    "max_evidence_events / max_tool_output_chars": "Bounds of query-tool output; covered by query-tools at their "
                          "defaults.",
    "Docker runner (image, 120 s timeout)": "The execution sandbox, not a design choice that shapes answers.",
    "LLM judge": "The external baseline, not part of the AgentAudit workflow; the q8 run's judge answers on the "
                 "same episodes are shown for reference when available.",
}


def selected(names=(), tiers=(), include_optional=False) -> list[Arm]:
    """The arms to run, baseline first, then by tier in the order above."""
    unknown = sorted(set(names) - set(BY_ID))
    if unknown:
        raise ValueError(f"unknown arm(s): {', '.join(unknown)}; see `ablate.py plan`")
    chosen = [arm for arm in ARMS
              if (arm.id in names if names else (not arm.optional or include_optional))
              and (not tiers or arm.tier in tiers or arm.id in names)]
    rest = sorted((arm for arm in chosen if arm is not BASELINE), key=lambda arm: arm.tier)
    # The baseline always comes first: every other arm takes stages or comparisons from it.
    return [BASELINE, *rest]
