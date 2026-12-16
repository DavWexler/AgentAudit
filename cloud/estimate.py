"""From a pilot's results: throughput measured, and the full run's time and cost extrapolated.

    python3 cloud/estimate.py runs/cloud-pilot-<date> [--gpus 2 4 8] [--dph-per-gpu 1.9] [--target-hours 4]

Measured on the pilot instance (one dataset, a few episodes, two arms per stage):
- tokens per episode by stage (full, tools, executor, the reasoning arm), from each run's usage;
- minutes per episode at the pilot's concurrency, the chain the full run cannot shorten;
- the servers' throughput while busy: prompt and generated tokens per GPU-second and the prefix-cache
  hit rate (logs/metrics.jsonl, vLLM's counters).

Extrapolated to each dataset's full share (50 benchmark episodes and the judge, every arm on 10):
- work, as tokens scaled by the Mac runs' tokens per episode of each dataset (config.EPISODE_TOKENS);
- GPU-hours = work / the measured throughput, where work weighs a prompt token that misses the prefix
  cache at ``--prefill-weight`` of a generated one (both share the GPU in continuous batching; the
  pilot cannot separate them, so the estimate is shown for three weights);
- wall time = the larger of GPU-hours / main GPUs and the longest dependent chain (a baseline episode,
  then a tools-stage episode; or one reasoning episode), plus about 0.4 h of setup.
These are estimates with the assumptions printed; the pilot is one dataset at low concurrency.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "Ablations"))
sys.path.insert(0, str(HERE.parent))

import config  # noqa: E402
from arms import ARMS, BY_ID  # noqa: E402

SETUP_HOURS = 0.4


def tokens(report: dict) -> tuple[int, int]:
    usage = report.get("usage") or {}
    return usage.get("reported_input_tokens") or usage.get("input_tokens") or 0, \
        usage.get("reported_output_tokens") or usage.get("output_tokens") or 0


def episodes(folder: Path) -> list[dict]:
    found = []
    for path in sorted(folder.glob("analysis/episodes/*/analysis.json")):
        if (path.parent / "ablation-reuse.json").exists():
            continue
        report = json.loads(path.read_text())
        prompt, generated = tokens(report)
        if prompt or generated:
            found.append({"prompt": prompt, "generated": generated, "seconds": report.get("seconds") or 0})
    return found


def mean(items, key):
    return statistics.mean(item[key] for item in items) if items else None


def measure(instance: Path) -> dict:
    job = json.loads((instance / "cloud-run.json").read_text())
    dataset = job["dataset"]
    stages = {"full": [], "tools": [], "executor": [], "reasoning": [], "benchmark": []}
    stages["benchmark"] = episodes(instance / "benchmark" / dataset)
    for arm_folder in sorted((instance / "ablations" / "arms").glob("*")):
        arm = BY_ID.get(arm_folder.name)
        if arm is None:
            continue
        stage = "reasoning" if arm.id == "reasoning" else arm.stage
        stages[stage] += episodes(arm_folder / dataset)
    samples = [json.loads(line) for line in (instance / "logs" / "metrics.jsonl").read_text().splitlines()]
    busy = [(a, b) for a, b in zip(samples, samples[1:]) if b["running"] > 0 or b["generation_tokens"] > a[
        "generation_tokens"]]
    busy_seconds = sum(b["time"] - a["time"] for a, b in busy)
    first, last = samples[0], samples[-1]
    gpus = len(job["main_gpus"])
    queries = last.get("prefix_queries", 0) - first.get("prefix_queries", 0)
    return {"dataset": dataset, "gpus": gpus, "stages": stages, "busy_seconds": busy_seconds,
            "wall_seconds": last["time"] - first["time"],
            "prompt_tokens": last["prompt_tokens"] - first["prompt_tokens"],
            "generation_tokens": last["generation_tokens"] - first["generation_tokens"],
            "prefix_hit_rate": (last.get("prefix_hits", 0) - first.get("prefix_hits", 0)) / queries if queries else 0.0,
            "concurrency": max((sample["running"] for sample in samples), default=0)}


def full_run_tokens(measured: dict, dataset: str) -> tuple[float, float]:
    """Prompt and generated tokens of one dataset's whole share, from the pilot's per-episode means."""
    base_prompt, base_out = config.EPISODE_TOKENS[measured["dataset"]]
    prompt_scale = config.EPISODE_TOKENS[dataset][0] / base_prompt
    out_scale = config.EPISODE_TOKENS[dataset][1] / base_out
    stages = measured["stages"]
    full = stages["full"] or stages["benchmark"]

    def per_episode(stage):
        items = stages[stage] or (full if stage != "executor" else [])
        if not items and stage == "executor":
            return 0.08 * mean(full, "prompt"), 0.08 * mean(full, "generated")
        return mean(items, "prompt"), mean(items, "generated")

    counts = {"full": 0, "tools": 0, "executor": 0, "reasoning": 0}
    for arm in ARMS:
        if arm.id in ("bf16-model", "q4-model"):
            continue   # the aux GPU's
        counts["reasoning" if arm.id == "reasoning" else arm.stage] += config.SUBSET_SIZE
    counts["full"] += config.SAMPLE_SIZE   # the benchmark's episodes
    prompt = generated = 0.0
    for stage, count in counts.items():
        p, g = per_episode(stage)
        prompt += count * p * prompt_scale
        generated += count * g * out_scale
    judge = config.JUDGE_TOKENS[dataset]
    return prompt + config.SAMPLE_SIZE * judge[0], generated + config.SAMPLE_SIZE * judge[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--gpus", type=int, nargs="*", default=[2, 4, 8], help="instance sizes to compare")
    parser.add_argument("--dph-per-gpu", type=float, default=1.9, help="$/GPU-hour (H100 SXM median on vast)")
    parser.add_argument("--target-hours", type=float, default=4.5)
    args = parser.parse_args(argv)
    instances = [path for path in sorted(args.run.iterdir()) if (path / "cloud-run.json").exists()]
    if not instances:
        print(f"{args.run} holds no instance results (cloud-run.json)")
        return 1
    measured = measure(instances[0])
    stages = measured["stages"]
    hours = measured["busy_seconds"] / 3600
    print(f"Pilot on {measured['dataset']}, {measured['gpus']} GPU(s), up to {measured['concurrency']:.0f} requests "
          f"running at once, busy {hours:.2f} h of {measured['wall_seconds'] / 3600:.2f} h:")
    gpu_seconds = max(1.0, measured["busy_seconds"] * measured["gpus"])
    print(f"  throughput per GPU: {measured['generation_tokens'] / gpu_seconds:.0f} generated tok/s, "
          f"{measured['prompt_tokens'] / gpu_seconds:.0f} prompt tok/s; prefix-cache hit rate "
          f"{measured['prefix_hit_rate']:.0%}")
    for stage, items in stages.items():
        if items:
            print(f"  {stage:9} {len(items):3} episode(s): {mean(items, 'prompt') / 1000:6.0f}k prompt, "
                  f"{mean(items, 'generated') / 1000:5.1f}k generated tokens, {mean(items, 'seconds') / 60:5.1f} min "
                  f"each (longest {max(item['seconds'] for item in items) / 60:.0f} min)")
    longest = lambda stage: max((item["seconds"] for item in stages[stage]), default=0)
    chain = max(longest("full") + longest("tools"), longest("benchmark"), longest("reasoning"),
                longest("full") + longest("executor"))
    print(f"  longest dependent chain: {chain / 3600:.2f} h (at the pilot's concurrency)")
    print("\nFull run, per dataset instance (aux GPU for bf16/int4 not counted in the main GPUs):")
    unit_pilot = lambda weight: measured["generation_tokens"] + weight * measured["prompt_tokens"] * (
        1 - measured["prefix_hit_rate"])
    print(f"{'dataset':10} {'Mtok in':>8} {'Mtok out':>8} " + " ".join(
        f"{f'{g}+1 GPUs: h / $':>18}" for g in args.gpus))
    total = {g: 0.0 for g in args.gpus}
    for dataset in config.EPISODE_TOKENS:
        prompt, generated = full_run_tokens(measured, dataset)
        cells = []
        for gpus in args.gpus:
            estimates = []
            for weight in (0.05, 0.1, 0.2):
                rate = unit_pilot(weight) / gpu_seconds
                work = generated + weight * prompt * (1 - measured["prefix_hit_rate"])
                scale = config.EPISODE_TOKENS[dataset][1] / config.EPISODE_TOKENS[measured["dataset"]][1]
                estimates.append(max(work / rate / 3600 / gpus, chain * scale / 3600) + SETUP_HOURS)
            wall = estimates[1]
            cost = wall * (gpus + 1) * args.dph_per_gpu
            total[gpus] += cost
            cells.append(f"{estimates[0]:4.1f}-{estimates[2]:4.1f} h ${cost:5.0f}")
        print(f"{dataset:10} {prompt / 1e6:8.0f} {generated / 1e6:8.1f} " + " ".join(f"{cell:>18}" for cell in cells))
    print("all four   " + " " * 18 + " ".join(f"{f'${total[g]:.0f}':>18}" for g in args.gpus))
    print(f"\nRanges: prefill weighed at 0.05-0.2 of a generated token (middle value priced). Target "
          f"{args.target_hours} h; ${args.dph_per_gpu}/GPU-h; +1 GPU is the aux GPU. The chain bound assumes the "
          "pilot's per-request speed; at a full instance's higher concurrency each request is slower, so treat "
          "an estimate near the target as over it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
