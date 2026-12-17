#!/usr/bin/env python3
"""Check, offline and without renting anything, that a run from this checkout repeats the paper's.

    python3 scripts/verify_reproduction.py        (./run.sh verify)

cloud/paper_run.json records what the paper's run used, from its own files.
This compares this checkout with it:

1. every prepared dataset (.cache/datasets/prepared, from ./run.sh prepare)
   has the paper's records_sha256 and episode count;
2. the benchmark's draw (50 balanced, seed 42) picks the paper's episodes, and
   the ablation study's draw (10 of those 50) picks the paper's ten;
3. the job `cloud/launch.py run` sends each instance, with its defaults, is the
   paper's job (GPUs, vLLM arguments, sampling defaults, sizes, arms);
4. the pinned vLLM image and model snapshots are the ones the paper's instances ran, and the
   ablation study's arms are the 41 (and baseline) that ran.

Exit 0 when everything matches, 1 otherwise (each difference is printed).
What it cannot check is the model's output itself: vLLM batches requests,
so even at temperature 0 two runs can differ in a token now and then.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE), str(HERE / "cloud"), str(HERE / "Ablations")]

from agent_audit import sampling  # noqa: E402

import arms as arms_module  # noqa: E402
import config  # noqa: E402
import launch  # noqa: E402

PAPER = json.loads((HERE / "cloud" / "paper_run.json").read_text(encoding="utf-8"))
PREPARED = HERE / ".cache" / "datasets" / "prepared"


def check(problems: list[str], ok: bool, what: str) -> None:
    print(f"  {'ok  ' if ok else 'DIFF'} {what}")
    if not ok:
        problems.append(what)


def draw(labels: dict, spec: dict, excluded=()) -> list[str]:
    return sampling.sample(labels, spec["size"], spec["balanced"], spec["seed"], sorted(excluded))


def main() -> int:
    problems: list[str] = []
    args = launch.parse(["run"])
    for name, paper in PAPER["datasets"].items():
        print(f"{name}:")
        manifest_path = PREPARED / name / "manifest.json"
        if not manifest_path.exists():
            check(problems, False, f"{name} is prepared (run ./run.sh prepare)")
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            check(problems, manifest.get("records_sha256") == paper["records_sha256"],
                  f"records_sha256 {str(manifest.get('records_sha256'))[:12]}... is the paper's "
                  f"{paper['records_sha256'][:12]}...")
            check(problems, manifest.get("episodes") == paper["episodes"],
                  f"{manifest.get('episodes')} episodes (paper {paper['episodes']})")
            labels = sampling.read_labels(PREPARED / name / "labels.csv")
            benchmark = draw(labels, paper["benchmark"])
            check(problems, benchmark == sorted(paper["benchmark"]["subjects"]),
                  f"benchmark draw: the paper's {len(paper['benchmark']['subjects'])} episodes")
            subset = draw(labels, paper["ablation_subset"], excluded=set(labels) - set(benchmark))
            check(problems, subset == sorted(paper["ablation_subset"]["subjects"]),
                  f"ablation draw: the paper's {len(paper['ablation_subset']['subjects'])} episodes")
        gpus = config.PAPER_GPUS[name]
        job = launch.job_for(name, args, False, gpus)
        differing = sorted(key for key in set(job) | set(paper["job"]) if job.get(key) != paper["job"].get(key))
        check(problems, not differing,
              f"default job on {gpus} GPUs is the paper's" + (f" (differs in {', '.join(differing)})" if differing else ""))
        check(problems, config.PAPER_RECORDS_SHA256.get(name) == paper["records_sha256"],
              "cloud/config.py PAPER_RECORDS_SHA256 agrees")
        check(problems, config.IMAGE.endswith(":v" + paper["vllm_version"]),
              f"vLLM image {config.IMAGE} is the paper's {paper['vllm_version']}")
    print("model:")
    check(problems, config.MODEL_REVISIONS == PAPER["model_revisions"],
          "checkpoint revisions are the snapshots the paper's run downloaded")
    print("ablation study:")
    chosen = sorted({arm.id for arm in arms_module.selected(include_optional=True)})  # the baseline among them
    check(problems, chosen == PAPER["arms"], f"{len(chosen)} arms with baseline are the paper's {len(PAPER['arms'])}")
    if problems:
        print(f"\n{len(problems)} difference(s): a run from this checkout would not repeat the paper's.")
        return 1
    print("\nEverything matches the paper's run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
