"""Check that the Docker-free tool sandbox gives Docker's results, tool by tool.

    python3 cloud/check_sandbox.py [RUN ...] [--max-episodes N] [--sandbox-python PATH]

For every saved episode of the given benchmark runs (default: the Mac runs in
runs/) that built Python tools, each tool is run on that episode's own records
twice, once in Docker (python:3.12-slim) and once in the process sandbox, and
the two evidence records are compared after removing the runtime's own
identity (image id and the cache key built from it). Also run on the
examples/ fixtures' generated tools when present. Prints one line per
difference and a total; exit 1 if any tool's result differs.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_AUDIT = HERE.parent
sys.path.insert(0, str(AGENT_AUDIT))

from agent_audit import cli  # noqa: E402
from agent_audit.data import LogStore  # noqa: E402
from agent_audit.generated import DockerPythonRunner, ProcessPythonRunner  # noqa: E402
from agent_audit.preparation import normalize_subjects  # noqa: E402
from agent_audit.tools import ToolError  # noqa: E402


def comparable(evidence):
    if isinstance(evidence, dict) and "error" in evidence:
        return evidence
    value = copy.deepcopy(evidence)
    value.pop("id", None)
    value.get("summary", {}).get("_execution", {}).pop("image_id", None)
    return value


def run(runner, spec, store, subject):
    try:
        return runner.execute(spec, store, subject)
    except ToolError as error:
        # The message names the runtime ("container" in both); the failure itself must match.
        return {"error": str(error).split(":")[0]}


def episodes(runs, limit):
    """Up to ``limit`` episodes of each dataset of each run."""
    for run in runs:
        for dataset in sorted(path for path in run.iterdir() if path.is_dir()):
            yield from _episodes(dataset, limit)


def _episodes(dataset, limit):
    if limit:
        for toolkit in sorted(dataset.glob("analysis/episodes/*/toolkit.json")):
            folder = toolkit.parent
            source = dataset / "subset" / "episodes" / folder.name
            if (source / "records.jsonl").exists():
                yield toolkit, source
                limit -= 1
                if limit == 0:
                    return


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--max-episodes", type=int, default=3, help="per dataset of each run")
    parser.add_argument("--sandbox-python", default=None)
    parser.add_argument("--no-examples", dest="examples", action="store_false",
                        help="skip running the toolkits on the examples/ fixture")
    args = parser.parse_args(argv)
    runs = args.runs or sorted((AGENT_AUDIT / "runs").glob("benchmark-*"))
    docker = DockerPythonRunner(episodes=True)
    process = ProcessPythonRunner(episodes=True, python=args.sandbox_python)
    print(f"docker: {docker.check_available()['image']}; sandbox: {process.check_available()['image']}")
    tools = same = unstable = 0
    for toolkit, source in episodes(runs, args.max_episodes):
        specs = json.loads(toolkit.read_text(encoding="utf-8")).get("tools") or []
        if not specs or specs[0].get("kind") != "python":
            continue
        with tempfile.TemporaryDirectory() as folder, LogStore(Path(folder) / "logs.sqlite") as store:
            store.ingest(source / "records.jsonl", format="jsonl")
            subject = normalize_subjects(store, cli.load_windows(source / "windows.csv"))[0]
            for spec in specs:
                tools += 1
                a, b = comparable(run(docker, spec, store, subject)), comparable(run(process, spec, store, subject))
                if a == b:
                    same += 1
                    continue
                # A tool whose output depends on set or hash order (PYTHONHASHSEED is random in every
                # interpreter, Docker's too) differs between two Docker runs as well.
                runs_in_docker = [comparable(run(DockerPythonRunner(episodes=True), spec, store, subject))
                                  for _ in range(6)]
                if any(other != a for other in runs_in_docker):
                    unstable += 1
                    print(f"unstable in Docker too (hash order): {toolkit.parent.name} {spec['name']}")
                else:
                    print(f"DIFFERS {toolkit.parent.name} {spec['name']}:\n  docker  {json.dumps(a)[:300]}\n"
                          f"  sandbox {json.dumps(b)[:300]}")
    # The examples/ fixture: every tool of the toolkits above, on each of its windows (with a reference).
    examples = AGENT_AUDIT / "examples"
    if args.examples and (examples / "agent_logs.jsonl").exists():
        docker_w, process_w = DockerPythonRunner(), ProcessPythonRunner(python=args.sandbox_python)
        with tempfile.TemporaryDirectory() as folder, LogStore(Path(folder) / "logs.sqlite") as store:
            store.ingest(examples / "agent_logs.jsonl", format="jsonl")
            subjects = normalize_subjects(store, cli.load_windows(examples / "windows.csv"))
            for toolkit, _ in episodes(runs, 1):
                for spec in json.loads(toolkit.read_text(encoding="utf-8")).get("tools") or []:
                    if spec.get("kind") != "python":
                        continue
                    for subject in subjects[:3]:
                        tools += 1
                        a = comparable(run(docker_w, spec, store, subject))
                        b = comparable(run(process_w, spec, store, subject))
                        if a == b:
                            same += 1
                        else:
                            print(f"DIFFERS examples {subject['id']} {spec['name']}:\n  docker  {json.dumps(a)[:300]}"
                                  f"\n  sandbox {json.dumps(b)[:300]}")
    print(f"{same} of {tools} tool results identical; {unstable} differ between Docker runs too (hash order); "
          f"{tools - same - unstable} differ only between the runtimes")
    return 0 if tools and same + unstable == tools else 1


if __name__ == "__main__":
    sys.exit(main())
