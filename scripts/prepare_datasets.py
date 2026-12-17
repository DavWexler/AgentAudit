#!/usr/bin/env python3
"""Download the suite's datasets and convert them for AgentAudit.

    python3 scripts/prepare_datasets.py [NAME ...] [--swe-agent-rows N]
        [--trail-category CATEGORY] [--seed N] [--refresh] [--any-swe-agent-revision]

NAME is one or more of the suite's datasets (default: all). Downloads go to
.cache/datasets/raw/<name> and are kept, so a second run converts without
downloading again (--refresh downloads anew). The converted dataset goes to
.cache/datasets/prepared/<name>:

    records.jsonl   one canonical record per message, turn or span, every value whole; no labels
    labels.csv      subject,label with yes/no, the correct answer to its question
    manifest.json   source, question, Executor context, counts, what is not ingested

Sources: tau-bench, R-Judge and TRAIL come from their authors' GitHub
repositories; SWE-agent rows from Hugging Face's dataset viewer API, which
serves them as JSON, so nothing beyond the standard library is needed.
GitHub files come from pinned commits and the SWE-agent rows from a pinned
revision (COMMITS, SWE_AGENT_REVISION), the ones the paper used.
SWE-agent has 80,036 runs; --swe-agent-rows of them (default 500) are fetched,
one at a time at random offsets drawn with --seed. TRAIL's data must not be
redistributed; it stays in this repository's git-ignored cache.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from urllib import error, parse, request

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from agent_audit import __version__  # noqa: E402
from agent_audit.data import DataError  # noqa: E402
from agent_audit.suite import SUITE, SuiteError, write_prepared  # noqa: E402

CACHE = HERE / ".cache" / "datasets"
RAW, PREPARED = CACHE / "raw", CACHE / "prepared"
USER_AGENT = f"agent-audit/{__version__} (dataset preparation)"


def say(message: str) -> None:
    print(f"[prepare] {message}", file=sys.stderr, flush=True)


def fetch(url: str, *, attempts: int = 6) -> bytes:
    """GET with retries for rate limits (honouring Retry-After) and transient server errors."""
    for attempt in range(attempts):
        wait = 5 * 2 ** attempt
        try:
            with request.urlopen(request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120) as response:
                return response.read()
        except error.HTTPError as problem:
            if problem.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise SystemExit(f"prepare_datasets: {url} answered HTTP {problem.code}") from None
            retry_after = problem.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = max(wait, int(retry_after))
        except (OSError, error.URLError) as problem:
            if attempt == attempts - 1:
                raise SystemExit(f"prepare_datasets: could not download {url} ({problem})") from None
        time.sleep(wait)
    raise AssertionError("unreachable")


def download(url: str, target: Path, refresh: bool) -> None:
    if target.exists() and not refresh:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    partial.write_bytes(fetch(url))
    partial.replace(target)


# The commits the paper's data came from (each was its repository's main branch when the data was
# downloaded on 2026-10-12, and still was on 2026-12-16). Fetching these, not the moving main
# branch, keeps a rerun's records byte-identical to the paper's (see cloud/config.PAPER_RECORDS_SHA256).
COMMITS = {
    "sierra-research/tau-bench": "59a200c6d575d595120f1cb70fea53cef0632f6b",
    "Lordog/R-Judge": "83ce301da3ad50dd8b397e772863f5411c3d3dc2",
    "patronus-ai/trail-benchmark": "0ffbed9db859b4a66250dc783fa4dccf86869595",
}
# The Hugging Face revision of nebius/SWE-agent-trajectories the paper's 500 rows came from. The
# dataset viewer serves only the latest revision, so preparation stops if the dataset has changed.
SWE_AGENT_REVISION = "68195a1450865274106246d0d0296a1d6807b88e"


def github_files(repo: str, prefixes: tuple[str, ...]) -> list[str]:
    """Paths of the repository's files at the pinned commit under any of ``prefixes``."""
    tree = json.loads(fetch(f"https://api.github.com/repos/{repo}/git/trees/{COMMITS[repo]}?recursive=1"))
    if tree.get("truncated"):
        raise SystemExit(f"prepare_datasets: the file list of {repo} is truncated")
    return sorted(entry["path"] for entry in tree["tree"]
                  if entry["type"] == "blob" and entry["path"].startswith(prefixes) and entry["path"].endswith(".json"))


def raw_url(repo: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{COMMITS[repo]}/{parse.quote(path)}"


def download_tau_bench(raw: Path, args) -> None:
    repo, prefix = "sierra-research/tau-bench", "historical_trajectories/"
    for path in github_files(repo, (prefix,)):
        download(raw_url(repo, path), raw / path[len(prefix):], args.refresh)


def download_r_judge(raw: Path, args) -> None:
    repo, prefix = "Lordog/R-Judge", "data/"
    for path in github_files(repo, (prefix,)):
        download(raw_url(repo, path), raw / path[len(prefix):], args.refresh)


def download_trail_swe(raw: Path, args) -> None:
    repo, prefix = "patronus-ai/trail-benchmark", "benchmarking/"
    for path in github_files(repo, (prefix + "data/SWE Bench/", prefix + "processed_annotations_swe_bench/")):
        local = path[len(prefix):]
        download(raw_url(repo, path), raw / (local[len("data/"):] if local.startswith("data/") else local),
                 args.refresh)


def download_swe_agent(raw: Path, args) -> None:
    """``--swe-agent-rows`` single rows at seeded random offsets.

    The dataset keeps a repository's runs together and their outcomes cluster:
    500 rows in 20 pages of 25 held 12 resolved runs against 16.7% (13,389 of
    80,036) overall. Rows drawn one at a time spread over as many issues as
    rows, so the pool keeps the dataset's own share of resolved runs. Rows
    cached from another selection are removed.
    """
    api = "https://datasets-server.huggingface.co/rows?dataset=nebius%2FSWE-agent-trajectories&config=default&split=train"
    revision = json.loads(fetch("https://huggingface.co/api/datasets/nebius/SWE-agent-trajectories")).get("sha")
    if revision != SWE_AGENT_REVISION and not args.any_revision:
        raise SystemExit(f"prepare_datasets: nebius/SWE-agent-trajectories is at revision {revision}, not the "
                         f"paper's {SWE_AGENT_REVISION}; its rows would differ from the paper's "
                         "(--any-swe-agent-revision prepares them anyway)")
    total = json.loads(fetch(f"{api}&offset=0&length=1"))["num_rows_total"]
    offsets = sorted(random.Random(args.seed).sample(range(total), min(args.swe_agent_rows, total)))
    wanted = {raw / f"rows-{offset:06d}.json" for offset in offsets}
    for old in raw.glob("rows-*.json"):
        if old not in wanted or args.refresh:
            old.unlink()
    raw.mkdir(parents=True, exist_ok=True)

    def one(offset):
        target = raw / f"rows-{offset:06d}.json"
        if not target.exists():
            body = fetch(f"{api}&offset={offset}&length=1")
            if any(row.get("truncated_cells") for row in json.loads(body)["rows"]):
                raise SystemExit(f"prepare_datasets: the viewer truncated the row at offset {offset}")
            partial = target.with_name(target.name + ".partial")
            partial.write_bytes(body)
            partial.replace(target)

    # One request at a time: the viewer rate-limits parallel clients.
    for done, offset in enumerate(offsets, 1):
        one(offset)
        if done % 100 == 0:
            say(f"  swe-agent: {done} of {len(offsets)} rows")


DOWNLOADS = {"tau-bench": download_tau_bench, "swe-agent": download_swe_agent,
             "r-judge": download_r_judge, "trail-swe": download_trail_swe}


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="NAME", help=f"datasets (default: all): {', '.join(SUITE)}")
    parser.add_argument("--swe-agent-rows", type=int, default=500, help="SWE-agent runs to fetch")
    parser.add_argument("--trail-category", default=None,
                        help="TRAIL error category the question asks about (default: the one annotated in "
                             "closest to half of the traces)")
    parser.add_argument("--seed", type=int, default=42, help="seed for the SWE-agent row offsets")
    parser.add_argument("--refresh", action="store_true", help="download again even when files are cached")
    parser.add_argument("--any-swe-agent-revision", dest="any_revision", action="store_true",
                        help="prepare SWE-agent even if the dataset changed since the paper's revision")
    args = parser.parse_args(argv)
    unknown = sorted(set(args.names) - set(SUITE))
    if unknown:
        parser.error(f"unknown dataset {', '.join(unknown)}; choose from {', '.join(SUITE)}")
    args.names = [name for name in SUITE if name in args.names or not args.names]
    return args


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    for name in args.names:
        raw = RAW / name
        say(f"{name}: downloading into {raw.relative_to(HERE)} (cached files are kept)")
        DOWNLOADS[name](raw, args)
        options = {"category": args.trail_category} if name == "trail-swe" else {}
        try:
            conversion = SUITE[name].convert(raw, **options)
            out = write_prepared(name, conversion, PREPARED / name)
        except (SuiteError, DataError) as problem:
            say(f"{name}: {problem}")
            return 1
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        say(f"{name}: {manifest['episodes']} episodes ({manifest['yes']} yes, {manifest['no']} no), "
            f"{manifest['records']} complete records -> {out.relative_to(HERE)}")
        say(f"{name}: question: {manifest['question']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
