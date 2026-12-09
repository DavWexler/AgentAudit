"""Which episodes of a labelled dataset a benchmark run audits.

A run audits ``size`` episodes (50 by default, as in the paper), drawn with a seed, or the whole
dataset when ``size`` is at least its number of episodes. Draws are balanced by
default: half the episodes are ones whose label -- the right answer to the
dataset's Executor question -- is yes and half are ones where it is no, so
always answering one way scores 50%. An odd size takes the extra episode as a
yes, and when one label has too few episodes, all of them are taken and the
rest comes from the other. ``balanced=False`` draws at random instead, keeping
the dataset's own mix. ``exclude`` leaves episodes out of the draw, for a
second sample that shares none with a first. The draw is written once into the
run folder (records and labels of the chosen episodes, and how they
were chosen), so a resumed run audits exactly the same episodes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

DEFAULT_SIZE = 50


class SamplingError(ValueError):
    pass


def sample(labels: dict[str, str], size: int = DEFAULT_SIZE, balanced: bool = True, seed: int = 42,
           exclude=()) -> list[str]:
    """The chosen subjects, sorted, never one of ``exclude``."""
    if type(size) is not int or size < 1:
        raise SamplingError("the sample size must be a positive integer")
    if any(label not in ("yes", "no") for label in labels.values()):
        raise SamplingError("labels must be yes or no")
    excluded = set(exclude)
    subjects = sorted(subject for subject in labels if subject not in excluded)
    if not subjects:
        raise SamplingError("every episode is excluded")
    if size >= len(subjects):
        return subjects
    rng = random.Random(seed)
    if not balanced:
        return sorted(rng.sample(subjects, size))
    yes = [subject for subject in subjects if labels[subject] == "yes"]
    no = [subject for subject in subjects if labels[subject] == "no"]
    # Half each, the odd one a yes; a label with too few episodes gives its
    # share to the other.
    take_yes = min(len(yes), (size + 1) // 2)
    take_no = min(len(no), size - take_yes)
    take_yes = min(len(yes), size - take_no)
    return sorted(rng.sample(yes, take_yes) + rng.sample(no, take_no))


def read_labels(path: Path) -> dict[str, str]:
    labels = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["episode", "label"]:
            raise SamplingError(f"{path}: the header must be episode,label")
        for row in reader:
            if row["episode"] in labels or row["label"] not in ("yes", "no"):
                raise SamplingError(f"{path}: episodes must be unique and labels yes or no")
            labels[row["episode"]] = row["label"]
    if not labels:
        raise SamplingError(f"{path}: no labels")
    return labels


def excluded_subjects(path: Path) -> list[str]:
    """The episodes named by another run's ``selection.json`` or ``labels.csv``, to leave out of a draw."""
    path = Path(path)
    if path.suffix == ".json":
        subjects = json.loads(path.read_text(encoding="utf-8")).get("subjects")
        if not isinstance(subjects, list) or not all(isinstance(subject, str) for subject in subjects):
            raise SamplingError(f"{path}: not a selection.json with a list of subjects")
        return sorted(set(subjects))
    return sorted(read_labels(path))


def write_subset(dataset: Path, out: Path, size: int = DEFAULT_SIZE, balanced: bool = True,
                 seed: int = 42, exclude=()) -> dict:
    """Draw the episodes of the dataset folder ``dataset`` and write their records and labels into ``out``.

    Returns the selection. A selection already in ``out`` is kept when it was
    drawn the same way from the same records, and refused otherwise.
    """
    dataset, out = Path(dataset), Path(out)
    labels = read_labels(dataset / "labels.csv")
    excluded = sorted(set(exclude) & set(labels))
    chosen = sample(labels, size, balanced, seed, excluded)
    records_sha256 = hashlib.sha256((dataset / "records.jsonl").read_bytes()).hexdigest()
    selection = {"dataset": dataset.name, "records_sha256": records_sha256,
                 "size": size, "balanced": balanced, "seed": seed, "episodes_available": len(labels),
                 "whole_dataset": len(chosen) == len(labels), "subjects": chosen,
                 "yes": sum(labels[subject] == "yes" for subject in chosen),
                 "no": sum(labels[subject] == "no" for subject in chosen)}
    if excluded:
        # Recorded so a resumed run is refused when it would leave out other episodes.
        selection.update(excluded=len(excluded),
                         excluded_sha256=hashlib.sha256("\n".join(excluded).encode()).hexdigest())
    recorded = out / "selection.json"
    if recorded.exists():
        previous = json.loads(recorded.read_text(encoding="utf-8"))
        if previous != selection:
            raise SamplingError(f"{out} holds episodes drawn another way (sample size, balance, seed, "
                                "excluded episodes or records differ); choose a new output folder")
        return selection
    out.mkdir(parents=True, exist_ok=True)
    wanted = set(chosen)
    found = set()
    with (dataset / "records.jsonl").open(encoding="utf-8") as source, \
            (out / "records.jsonl").open("w", encoding="utf-8") as target:
        for line in source:
            if line.strip() and (episode := json.loads(line).get("episode")) in wanted:
                found.add(episode)
                target.write(line if line.endswith("\n") else line + "\n")
    if found != wanted:
        raise SamplingError(f"{dataset}: {len(wanted - found)} labelled episodes have no records, "
                            f"e.g. {sorted(wanted - found)[0]}")
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode", "label"])
        writer.writerows([subject, labels[subject]] for subject in chosen)
    recorded.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return selection
