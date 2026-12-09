"""Which records the Decomposer reads when the whole log does not fit its request.

``rank`` puts the records in the order they should be shown, so that any prefix
of the order is a good selection and a request takes the longest prefix it can
hold. Records are compared by TF-IDF over their words and field names. Two kinds
of record alternate, so every prefix keeps the balance between them:

- typical: closest to the centroid of its activity type, with the types drawn in
  proportion to their record counts, so the prefix reads like the log;
- varied: the most words and fields not yet shown, weighted by inverse document
  frequency, per character of request it costs.

The most typical record of each activity type comes first, so a type is shown
however few records fit. Standard library only, like the rest of the package.
"""
from __future__ import annotations

from collections import Counter
import heapq
import json
import math
import re

_WORD = re.compile(r"[^\W_]+")
_PROVENANCE_KEYS = frozenset({"_source", "dataset_source"})


def _terms(record) -> Counter:
    """A record's words and field names.

    Anything carrying a digit is left out: ids, sizes and timestamps are unique
    in every record and would make all of them look rare. The record's own id,
    subject and timestamp are left out for the same reason.
    """
    terms = Counter({"activity:" + str(record.get("activity")): 1})

    def walk(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                if key not in _PROVENANCE_KEYS:
                    terms["field:" + path + str(key)] += 1
                    walk(item, path + str(key) + ".")
        elif isinstance(value, list):
            for item in value:
                walk(item, path)
        elif isinstance(value, bool):
            terms[f"value:{path}{value}"] += 1
        elif isinstance(value, str):
            terms.update(word for word in _WORD.findall(value.lower())
                         if len(word) > 1 and not any(character.isdigit() for character in word))

    walk(record.get("fields"), "")
    return terms


def rank(records: list[dict]) -> list[int]:
    """The indexes of ``records`` in showing order; deterministic, ties in the given order."""
    count = len(records)
    terms = [_terms(record) for record in records]
    frequency = Counter(term for counts in terms for term in counts)
    idf = {term: math.log((1 + count) / (1 + seen)) + 1 for term, seen in frequency.items()}

    centroids: dict = {}
    members: dict = {}
    vectors = []
    for index, (record, counts) in enumerate(zip(records, terms)):
        vector = {term: (1 + math.log(seen)) * idf[term] for term, seen in counts.items()}
        norm = math.sqrt(sum(weight * weight for weight in vector.values()))
        vector = {term: weight / norm for term, weight in vector.items()}
        vectors.append(vector)
        activity = record.get("activity")
        members.setdefault(activity, []).append(index)
        centroid = centroids.setdefault(activity, Counter())
        for term, weight in vector.items():
            centroid[term] += weight

    # Most central first within each type; repeats of a record's exact words wait.
    queues = {}
    for activity, indexes in members.items():
        centroid = centroids[activity]
        centrality = {index: sum(weight * centroid[term] for term, weight in vectors[index].items())
                      for index in indexes}
        queues[activity] = sorted(indexes, key=lambda index: (-centrality[index], index))
    positions = dict.fromkeys(queues, 0)
    taken_by_type = Counter()

    order: list[int] = []
    shown: set[int] = set()
    covered: set = set()
    wordings: set = set()

    def take(index):
        order.append(index)
        shown.add(index)
        covered.update(terms[index])
        wordings.add(frozenset(terms[index]))
        taken_by_type[records[index].get("activity")] += 1

    def next_of(activity):
        """The type's next most central record that is new in its wording."""
        queue = queues[activity]
        while positions[activity] < len(queue):
            index = queue[positions[activity]]
            positions[activity] += 1
            if index not in shown and frozenset(terms[index]) not in wordings:
                return index
        return None

    def typical():
        # D'Hondt: the type furthest behind its share of the records goes next.
        waiting = sorted(queues, key=lambda activity: (-len(queues[activity]) / (taken_by_type[activity] + 1),
                                                       str(activity)))
        for activity in waiting:
            index = next_of(activity)
            if index is not None:
                return index
        return None

    costs = [len(json.dumps(record, ensure_ascii=False, default=str)) for record in records]

    def gain(index):
        return sum(idf[term] for term in terms[index] if term not in covered) / costs[index]

    heap = [(-gain(index), index) for index in range(count)]
    heapq.heapify(heap)

    def varied():
        # What a record adds only shrinks as more is shown, so a stale score is
        # an upper bound: re-score the top until it stays on top.
        while heap:
            _, index = heapq.heappop(heap)
            if index in shown:
                continue
            score = gain(index)
            if score <= 0:
                continue
            if not heap or -score <= heap[0][0]:
                return index
            heapq.heappush(heap, (-score, index))
        return None

    for activity in sorted(queues, key=lambda activity: (-len(queues[activity]), str(activity))):
        take(next_of(activity))
    while True:
        picks = 0
        for pick in (typical, varied):
            index = pick()
            if index is not None:
                take(index)
                picks += 1
        if not picks:
            break
    # What is left repeats the wording of records already shown; in log order.
    rest = [index for queue in queues.values() for index in queue if index not in shown]
    return order + sorted(rest)
