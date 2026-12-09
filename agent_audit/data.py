"""Agent logs: JSONL input and a read-only SQLite record store.

An agent log is a JSONL file with one record per line::

    {"episode": "run-17", "activity": "tool_call", "fields": {"tool": "search", "query": "..."}}

- ``episode`` (required): the episode the record belongs to. Every episode is
  audited on its own.
- ``activity`` (required): the record's kind, e.g. ``user``, ``agent``,
  ``tool_call``, ``observation``. The Decomposer plans its checks per activity.
- ``fields`` (optional object): everything else the record says, kept whole.
- ``id`` (optional): unique record id; default ``<episode>:<n>``, n counting the
  episode's records from 0 in file order (four digits, zero-padded).
- ``timestamp`` (optional): ISO 8601 with a timezone; default one second per
  record from 2025-01-01T00:00:00Z, so the timestamps carry the order of the
  steps and nothing else.

Records are stored as ``{"id", "timestamp", "user", "activity", "fields"}``:
the episode id is stored under ``user``, the name the prompts and the generated
tools use for the analysed subject. Evaluation labels (``label``,
``ground_truth``, ``malicious`` and the like) are stripped at every nesting
level before a record is stored, so no model ever reads one. Input files are
never modified.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import jsonio


class DataError(ValueError):
    """The input does not satisfy the record schema."""


INPUT_KEYS = frozenset({"episode", "activity", "fields", "id", "timestamp"})
# A stored record: the episode id is kept under "user".
CANONICAL_KEYS = frozenset({"id", "timestamp", "user", "activity", "fields"})
LABEL_KEYS = frozenset({"label", "labels", "groundtruth", "groundtruthlabel", "malicious", "ismalicious",
                        "anomalylabel", "isanomaly"})
# Records without timestamps are one second apart from here.
EPOCH = datetime(2025, 1, 1, tzinfo=timezone.utc)


def is_label_key(key: str) -> bool:
    return "".join(character for character in key.casefold() if character.isalnum()) in LABEL_KEYS


def _clean(value: Any) -> Any:
    """Copy only JSON data, stripping evaluation labels at every nesting level."""
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise DataError("Object keys must be strings")
        return {key: _clean(item) for key, item in value.items() if not is_label_key(key)}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise DataError("Records must contain finite JSON values")


_json = jsonio.dumps
_STRICT = jsonio.strict_hooks(DataError, duplicate="Duplicate JSON key: {key}",
                              nonfinite="Non-finite JSON numbers are not supported")


def _parse_json(value: str) -> Any:
    try:
        return json.loads(value, **_STRICT)
    except json.JSONDecodeError as exc:
        raise DataError(f"Invalid JSON at column {exc.colno}") from exc


def _timestamp(value: Any) -> str:
    """A canonical UTC timestamp (microseconds, ``Z``) from ISO 8601 text with a timezone."""
    if not isinstance(value, str) or not value.strip():
        raise DataError("timestamp must be a nonempty string")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        raise DataError("timestamp must be ISO 8601 with a timezone") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise DataError("timestamp must include a timezone; use Z for UTC")
    try:
        return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    except (ValueError, OverflowError) as exc:
        raise DataError("timestamp is outside the supported range") from exc


def step_timestamp(step: int) -> str:
    """The default timestamp of an episode's ``step``-th record."""
    return (EPOCH + timedelta(seconds=step)).isoformat().replace("+00:00", "Z")


def _canonical(record: Any, step: int, source: dict[str, Any]) -> dict[str, Any]:
    """One input record as stored; ``step`` is its position within its episode."""
    if not isinstance(record, dict):
        raise DataError("Each record must be a JSON object")
    record = _clean(record)
    unknown = set(record) - INPUT_KEYS
    if unknown:
        hint = " (the episode id goes in 'episode')" if "user" in unknown else "; put attributes inside fields"
        raise DataError(f"Unknown record keys: {', '.join(sorted(unknown))}{hint}")
    for key in ("episode", "activity"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise DataError(f"{key} must be a nonempty string")
    record_id = record.get("id", f"{record['episode']}:{step:04d}")
    if not isinstance(record_id, str) or not record_id.strip():
        raise DataError("id must be a nonempty string")
    fields = record.get("fields", {})
    if not isinstance(fields, dict):
        raise DataError("fields must be an object")
    if "_source" in fields:
        raise DataError("fields._source is reserved for ingestion provenance")
    fields["_source"] = source
    return {"id": record_id, "timestamp": _timestamp(record.get("timestamp", step_timestamp(step))),
            "user": record["episode"], "activity": record["activity"], "fields": fields}


def read_episodes(path: str | Path) -> dict[str, list[str]]:
    """The raw JSONL lines of each episode in ``path``, in file order, without storing them."""
    episodes: dict[str, list[str]] = {}
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = _parse_json(line)
            except DataError as error:
                raise DataError(f"{Path(path).name}, line {number}: {error}") from None
            episode = record.get("episode") if isinstance(record, dict) else None
            if not isinstance(episode, str) or not episode.strip():
                raise DataError(f"{Path(path).name}, line {number}: episode must be a nonempty string")
            episodes.setdefault(episode, []).append(line if line.endswith("\n") else line + "\n")
    if not episodes:
        raise DataError(f"{path} holds no records")
    return episodes


class LogStore:
    """SQLite record storage; a failed ingest rolls back every record of that file."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._connection = sqlite3.connect(self.path)
        self._connection.executescript("""
            CREATE TABLE IF NOT EXISTS audit_events (
                id TEXT PRIMARY KEY, timestamp TEXT NOT NULL,
                user TEXT NOT NULL, activity TEXT NOT NULL, document TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS audit_events_user_time ON audit_events(user, timestamp, id);
            CREATE INDEX IF NOT EXISTS audit_events_activity ON audit_events(activity);
            CREATE TABLE IF NOT EXISTS audit_sources (
                source_key TEXT PRIMARY KEY, path TEXT NOT NULL, sha256 TEXT NOT NULL,
                format TEXT NOT NULL, event_count INTEGER NOT NULL
            );
        """)
        self._fingerprint_cache: tuple[tuple[int, int], str] | None = None

    def __enter__(self) -> LogStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        self._connection.close()

    def ingest(self, path: str | Path) -> int:
        """Store every record of a JSONL agent log; returns how many."""
        source_path = Path(path).expanduser().resolve()
        if source_path.suffix.lower() not in {".jsonl", ".ndjson"}:
            raise DataError(f"{source_path.name}: agent logs must be JSONL files (.jsonl)")
        count, line_number = 0, 0
        steps: dict[str, int] = {}
        try:
            start_stat = source_path.stat()
            source_hash = jsonio.file_sha256(source_path)
            with source_path.open(encoding="utf-8-sig", newline="") as stream, self._connection:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    record = _parse_json(line)
                    episode = record.get("episode") if isinstance(record, dict) else None
                    step = steps.get(episode, 0) if isinstance(episode, str) else 0
                    source = {"path": str(source_path), "sha256": source_hash, "line": line_number,
                              "format": "jsonl"}
                    event = _canonical(record, step, source)
                    steps[event["user"]] = step + 1
                    self._connection.execute("INSERT INTO audit_events VALUES (?, ?, ?, ?, ?)",
                                             (event["id"], event["timestamp"], event["user"], event["activity"],
                                              _json(event)))
                    count += 1
                end_stat = source_path.stat()
                if ((start_stat.st_size, start_stat.st_mtime_ns, start_stat.st_ino)
                        != (end_stat.st_size, end_stat.st_mtime_ns, end_stat.st_ino)):
                    raise DataError("Input file changed during ingestion; transaction rolled back")
                source_key = hashlib.sha256(_json([str(source_path), source_hash, "jsonl", None]).encode()).hexdigest()
                self._connection.execute("INSERT OR REPLACE INTO audit_sources VALUES (?, ?, ?, ?, ?)",
                                         (source_key, str(source_path), source_hash, "jsonl", count))
        except sqlite3.IntegrityError as exc:
            raise DataError(f"Duplicate record id in {source_path.name} at line {line_number}; "
                            "entire file rolled back") from exc
        except (DataError, UnicodeError) as exc:
            raise DataError(f"{source_path.name}, line {line_number}: {exc}") from exc
        except OSError as exc:
            raise DataError(f"Cannot read input file {source_path}: {exc.strerror}") from exc
        self._fingerprint_cache = None
        return count

    def subjects(self) -> list[str]:
        """The episodes, in id order."""
        return [row[0] for row in self._connection.execute("SELECT DISTINCT user FROM audit_events ORDER BY user")]

    def activity_types(self) -> list[str]:
        return [row[0] for row in self._connection.execute(
            "SELECT DISTINCT activity FROM audit_events ORDER BY activity")]

    @staticmethod
    def _selection(user: str, activity_types: list[str] | None) -> tuple[str, list[Any]] | None:
        """WHERE clause for one episode's records, optionally of some activity types.

        Returns None when the activity list is empty, meaning nothing can match.
        """
        if not isinstance(user, str) or not user:
            raise DataError("episode must be a nonempty string")
        clause, parameters = "user = ?", [user]
        if activity_types is not None:
            if not isinstance(activity_types, list) or any(not isinstance(item, str) or not item
                                                           for item in activity_types):
                raise DataError("activity_types must be a list of nonempty strings")
            if not activity_types:
                return None
            clause += " AND activity IN (" + ",".join("?" for _ in activity_types) + ")"
            parameters.extend(activity_types)
        return clause, parameters

    def iter_events(self, user: str, activity_types: list[str] | None = None) -> Iterator[dict[str, Any]]:
        """Stream one episode's records in timestamp/id order."""
        selection = self._selection(user, activity_types)
        if selection is None:
            return
        clause, parameters = selection
        for row in self._connection.execute(
                "SELECT document FROM audit_events WHERE " + clause + " ORDER BY timestamp, id", parameters):
            yield json.loads(row[0])

    def events(self, user: str, activity_types: list[str] | None = None) -> list[dict[str, Any]]:
        return list(self.iter_events(user, activity_types))

    def count_events(self, user: str, activity_types: list[str] | None = None) -> int:
        selection = self._selection(user, activity_types)
        if selection is None:
            return 0
        clause, parameters = selection
        return self._connection.execute("SELECT COUNT(*) FROM audit_events WHERE " + clause,
                                        parameters).fetchone()[0]

    def history_span(self, user: str) -> tuple[str | None, str | None]:
        """First and last timestamp of one episode."""
        if not isinstance(user, str) or not user:
            raise DataError("episode must be a nonempty string")
        return tuple(self._connection.execute(
            "SELECT MIN(timestamp), MAX(timestamp) FROM audit_events WHERE user = ?", (user,)).fetchone())

    def subject_spread(self, values: list[str]) -> dict[str, int]:
        """How many distinct episodes have a record containing each value.

        Matching is textual over the stored JSON, so each value is looked up in
        its encoded form and can occur in any field. Tells shared vocabulary
        from values that single out one episode.
        """
        if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
            raise DataError("values must be a list of nonempty strings")
        spread: dict[str, int] = {}
        distinct = list(dict.fromkeys(values))
        for offset in range(0, len(distinct), 100):
            chunk = distinct[offset:offset + 100]
            columns = ", ".join("COUNT(DISTINCT CASE WHEN instr(document, ?) > 0 THEN user END)" for _ in chunk)
            row = self._connection.execute(f"SELECT {columns} FROM audit_events",
                                           [_json(value)[1:-1] for value in chunk]).fetchone()
            spread.update(zip(chunk, row))
        return spread

    def sample_by_activity(self, n: int = 3, seed: int = 42) -> dict[str, list[dict[str, Any]]]:
        """Deterministic reservoir sampling of ``n`` records per activity type."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise DataError("sample size must be a nonnegative integer")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise DataError("sample seed must be an integer")
        rng = random.Random(seed)
        result: dict[str, list[dict[str, Any]]] = {}
        counts: dict[str, int] = {}
        for activity, document in self._connection.execute(
                "SELECT activity, document FROM audit_events ORDER BY activity, timestamp, id"):
            bucket = result.setdefault(activity, [])
            counts[activity] = counts.get(activity, 0) + 1
            if len(bucket) < n:
                bucket.append(json.loads(document))
            elif n:
                index = rng.randrange(counts[activity])
                if index < n:
                    bucket[index] = json.loads(document)
        for bucket in result.values():
            bucket.sort(key=lambda event: (event["timestamp"], event["id"]))
        return result

    def summary(self) -> dict[str, Any]:
        connection = self._connection
        count, episodes, earliest, latest = connection.execute(
            "SELECT COUNT(*), COUNT(DISTINCT user), MIN(timestamp), MAX(timestamp) FROM audit_events").fetchone()
        activities = dict(connection.execute(
            "SELECT activity, COUNT(*) FROM audit_events GROUP BY activity ORDER BY activity"))
        sources = [{"path": path, "sha256": digest, "format": fmt, "event_count": total}
                   for path, digest, fmt, total in connection.execute(
                       "SELECT path, sha256, format, event_count FROM audit_sources ORDER BY path, sha256, format")]
        return {"event_count": count, "subject_count": episodes, "activity_counts": activities,
                "first_timestamp": earliest, "last_timestamp": latest, "sources": sources,
                "labels_policy": "Label, ground_truth, malicious, and equivalent evaluation keys are stripped "
                                 "recursively."}

    def fingerprint(self) -> str:
        """Content digest of every stored record, cached until this or another connection changes the store."""
        version = (self._connection.execute("PRAGMA data_version").fetchone()[0], self._connection.total_changes)
        if self._fingerprint_cache is None or self._fingerprint_cache[0] != version:
            digest = hashlib.sha256()
            for (document,) in self._connection.execute("SELECT document FROM audit_events ORDER BY id"):
                digest.update(document.encode("utf-8"))
                digest.update(b"\n")
            self._fingerprint_cache = (version, digest.hexdigest())
        return self._fingerprint_cache[1]
