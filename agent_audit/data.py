"""Read-only log adapters and a streaming, transactional SQLite event store.

Canonical JSONL/CSV timestamps must include a timezone. CERT's timezone-free
``date`` values are interpreted as UTC, an explicit convention rather than a
claim about the original machines' local time. Labels are removed recursively
before any event is stored or passed to a model. Input files are never modified.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import sqlite3
import threading
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import jsonio


class DataError(ValueError):
    """The input does not satisfy the supported event schema."""


CANONICAL_KEYS = frozenset({"id", "timestamp", "user", "activity", "fields"})
CERT_ACTIVITIES = frozenset({"logon", "device", "file", "email", "http"})
LABEL_KEYS = frozenset({"label", "labels", "groundtruth", "groundtruthlabel", "malicious", "ismalicious", "anomalylabel", "isanomaly"})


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
    raise DataError("Events must contain finite JSON values")


_json = jsonio.dumps
_STRICT = jsonio.strict_hooks(DataError, duplicate="Duplicate JSON key: {key}",
                              nonfinite="Non-finite JSON numbers are not supported")


def _parse_json(value: str) -> Any:
    try:
        return json.loads(value, **_STRICT)
    except json.JSONDecodeError as exc:
        raise DataError(f"Invalid JSON at column {exc.colno}") from exc


def _timestamp(value: Any, *, cert: bool = False) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DataError("timestamp must be a nonempty string")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        if not cert:
            raise DataError("timestamp must be ISO 8601 with a timezone") from None
        parsed = None
        for pattern in ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S.%f"):
            try:
                parsed = datetime.strptime(value.strip(), pattern)
                break
            except ValueError:
                pass
        if parsed is None:
            raise DataError("Unsupported CERT date; expected MM/DD/YYYY HH:MM:SS")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        if not cert:
            raise DataError("Canonical timestamp must include a timezone; use Z for UTC")
        parsed = parsed.replace(tzinfo=timezone.utc)
    try:
        return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    except (ValueError, OverflowError) as exc:
        raise DataError("timestamp is outside the supported range") from exc


def after_timestamp(value: str) -> str:
    """The smallest canonical timestamp strictly after ``value``.

    Windows are half-open, so a whole-history window whose end is the last
    event's own timestamp would exclude that event. This is the exclusive
    upper bound that includes it.
    """
    from datetime import timedelta
    parsed = datetime.fromisoformat(_timestamp(value).replace("Z", "+00:00"))
    try:
        return _timestamp((parsed + timedelta(microseconds=1)).isoformat())
    except (OverflowError, DataError) as exc:
        raise DataError("timestamp is outside the supported range") from exc


def _canonical(record: Any, source: dict[str, Any], *, cert: bool = False) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise DataError("Each record must be a JSON object")
    record = _clean(record)
    unknown = set(record) - CANONICAL_KEYS
    if unknown:
        raise DataError(f"Unknown canonical fields: {', '.join(sorted(unknown))}; put attributes inside fields")
    for key in ("id", "user", "activity"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise DataError(f"{key} must be a nonempty string")
    fields = record.get("fields", {})
    if not isinstance(fields, dict):
        raise DataError("fields must be an object")
    if "_source" in fields:
        raise DataError("fields._source is reserved for verified ingestion provenance")
    fields["_source"] = source
    return {"id": record["id"], "timestamp": _timestamp(record.get("timestamp"), cert=cert),
            "user": record["user"], "activity": record["activity"], "fields": fields}


class LogStore:
    """SQLite log storage; a failed ingest rolls back every record in that file.

    Writes (``ingest``) belong to the creating thread. Reads may come from any
    thread: a file-backed store opens one extra read connection per thread on
    demand, so concurrent audits never share a cursor.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)
        # The owner thread's connection also serves other threads' reads of an
        # in-memory store (a second :memory: connection would be a different,
        # empty database); sqlite3 is built in serialized mode, and close()
        # must be able to release every connection from the owner thread.
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.execute("PRAGMA foreign_keys=ON")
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
        self._owner = threading.get_ident()
        self._local = threading.local()
        self._readers: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        self._fingerprint_cache: str | None = None
        # Per connection, the (data_version, total_changes) pair last seen by
        # fingerprint(): a change on any connection invalidates the digest once.
        self._seen_versions: dict[int, tuple[int, int]] = {}

    def __enter__(self) -> LogStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @property
    def _reader(self) -> sqlite3.Connection:
        """This thread's read connection; the owner's for the owner or :memory:."""
        if self.path == ":memory:" or threading.get_ident() == self._owner:
            return self._connection
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(self.path, check_same_thread=False)
            connection.execute("PRAGMA foreign_keys=ON")
            with self._lock:
                self._readers.append(connection)
            self._local.connection = connection
        return connection

    def close(self) -> None:
        with self._lock:
            readers, self._readers = self._readers, []
        for connection in readers:
            connection.close()
        self._connection.close()

    def ingest(self, path: str | Path, format: str = "auto", activity: str | None = None) -> int:
        """Ingest canonical JSONL/CSV or CERT CSV without retaining label columns.

        ``format`` accepts auto, jsonl, csv, or cert (also cert-csv/cert_csv).
        CERT activity is inferred only from a known filename, otherwise must be
        provided. CERT's original activity column becomes ``fields.action``.
        """
        source_path = Path(path).expanduser().resolve()
        if self.path != ":memory:" and source_path == Path(self.path).expanduser().resolve():
            raise DataError("Input log and SQLite database must be different files")
        if not isinstance(format, str):
            raise DataError("format must be auto, jsonl, csv, or cert")
        format = {"cert-csv": "cert", "cert_csv": "cert", "ndjson": "jsonl"}.get(format, format)
        if format not in {"auto", "jsonl", "csv", "cert"}:
            raise DataError("format must be auto, jsonl, csv, or cert")
        if activity is not None and (not isinstance(activity, str) or not activity.strip()):
            raise DataError("activity must be a nonempty string")
        if format == "auto":
            if source_path.suffix.lower() in {".jsonl", ".ndjson"}:
                format = "jsonl"
            elif source_path.suffix.lower() == ".csv":
                format = "csv"
            else:
                raise DataError("Cannot infer format; choose jsonl, csv, or cert explicitly")
        count, line_number = 0, 0
        try:
            with source_path.open("rb") as binary:
                start_stat = source_path.stat()
                source_hash = jsonio.file_sha256(source_path)
                binary.seek(0)
                stream = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
                reader = None
                if format in {"csv", "cert"}:
                    reader = csv.DictReader(stream, strict=True)
                    headers = reader.fieldnames
                    if not headers or len(set(headers)) != len(headers) or any(not key for key in headers):
                        raise DataError("CSV must have a nonempty header with unique nonempty columns")
                    if format == "csv" and "date" in headers and "timestamp" not in headers:
                        format = "cert"
                    required = {"id", "date", "user"} if format == "cert" else {"id", "timestamp", "user", "activity"}
                    if not required.issubset(headers):
                        raise DataError(f"CSV is missing required columns: {', '.join(sorted(required - set(headers)))}")
                    if format == "csv":
                        unknown = {key for key in headers if key not in CANONICAL_KEYS and not is_label_key(key)}
                        if unknown:
                            raise DataError(f"Unknown canonical CSV columns: {', '.join(sorted(unknown))}; put attributes inside fields")
                    if format == "cert":
                        activity = activity or (source_path.stem.lower() if source_path.stem.lower() in CERT_ACTIVITIES else None)
                        if activity is None:
                            raise DataError("CERT activity cannot be inferred; provide activity explicitly")
                if activity is not None and format != "cert":
                    raise DataError("activity overrides are supported only for CERT CSV")
                with self._connection:
                    rows = enumerate(stream, 1) if reader is None else enumerate(reader, 2)
                    for line_number, raw_record in rows:
                        if reader is None:
                            if not raw_record.strip():
                                continue
                            record = _parse_json(raw_record)
                        else:
                            line_number = reader.line_num
                            if None in raw_record or any(value is None for value in raw_record.values()):
                                raise DataError("CSV row has a different number of columns than its header")
                            if format == "cert":
                                fields = {key: value for key, value in raw_record.items() if key not in {"id", "date", "user"}}
                                if "activity" in fields:
                                    fields["action"] = fields.pop("activity")
                                record = {"id": raw_record["id"], "timestamp": raw_record["date"],
                                          "user": raw_record["user"], "activity": activity, "fields": fields}
                            else:
                                record = dict(raw_record)
                                if "fields" in record:
                                    record["fields"] = _parse_json(record["fields"]) if record["fields"].strip() else {}
                        source = {"path": str(source_path), "sha256": source_hash, "line": line_number, "format": format}
                        event = _canonical(record, source, cert=format == "cert")
                        self._connection.execute("INSERT INTO audit_events VALUES (?, ?, ?, ?, ?)",
                                                 (event["id"], event["timestamp"], event["user"], event["activity"], _json(event)))
                        count += 1
                    end_stat = source_path.stat()
                    if (start_stat.st_size, start_stat.st_mtime_ns, start_stat.st_ino) != (end_stat.st_size, end_stat.st_mtime_ns, end_stat.st_ino):
                        raise DataError("Input file changed during ingestion; transaction rolled back")
                    source_key = hashlib.sha256(_json([str(source_path), source_hash, format, activity]).encode()).hexdigest()
                    self._connection.execute("INSERT OR REPLACE INTO audit_sources VALUES (?, ?, ?, ?, ?)",
                                             (source_key, str(source_path), source_hash, format, count))
        except sqlite3.IntegrityError as exc:
            raise DataError(f"Duplicate event id in {source_path.name} at record ending on line {line_number}; entire file rolled back") from exc
        except (DataError, UnicodeError, csv.Error) as exc:
            raise DataError(f"{source_path.name}, line {line_number}: {exc}") from exc
        except OSError as exc:
            raise DataError(f"Cannot read input file {source_path}: {exc.strerror}") from exc
        self._fingerprint_cache = None
        return count

    def subjects(self) -> list[str]:
        return [row[0] for row in self._reader.execute("SELECT DISTINCT user FROM audit_events ORDER BY user")]

    def activity_types(self) -> list[str]:
        return [row[0] for row in self._reader.execute("SELECT DISTINCT activity FROM audit_events ORDER BY activity")]

    def _selection(self, user: str, activity_types: list[str] | None,
                   start: str | None, end: str | None) -> tuple[str, list[Any]] | None:
        """WHERE clause for one user's events, optionally by activity and window.

        Returns None when the activity list is empty, meaning nothing can match.
        ``start`` is inclusive and ``end`` exclusive; both are canonical UTC
        timestamps, so string comparison on the indexed column is exact.
        """
        if not isinstance(user, str) or not user:
            raise DataError("user must be a nonempty string")
        clause, parameters = "user = ?", [user]
        if activity_types is not None:
            if not isinstance(activity_types, list) or any(not isinstance(item, str) or not item for item in activity_types):
                raise DataError("activity_types must be a list of nonempty strings")
            if not activity_types:
                return None
            clause += " AND activity IN (" + ",".join("?" for _ in activity_types) + ")"
            parameters.extend(activity_types)
        for bound, operator in ((start, ">="), (end, "<")):
            if bound is not None:
                clause += f" AND timestamp {operator} ?"
                parameters.append(_timestamp(bound))
        return clause, parameters

    def iter_events(self, user: str, activity_types: list[str] | None = None,
                    start: str | None = None, end: str | None = None) -> Iterator[dict[str, Any]]:
        """Stream one user's history in timestamp/id order, optionally windowed."""
        selection = self._selection(user, activity_types, start, end)
        if selection is None:
            return
        clause, parameters = selection
        for row in self._reader.execute(
                "SELECT document FROM audit_events WHERE " + clause + " ORDER BY timestamp, id", parameters):
            yield json.loads(row[0])

    def events(self, user: str, activity_types: list[str] | None = None,
               start: str | None = None, end: str | None = None) -> list[dict[str, Any]]:
        return list(self.iter_events(user, activity_types, start, end))

    def count_events(self, user: str, activity_types: list[str] | None = None,
                     start: str | None = None, end: str | None = None) -> int:
        """Exact number of matching events without materializing them."""
        selection = self._selection(user, activity_types, start, end)
        if selection is None:
            return 0
        clause, parameters = selection
        return self._reader.execute("SELECT COUNT(*) FROM audit_events WHERE " + clause, parameters).fetchone()[0]

    def history_span(self, user: str) -> tuple[str | None, str | None]:
        """First and last timestamp of one user's complete history."""
        if not isinstance(user, str) or not user:
            raise DataError("user must be a nonempty string")
        return tuple(self._reader.execute(
            "SELECT MIN(timestamp), MAX(timestamp) FROM audit_events WHERE user = ?", (user,)).fetchone())

    def subject_spread(self, values: list[str]) -> dict[str, int]:
        """How many distinct subjects have a record containing each value.

        One table scan answers every value. Matching is textual over the stored
        JSON, so each value is looked up in its encoded form (escaped like the
        documents) and can occur in any field. Tells shared vocabulary -- an RPC
        operation name, a cipher suite -- from values that single out a subject.
        """
        if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
            raise DataError("values must be a list of nonempty strings")
        spread: dict[str, int] = {}
        distinct = list(dict.fromkeys(values))
        for offset in range(0, len(distinct), 100):
            chunk = distinct[offset:offset + 100]
            columns = ", ".join("COUNT(DISTINCT CASE WHEN instr(document, ?) > 0 THEN user END)" for _ in chunk)
            row = self._reader.execute(f"SELECT {columns} FROM audit_events",
                                           [_json(value)[1:-1] for value in chunk]).fetchone()
            spread.update(zip(chunk, row))
        return spread

    def sample_by_activity(self, n: int = 3, seed: int = 42) -> dict[str, list[dict[str, Any]]]:
        """Deterministic bounded-memory reservoir sampling over each activity."""
        import random

        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise DataError("sample size must be a nonnegative integer")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise DataError("sample seed must be an integer")
        rng = random.Random(seed)
        result: dict[str, list[dict[str, Any]]] = {}
        counts: dict[str, int] = {}
        for activity, document in self._reader.execute("SELECT activity, document FROM audit_events ORDER BY activity, timestamp, id"):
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

    def summary(self, user: str | None = None) -> dict[str, Any]:
        condition, parameters = (" WHERE user = ?", (user,)) if user is not None else ("", ())
        connection = self._reader
        count, users, earliest, latest = connection.execute(
            "SELECT COUNT(*), COUNT(DISTINCT user), MIN(timestamp), MAX(timestamp) FROM audit_events" + condition,
            parameters).fetchone()
        activities = dict(connection.execute("SELECT activity, COUNT(*) FROM audit_events" + condition + " GROUP BY activity ORDER BY activity", parameters))
        sources = [{"path": path, "sha256": digest, "format": fmt, "event_count": total}
                   for path, digest, fmt, total in connection.execute("SELECT path, sha256, format, event_count FROM audit_sources ORDER BY path, sha256, format")]
        return {"event_count": count, "subject_count": users, "activity_counts": activities,
                "first_timestamp": earliest, "last_timestamp": latest, "sources": sources,
                "timezone_policy": "Canonical timestamps require an offset; naive CERT timestamps are interpreted as UTC.",
                "labels_policy": "Label, ground_truth, malicious, and equivalent evaluation keys are stripped recursively."}

    def fingerprint(self) -> str:
        """Content digest cached until this or another connection changes the DB.

        Computed once per process: every thread's connection reports its own
        change counters, so the digest is discarded only when a connection
        that already contributed to it observes a change, never because a
        fresh read connection looks for the first time.
        """
        connection = self._reader
        version = (connection.execute("PRAGMA data_version").fetchone()[0], connection.total_changes)
        with self._lock:
            key = id(connection)
            if key in self._seen_versions and self._seen_versions[key] != version:
                self._fingerprint_cache = None
            self._seen_versions[key] = version
            if self._fingerprint_cache is None:
                self._fingerprint_cache = self._compute_fingerprint(connection)
            return self._fingerprint_cache

    @staticmethod
    def _compute_fingerprint(connection: sqlite3.Connection) -> str:
        digest = hashlib.sha256()
        for (document,) in connection.execute("SELECT document FROM audit_events ORDER BY id"):
            digest.update(document.encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()
