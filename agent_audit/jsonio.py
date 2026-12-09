"""One JSON and hashing contract for every module.

Canonical serialization and strict parsing were previously written out in each
module that needed them -- four ``_json`` helpers, five duplicate-key hooks, five
non-finite guards and five chunked file digests. They had already drifted: one
copy omitted ``sort_keys``, so the packer measured sizes against a different
serialization from the one used for digests.

Strict parsing is exposed as hooks rather than a wrapper so each caller keeps
raising its own error type with its own message: a malformed model response and
a malformed input file are different failures to the reader of a traceback.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

_SEPARATORS = (",", ":")
_CHUNK = 1024 * 1024


def dumps(value: Any, *, sort_keys: bool = True) -> str:
    """Compact JSON text: no spaces, real Unicode, and no NaN or Infinity.

    ``sort_keys`` is on by default so digests and cache keys are stable. Pass
    ``False`` where the output is shown to a model and the author's key order
    carries meaning; serialized length is identical either way, so size
    measurements are unaffected by the choice.
    """
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=sort_keys, separators=_SEPARATORS)


def strict_hooks(error: type[Exception], *, duplicate: str = "Duplicate JSON key",
                 nonfinite: str = "Non-finite JSON number") -> dict[str, Callable]:
    """``json.loads`` hooks rejecting duplicate keys and non-finite numbers.

    A duplicate key silently discards data, and NaN or Infinity is not JSON;
    both are refused rather than resolved. Returns kwargs to splat into
    ``json.loads``.
    """
    def object_pairs_hook(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise error(duplicate if "{key}" not in duplicate
                            else duplicate.format(key=key))
            result[key] = value
        return result

    def parse_constant(_):
        raise error(nonfinite)

    return {"object_pairs_hook": object_pairs_hook, "parse_constant": parse_constant}


def file_sha256(path: str | Path, *, chunk: int = _CHUNK) -> str:
    """Digest a file without reading it into memory; inputs reach 430 MB."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
