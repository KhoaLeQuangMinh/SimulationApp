"""On-disk cache of preparation step outputs, keyed by everything that determines them.

Layout: <root>/<case>/<step>/<key>.pkl.gz. The key hashes the case's input files, the step's name and version, the
quality level (for per-quality steps), the step's parameter values and the keys of the steps it uses, so a change
anywhere upstream gives a new key. Only this application reads these files; delete the folder to clear it.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import pickle
import uuid
from pathlib import Path
from typing import Any


def make_key(**parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:20]


class Cache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, case: str, step: str, key: str) -> Path:
        return self.root / case / step / f"{key}.pkl.gz"

    def has(self, case: str, step: str, key: str) -> bool:
        return self._path(case, step, key).exists()

    def load(self, case: str, step: str, key: str) -> Any:
        with gzip.open(self._path(case, step, key), "rb") as f:
            return pickle.load(f)

    def store(self, case: str, step: str, key: str, value: Any) -> None:
        p = self._path(case, step, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        # A temporary file per writer: processes preparing the same case at once never share one; the last
        # complete write wins (the contents are identical)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        with gzip.open(tmp, "wb", compresslevel=1) as f:
            pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(p)                       # atomic: never leave a half-written entry
