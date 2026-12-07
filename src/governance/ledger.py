"""R7: tamper-evident audit ledger, a SHA-256 hash chain (Eq. 5.6).

Each line of the ledger file is ``<hash>\t<canonical JSON record>``. Verification recomputes
the chain; changing, deleting or inserting any record breaks every later hash.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REQUIRED_FIELDS = ("txn", "x_hash", "scores", "health", "versions", "p", "u", "proposed",
                   "rules", "final", "actor", "ts")
SEED = "governed-mas-ledger-v1"


def _h(prev: str, payload: str) -> str:
    return hashlib.sha256((prev + payload).encode("utf-8")).hexdigest()


class AuditLedger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "w", encoding="utf-8")
        self.head = _h("", SEED)
        self.n = 0
        self.complete = 0

    def append(self, record: dict) -> str:
        payload = json.dumps(record, sort_keys=True, separators=(",", ":"), default=float)
        self.head = _h(self.head, payload)
        self.fh.write(self.head + "\t" + payload + "\n")
        self.n += 1
        if all(record.get(k) is not None for k in REQUIRED_FIELDS):
            self.complete += 1
        return self.head

    def close(self) -> str:
        self.fh.close()
        return self.head

    @property
    def completeness(self) -> float:
        return self.complete / self.n if self.n else 0.0


def verify(path: str | Path, expected_head: str | None = None) -> tuple[bool, int | None]:
    """Return (ok, index of first bad line or None). Checks the stored head if given."""
    prev = _h("", SEED)
    i = -1
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            stored, payload = line.rstrip("\n").split("\t", 1)
            prev = _h(prev, payload)
            if prev != stored:
                return False, i
    if expected_head is not None and prev != expected_head:
        return False, i + 1   # truncation or rewritten chain detected against the stored head
    return True, None


def tamper(path: str | Path, line_index: int, field: str = "final", value=-1) -> None:
    """Test helper: edit one record in place WITHOUT fixing the hashes (simulated tampering)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    stored, payload = lines[line_index].split("\t", 1)
    rec = json.loads(payload)
    rec[field] = value
    lines[line_index] = stored + "\t" + json.dumps(rec, sort_keys=True, separators=(",", ":"))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
