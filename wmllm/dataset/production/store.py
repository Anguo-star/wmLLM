"""One coordinator, isolated workers, immutable jobs and verified resume."""

from __future__ import annotations

import fcntl
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from .contract import DataError, digest, encode, file_digest, inside, loads


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.partial")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(encode(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


@contextmanager
def exclusive(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".coordinator.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise DataError("batch_already_running") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def seal(root):
    root = Path(root)
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise DataError("symlink_in_job_output")
        if path.is_file() and path.name != "files.json":
            files[path.relative_to(root).as_posix()] = file_digest(path)
    if not files or "records.jsonl" not in files:
        raise DataError("empty_job_output")
    atomic_json(root / "files.json", {"files": files})
    return file_digest(root / "files.json")


def verify(root, manifest_hash=None):
    root = Path(root)
    if manifest_hash and file_digest(root / "files.json") != manifest_hash:
        raise DataError("job_manifest_changed")
    files = loads((root / "files.json").read_text())["files"]
    if not files or "records.jsonl" not in files:
        raise DataError("incomplete_job_manifest")
    for name, expected in files.items():
        if file_digest(inside(root, name)) != expected:
            raise DataError(f"job_file_changed:{name}")
    return True


def job_path(root, key):
    """A tiny atomic reference commits an immutable directory; no directory rename."""
    root = Path(root).resolve()
    index = root / "jobs" / (key + ".json")
    if not index.exists():
        return root / "jobs" / key  # compatible with older direct-directory jobs
    value = loads(index.read_text())
    rel = Path(value["path"])
    path = root / rel
    if rel.is_absolute() or ".." in rel.parts or not path.resolve().is_relative_to(root) or not path.is_dir():
        raise DataError("invalid_job_reference")
    return path


class Ledger:
    def __init__(self, root, signature):
        self.root = Path(root)
        self.db = sqlite3.connect(self.root / "jobs.sqlite3", timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, spec TEXT NOT NULL, status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0, error TEXT, manifest_hash TEXT,
                updated REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events(
                serial INTEGER PRIMARY KEY, job_id TEXT, status TEXT, detail TEXT, timestamp REAL
            );
        """)
        old = self.db.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()
        if old and old[0] != signature:
            self.db.close()
            raise DataError("batch_inputs_or_code_changed:use_a_new_output_directory")
        self.db.execute("INSERT OR IGNORE INTO metadata VALUES('signature',?)", (signature,))
        self.db.execute("UPDATE jobs SET status='pending', error='interrupted' WHERE status='running'")
        self.db.commit()

    def add(self, spec):
        key = digest(spec)
        self.db.execute("INSERT OR IGNORE INTO jobs(id,spec,status,updated) VALUES(?,?,'pending',?)",
                        (key, encode(spec), time.time()))
        self.db.commit()
        return key

    def set(self, key, status, detail=None, manifest_hash=None):
        self.db.execute("UPDATE jobs SET status=?,error=?,manifest_hash=?,updated=? WHERE id=?",
                        (status, detail, manifest_hash, time.time(), key))
        self.db.execute("INSERT INTO events(job_id,status,detail,timestamp) VALUES(?,?,?,?)",
                        (key, status, detail, time.time()))
        self.db.commit()

    def recover_completed(self):
        for row in list(self.db.execute("SELECT * FROM jobs WHERE status='completed'")):
            try:
                verify(job_path(self.root, row["id"]), row["manifest_hash"])
            except (ValueError, OSError, KeyError) as exc:
                # Preserve corrupted output; a retry must never overwrite audit evidence.
                quarantine = self.root / "quarantine"
                quarantine.mkdir(exist_ok=True)
                atomic_json(quarantine / f"{row['id']}.{time.time_ns()}.json",
                            {"job_id": row["id"], "reason": str(exc), "retention": "original_directory_kept_in_place"})
                self.db.execute("UPDATE jobs SET attempts=0 WHERE id=?", (row["id"],))
                self.set(row["id"], "pending", "invalid_completed_output:" + str(exc))

    def claim(self, max_attempts):
        row = self.db.execute("SELECT * FROM jobs WHERE status='pending' AND attempts<? ORDER BY id LIMIT 1",
                              (max_attempts,)).fetchone()
        if row is None:
            self.db.execute("UPDATE jobs SET status='failed',error=COALESCE(error,'attempt_budget_exhausted') WHERE status='pending'")
            self.db.commit()
            return None
        self.db.execute("UPDATE jobs SET attempts=attempts+1 WHERE id=?", (row["id"],))
        self.set(row["id"], "running")
        return row["id"], loads(row["spec"]), row["attempts"] + 1

    def completed(self):
        return self.db.execute("SELECT id,manifest_hash FROM jobs WHERE status='completed' ORDER BY id")

    def summary(self):
        return dict(self.db.execute("SELECT status,count(*) FROM jobs GROUP BY status").fetchall())

    def close(self):
        self.db.close()


class SplitGroups:
    """Disk-backed union/find. Resolve all aliases before publishing any row."""

    BITS = {"unassigned": 0, "train": 1, "validation": 2, "test": 4, "sealed": 8, "reserved": 16}

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS nodes(id TEXT PRIMARY KEY,parent TEXT,bits INTEGER)")

    def root(self, alias):
        self.db.execute("INSERT OR IGNORE INTO nodes VALUES(?,?,0)", (alias, alias))
        trail, at = [], alias
        while True:
            parent = self.db.execute("SELECT parent FROM nodes WHERE id=?", (at,)).fetchone()[0]
            if parent == at:
                break
            trail.append(at)
            at = parent
        for item in trail:
            self.db.execute("UPDATE nodes SET parent=? WHERE id=?", (at, item))
        return at

    def add(self, aliases, split):
        if split not in self.BITS or not aliases:
            raise DataError("invalid_split_or_missing_aliases")
        roots = sorted({self.root(a) for a in aliases})
        parent = roots[0]
        bits = self.BITS[split]
        for root in roots:
            bits |= self.db.execute("SELECT bits FROM nodes WHERE id=?", (root,)).fetchone()[0]
        for root in roots:
            self.db.execute("UPDATE nodes SET parent=? WHERE id=?", (parent, root))
        self.db.execute("UPDATE nodes SET bits=? WHERE id=?", (bits, parent))

    def state(self, alias):
        root = self.root(alias)
        bits = self.db.execute("SELECT bits FROM nodes WHERE id=?", (root,)).fetchone()[0]
        return root, bits.bit_count() > 1 or bool(bits & self.BITS["reserved"])

    def close(self):
        self.db.commit()
        self.db.close()
