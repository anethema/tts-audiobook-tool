"""Project-local render plans, submitted job IDs and collected checkpoints."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, closing
import json
from pathlib import Path
import re
import sqlite3

from filelock import FileLock, Timeout

from tts_audiobook_tool.web_runpod_client import RunpodError


def safe_child(parent: Path, name: str) -> Path:
    path = parent / name
    if parent.is_symlink() or path.is_symlink() or path.resolve() != path:
        raise RunpodError("The Runpod render workspace contains an invalid path.")
    return path


def root(session) -> Path:
    return safe_child(Path(session.project_dir).resolve(), ".runpod")


def render_directory(session, plan: dict) -> Path:
    checkpoint = plan["checkpoint"]
    if not re.fullmatch(r"[0-9a-f]{64}", checkpoint):
        raise RunpodError("The saved Runpod render ID is invalid.")
    renders = safe_child(Path(session.project_dir).resolve(), "renders")
    return safe_child(renders, checkpoint)


@contextmanager
def manifest(session, *, write: bool = False) -> Iterator[sqlite3.Connection | None]:
    folder = root(session)
    db = safe_child(folder, "jobs.sqlite3")
    if not write and not db.is_file():
        yield None
        return
    folder.mkdir(mode=0o700, exist_ok=True)
    lock = FileLock(str(safe_child(folder, "coordinator.lock")), timeout=0)
    try:
        if write:
            lock.acquire()
        with closing(sqlite3.connect(db)) as connection:
            connection.row_factory = sqlite3.Row
            if write:
                connection.executescript("""
                    CREATE TABLE IF NOT EXISTS plans (
                        id INTEGER PRIMARY KEY, config TEXT NOT NULL, phase TEXT NOT NULL, staged INTEGER DEFAULT 0
                    );
                    CREATE TABLE IF NOT EXISTS shards (
                        plan INTEGER NOT NULL, token TEXT PRIMARY KEY, lines TEXT NOT NULL,
                        state TEXT NOT NULL DEFAULT 'pending', job_id TEXT, attempt TEXT, submitted REAL,
                        polled REAL NOT NULL DEFAULT 0, saved INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE INDEX IF NOT EXISTS by_plan ON shards(plan, state, polled);
                    CREATE TABLE IF NOT EXISTS staging (
                        plan INTEGER NOT NULL, part INTEGER NOT NULL, job_id TEXT,
                        acknowledged INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (plan, part)
                    );
                """)
            yield connection
    except Timeout:
        raise RunpodError("Another Runpod action is in progress for this project.") from None
    except sqlite3.DatabaseError:
        raise RunpodError("The saved Runpod job manifest could not be read or written.") from None
    finally:
        if write:
            lock.release()


def latest(db):
    if db is None:
        return None
    row = db.execute("SELECT * FROM plans ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    plan = json.loads(row["config"])
    if not re.fullmatch(r"[a-f0-9]{32}", plan["snapshot"]):
        raise RunpodError("The saved Runpod snapshot ID is invalid.")
    return {**plan, "id": row["id"], "phase": row["phase"], "staged": row["staged"]}


def phase(db, plan, value):
    with db:
        db.execute("UPDATE plans SET phase=? WHERE id=?", (value, plan["id"]))
    plan["phase"] = value


def progress(db, plan):
    count = db.execute("SELECT COALESCE(SUM(saved),0) FROM shards WHERE plan=?", (plan["id"],)).fetchone()[0]
    return plan["reused"] + count, plan["total"]


def describe(db, plan):
    completed, total = progress(db, plan)
    counts = dict(db.execute("SELECT state, COUNT(*) FROM shards WHERE plan=? GROUP BY state", (plan["id"],)))
    labels = ", ".join(f"{n:,} {state}" for state, n in sorted(counts.items()))
    return f"Runpod {plan['phase']}. {completed:,}/{total:,} lines saved locally." + (f" Shards: {labels}." if labels else "")
