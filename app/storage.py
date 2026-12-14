"""SQLite records on this PC. The files themselves are on the GPU server."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
    filename TEXT NOT NULL, size INTEGER NOT NULL, info TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
    image_id TEXT NOT NULL REFERENCES images(id), target_class TEXT NOT NULL,
    confidence REAL NOT NULL, engine TEXT NOT NULL DEFAULT 'sam3', model_pack TEXT,
    params TEXT, status TEXT NOT NULL, error TEXT,
    tiles_done INTEGER NOT NULL DEFAULT 0, tiles_total INTEGER NOT NULL DEFAULT 0,
    result TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
"""
JSON_COLUMNS = ("info", "result", "params")
RUN_MIGRATIONS = {
    "engine": "TEXT NOT NULL DEFAULT 'sam3'",
    "model_pack": "TEXT",
    "params": "TEXT",
}
ACTIVE_STATUSES = ("queued", "running")


class BusyError(RuntimeError):
    """A queued or running run still needs the files."""


def new_id() -> str:
    return uuid.uuid4().hex


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Storage:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(SCHEMA)
            self._migrate(db)

    @staticmethod
    def _migrate(db) -> None:
        columns = {row["name"] for row in db.execute("PRAGMA table_info(runs)")}
        for name, declaration in RUN_MIGRATIONS.items():
            if name not in columns:
                db.execute(f"ALTER TABLE runs ADD COLUMN {name} {declaration}")

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.data_dir / "vistaflow.db", timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def _query(self, sql: str, *args) -> list[dict]:
        with self._db() as db:
            rows = [dict(row) for row in db.execute(sql, args)]
        for row in rows:
            for column in JSON_COLUMNS:
                if row.get(column):
                    row[column] = json.loads(row[column])
        return rows

    def _one(self, sql: str, *args) -> dict | None:
        rows = self._query(sql, *args)
        return rows[0] if rows else None

    def _insert(self, table: str, values: dict) -> None:
        columns = ", ".join(values)
        marks = ", ".join("?" * len(values))
        with self._db() as db:
            db.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(values.values()))

    # --- Projects ---
    def create_project(self, name: str) -> dict:
        project = {"id": new_id(), "name": name, "created_at": now()}
        self._insert("projects", project)
        return project

    def projects(self) -> list[dict]:
        return self._query("SELECT * FROM projects ORDER BY created_at DESC")

    def project(self, project_id: str) -> dict | None:
        return self._one("SELECT * FROM projects WHERE id = ?", project_id)

    # --- Images ---
    def add_image(self, image_id: str, project_id: str, filename: str, size: int, info: dict):
        self._insert("images", {
            "id": image_id, "project_id": project_id, "filename": filename,
            "size": size, "info": json.dumps(info), "created_at": now(),
        })
        return self.image(image_id)

    def image(self, image_id: str) -> dict | None:
        return self._one("SELECT * FROM images WHERE id = ?", image_id)

    def images(self, project_id: str) -> list[dict]:
        return self._query("SELECT * FROM images WHERE project_id = ? ORDER BY created_at", project_id)

    # --- Runs ---
    def create_run(self, project_id: str, image_id: str, target_class: str, confidence: float,
                   engine: str = "sam3", model_pack: str | None = None,
                   params: dict | None = None):
        run_id, stamp = new_id(), now()
        self._insert("runs", {
            "id": run_id, "project_id": project_id, "image_id": image_id,
            "target_class": target_class, "confidence": confidence, "engine": engine,
            "model_pack": model_pack, "params": json.dumps(params) if params else None,
            "status": "queued", "created_at": stamp, "updated_at": stamp,
        })
        return self.run(run_id)

    def run(self, run_id: str) -> dict | None:
        return self._one("SELECT * FROM runs WHERE id = ?", run_id)

    def runs(self, project_id: str) -> list[dict]:
        return self._query("SELECT * FROM runs WHERE project_id = ? ORDER BY created_at", project_id)

    def update_run(self, run_id: str, **values) -> None:
        if values.get("result") is not None:
            values["result"] = json.dumps(values["result"])
        if values.get("params") is not None:
            values["params"] = json.dumps(values["params"])
        values["updated_at"] = now()
        assignments = ", ".join(f"{column} = ?" for column in values)
        with self._db() as db:
            db.execute(f"UPDATE runs SET {assignments} WHERE id = ?", [*values.values(), run_id])

    def recover_runs(self) -> list[str]:
        """Fail runs cut off by a restart; return queued run IDs to resume."""
        with self._db() as db:
            db.execute(
                "UPDATE runs SET status = 'failed', error = ?, updated_at = ? "
                "WHERE status = 'running'",
                ("Interrupted by a server restart", now()),
            )
        rows = self._query("SELECT id FROM runs WHERE status = 'queued' ORDER BY created_at")
        return [row["id"] for row in rows]

    # --- Deletion ---
    @contextmanager
    def _deletion(self, column: str, value: str):
        """Delete matching runs in one locked transaction, unless any is still active."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            query = f"SELECT id, status FROM runs WHERE {column} = ?"
            rows = db.execute(query, (value,)).fetchall()
            if any(row["status"] in ACTIVE_STATUSES for row in rows):
                raise BusyError("A run is still queued or running. Wait for it to finish.")
            db.execute(f"DELETE FROM runs WHERE {column} = ?", (value,))
            yield db, [row["id"] for row in rows]

    def delete_run(self, run_id: str) -> None:
        with self._deletion("id", run_id):
            pass

    def delete_image(self, image_id: str) -> list[str]:
        """Delete an image record with its runs. Returns the deleted run IDs."""
        with self._deletion("image_id", image_id) as (db, run_ids):
            db.execute("DELETE FROM images WHERE id = ?", (image_id,))
        return run_ids

    def delete_project(self, project_id: str) -> None:
        with self._deletion("project_id", project_id) as (db, _):
            db.execute("DELETE FROM images WHERE project_id = ?", (project_id,))
            db.execute("DELETE FROM projects WHERE id = ?", (project_id,))
