"""SQLite persistent storage for ForgeAI projects, versions, and artifacts."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import List, Optional

from app.models import AgentProjectRecord, utc_now_iso


class ProjectStore:
    """Lightweight SQLite store persisting complete AgentProjectRecord JSON blobs."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    is_demo INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS project_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save(self, project: AgentProjectRecord, record_version: bool = False) -> AgentProjectRecord:
        project.updated_at = utc_now_iso()
        payload = project.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (
                    project_id, name, stage, version, is_demo, created_at, updated_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    name = excluded.name,
                    stage = excluded.stage,
                    version = excluded.version,
                    is_demo = excluded.is_demo,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                """,
                (
                    project.project_id,
                    project.name,
                    project.stage.value,
                    project.version,
                    1 if project.is_demo else 0,
                    project.created_at,
                    project.updated_at,
                    payload,
                ),
            )
            if record_version:
                conn.execute(
                    """
                    INSERT INTO project_versions (project_id, version, created_at, payload_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (project.project_id, project.version, project.updated_at, payload),
                )
            conn.commit()
        return project

    def get(self, project_id: str) -> Optional[AgentProjectRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM projects WHERE project_id = ?",
                (project_id,),
            ).fetchone()
        if not row:
            return None
        return AgentProjectRecord.model_validate_json(row["payload_json"])

    def list_all(self) -> List[AgentProjectRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM projects ORDER BY updated_at DESC"
            ).fetchall()
        return [AgentProjectRecord.model_validate_json(r["payload_json"]) for r in rows]

    def list_versions(self, project_id: str) -> List[AgentProjectRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM project_versions WHERE project_id = ? ORDER BY version DESC, id DESC",
                (project_id,),
            ).fetchall()
        return [AgentProjectRecord.model_validate_json(r["payload_json"]) for r in rows]

    def delete(self, project_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM project_versions WHERE project_id = ?", (project_id,))
            conn.commit()
        return cur.rowcount > 0

    def get_aggregate_stats(self) -> dict:
        projects = self.list_all()
        completed = [p for p in projects if p.final_report is not None]
        avg_initial = (
            sum(p.final_report.initial_score for p in completed) / len(completed)
            if completed
            else 0.0
        )
        avg_final = (
            sum(p.final_report.final_score for p in completed) / len(completed)
            if completed
            else 0.0
        )
        total_eval_cases = sum(
            len(p.eval_dataset.cases) for p in projects if p.eval_dataset is not None
        )
        total_docs = sum(len(p.documents) for p in projects)
        total_llm_calls = sum(p.usage_metrics.total_llm_calls for p in projects)
        return {
            "total_projects": len(projects),
            "completed_agents": len(completed),
            "total_documents_processed": total_docs,
            "total_eval_cases_generated": total_eval_cases,
            "total_llm_calls": total_llm_calls,
            "average_initial_score": round(avg_initial, 4),
            "average_final_score": round(avg_final, 4),
            "average_improvement_delta": round(avg_final - avg_initial, 4),
        }

