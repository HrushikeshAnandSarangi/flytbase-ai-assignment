"""SQLite relational store for patrol runs, frame logs, alerts, and benchmark metrics."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

from drone_analyst.schemas import (
    AlertEvent,
    DetectedObject,
    EntityVisitState,
    FrameLogEntry,
    PatrolRunResult,
    RunMetrics,
)


class SQLiteOpsStore:
    """Thread-safe SQLite repository for drone patrol telemetry logs and mode benchmarks."""

    def __init__(self, db_path: str = "data/drone_ops.db"):
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS patrol_runs (
                    run_id TEXT PRIMARY KEY,
                    scenario_name TEXT NOT NULL,
                    pipeline_mode TEXT NOT NULL,
                    provider_used TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    entity_counts_json TEXT NOT NULL DEFAULT '{}',
                    entity_visits_json TEXT NOT NULL DEFAULT '{}',
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS frame_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    clock_time TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    altitude_m REAL NOT NULL,
                    gated_out INTEGER NOT NULL DEFAULT 0,
                    gate_reason TEXT NOT NULL DEFAULT '',
                    caption TEXT NOT NULL,
                    activity TEXT NOT NULL,
                    objects_json TEXT NOT NULL DEFAULT '[]',
                    entities_json TEXT NOT NULL DEFAULT '[]',
                    repeat_visit_notes_json TEXT NOT NULL DEFAULT '[]',
                    severity TEXT NOT NULL,
                    log_line TEXT NOT NULL,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    tokens_used INTEGER NOT NULL DEFAULT 0,
                    critic_status TEXT NOT NULL DEFAULT 'SKIPPED',
                    annotated_image_b64 TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_frame_logs_run_time
                    ON frame_logs(run_id, timestamp_sec);

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    clock_time TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    alert_source TEXT NOT NULL DEFAULT 'CONTEXTUAL_VISUAL',
                    rule_triggered TEXT NOT NULL,
                    message TEXT NOT NULL,
                    recommendation TEXT NOT NULL,
                    critic_status TEXT NOT NULL,
                    critic_rationale TEXT NOT NULL DEFAULT '',
                    alert_latency_ms REAL NOT NULL DEFAULT 0.0,
                    annotated_image_b64 TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_alerts_run
                    ON alerts(run_id, frame_index);
                """
            )
            # Safe forward-migrations for existing DBs
            for stmt in (
                "ALTER TABLE patrol_runs ADD COLUMN entity_visits_json TEXT NOT NULL DEFAULT '{}'",
                "ALTER TABLE alerts ADD COLUMN alert_source TEXT NOT NULL DEFAULT 'CONTEXTUAL_VISUAL'",
                "ALTER TABLE alerts ADD COLUMN alert_latency_ms REAL NOT NULL DEFAULT 0.0",
                "ALTER TABLE alerts ADD COLUMN annotated_image_b64 TEXT",
                "ALTER TABLE frame_logs ADD COLUMN annotated_image_b64 TEXT",
            ):
                try:
                    self._conn.execute(stmt)
                except sqlite3.OperationalError:
                    pass

    def save_run_result(self, result: PatrolRunResult) -> None:
        """Persist a full patrol run, its frame logs, and its alerts."""
        now_iso = datetime.now(timezone.utc).isoformat()
        m = result.metrics
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO patrol_runs
                (run_id, scenario_name, pipeline_mode, provider_used, summary, entity_counts_json, entity_visits_json, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    m.run_id,
                    m.scenario_name,
                    m.pipeline_mode,
                    m.provider_used,
                    result.summary,
                    json.dumps(result.entity_counts),
                    json.dumps({k: v.model_dump() for k, v in result.entity_visits.items()}),
                    m.model_dump_json(),
                    now_iso,
                ),
            )
            self._conn.execute("DELETE FROM frame_logs WHERE run_id = ?", (m.run_id,))
            self._conn.execute("DELETE FROM alerts WHERE run_id = ?", (m.run_id,))

            for entry in result.logs:
                self._conn.execute(
                    """
                    INSERT INTO frame_logs (
                        run_id, frame_index, timestamp_sec, clock_time, zone,
                        latitude, longitude, altitude_m, gated_out, gate_reason,
                        caption, activity, objects_json, entities_json,
                        repeat_visit_notes_json, severity, log_line,
                        latency_ms, tokens_used, critic_status, annotated_image_b64
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.run_id,
                        entry.frame_index,
                        entry.timestamp_sec,
                        entry.clock_time,
                        entry.zone,
                        entry.latitude,
                        entry.longitude,
                        entry.altitude_m,
                        1 if entry.gated_out else 0,
                        entry.gate_reason,
                        entry.caption,
                        entry.activity,
                        json.dumps([o.model_dump() for o in entry.objects]),
                        json.dumps(entry.entities),
                        json.dumps(entry.repeat_visit_notes),
                        entry.severity,
                        entry.log_line,
                        entry.latency_ms,
                        entry.tokens_used,
                        entry.critic_status,
                        entry.annotated_image_b64,
                    ),
                )

            for alert in result.alerts:
                self._conn.execute(
                    """
                    INSERT INTO alerts (
                        alert_id, run_id, frame_index, clock_time, zone,
                        severity, alert_source, rule_triggered, message, recommendation,
                        critic_status, critic_rationale, alert_latency_ms, annotated_image_b64
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        alert.alert_id,
                        alert.run_id,
                        alert.frame_index,
                        alert.clock_time,
                        alert.zone,
                        alert.severity,
                        alert.alert_source,
                        alert.rule_triggered,
                        alert.message,
                        alert.recommendation,
                        alert.critic_status,
                        alert.critic_rationale,
                        alert.alert_latency_ms,
                        alert.annotated_image_b64,
                    ),
                )

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        """Return recent patrol runs ordered newest first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT run_id, scenario_name, pipeline_mode, provider_used, summary,
                       entity_counts_json, metrics_json, created_at
                FROM patrol_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "run_id": r["run_id"],
                    "scenario_name": r["scenario_name"],
                    "pipeline_mode": r["pipeline_mode"],
                    "provider_used": r["provider_used"],
                    "summary": r["summary"],
                    "entity_counts": json.loads(r["entity_counts_json"]),
                    "metrics": json.loads(r["metrics_json"]),
                    "created_at": r["created_at"],
                }
            )
        return out

    def get_run(self, run_id: str) -> PatrolRunResult | None:
        """Load a complete patrol run by run_id."""
        with self._lock:
            run_row = self._conn.execute(
                "SELECT * FROM patrol_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if not run_row:
                return None
            frame_rows = self._conn.execute(
                "SELECT * FROM frame_logs WHERE run_id = ? ORDER BY frame_index ASC",
                (run_id,),
            ).fetchall()
            alert_rows = self._conn.execute(
                "SELECT * FROM alerts WHERE run_id = ? ORDER BY frame_index ASC",
                (run_id,),
            ).fetchall()

        metrics = RunMetrics.model_validate_json(run_row["metrics_json"])
        logs = [
            FrameLogEntry(
                run_id=fr["run_id"],
                frame_index=fr["frame_index"],
                timestamp_sec=fr["timestamp_sec"],
                clock_time=fr["clock_time"],
                zone=fr["zone"],
                latitude=fr["latitude"],
                longitude=fr["longitude"],
                altitude_m=fr["altitude_m"],
                gated_out=bool(fr["gated_out"]),
                gate_reason=fr["gate_reason"],
                caption=fr["caption"],
                activity=fr["activity"],
                objects=[DetectedObject(**o) for o in json.loads(fr["objects_json"])],
                entities=json.loads(fr["entities_json"]),
                repeat_visit_notes=json.loads(fr["repeat_visit_notes_json"]),
                severity=fr["severity"],
                log_line=fr["log_line"],
                latency_ms=fr["latency_ms"],
                tokens_used=fr["tokens_used"],
                critic_status=fr["critic_status"],
                annotated_image_b64=fr["annotated_image_b64"] if "annotated_image_b64" in fr.keys() else None,
            )
            for fr in frame_rows
        ]
        alerts = [
            AlertEvent(
                alert_id=ar["alert_id"],
                run_id=ar["run_id"],
                frame_index=ar["frame_index"],
                clock_time=ar["clock_time"],
                zone=ar["zone"],
                severity=ar["severity"],
                alert_source=ar["alert_source"] if "alert_source" in ar.keys() else "CONTEXTUAL_VISUAL",
                rule_triggered=ar["rule_triggered"],
                message=ar["message"],
                recommendation=ar["recommendation"],
                critic_status=ar["critic_status"],
                critic_rationale=ar["critic_rationale"],
                alert_latency_ms=ar["alert_latency_ms"] if "alert_latency_ms" in ar.keys() else 0.0,
                annotated_image_b64=ar["annotated_image_b64"] if "annotated_image_b64" in ar.keys() else None,
            )
            for ar in alert_rows
        ]
        visits_raw = json.loads(run_row["entity_visits_json"]) if "entity_visits_json" in run_row.keys() else {}
        return PatrolRunResult(
            metrics=metrics,
            logs=logs,
            alerts=alerts,
            summary=run_row["summary"],
            entity_counts=json.loads(run_row["entity_counts_json"]),
            entity_visits={k: EntityVisitState(**v) for k, v in visits_raw.items()},
        )

    def query_frames_sql(
        self,
        run_id: str | None = None,
        zone: str | None = None,
        object_label: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        severity: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Query frame logs using structured SQL filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if run_id:
            clauses.append("run_id = ?")
            params.append(run_id)
        if zone:
            clauses.append("LOWER(zone) = LOWER(?)")
            params.append(zone)
        if start_sec is not None:
            clauses.append("timestamp_sec >= ?")
            params.append(start_sec)
        if end_sec is not None:
            clauses.append("timestamp_sec <= ?")
            params.append(end_sec)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if object_label:
            clauses.append("(LOWER(objects_json) LIKE ? OR LOWER(caption) LIKE ? OR LOWER(entities_json) LIKE ?)")
            pat = f"%{object_label.lower()}%"
            params.extend([pat, pat, pat])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT run_id, frame_index, timestamp_sec, clock_time, zone,
                   caption, activity, entities_json, severity, log_line, critic_status
            FROM frame_logs
            {where_sql}
            ORDER BY timestamp_sec ASC
            LIMIT ?
        """
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "run_id": r["run_id"],
                "frame_index": r["frame_index"],
                "timestamp_sec": r["timestamp_sec"],
                "clock_time": r["clock_time"],
                "zone": r["zone"],
                "caption": r["caption"],
                "activity": r["activity"],
                "entities": json.loads(r["entities_json"]),
                "severity": r["severity"],
                "log_line": r["log_line"],
                "critic_status": r["critic_status"],
            }
            for r in rows
        ]

    def list_alerts(self, run_id: str | None = None, include_suppressed: bool = True) -> list[dict[str, Any]]:
        """List alerts, optionally filtered by run_id."""
        clauses: list[str] = []
        params: list[Any] = []
        if run_id:
            clauses.append("run_id = ?")
            params.append(run_id)
        if not include_suppressed:
            clauses.append("critic_status != 'SUPPRESSED'")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM alerts {where_sql} ORDER BY frame_index ASC",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_mode_comparison(self, scenario_name: str | None = None) -> list[dict[str, Any]]:
        """Return latest run metrics grouped by pipeline_mode for trade-off comparisons."""
        where_sql = "WHERE scenario_name = ?" if scenario_name else ""
        params = (scenario_name,) if scenario_name else ()
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT scenario_name, pipeline_mode, metrics_json, created_at
                FROM patrol_runs
                {where_sql}
                ORDER BY created_at DESC
                """,
                params,
            ).fetchall()
        seen_keys: set[tuple[str, str]] = set()
        results: list[dict[str, Any]] = []
        for r in rows:
            key = (r["scenario_name"], r["pipeline_mode"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            results.append(json.loads(r["metrics_json"]))
        return results

    def close(self) -> None:
        with self._lock:
            self._conn.close()
