"""Unit tests for embeddings, SQLite persistence, and Qdrant frame indexing."""

from drone_analyst.config import Settings
from drone_analyst.embeddings import EmbeddingService
from drone_analyst.schemas import AlertEvent, DetectedObject, FrameLogEntry, PatrolRunResult, RunMetrics
from drone_analyst.storage.qdrant_store import QdrantFrameIndex
from drone_analyst.storage.sqlite_store import SQLiteOpsStore


def _make_entry(
    run_id: str,
    idx: int,
    t_sec: float,
    clock: str,
    zone: str,
    caption: str,
    obj_label: str,
    color: str = "unknown",
    make_model: str = "",
    severity: str = "INFO",
) -> FrameLogEntry:
    obj = DetectedObject(label=obj_label, color=color, make_model=make_model)
    return FrameLogEntry(
        run_id=run_id,
        frame_index=idx,
        timestamp_sec=t_sec,
        clock_time=clock,
        zone=zone,
        latitude=37.422,
        longitude=-122.084,
        altitude_m=18.0,
        caption=caption,
        activity="spotted",
        objects=[obj],
        entities=[obj.canonical_name()],
        severity=severity,
        log_line=f"{obj.canonical_name()} spotted at {zone}, {clock}.",
    )


def test_qdrant_hybrid_search_time_object_and_semantic():
    settings = Settings(google_api_key="", openai_api_key="", qdrant_url="", _env_file=None)
    embedder = EmbeddingService(settings, provider_override="mock")
    qdrant = QdrantFrameIndex(settings, embedder)

    e1 = _make_entry("r1", 0, 10.0, "12:00", "garage", "Blue Ford F150 parked at garage", "truck", "blue", "Ford F150")
    e2 = _make_entry("r1", 1, 60.0, "00:01", "main_gate", "Person loitering at main gate", "person", severity="CRITICAL")
    e3 = _make_entry("r1", 2, 120.0, "16:15", "main_gate", "Blue Ford F150 entering gate", "truck", "blue", "Ford F150")

    for e in (e1, e2, e3):
        qdrant.upsert_frame(e)

    # Filter by object_label="truck"
    truck_hits = qdrant.search_frames(run_id="r1", object_label="truck")
    assert len(truck_hits) == 2
    assert all("truck" in h["object_labels"] for h in truck_hits)

    # Filter by time window
    late_hits = qdrant.search_frames(run_id="r1", start_sec=50.0, end_sec=100.0)
    assert len(late_hits) == 1
    assert late_hits[0]["clock_time"] == "00:01"

    # Semantic synonym search ("delivery vehicle" -> blue Ford F150)
    sem_hits = qdrant.search_frames(query="delivery vehicle at garage", run_id="r1", limit=2)
    assert len(sem_hits) >= 1
    assert sem_hits[0]["zone"] == "garage"


def test_qdrant_entity_reid_and_critic_context():
    settings = Settings(google_api_key="", openai_api_key="", qdrant_url="", _env_file=None)
    embedder = EmbeddingService(settings, provider_override="mock")
    qdrant = QdrantFrameIndex(settings, embedder)

    e0 = _make_entry("r2", 0, 1.0, "00:00", "main_gate", "Person walking near main gate", "person")
    e1 = _make_entry("r2", 1, 5.0, "00:01", "main_gate", "Person still standing at main gate", "person")
    e2 = _make_entry("r2", 2, 10.0, "12:00", "garage", "Blue Ford F150 truck at garage", "truck", "blue", "Ford F150")

    for e in (e0, e1, e2):
        qdrant.upsert_frame(e)

    recent = qdrant.get_recent_zone_frames(run_id="r2", zone="main_gate", before_frame_index=2, limit=4)
    assert [r["frame_index"] for r in recent] == [1, 0]

    reid = qdrant.find_similar_entities("blue Ford F150 pickup truck", run_id="r2", object_label="truck", score_threshold=0.5)
    assert len(reid) == 1
    assert reid[0]["frame_index"] == 2


def test_sqlite_store_save_query_and_mode_comparison(tmp_path):
    db_file = str(tmp_path / "test_ops.db")
    store = SQLiteOpsStore(db_file)

    entry = _make_entry("run-h", 0, 12.0, "12:00", "garage", "Blue Ford F150 spotted", "truck", "blue", "Ford F150")
    alert = AlertEvent(
        alert_id="a1",
        run_id="run-h",
        frame_index=1,
        clock_time="00:01",
        zone="main_gate",
        severity="CRITICAL",
        rule_triggered="MIDNIGHT_LOITERING",
        message="Person loitering at main gate, 00:01.",
        recommendation="Activate floodlights and dispatch patrol guard.",
        critic_status="CONFIRMED",
        critic_rationale="Confirmed across consecutive frames.",
    )
    res_hybrid = PatrolRunResult(
        metrics=RunMetrics(run_id="run-h", scenario_name="gate_watch", pipeline_mode="hybrid", total_frames=10, frames_gated_out=6),
        logs=[entry],
        alerts=[alert],
        summary="Blue Ford F150 visited garage and one midnight loitering alert was confirmed at main gate.",
        entity_counts={"blue Ford F150 truck": 1},
    )
    res_arch2 = PatrolRunResult(
        metrics=RunMetrics(run_id="run-a2", scenario_name="gate_watch", pipeline_mode="arch2", total_frames=10, frames_gated_out=6),
        logs=[],
        alerts=[],
        summary="Arch2 summary",
        entity_counts={},
    )
    store.save_run_result(res_hybrid)
    store.save_run_result(res_arch2)

    loaded = store.get_run("run-h")
    assert loaded is not None
    assert loaded.metrics.pipeline_mode == "hybrid"
    assert len(loaded.alerts) == 1

    sql_trucks = store.query_frames_sql(run_id="run-h", object_label="truck")
    assert len(sql_trucks) == 1

    comp = store.get_mode_comparison(scenario_name="gate_watch")
    assert {c["pipeline_mode"] for c in comp} == {"hybrid", "arch2"}
    store.close()
