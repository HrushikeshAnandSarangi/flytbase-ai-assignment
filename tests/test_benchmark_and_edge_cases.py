"""Unit and integration tests for 3-mode benchmark runner, Qdrant Re-ID drift, and edge cases."""

from fastapi.testclient import TestClient

from drone_analyst.app import create_app
from drone_analyst.benchmark import format_markdown_table, run_three_mode_benchmark
from drone_analyst.config import Settings
from drone_analyst.embeddings import EmbeddingService
from drone_analyst.graphs.patrol_graph import PatrolRunner
from drone_analyst.llm import AnalystLLMService
from drone_analyst.rules import evaluate_reflex_gate, evaluate_telemetry_safety, is_curfew_hour, parse_hour
from drone_analyst.schemas import FrameTelemetryPacket
from drone_analyst.storage.qdrant_store import QdrantFrameIndex
from drone_analyst.storage.sqlite_store import SQLiteOpsStore


def _make_runner(tmp_path):
    settings = Settings(
        google_api_key="",
        openai_api_key="",
        qdrant_url="",
        sqlite_db_path=str(tmp_path / "bench.db"),
        _env_file=None,
    )
    embedder = EmbeddingService(settings, provider_override="mock")
    qdrant = QdrantFrameIndex(settings, embedder)
    sqlite_store = SQLiteOpsStore(settings.sqlite_db_path)
    llm = AnalystLLMService(settings, provider_override="mock")
    return PatrolRunner(settings, llm, qdrant, sqlite_store), sqlite_store


def test_three_mode_benchmark_runner_and_markdown(tmp_path):
    runner, sqlite_store = _make_runner(tmp_path)
    bench = run_three_mode_benchmark(runner, scenario_id="false_positive_noise_test")

    summary = bench["tradeoff_summary"]
    assert summary["hybrid_token_savings_vs_arch3_pct"] > 0
    assert summary["hybrid_critic_savings_vs_arch3_pct"] > 0
    assert summary["hybrid_false_positives_suppressed_vs_arch2"] >= 2
    assert summary["hybrid_frames_gated_out"] >= 1

    md = format_markdown_table(bench)
    assert "| `arch2` |" in md
    assert "| `arch3` |" in md
    assert "| `hybrid` |" in md
    sqlite_store.close()


def test_qdrant_semantic_reid_handles_vehicle_phrasing_drift(tmp_path):
    runner, sqlite_store = _make_runner(tmp_path)
    packets = [
        FrameTelemetryPacket(
            run_id="reid-drift-1",
            frame_index=0,
            timestamp_sec=0.0,
            clock_time="12:00",
            zone="garage",
            motion_score=0.22,
            simulated_description="Blue Ford F150 truck parked at garage.",
        ),
        FrameTelemetryPacket(
            run_id="reid-drift-1",
            frame_index=1,
            timestamp_sec=15.0,
            clock_time="16:00",
            zone="main_gate",
            motion_score=0.24,
            simulated_description="Blue pickup truck entering through main gate.",
        ),
    ]
    res = runner.run(packets, scenario_name="reid_drift", pipeline_mode="hybrid")
    # Qdrant Re-ID should merge the second truck sighting into visit #2
    assert any(cnt >= 2 for cnt in res.entity_counts.values())
    assert any("REPEAT_VEHICLE_ENTRY" == a.rule_triggered for a in res.alerts)

    # Cross-label vehicle Re-ID: Frame 0 labeled 'truck', Frame 1 labeled 'car'
    cross_packets = [
        FrameTelemetryPacket(
            run_id="reid-cross-lbl",
            frame_index=0,
            timestamp_sec=0.0,
            clock_time="10:00",
            zone="garage",
            motion_score=0.22,
            simulated_description="Blue Ford F150 truck entering garage.",
        ),
        FrameTelemetryPacket(
            run_id="reid-cross-lbl",
            frame_index=1,
            timestamp_sec=20.0,
            clock_time="15:00",
            zone="garage",
            motion_score=0.22,
            simulated_description="Blue Ford F150 sedan car entering garage.",
        ),
    ]
    cross_res = runner.run(cross_packets, scenario_name="reid_cross_lbl", pipeline_mode="hybrid")
    assert any(cnt >= 2 for cnt in cross_res.entity_counts.values())
    sqlite_store.close()


def test_rules_curfew_and_reflex_gate_edge_cases():
    assert parse_hour("00:01") == 0
    assert parse_hour("bad") == 12
    assert is_curfew_hour("22:00") is True
    assert is_curfew_hour("00:01") is True
    assert is_curfew_hour("05:00") is True
    assert is_curfew_hour("12:00") is False

    # Low altitude anomaly caught immediately by deterministic telemetry safety check
    anomaly_pkt = FrameTelemetryPacket(
        run_id="r",
        frame_index=1,
        timestamp_sec=3.0,
        clock_time="12:00",
        zone="perimeter",
        altitude_m=2.5,
        motion_score=0.001,
        simulated_description="Static empty perimeter fence.",
    )
    safety_alerts = evaluate_telemetry_safety(anomaly_pkt, Settings(_env_file=None))
    assert any(a["rule_triggered"] == "ALTITUDE_BREACH" for a in safety_alerts)

    # Heartbeat triggers after >= 10s even on low motion
    hb_pkt = FrameTelemetryPacket(
        run_id="r",
        frame_index=2,
        timestamp_sec=15.0,
        clock_time="12:05",
        zone="perimeter",
        altitude_m=18.0,
        motion_score=0.01,
        simulated_description="Routine scan.",
    )
    should_hb, reason_hb = evaluate_reflex_gate(hb_pkt, last_analyzed_sec=0.0, heartbeat_sec=10.0)
    assert should_hb is True
    assert reason_hb == "heartbeat_interval"


def test_api_error_handling_and_benchmark_endpoint(tmp_path):
    settings = Settings(
        google_api_key="",
        openai_api_key="",
        qdrant_url="",
        sqlite_db_path=str(tmp_path / "edge.db"),
        _env_file=None,
    )
    with TestClient(create_app(custom_settings=settings)) as client:
        assert client.get("/api/runs/does-not-exist").status_code == 404
        assert client.post("/api/patrol/scenario", json={"scenario_id": "invalid_id"}).status_code == 400
        assert client.post("/api/benchmark?scenario_id=invalid_id").status_code == 400

        r_bad_vid = client.post(
            "/api/patrol/video",
            files={"file": ("corrupt.mp4", b"not-a-valid-mp4", "video/mp4")},
        )
        assert r_bad_vid.status_code == 400

        r_bench = client.post("/api/benchmark?scenario_id=standard_gate_and_garage")
        assert r_bench.status_code == 200
        data = r_bench.json()
        assert set(data["modes"].keys()) == {"arch2", "arch3", "hybrid"}
