"""Comprehensive tests for the 6 labeled scenarios, threshold sweep, and degraded Qdrant fallback."""

from fastapi.testclient import TestClient

from drone_analyst.app import create_app
from drone_analyst.benchmark import evaluate_labeled_suite, sweep_gate_thresholds
from drone_analyst.config import Settings
from drone_analyst.embeddings import EmbeddingService
from drone_analyst.graphs.patrol_graph import PatrolRunner
from drone_analyst.llm import AnalystLLMService
from drone_analyst.storage.qdrant_store import QdrantFrameIndex
from drone_analyst.storage.sqlite_store import SQLiteOpsStore
from drone_analyst.telemetry import build_packets_from_scenario


def _setup(tmp_path):
    settings = Settings(
        google_api_key="",
        openai_api_key="",
        qdrant_url="",
        sqlite_db_path=str(tmp_path / "eval.db"),
        _env_file=None,
    )
    embedder = EmbeddingService(settings, provider_override="mock")
    qdrant = QdrantFrameIndex(settings, embedder)
    sqlite_store = SQLiteOpsStore(settings.sqlite_db_path)
    llm = AnalystLLMService(settings, provider_override="mock")
    runner = PatrolRunner(settings, llm, qdrant, sqlite_store)
    return settings, embedder, qdrant, sqlite_store, llm, runner


def test_scenario_1_stationary_midnight_loiterer_sampled_and_caught(tmp_path):
    _, _, _, sqlite_store, _, runner = _setup(tmp_path)
    packets = build_packets_from_scenario("stationary_midnight_loiterer", run_id="lbl-1")
    res = runner.run(packets, scenario_name="stationary_midnight_loiterer", pipeline_mode="hybrid")

    # State-Aware Gate must keep sampling stationary person every 3s despite motion=0.005
    assert res.metrics.frames_analyzed >= 5
    loiter_alerts = [
        a for a in res.alerts
        if a.rule_triggered == "MIDNIGHT_LOITERING" and a.severity == "CRITICAL" and a.critic_status == "CONFIRMED"
    ]
    assert len(loiter_alerts) >= 1
    assert any("dwell" in a.message.lower() for a in loiter_alerts)
    sqlite_store.close()


def test_scenario_2_truck_entering_twice_visit_state_and_recall(tmp_path):
    _, _, qdrant, sqlite_store, _, runner = _setup(tmp_path)
    packets = build_packets_from_scenario("truck_entering_twice", run_id="lbl-2")
    res = runner.run(packets, scenario_name="truck_entering_twice", pipeline_mode="hybrid")

    visit = res.entity_visits["blue ford f150 truck"]
    assert visit.visit_count == 2
    assert visit.events == ["ENTERED", "EXITED", "ENTERED"]
    assert any(a.rule_triggered == "REPEAT_VEHICLE_ENTRY" for a in res.alerts)

    hits = qdrant.search_frames(run_id="lbl-2", object_label="truck", limit=5)
    assert len(hits) >= 2
    sqlite_store.close()


def test_scenario_3_daytime_delivery_negative_control_zero_alerts(tmp_path):
    _, _, _, sqlite_store, _, runner = _setup(tmp_path)
    packets = build_packets_from_scenario("daytime_delivery_negative_control", run_id="lbl-3")
    res = runner.run(packets, scenario_name="daytime_delivery_negative_control", pipeline_mode="hybrid")

    confirmed = [a for a in res.alerts if a.critic_status != "SUPPRESSED"]
    assert len(confirmed) == 0
    assert any("delivery van" in l.log_line.lower() for l in res.logs)
    sqlite_store.close()


def test_scenario_4_telemetry_safety_emergencies_bypass_critic_and_gate(tmp_path):
    _, _, _, sqlite_store, _, runner = _setup(tmp_path)
    for mode in ("hybrid", "arch3"):
        packets = build_packets_from_scenario("telemetry_safety_emergencies", run_id=f"lbl-4-{mode}")
        res = runner.run(packets, scenario_name="telemetry_safety_emergencies", pipeline_mode=mode)

        safety_alerts = [a for a in res.alerts if a.alert_source == "TELEMETRY_SAFETY"]
        rules = {a.rule_triggered for a in safety_alerts}
        assert {"LOW_BATTERY", "ALTITUDE_BREACH", "SIGNAL_LOSS"} <= rules
        assert all(a.critic_status == "SKIPPED" for a in safety_alerts)
        assert all(a.severity == "CRITICAL" for a in safety_alerts)
        assert all(a.alert_latency_ms < 50.0 for a in safety_alerts)
    sqlite_store.close()


def test_scenario_5_single_frame_shadow_trap_suppressed_in_hybrid_and_arch3(tmp_path):
    _, _, _, sqlite_store, _, runner = _setup(tmp_path)

    r_arch2 = runner.run(
        build_packets_from_scenario("single_frame_shadow_trap", run_id="lbl-5-a2"),
        scenario_name="single_frame_shadow_trap",
        pipeline_mode="arch2",
    )
    r_hybrid = runner.run(
        build_packets_from_scenario("single_frame_shadow_trap", run_id="lbl-5-hyb"),
        scenario_name="single_frame_shadow_trap",
        pipeline_mode="hybrid",
    )
    assert r_arch2.metrics.alerts_confirmed >= 1
    assert r_hybrid.metrics.alerts_confirmed == 0
    assert r_hybrid.metrics.alerts_suppressed_by_critic >= 1
    sqlite_store.close()


def test_evaluate_suite_and_threshold_sweep_and_api_endpoints(tmp_path):
    settings, _, qdrant, sqlite_store, llm, _ = _setup(tmp_path)
    eval_report = evaluate_labeled_suite(settings, llm, qdrant, sqlite_store)
    assert eval_report["modes"]["hybrid"]["precision"] >= eval_report["modes"]["arch2"]["precision"]
    assert eval_report["modes"]["hybrid"]["false_positive_rate"] <= eval_report["modes"]["arch2"]["false_positive_rate"]
    assert eval_report["modes"]["hybrid"]["recall_at_5"] == 1.0
    assert "object_label_accuracy" in eval_report["modes"]["hybrid"]
    assert "hallucinated_objects" in eval_report["modes"]["hybrid"]
    assert eval_report["modes"]["hybrid"]["total_tokens"] < eval_report["modes"]["arch3"]["total_tokens"]

    sweep_rows = sweep_gate_thresholds(settings, llm, qdrant, sqlite_store)
    assert len(sweep_rows) == 3
    assert all(r["alerts_missed_pct"] == 0.0 for r in sweep_rows)
    sqlite_store.close()

    # Degraded mode Qdrant fallback when unreachable URL is provided
    degraded_settings = Settings(
        google_api_key="",
        openai_api_key="",
        qdrant_url="http://127.0.0.1:59999",
        sqlite_db_path=str(tmp_path / "degraded.db"),
        _env_file=None,
    )
    with TestClient(create_app(custom_settings=degraded_settings)) as client:
        h = client.get("/api/health").json()
        assert h["storage_mode"] == "qdrant_memory_fallback"
        assert client.post("/api/evaluate").status_code == 200
        assert len(client.post("/api/sweep-thresholds").json()["rows"]) == 3
