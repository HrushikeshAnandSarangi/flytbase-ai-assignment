"""Unit and integration tests for the multi-mode LangGraph Patrol Pipeline."""

from drone_analyst.config import Settings
from drone_analyst.embeddings import EmbeddingService
from drone_analyst.graphs.patrol_graph import PatrolRunner
from drone_analyst.llm import AnalystLLMService
from drone_analyst.storage.qdrant_store import QdrantFrameIndex
from drone_analyst.storage.sqlite_store import SQLiteOpsStore
from drone_analyst.telemetry import build_packets_from_scenario


def _make_runner(tmp_path):
    settings = Settings(
        google_api_key="",
        openai_api_key="",
        qdrant_url="",
        sqlite_db_path=str(tmp_path / "ops.db"),
        _env_file=None,
    )
    embedder = EmbeddingService(settings, provider_override="mock")
    qdrant = QdrantFrameIndex(settings, embedder)
    sqlite_store = SQLiteOpsStore(settings.sqlite_db_path)
    llm = AnalystLLMService(settings, provider_override="mock")
    return PatrolRunner(settings, llm, qdrant, sqlite_store), qdrant, sqlite_store


def test_hybrid_mode_logs_truck_repeat_and_midnight_alert(tmp_path):
    runner, qdrant, sqlite_store = _make_runner(tmp_path)
    packets = build_packets_from_scenario("standard_gate_and_garage", run_id="run-hyb")

    res = runner.run(packets, scenario_name="standard_gate_and_garage", pipeline_mode="hybrid")

    # Static perimeter frames gated out (exit check on garage driveway runs intentionally)
    assert res.metrics.frames_gated_out >= 2
    assert res.metrics.vlm_calls < res.metrics.total_frames

    # Repeat Ford F150 tracked via EntityVisitState (ENTERED -> EXITED -> ENTERED)
    assert res.entity_counts.get("blue ford f150 truck") == 2
    assert res.entity_visits["blue ford f150 truck"].events[:3] == ["ENTERED", "EXITED", "ENTERED"]
    assert any("Ford F150" in log.log_line for log in res.logs)

    # Noise frame at 23:55 suppressed by Critic; midnight loitering confirmed
    suppressed = [a for a in res.alerts if a.critic_status == "SUPPRESSED"]
    confirmed_crit = [a for a in res.alerts if a.critic_status == "CONFIRMED" and a.severity == "CRITICAL"]
    assert len(suppressed) >= 1
    assert any("loitering at main gate" in a.message.lower() for a in confirmed_crit)
    assert res.summary

    # Qdrant indexed frames queryable by object
    trucks = qdrant.search_frames(run_id="run-hyb", object_label="truck")
    assert len(trucks) == 2
    sqlite_store.close()


def test_mode_tradeoffs_arch2_vs_arch3_vs_hybrid(tmp_path):
    runner, _, sqlite_store = _make_runner(tmp_path)

    p_arch2 = build_packets_from_scenario("false_positive_noise_test", run_id="cmp-arch2")
    p_arch3 = build_packets_from_scenario("false_positive_noise_test", run_id="cmp-arch3")
    p_hybrid = build_packets_from_scenario("false_positive_noise_test", run_id="cmp-hybrid")

    r_arch2 = runner.run(p_arch2, scenario_name="false_positive_noise_test", pipeline_mode="arch2")
    r_arch3 = runner.run(p_arch3, scenario_name="false_positive_noise_test", pipeline_mode="arch3")
    r_hybrid = runner.run(p_hybrid, scenario_name="false_positive_noise_test", pipeline_mode="hybrid")

    # Arch 2 has 0 critic calls and raises false-positive noise alerts
    assert r_arch2.metrics.critic_calls == 0
    assert r_arch2.metrics.alerts_suppressed_by_critic == 0
    assert r_arch2.metrics.alerts_confirmed > r_hybrid.metrics.alerts_confirmed

    # Arch 3 bypasses reflex gate and runs Critic on every frame (highest VLM + Critic calls)
    assert r_arch3.metrics.frames_gated_out == 0
    assert r_arch3.metrics.vlm_calls == len(p_arch3)
    assert r_arch3.metrics.critic_calls == len(p_arch3)
    assert r_arch3.metrics.total_tokens > r_hybrid.metrics.total_tokens

    # Hybrid matches Arch 3 suppression precision while keeping Reflex token savings
    assert r_hybrid.metrics.frames_gated_out >= 1
    assert r_hybrid.metrics.alerts_suppressed_by_critic == r_arch3.metrics.alerts_suppressed_by_critic
    assert r_hybrid.metrics.critic_calls < r_arch3.metrics.critic_calls
    sqlite_store.close()


def test_midnight_intrusion_stress_raises_at_00_01_and_telemetry_anomaly(tmp_path):
    runner, _, sqlite_store = _make_runner(tmp_path)
    packets = build_packets_from_scenario("midnight_intrusion_stress", run_id="run-stress")
    res = runner.run(packets, scenario_name="midnight_intrusion_stress", pipeline_mode="hybrid")

    visual_confirmed = [a.message for a in res.alerts if a.critic_status == "CONFIRMED"]
    safety_bypassed = [a for a in res.alerts if a.alert_source == "TELEMETRY_SAFETY"]
    assert any("00:01" in m and "main gate" in m.lower() for m in visual_confirmed)
    assert any("altitude anomaly" in a.message.lower() and a.critic_status == "SKIPPED" for a in safety_bypassed)
    sqlite_store.close()
