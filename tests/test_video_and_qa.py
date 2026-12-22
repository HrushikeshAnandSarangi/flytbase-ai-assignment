"""Unit and integration tests for OpenCV video ingestion and LangGraph Analyst Q&A."""

from drone_analyst.config import Settings
from drone_analyst.embeddings import EmbeddingService
from drone_analyst.graphs.patrol_graph import PatrolRunner
from drone_analyst.graphs.qa_graph import AnalystQAAgent
from drone_analyst.llm import AnalystLLMService
from drone_analyst.storage.qdrant_store import QdrantFrameIndex
from drone_analyst.storage.sqlite_store import SQLiteOpsStore
from drone_analyst.telemetry import build_packets_from_scenario
from drone_analyst.video_ingest import extract_video_packets, generate_sample_patrol_video


def test_video_ingestion_motion_delta_and_pipeline(tmp_path):
    video_file = generate_sample_patrol_video(tmp_path / "patrol.mp4", fps=4, duration_sec=6)
    packets = extract_video_packets(
        video_file,
        run_id="vid-run-1",
        sample_interval_sec=1.0,
        max_frames=10,
        zone="main_gate",
        start_clock="00:00",
    )
    assert len(packets) == 6
    assert all(p.image_b64 for p in packets)
    # Frame 1 (still static) should have near-zero motion; Frame 2+ (truck enters) should have higher motion
    assert packets[1].motion_score is not None and packets[1].motion_score < 0.01
    assert any((p.motion_score or 0.0) > 0.01 for p in packets[2:])

    settings = Settings(google_api_key="", openai_api_key="", qdrant_url="", sqlite_db_path=str(tmp_path / "vid.db"), _env_file=None)
    embedder = EmbeddingService(settings, provider_override="mock")
    qdrant = QdrantFrameIndex(settings, embedder)
    sqlite_store = SQLiteOpsStore(settings.sqlite_db_path)
    llm = AnalystLLMService(settings, provider_override="mock")
    runner = PatrolRunner(settings, llm, qdrant, sqlite_store)

    res = runner.run(packets, scenario_name="synthetic_mp4", pipeline_mode="hybrid")
    assert res.metrics.total_frames == 6
    assert res.metrics.frames_analyzed >= 1
    assert res.summary
    sqlite_store.close()


def test_qa_agent_answers_objects_trucks_alerts_and_time_range(tmp_path):
    settings = Settings(google_api_key="", openai_api_key="", qdrant_url="", sqlite_db_path=str(tmp_path / "qa.db"), _env_file=None)
    embedder = EmbeddingService(settings, provider_override="mock")
    qdrant = QdrantFrameIndex(settings, embedder)
    sqlite_store = SQLiteOpsStore(settings.sqlite_db_path)
    llm = AnalystLLMService(settings, provider_override="mock")
    runner = PatrolRunner(settings, llm, qdrant, sqlite_store)

    packets = build_packets_from_scenario("standard_gate_and_garage", run_id="qa-run-1")
    runner.run(packets, scenario_name="standard_gate_and_garage", pipeline_mode="hybrid")

    qa = AnalystQAAgent(llm, qdrant, sqlite_store)

    r_obj = qa.ask("What objects were in the video?", run_id="qa-run-1")
    assert "get_patrol_summary_and_entities" in r_obj.tools_used
    assert "ford f150" in r_obj.answer.lower()

    r_truck = qa.ask("Show all truck events", run_id="qa-run-1")
    assert "search_frames_semantic" in r_truck.tools_used
    assert len(r_truck.cited_frames) >= 2

    r_alert = qa.ask("Were any midnight alerts confirmed or suppressed by the critic?", run_id="qa-run-1")
    assert "get_patrol_alerts" in r_alert.tools_used
    assert "Confirmed alerts" in r_alert.answer
    assert "Critic-suppressed alerts" in r_alert.answer

    r_time = qa.ask("What happened between 45 and 60 seconds?", run_id="qa-run-1")
    assert "query_frames_by_time" in r_time.tools_used
    assert "main_gate" in r_time.answer
    sqlite_store.close()
