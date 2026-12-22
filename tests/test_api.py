"""FastAPI endpoint and SSE streaming tests."""

from fastapi.testclient import TestClient

from drone_analyst.app import create_app
from drone_analyst.config import Settings


def _make_client(tmp_path):
    settings = Settings(
        google_api_key="",
        openai_api_key="",
        qdrant_url="",
        sqlite_db_path=str(tmp_path / "api_test.db"),
        _env_file=None,
    )
    app = create_app(custom_settings=settings)
    return TestClient(app)


def test_health_dashboard_and_initial_seeded_demo(tmp_path):
    with _make_client(tmp_path) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["default_pipeline_mode"] == "hybrid"

        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "Drone Security Analyst Agent" in r_ui.text

        r_runs = client.get("/api/runs")
        assert r_runs.status_code == 200
        assert len(r_runs.json()["runs"]) >= 1


def test_scenario_modes_sse_search_qa_and_video_endpoints(tmp_path):
    with _make_client(tmp_path) as client:
        # Run custom dynamic scenario in arch2 and hybrid
        payload = {
            "pipeline_mode": "hybrid",
            "scenario_name": "api_custom_test",
            "custom_frames": [
                {"timestamp_sec": 0, "clock_time": "12:00", "zone": "garage", "motion_score": 0.2, "simulated_description": "Blue Ford F150 truck at garage."},
                {"timestamp_sec": 5, "clock_time": "23:55", "zone": "perimeter", "motion_score": 0.06, "simulated_description": "Brief headlight flicker near fence."},
                {"timestamp_sec": 10, "clock_time": "00:01", "zone": "main_gate", "motion_score": 0.15, "simulated_description": "Person loitering at main gate."},
            ],
        }
        r_scen = client.post("/api/patrol/scenario", json=payload)
        assert r_scen.status_code == 200
        run_data = r_scen.json()
        run_id = run_data["metrics"]["run_id"]
        assert run_data["metrics"]["pipeline_mode"] == "hybrid"

        # Frame search by object="truck"
        r_search = client.post("/api/frames/search", json={"run_id": run_id, "object_label": "truck"})
        assert r_search.status_code == 200
        assert r_search.json()["count"] == 1

        # Q&A endpoint
        r_qa = client.post("/api/qa", json={"question": "Show all truck events", "run_id": run_id})
        assert r_qa.status_code == 200
        assert "ford f150" in r_qa.json()["answer"].lower()

        # SSE streaming endpoint
        r_sse = client.post("/api/patrol/stream", json={"scenario_id": "midnight_intrusion_stress", "pipeline_mode": "arch2"})
        assert r_sse.status_code == 200
        assert "patrol_complete" in r_sse.text
        assert "run_result" in r_sse.text

        # Synthetic MP4 upload endpoint
        r_vid = client.post("/api/patrol/video", data={"use_synthetic_sample": "true", "pipeline_mode": "hybrid"})
        assert r_vid.status_code == 200
        assert r_vid.json()["metrics"]["total_frames"] >= 4
