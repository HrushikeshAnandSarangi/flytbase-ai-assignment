"""Unit tests for configuration and Pydantic domain schemas."""

from drone_analyst.config import Settings
from drone_analyst.schemas import DetectedObject, FrameTelemetryPacket, RunMetrics


def test_settings_default_pipeline_mode_is_hybrid():
    settings = Settings(google_api_key="", openai_api_key="", _env_file=None)
    assert settings.pipeline_mode == "hybrid"
    assert settings.resolve_provider() == "mock"


def test_settings_provider_resolution_priority():
    s_gemini = Settings(google_api_key="test-g", openai_api_key="", _env_file=None)
    assert s_gemini.resolve_provider() == "gemini"

    s_openai = Settings(google_api_key="", openai_api_key="test-o", _env_file=None)
    assert s_openai.resolve_provider() == "openai"
    assert s_openai.resolve_provider("mock") == "mock"


def test_detected_object_canonical_name():
    obj1 = DetectedObject(label="truck", color="blue", make_model="Ford F150")
    assert obj1.canonical_name() == "blue Ford F150 truck"

    obj2 = DetectedObject(label="truck", color="blue", make_model="pickup truck")
    assert obj2.canonical_name() == "blue pickup truck"


def test_packet_and_metrics_validation():
    pkt = FrameTelemetryPacket(
        run_id="run-1",
        frame_index=0,
        timestamp_sec=1.0,
        clock_time="00:01",
        zone="main_gate",
        simulated_description="Person standing near main gate",
    )
    assert pkt.zone == "main_gate"

    metrics = RunMetrics(run_id="run-1", scenario_name="test", pipeline_mode="hybrid")
    assert metrics.pipeline_mode == "hybrid"
