"""Pydantic schemas shared across ingestion, LangGraph state, storage, and API."""

from typing import Literal
from pydantic import BaseModel, Field

PipelineMode = Literal["hybrid", "arch2", "arch3"]
AlertSeverity = Literal["INFO", "WATCH", "CRITICAL"]
AlertSource = Literal["TELEMETRY_SAFETY", "CONTEXTUAL_VISUAL"]
CriticStatus = Literal["SKIPPED", "CONFIRMED", "SUPPRESSED"]


class DetectedObject(BaseModel):
    """Structured object observation extracted from a frame."""

    label: str = Field(..., description="Primary object category, e.g., truck, person, car")
    color: str = Field(default="unknown", description="Dominant color if applicable")
    make_model: str = Field(default="", description="Vehicle make/model or person descriptor")
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    bbox: list[int] | None = Field(
        default=None,
        description="Optional normalized [ymin, xmin, ymax, xmax] bounding box on a 0..1000 scale",
    )

    def canonical_name(self) -> str:
        parts = [p for p in [self.color if self.color != "unknown" else "", self.make_model, self.label] if p]
        # Avoid duplicate label if make_model already ends with label
        if self.make_model and self.label.lower() in self.make_model.lower():
            parts = [p for p in [self.color if self.color != "unknown" else "", self.make_model] if p]
        return " ".join(parts).strip() or self.label


class FrameTelemetryPacket(BaseModel):
    """Aligned video frame and drone telemetry packet entering the pipeline."""

    run_id: str
    frame_index: int = Field(..., ge=0)
    timestamp_sec: float = Field(..., ge=0.0)
    clock_time: str = Field(..., description="HH:MM or HH:MM:SS property local time")
    zone: str = Field(default="perimeter", description="Property zone, e.g. main_gate, garage")
    latitude: float = Field(default=37.4220)
    longitude: float = Field(default=-122.0841)
    altitude_m: float = Field(default=18.0)
    drone_status: str = Field(default="PATROL")
    battery_pct: float = Field(default=95.0, ge=0.0, le=100.0)
    signal_strength_pct: float = Field(default=98.0, ge=0.0, le=100.0)
    link_lost: bool = Field(default=False)
    expected_zone: str | None = Field(default=None)
    image_b64: str | None = Field(default=None, description="Optional base64-encoded JPEG frame")
    simulated_description: str | None = Field(
        default=None, description="Optional simulated frame text description"
    )
    motion_score: float | None = Field(
        default=None, description="Normalized visual delta against previous frame (0..1)"
    )


class EntityVisitState(BaseModel):
    """Per-entity presence and visit-entry state across a patrol session."""

    entity_key: str
    status: Literal["present", "absent"] = "present"
    visit_count: int = Field(default=1, ge=0)
    first_seen_sec: float
    last_seen_sec: float
    last_zone: str
    events: list[Literal["ENTERED", "EXITED"]] = Field(default_factory=list)


class VisionObservation(BaseModel):
    """Structured VLM extraction output for a single frame."""

    objects: list[DetectedObject] = Field(default_factory=list)
    activity: str = Field(default="routine patrol scan")
    caption: str = Field(..., description="Meaningful natural-language description of the frame")
    risk_cues: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    tokens_used: int = Field(default=0, ge=0)


class CriticVerdict(BaseModel):
    """Critic/Verifier node judgment over multi-frame context."""

    confirmed: bool = Field(..., description="True if alert/hazard is backed by evidence")
    adjusted_severity: AlertSeverity = Field(default="WATCH")
    rationale: str = Field(..., description="Why the alert was confirmed, downgraded, or suppressed")
    tokens_used: int = Field(default=0, ge=0)


class AlertEvent(BaseModel):
    """Security or safety alert emitted or suppressed during patrol."""

    alert_id: str
    run_id: str
    frame_index: int
    clock_time: str
    zone: str
    severity: AlertSeverity
    alert_source: AlertSource = "CONTEXTUAL_VISUAL"
    rule_triggered: str
    message: str
    recommendation: str
    critic_status: CriticStatus = "SKIPPED"
    critic_rationale: str = ""
    alert_latency_ms: float = 0.0
    annotated_image_b64: str | None = Field(
        default=None, description="Optional base64 JPEG frame annotated with detection bounding boxes"
    )


class FrameLogEntry(BaseModel):
    """Indexed frame record stored in SQLite and Qdrant."""

    run_id: str
    frame_index: int
    timestamp_sec: float
    clock_time: str
    zone: str
    latitude: float
    longitude: float
    altitude_m: float
    gated_out: bool = False
    gate_reason: str = ""
    caption: str
    activity: str
    objects: list[DetectedObject] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    repeat_visit_notes: list[str] = Field(default_factory=list)
    severity: AlertSeverity = "INFO"
    log_line: str
    latency_ms: float = 0.0
    tokens_used: int = 0
    critic_status: CriticStatus = "SKIPPED"
    annotated_image_b64: str | None = Field(
        default=None, description="Optional base64 JPEG frame annotated with detection bounding boxes"
    )


class RunMetrics(BaseModel):
    """Operational and accuracy metrics for comparing hybrid vs arch2 vs arch3."""

    run_id: str
    scenario_name: str
    pipeline_mode: PipelineMode
    provider_used: str = "mock"
    total_frames: int = 0
    frames_gated_out: int = 0
    frames_analyzed: int = 0
    vlm_calls: int = 0
    critic_calls: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    avg_frame_latency_ms: float = 0.0
    total_run_ms: float = 0.0
    alerts_candidate: int = 0
    alerts_confirmed: int = 0
    alerts_suppressed_by_critic: int = 0
    precision: float | None = None
    recall: float | None = None
    false_positive_rate: float | None = None
    alert_latency_ms: float | None = None
    recall_at_k: float | None = None
    summary: str = ""
    langsmith_project: str = ""


class PatrolRunResult(BaseModel):
    """Complete result returned after executing a patrol session."""

    metrics: RunMetrics
    logs: list[FrameLogEntry] = Field(default_factory=list)
    alerts: list[AlertEvent] = Field(default_factory=list)
    summary: str = ""
    entity_counts: dict[str, int] = Field(default_factory=dict)
    entity_visits: dict[str, EntityVisitState] = Field(default_factory=dict)


class SearchFramesRequest(BaseModel):
    """Query parameters for searching indexed frames."""

    query: str = ""
    run_id: str | None = None
    zone: str | None = None
    object_label: str | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    severity: AlertSeverity | None = None
    limit: int = Field(default=15, ge=1, le=100)


class QARequest(BaseModel):
    """Follow-up question sent to the Analyst Q&A graph."""

    question: str
    run_id: str | None = None


class QAResponse(BaseModel):
    """Grounded answer with tool calls and cited frame timestamps."""

    question: str
    answer: str
    cited_frames: list[dict] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
