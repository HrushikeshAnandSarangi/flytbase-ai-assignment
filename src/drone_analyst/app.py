"""FastAPI web server, SSE live patrol stream, and dashboard static host."""

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import tempfile
from typing import Any
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from drone_analyst.benchmark import (
    evaluate_labeled_suite,
    run_three_mode_benchmark,
    sweep_gate_thresholds,
)
from drone_analyst.config import PipelineMode, Settings, get_settings
from drone_analyst.embeddings import EmbeddingService
from drone_analyst.graphs.patrol_graph import PatrolRunner
from drone_analyst.graphs.qa_graph import AnalystQAAgent
from drone_analyst.llm import AnalystLLMService
from drone_analyst.schemas import PatrolRunResult, QARequest, QAResponse, SearchFramesRequest
from drone_analyst.storage.qdrant_store import QdrantFrameIndex
from drone_analyst.storage.sqlite_store import SQLiteOpsStore
from drone_analyst.telemetry import (
    build_packets_from_custom,
    build_packets_from_scenario,
    list_builtin_scenarios,
)
from drone_analyst.video_ingest import (
    DEFAULT_REAL_CLIP_PATH,
    extract_video_packets,
    generate_sample_patrol_video,
)

STATIC_DIR = Path(__file__).parent / "static"


class ScenarioRunRequest(BaseModel):
    """Request payload for running a built-in or custom frame+telemetry scenario."""

    scenario_id: str = Field(default="standard_gate_and_garage")
    pipeline_mode: PipelineMode = Field(default="hybrid")
    provider_override: str | None = Field(default=None)
    custom_frames: list[dict[str, Any]] | None = Field(default=None)
    scenario_name: str | None = Field(default=None)


class AppServices:
    """Container holding shared runtime services."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.embedder = EmbeddingService(settings)
        self.qdrant = QdrantFrameIndex(settings, self.embedder)
        self.sqlite = SQLiteOpsStore(settings.sqlite_db_path)
        self.llm = AnalystLLMService(settings)
        self.qa = AnalystQAAgent(self.llm, self.qdrant, self.sqlite)

    def make_runner(self, provider_override: str | None = None, event_callback=None) -> PatrolRunner:
        llm = (
            AnalystLLMService(self.settings, provider_override=provider_override)
            if provider_override
            else self.llm
        )
        return PatrolRunner(self.settings, llm, self.qdrant, self.sqlite, event_callback=event_callback)

    def seed_initial_demo(self) -> None:
        """Populate one default hybrid patrol on startup if DB is empty (great for Render cold boots)."""
        if self.sqlite.list_runs(limit=1):
            latest = self.sqlite.list_runs(limit=1)[0]
            if not self.qdrant.search_frames(run_id=latest["run_id"], limit=1):
                run_obj = self.sqlite.get_run(latest["run_id"])
                if run_obj:
                    for entry in run_obj.logs:
                        if not entry.gated_out:
                            self.qdrant.upsert_frame(entry)
            return

        run_id = "demo-hybrid-01"
        packets = build_packets_from_scenario("standard_gate_and_garage", run_id=run_id)
        # Seed initial demo quickly without blocking Render startup port-binding on external LLM calls
        self.make_runner(provider_override="mock").run(
            packets, scenario_name="standard_gate_and_garage", pipeline_mode="hybrid"
        )


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        services = AppServices(settings)
        services.seed_initial_demo()
        application.state.services = services
        yield
        services.sqlite.close()

    app = FastAPI(
        title="FlytBase Drone Security Analyst Agent",
        version="0.6.0",
        lifespan=lifespan,
    )
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def get_services() -> AppServices:
        return app.state.services

    @app.get("/", include_in_schema=False)
    def serve_dashboard():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        svc = get_services()
        return {
            "status": "ok",
            "default_pipeline_mode": svc.settings.pipeline_mode,
            "llm_provider": svc.llm.provider,
            "qdrant_mode": "cloud" if svc.qdrant.is_cloud else "memory",
            "storage_mode": svc.qdrant.storage_mode,
            "langsmith_enabled": bool(svc.settings.langsmith_api_key and svc.settings.langsmith_tracing),
            "langsmith_project": svc.settings.langsmith_project,
        }

    @app.get("/api/scenarios")
    def api_scenarios() -> dict[str, Any]:
        return {"scenarios": list_builtin_scenarios()}

    @app.get("/api/runs")
    def api_list_runs(limit: int = 25) -> dict[str, Any]:
        return {"runs": get_services().sqlite.list_runs(limit=limit)}

    @app.get("/api/runs/{run_id}", response_model=PatrolRunResult)
    def api_get_run(run_id: str):
        res = get_services().sqlite.get_run(run_id)
        if res is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return res

    @app.post("/api/patrol/scenario", response_model=PatrolRunResult)
    def api_run_scenario(req: ScenarioRunRequest):
        svc = get_services()
        run_id = f"{req.pipeline_mode}-{uuid.uuid4().hex[:6]}"
        if req.custom_frames:
            packets = build_packets_from_custom(req.custom_frames, run_id=run_id)
            sname = req.scenario_name or "custom_telemetry_stream"
        else:
            try:
                packets = build_packets_from_scenario(req.scenario_id, run_id=run_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            sname = req.scenario_name or req.scenario_id

        runner = svc.make_runner(provider_override=req.provider_override)
        return runner.run(packets, scenario_name=sname, pipeline_mode=req.pipeline_mode)

    @app.post("/api/patrol/stream")
    async def api_stream_scenario(req: ScenarioRunRequest):
        """Stream live LangGraph frame & alert events via Server-Sent Events (SSE)."""
        svc = get_services()
        run_id = f"{req.pipeline_mode}-{uuid.uuid4().hex[:6]}"
        if req.custom_frames:
            packets = build_packets_from_custom(req.custom_frames, run_id=run_id)
            sname = req.scenario_name or "custom_telemetry_stream"
        else:
            try:
                packets = build_packets_from_scenario(req.scenario_id, run_id=run_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            sname = req.scenario_name or req.scenario_id

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def on_event(evt: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, evt)

        def execute_sync():
            try:
                runner = svc.make_runner(provider_override=req.provider_override, event_callback=on_event)
                result = runner.run(packets, scenario_name=sname, pipeline_mode=req.pipeline_mode)
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {"type": "run_result", "data": result.model_dump()},
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async def event_gen():
            worker = asyncio.create_task(asyncio.to_thread(execute_sync))
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield f"data: {json.dumps(item)}\n\n"
            finally:
                await worker

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.post("/api/patrol/video", response_model=PatrolRunResult)
    async def api_run_video(
        file: UploadFile | None = File(default=None),
        use_default_scene: bool = Form(default=False),
        use_synthetic_sample: bool = Form(default=False),
        pipeline_mode: PipelineMode = Form(default="hybrid"),
        sample_interval_sec: float = Form(default=1.1),
        zone: str = Form(default="plaza_intersection"),
        start_clock: str = Form(default="12:00"),
        provider_override: str | None = Form(default=None),
    ):
        """Process an uploaded MP4/MOV/AVI video or analyze the bundled Mixkit aerial clip (public/scene.mp4)."""
        svc = get_services()
        run_id = f"vid-{pipeline_mode}-{uuid.uuid4().hex[:6]}"

        with tempfile.TemporaryDirectory() as tmpdir:
            if file is not None:
                suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
                vid_path = Path(tmpdir) / f"upload{suffix}"
                vid_path.write_bytes(await file.read())
                sname = file.filename or "uploaded_video"
            elif (use_default_scene or not use_synthetic_sample) and DEFAULT_REAL_CLIP_PATH.exists():
                vid_path = DEFAULT_REAL_CLIP_PATH
                sname = "mixkit_aerial_scene"
            else:
                vid_path = generate_sample_patrol_video(Path(tmpdir) / "synthetic_patrol.mp4")
                sname = "synthetic_patrol_mp4"

            try:
                packets = extract_video_packets(
                    vid_path,
                    run_id=run_id,
                    sample_interval_sec=sample_interval_sec,
                    max_frames=20,
                    zone=zone,
                    start_clock=start_clock,
                    altitude_m=45.0 if sname == "mixkit_aerial_scene" else 16.0,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not packets:
            raise HTTPException(status_code=400, detail="No frames could be extracted from the video.")

        runner = svc.make_runner(provider_override=provider_override)
        return runner.run(packets, scenario_name=sname, pipeline_mode=pipeline_mode)

    @app.post("/api/frames/search")
    def api_search_frames(req: SearchFramesRequest) -> dict[str, Any]:
        svc = get_services()
        hits = svc.qdrant.search_frames(
            query=req.query,
            run_id=req.run_id,
            zone=req.zone or None,
            object_label=req.object_label or None,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            severity=req.severity,
            limit=req.limit,
        )
        return {"count": len(hits), "frames": hits}

    @app.post("/api/qa", response_model=QAResponse)
    def api_qa(req: QARequest):
        svc = get_services()
        return svc.qa.ask(req.question, run_id=req.run_id)

    @app.get("/api/comparison")
    def api_comparison(scenario_name: str | None = None) -> dict[str, Any]:
        svc = get_services()
        return {"comparisons": svc.sqlite.get_mode_comparison(scenario_name=scenario_name)}

    @app.post("/api/benchmark")
    def api_run_benchmark(scenario_id: str = "standard_gate_and_garage") -> dict[str, Any]:
        svc = get_services()
        try:
            return run_three_mode_benchmark(svc.make_runner(), scenario_id=scenario_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/evaluate")
    def api_evaluate_suite() -> dict[str, Any]:
        svc = get_services()
        return evaluate_labeled_suite(svc.settings, svc.llm, svc.qdrant, svc.sqlite)

    @app.post("/api/sweep-thresholds")
    def api_sweep_thresholds() -> dict[str, Any]:
        svc = get_services()
        return {"rows": sweep_gate_thresholds(svc.settings, svc.llm, svc.qdrant, svc.sqlite)}

    return app


app = create_app()
