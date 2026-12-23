# Changelog

All notable changes to the **FlytBase Drone Security Analyst Agent** project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.16.2] - 2026-12-23
### Added
- Added dedicated **Assumptions**, **Tool Choices**, **Testing & Validation**, and **Limitations of the Current Architecture** sections to `REPORT.md`.

## [0.16.1] - 2026-12-23
### Updated
- Rewrote `REPORT.md` to incorporate all review improvements: full architecture names only, zero internal references, upfront key findings, post-fix cross-vehicle Re-ID recovery verification, real 20-frame Mixkit object accuracy & hallucination metrics, statistical variance disclosure, concrete daily/worker scalability math, candid AI-assisted process notes, screenshot placeholders, and compact Appendix.
- Updated `BENCHMARKS.md` with the Mixkit `public/scene.mp4` live evaluation numbers, cross-vehicle Re-ID recovery result, and offline baseline clarification.

## [0.16.0] - 2026-12-23
### Added
- Added `DetectedObject.bbox` (`[ymin, xmin, ymax, xmax]` 0..1000) extraction in `src/drone_analyst/llm.py` and `annotate_frame_bboxes` (with OpenCV contour fallback) in `src/drone_analyst/video_ingest.py`.
- Attached `annotated_image_b64` onto `AlertEvent` and `FrameLogEntry` across `PatrolRunner` and `SQLiteOpsStore`, and updated the Ops Dashboard (`index.html`, `app.js`) to render bounding-boxed alerted frames inside Alert Cards, in an interactive Visual Evidence gallery with lightbox zoom, and via a 1-click **Night Patrol Mixkit (00:01 Alerts)** preset.
- Added unit tests for bounding-box rendering and alerted-frame persistence in `tests/test_video_and_qa.py`.

### Fixed
- Added `timeout=35.0, max_retries=2` to `ChatGoogleGenerativeAI` and `ChatOpenAI` in `src/drone_analyst/llm.py` to prevent hung HTTPS sockets.
- Redacted `image_b64` from LangSmith `@traceable` inputs (`vlm_analyze_frame`, `run_patrol_pipeline`) so traces stay lightweight and avoid multipart upload timeouts.

## [0.15.1] - 2026-12-23
### Fixed
- Stripped raw `image_b64` blobs from `PatrolState["packets"]` in `src/drone_analyst/graphs/patrol_graph.py` (re-attaching them only in `vision_analyze`), preventing multi-megabyte LangSmith trace bloat and timeouts on 20-frame video runs.
- Increased Qdrant Cloud client timeout (`30.0s`) and added 3-attempt upsert retry in `src/drone_analyst/storage/qdrant_store.py`.

## [0.15.0] - 2026-12-23
### Added
- Integrated the real overhead Mixkit aerial clip `public/scene.mp4` (`1280x720`, `22.65s`) as the default video asset in `src/drone_analyst/video_ingest.py`, `src/drone_analyst/app.py`, `Dockerfile`, and the Ops Dashboard UI.
- Added 20-frame hand-labeled Mixkit object-label accuracy (`vehicle_detection_rate`, `person_detection_rate`, `object_label_accuracy`) and out-of-taxonomy `hallucinated_objects` scoring to `evaluate_labeled_suite` in `src/drone_analyst/benchmark.py`.

### Fixed
- Expanded vehicle Re-ID matching in `src/drone_analyst/storage/qdrant_store.py`, `src/drone_analyst/graphs/patrol_graph.py`, and `src/drone_analyst/rules.py` to match across all vehicle labels (`truck`, `pickup`, `van`, `car`, `suv`, `sedan`, `vehicle`) instead of strict single-label equality.

## [0.14.0] - 2026-12-23
### Added
- Created standalone engineering report `REPORT.md` following all FlytBase assignment requirements, using full architecture names, metric-wise live and offline trade-offs, testing results, AI-tooling process, and scalability roadmap.

## [0.13.0] - 2026-12-23
### Added
- Created `BENCHMARKS.md` containing full live end-to-end (`gemini-3.5-flash-lite` + `models/gemini-embedding-001` + Qdrant Cloud + LangSmith) and offline deterministic accuracy, latency, cost, per-scenario, and gate threshold-sweep metrics.

### Updated
- Updated `docs/DECISIONS_AND_TRADEOFFS.md` (Section 6) and `README.md` with live E2E benchmark numbers and link to `BENCHMARKS.md`.

## [0.12.2] - 2026-12-23
### Fixed
- Tuned Qdrant entity Re-ID similarity threshold (`0.72` -> `0.62`) in `src/drone_analyst/graphs/patrol_graph.py` based on live `gemini-embedding-001` cosine measurements (`~0.69`), ensuring cross-phrasing vehicle re-identification merges reliably.
- Increased contrast and scale of simulated objects in `generate_sample_patrol_video` (`src/drone_analyst/video_ingest.py`) so OpenCV motion delta cleanly triggers Path A Reflex Gate during live multimodal VLM demos.

## [0.12.1] - 2026-12-23
### Fixed
- Updated default Gemini models in `src/drone_analyst/config.py` to live-verified `gemini-3.5-flash-lite` and `models/gemini-embedding-001` (replacing retired `gemini-2.0-flash` and `models/text-embedding-004`).
- Updated `EmbeddingService` to use `3072` dimensions for `models/gemini-embedding-001` so Qdrant Cloud collection creation matches live embedding vectors.
- Added `extract_text_content` in `src/drone_analyst/llm.py` (used by `summarize_patrol` and `AnalystQAAgent`) to normalize Gemini 3.x list content blocks cleanly into plain text.
- Configured startup demo seeding in `src/drone_analyst/app.py` to use fast deterministic seeding so Render `/health` port-binding never blocks on startup.

## [0.12.0] - 2026-12-23
### Added
- Added 5 ground-truth labeled scenarios (`stationary_midnight_loiterer`, `truck_entering_twice`, `daytime_delivery_negative_control`, `telemetry_safety_emergencies`, `single_frame_shadow_trap`) in `src/drone_analyst/telemetry.py`.
- Implemented `evaluate_labeled_suite` (Precision, Recall, FP Rate, Alert Latency, Qdrant `Recall@5`, Tokens/Cost across 6 scenarios including a synthetic real MP4 clip) and `sweep_gate_thresholds` in `src/drone_analyst/benchmark.py`.
- Added `/api/health` (`storage_mode` reporting), `POST /api/evaluate`, and `POST /api/sweep-thresholds` in `src/drone_analyst/app.py`, plus Qdrant Cloud-to-`:memory:` degraded fallback in `qdrant_store.py`.
- Updated the Ops Dashboard (`index.html`, `app.js`) to display `SAFETY BYPASS` vs `VISUAL` alerts, alert latencies, `EntityVisitState` transitions, and the live 6-Scenario Evaluation & Gate Sweep panel.
- Added comprehensive tests in `tests/test_labeled_evaluation_suite.py`.

### Updated
- Recorded observed 6-scenario evaluation and threshold-sweep benchmarks in `docs/DECISIONS_AND_TRADEOFFS.md`.

## [0.11.0] - 2026-12-23
### Added
- Wired `telemetry_safety_check` node into `src/drone_analyst/graphs/patrol_graph.py` so `TELEMETRY_SAFETY` alerts fire immediately (<50ms) and bypass both Reflex Gate and Critic across all modes (`hybrid`, `arch2`, `arch3`).
- Implemented the `EntityVisitState` (`absent <-> present`, `ENTERED`/`EXITED`) state machine, Qdrant cross-visit Re-ID, and timestamp-based `dwell_sec` tracking in `PatrolRunner`.
- Extended `src/drone_analyst/storage/sqlite_store.py` to persist `entity_visits_json`, `alert_source`, and `alert_latency_ms` with safe schema migration.

## [0.10.0] - 2026-12-23
### Added
- Implemented `evaluate_telemetry_safety` in `src/drone_analyst/rules.py` covering `LOW_BATTERY`, `SIGNAL_LOSS`, `ALTITUDE_BREACH`, and `GEOFENCE_BREACH` (`TELEMETRY_SAFETY` alerts that bypass Critic & gate).
- Upgraded `evaluate_reflex_gate` to a State-Aware Reflex Gate sampling active-entity zones at `tracked_zone_sample_sec` (`3.0s`) even when `motion_score ~ 0`.
- Upgraded `evaluate_policy_rules` with timestamp-based dwell loitering (`dwell_sec >= loitering_dwell_threshold_sec`), repeat-entry vehicle triggers, and low-confidence shadow noise detection.
- Added unit tests in `tests/test_rules_safety_and_gate.py`.

## [0.9.0] - 2026-12-23
### Updated
- Updated `docs/ARCHITECTURE.md` with State-Aware Reflex Gate, Entity Visit State Machine (`absent <-> present`), Telemetry Safety Bypass (`TELEMETRY_SAFETY`), Evaluation & Gate Threshold Sweep design, and tightened scalability/reliability wording.
- Extended `src/drone_analyst/config.py` and `.env.example` with `tracked_zone_sample_sec`, `visit_absence_gap_sec`, `loitering_dwell_threshold_sec`, and telemetry safety thresholds (`low_battery_pct`, `min_signal_pct`, `min_altitude_m`, `max_altitude_m`, `max_geofence_radius_m`).
- Extended `src/drone_analyst/schemas.py` with `EntityVisitState`, `AlertSource`, telemetry safety fields on `FrameTelemetryPacket`, `alert_latency_ms`, and ground-truth evaluation fields on `RunMetrics`.

## [0.8.0] - 2026-12-23
### Added
- Added `render.yaml` Blueprint and `Dockerfile` configured for Render Free Tier (512 MB RAM) with `/health` check and environment variable specs.
- Added `docs/REPORT_OUTLINE_AND_VIDEO_SCRIPT.md` to guide final report authoring and the 5–8 minute voiced walkthrough.

### Updated
- Updated `README.md` with complete local quickstart, `pytest` / CLI benchmark commands, and Render deployment instructions.
- Updated `docs/DECISIONS_AND_TRADEOFFS.md` Section 4 with observed 3-mode benchmark results (`arch2` vs `arch3` vs `hybrid`).

## [0.7.0] - 2026-12-23
### Added
- Implemented `src/drone_analyst/benchmark.py` with `run_three_mode_benchmark`, Markdown trade-off formatter, and CLI flags (`--mode hybrid|arch2|arch3`, `--compare-all`).
- Added `POST /api/benchmark` endpoint in `src/drone_analyst/app.py`.
- Added comprehensive benchmark, Qdrant phrasing-drift Re-ID, curfew/reflex edge-case, and API error-handling tests in `tests/test_benchmark_and_edge_cases.py`.

## [0.6.0] - 2026-12-23
### Added
- Implemented `src/drone_analyst/app.py` with FastAPI endpoints (`/health`, `/api/scenarios`, `/api/runs`, `/api/patrol/scenario`, `/api/patrol/stream` SSE, `/api/patrol/video`, `/api/frames/search`, `/api/qa`, `/api/comparison`) and automatic startup demo seeding.
- Built the tactical dark-mode Operations Dashboard UI (`src/drone_analyst/static/index.html`, `src/drone_analyst/static/app.js`) with `pipeline_mode` switcher (`hybrid` | `arch2` | `arch3`), SSE live event feed, video/custom stream runner, Qdrant frame search, Analyst Q&A chat, and 3-mode comparison matrix.
- Added FastAPI integration tests in `tests/test_api.py`.

## [0.5.0] - 2026-12-23
### Added
- Implemented `src/drone_analyst/video_ingest.py` with OpenCV frame sampling, grayscale motion-delta scoring, JPEG base64 encoding, telemetry alignment, and synthetic patrol MP4 generator.
- Implemented `src/drone_analyst/graphs/qa_graph.py` providing the LangGraph tool-calling `AnalystQAAgent` grounded in Qdrant semantic/time tools and SQLite alert/summary tools.
- Added unit and integration tests in `tests/test_video_and_qa.py` covering MP4 ingestion, motion gating, and Q&A follow-ups.

## [0.4.0] - 2026-12-23
### Added
- Implemented `src/drone_analyst/telemetry.py` with 3 built-in benchmark patrol scenarios (`standard_gate_and_garage`, `midnight_intrusion_stress`, `false_positive_noise_test`) and custom frame+telemetry normalizers.
- Implemented `src/drone_analyst/rules.py` containing Path A Fast Reflex Gate and deterministic security/safety policy rules (`MIDNIGHT_LOITERING`, `CURFEW_PERSON_DETECTED`, `REPEAT_VEHICLE_ENTRY`, `DRONE_TELEMETRY_ANOMALY`, `PERIMETER_MOTION_CANDIDATE`).
- Implemented `src/drone_analyst/llm.py` with LangChain structured-output VLM/Critic/Summarizer calls, LangSmith `@traceable` hooks, and deterministic offline fallback.
- Implemented `src/drone_analyst/graphs/patrol_graph.py` with parameterized LangGraph `StateGraph` supporting `hybrid` (default), `arch2`, and `arch3` pipeline modes, Qdrant semantic entity Re-ID, Critic multi-frame verification, and SQLite/Qdrant indexing.
- Added integration tests in `tests/test_patrol_pipeline.py` verifying repeat truck logging, midnight loitering alerts, and `arch2` vs `arch3` vs `hybrid` metric trade-offs.

## [0.3.0] - 2026-12-23
### Added
- Implemented `src/drone_analyst/embeddings.py` supporting Gemini, OpenAI, and deterministic domain-aware offline embeddings.
- Implemented `src/drone_analyst/storage/sqlite_store.py` for relational patrol runs, frame logs, alerts, and multi-mode benchmark comparisons.
- Implemented `src/drone_analyst/storage/qdrant_store.py` for hybrid semantic + payload-filtered frame search, entity re-identification, and Critic neighbor-frame context retrieval (with automatic `:memory:` fallback when `QDRANT_URL` is unset).
- Added unit tests in `tests/test_storage.py`.

## [0.2.0] - 2026-12-23
### Added
- Scaffolded Python package (`pyproject.toml`, `requirements.txt`, `.env.example`, `.gitignore`, `README.md`).
- Implemented `src/drone_analyst/config.py` with `pipeline_mode` flags (`hybrid`, `arch2`, `arch3`), provider resolution, and LangSmith/Qdrant settings.
- Implemented `src/drone_analyst/schemas.py` defining core Pydantic models (`FrameTelemetryPacket`, `VisionObservation`, `CriticVerdict`, `AlertEvent`, `FrameLogEntry`, `RunMetrics`, `QARequest`, `QAResponse`).
- Added unit tests in `tests/test_schemas.py`.

## [0.1.0] - 2026-12-23
### Added
- Created `docs/FEATURE_SPEC.md` defining property-owner value proposition, 3 core requirements, expected output formats, and `pipeline_mode` flag semantics (`hybrid` default, `arch2`, `arch3`).
- Created `docs/ARCHITECTURE.md` detailing the unified FastAPI + LangChain + LangGraph + LangSmith + Qdrant + SQLite architecture, mode-flag graph routing, data schemas, and Render 512 MB memory design.
- Created `docs/DECISIONS_AND_TRADEOFFS.md` capturing architecture-wise, technology-wise, and phase-wise advantages, disadvantages, trade-offs, and benchmark metric definitions.
- Initialized `CHANGELOG.md` to track every feature, bugfix, and experiment across phases.
