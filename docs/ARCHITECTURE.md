# System Architecture: Drone Security Analyst Agent

## 1. High-Level Overview
The prototype runs as a **single unified Python FastAPI service** optimized for **Render (512 MB RAM)**, combining:
* **LangChain** for multimodal VLM calls, Pydantic-validated structured outputs, embeddings, and `@tool` definitions.
* **LangGraph** for stateful patrol execution (`StateGraph` with conditional routing & cross-frame memory) and tool-calling Analyst Q&A.
* **Qdrant** (Qdrant Cloud Free Tier in production; `QdrantClient(":memory:")` in tests/local fallback) for hybrid semantic + payload-filtered frame indexing, entity re-identification, and neighbor-frame context retrieval.
* **SQLite** for relational event logs, deterministic rule audit trails, entity visit states, and run-to-run benchmark metrics.
* **LangSmith** for end-to-end trace waterfalls, node latencies, token accounting, and A/B mode evaluations.

```mermaid
flowchart TD
    IN["Input: Video Upload (OpenCV Keyframes) OR Simulated Frame+Telemetry Stream"] --> Q["In-Process Async Queue + SSE<br/>(Prototype; Prod: Redis Streams/Kafka)"]
    Q --> SAFETY["Deterministic Telemetry Safety Check<br/>• Battery <= 20% / Signal Loss<br/>• Altitude Breach / Off-Route Geofence"]

    SAFETY -->|"Safety Violation"| EMIT_SAFE["Immediate Safety Alert<br/>(Bypasses Critic & Gate)"]
    SAFETY -->|"Telemetry Nominal"| MODE{"pipeline_mode Flag<br/>(hybrid | arch2 | arch3)"}

    MODE -->|"hybrid / arch2"| REFLEX["Path A: State-Aware Reflex Gate<br/>• Motion delta >= threshold OR<br/>• Active entity in zone (fixed 3s sample) OR<br/>• 10s heartbeat"]
    MODE -->|"arch3 (bypass gate)"| VLM

    REFLEX -->|"Static & No Active Entity"| DROP["Skip VLM & Log Heartbeat"]
    REFLEX -->|"Triggered"| VLM["LangChain VLM Node<br/>(Structured Objects + Caption)"]

    VLM --> REID["Entity Visit & Temporal State Node<br/>• Qdrant Re-ID (entity matching)<br/>• State: absent <-> present (ENTERED/EXITED)<br/>• Dwell = last_seen_ts - first_seen_ts"]
    REID --> POLICY["Security Policy Router<br/>• Contextual rules (midnight loitering, repeat visit)"]

    POLICY -->|"No Alert"| INDEX
    POLICY -->|"Alert + arch2"| RAISE["Emit Security Alert + AI Recommendation"]
    POLICY -->|"Visual/Contextual Alert + hybrid/arch3"| CRITIC["Critic / Verifier Node<br/>• Queries trailing Qdrant frames in zone<br/>• Verifies multi-frame continuity"]

    CRITIC -->|"Confirmed"| RAISE
    CRITIC -->|"Single-Frame Noise"| SUPPRESS["Downgrade to WATCH / Suppress"]

    EMIT_SAFE --> INDEX["Dual Index Writer<br/>• Qdrant (Cloud + :memory: fallback)<br/>• SQLite (Logs, Visits, Metrics)"]
    RAISE --> INDEX
    SUPPRESS --> INDEX
    INDEX --> SUMMARY["Patrol Summary Node<br/>(1-Sentence Summary + Run Metrics)"]

    INDEX --> QA["LangGraph Analyst Q&A (@tools)<br/>• query_by_time / query_by_object<br/>• semantic_search / get_alerts"]

    EVAL["Evaluation & Benchmark Harness<br/>• Labeled Scenarios + Hand-Labeled Clip<br/>• Event & Alert P/R, Recall@k, Latency, Cost/Run"] -.->|"Sweeps hybrid vs arch2 vs arch3<br/>& Tunes Gate Thresholds"| MODE
```

---

## 2. How the `pipeline_mode` Flag Switches Architectures
Instead of duplicating codebases, all three architectures execute over **one parameterized LangGraph topology** controlled by `pipeline_mode="hybrid" | "arch2" | "arch3"`:

| Mode | `use_reflex_gate` | `critic_policy` | Graph Path Executed |
| :--- | :---: | :---: | :--- |
| **`hybrid`** *(Default)* | `True` | `"on_alert"` | `Telemetry Safety Check` → (if nominal) `State-Aware Reflex Gate` → `VLM` → `Entity Visit State & Qdrant Re-ID` → `Policy` → (if visual alert) `Critic` → `Index` |
| **`arch2`** | `True` | `"never"` | `Telemetry Safety Check` → (if nominal) `State-Aware Reflex Gate` → `VLM` → `Entity Visit State & Qdrant Re-ID` → `Policy` → `Index` |
| **`arch3`** | `False` | `"always"` | `Telemetry Safety Check` → (if nominal) `Perception (VLM)` → `Entity Visit State & Qdrant Re-ID` → `Policy` → `Critic` (every frame) → `Index` |

---

## 3. State-Aware Reflex Gate & Entity Visit State Machine

### A. State-Aware Reflex Gate (`Path A`)
* **Rule:** Drop a frame *only* if `motion_score < motion_delta_threshold` **AND** `zone` has **no** currently `present` person/vehicle **AND** `time_since_last_sample < frame_heartbeat_sec`.
* **Stationary Loiterer Fix:** If an entity is currently `present` in that zone, sampling continues at `tracked_zone_sample_sec` (`3.0s`) even when `motion_score ≈ 0`, and dwell duration is computed strictly from timestamps:
  $$\text{dwell\_sec} = \text{packet.timestamp\_sec} - \text{track.first\_seen\_sec}$$
  When `dwell_sec >= loitering_dwell_threshold_sec` (`10.0s`) during curfew hours, a `MIDNIGHT_LOITERING` alert fires even for a completely stationary person.

### B. Entity Visit State Machine (`absent <-> present`)
* Each tracked entity maintains an `EntityVisitState` (`status`: `"present"` | `"absent"`, `visit_count`, `first_seen_sec`, `last_seen_sec`, `last_zone`, `events`: `ENTERED` / `EXITED`).
* `absent -> present` (or when `packet.timestamp_sec - last_seen_sec > visit_absence_gap_sec`) increments `visit_count` and logs `"Blue Ford F150 entered garage, 12:00."`
* `present -> absent` (when unseen beyond `visit_absence_gap_sec` during empty/other-zone scans) records an `EXITED` transition so a subsequent return triggers visit `#2` (`"entered twice today"`).

### C. Telemetry Safety Rules & Critic Bypass Policy
* Deterministic safety checks run on **every** telemetry packet prior to gating or VLM analysis:
  * `battery_pct <= 20.0` (`LOW_BATTERY`)
  * `link_lost or signal_strength_pct < 25.0` (`SIGNAL_LOSS`)
  * `altitude_m < 2.0 or altitude_m > 120.0` during `PATROL` (`ALTITUDE_BREACH`)
  * `off_route` / geofence radius > `250.0m` or `zone != expected_zone` (`GEOFENCE_BREACH`)
* Alerts carry `alert_source`: `"TELEMETRY_SAFETY"` vs. `"CONTEXTUAL_VISUAL"`.
* `TELEMETRY_SAFETY` alerts **always bypass the Critic** (`critic_status="SKIPPED"`) and emit immediately with `<50ms` latency even in `hybrid` and `arch3` modes.

---

## 4. Core Data Schemas (Pydantic)
* **`FrameTelemetryPacket`**: `run_id`, `frame_index`, `timestamp_sec`, `clock_time`, `zone`, `latitude`, `longitude`, `altitude_m`, `drone_status`, `battery_pct`, `signal_strength_pct`, `link_lost`, `expected_zone`, `image_b64`, `simulated_description`, `motion_score`.
* **`EntityVisitState`**: `entity_key`, `status` (`present` | `absent`), `visit_count`, `first_seen_sec`, `last_seen_sec`, `last_zone`, `events` (`ENTERED` | `EXITED`).
* **`VisionObservation`**: `objects` (`list[DetectedObject]`), `activity`, `caption`, `confidence`, `risk_cues`, `tokens_used`.
* **`AlertEvent`**: `alert_id`, `severity` (`INFO` | `WATCH` | `CRITICAL`), `alert_source` (`TELEMETRY_SAFETY` | `CONTEXTUAL_VISUAL`), `rule_triggered`, `message`, `recommendation`, `critic_status` (`SKIPPED` | `CONFIRMED` | `SUPPRESSED`), `critic_rationale`, `alert_latency_ms`.
* **`RunMetrics`**: `run_id`, `pipeline_mode`, `total_frames`, `frames_gated_out`, `vlm_calls`, `critic_calls`, `total_tokens`, `avg_frame_latency_ms`, `total_run_ms`, `alerts_confirmed`, `alerts_suppressed_by_critic`, plus optional labeled eval metrics (`precision`, `recall`, `false_positive_rate`, `alert_latency_ms`, `recall_at_k`).

---

## 5. Dual Storage Design (Render 512 MB Safe)

### Qdrant Engine (`drone_frames_{dim}` collection)
* **Vector:** Semantic embedding of `"{zone} | {clock_time} | {caption} | {objects}"` (via `GoogleGenerativeAIEmbeddings`, with deterministic domain-aware fallback vector in offline/test mode).
* **Indexed Payloads:** `run_id`, `frame_index`, `timestamp_sec`, `clock_time`, `zone`, `object_labels`, `entities`, `severity`, `critic_status`, `caption`.
* **Degraded Mode Resilience:** `/health` and the dashboard header surface active `qdrant_mode` (`cloud` vs. `memory` fallback) and `llm_provider`. On startup, demo patrols seed automatically into `:memory:` if Qdrant Cloud is unconfigured or unreachable.

### SQLite (`data/drone_ops.db`)
* Stores relational tables (`patrol_runs`, `frame_logs`, `alerts`, `entity_visits`, `run_metrics`) for auditability, exact visit-state persistence, and side-by-side mode benchmarks.

---

## 6. Evaluation, Threshold Tuning & Production Scalability

### Evaluation & Threshold Tuning
* A labeled evaluation harness sweeps **6 ground-truth scenarios** (stationary midnight loiterer, truck entering twice, daytime delivery negative control, telemetry safety emergencies, single-frame shadow trap, and a hand-labeled synthetic real MP4 clip) across `hybrid`, `arch2`, and `arch3`.
* Computes **Alert Precision / Recall / FP Rate**, **Alert Detection Latency (ms)**, **Qdrant Search `Recall@k`**, and **Tokens/Cost per Run**.
* Includes a **Gate Threshold Sweep** (`motion_delta_threshold`, `tracked_zone_sample_sec`, `frame_heartbeat_sec`) on the labeled clip to measure `frames_gated_out %` vs. `alerts_missed %` empirically rather than guessing defaults.

### Production Scalability & Reliability Notes
* **Queueing:** `asyncio.Queue` in this prototype provides single-node async streaming; production scales via per-dock topics in **Redis Streams / Kafka** feeding stateless VLM worker pools, with Critic and Summary decoupled as downstream async consumers.
* **Raw Video Retention:** Hot storage (Qdrant + SQLite) keeps only keyframes, metadata, and embeddings; raw video segments archive to object storage (S3/GCS) with lifecycle TTL policies.
* **Edge Intent (Untested):** Moving Path A (`State-Aware Reflex Gate` + `Telemetry Safety Check`) onto a **Jetson / drone dock** is an *untested architectural design intent* for production LTE/5G bandwidth savings, not executed on edge hardware in this prototype.
