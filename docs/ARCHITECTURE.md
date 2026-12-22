# System Architecture: Drone Security Analyst Agent

## 1. High-Level Overview
The prototype runs as a **single unified Python FastAPI service** optimized for **Render (512 MB RAM)**, combining:
* **LangChain** for multimodal VLM calls, Pydantic-validated structured outputs, embeddings, and `@tool` definitions.
* **LangGraph** for stateful patrol execution (`StateGraph` with conditional routing & cross-frame memory) and tool-calling Analyst Q&A.
* **Qdrant** (Qdrant Cloud Free Tier in production; `QdrantClient(":memory:")` in tests/local fallback) for hybrid semantic + payload-filtered frame indexing, entity re-identification, and neighbor-frame context retrieval.
* **SQLite** for relational event logs, deterministic rule audit trails, and run-to-run benchmark metrics.
* **LangSmith** for end-to-end trace waterfalls, node latencies, token accounting, and A/B mode evaluations.

```mermaid
flowchart TD
    IN["Input: Video Upload (OpenCV Keyframes) OR Simulated Frame+Telemetry Stream"] --> Q["Async Patrol Queue + SSE Stream"]
    Q --> MODE{"pipeline_mode Flag<br/>(hybrid | arch2 | arch3)"}

    MODE -->|"hybrid / arch2"| REFLEX["Path A: Fast Reflex Gate<br/>• Telemetry curfew & geofence check<br/>• OpenCV frame-delta / heartbeat gate"]
    MODE -->|"arch3 (bypass gate)"| VLM

    REFLEX -->|"Static / Safe Frame"| DROP["Skip VLM & Log Heartbeat Metric"]
    REFLEX -->|"Motion / Telemetry Trigger"| VLM["LangChain VLM Node<br/>(Structured Objects + Caption)"]

    VLM --> REID["Temporal Memory & Qdrant Re-ID Node<br/>• Repeat vehicle/person lookup<br/>• Zone dwell-time accumulation"]
    REID --> POLICY["Policy & Alert Router Node<br/>• Deterministic rules + contextual risk"]

    POLICY -->|"No Alert"| INDEX
    POLICY -->|"Candidate Alert + arch2"| RAISE["Emit Alert + AI Recommendation"]
    POLICY -->|"Candidate Alert + hybrid / arch3"| CRITIC["Critic / Verifier Node<br/>• Queries last N Qdrant frames in zone<br/>• Verifies multi-frame evidence"]

    CRITIC -->|"Confirmed"| RAISE
    CRITIC -->|"Weak / Single-Frame Noise"| SUPPRESS["Downgrade to WATCH / Suppress Alert"]

    RAISE --> INDEX["Dual Index Writer<br/>• Qdrant (Vector + Payload)<br/>• SQLite (Event Logs + Metrics)"]
    SUPPRESS --> INDEX
    INDEX --> SUMMARY["Patrol Summary Node<br/>(1-Sentence AI Summary + Run Metrics)"]

    INDEX --> QA["LangGraph Analyst Q&A Agent (@tools)<br/>• query_by_time / query_by_object<br/>• semantic_search / get_alerts"]
```

---

## 2. How the `pipeline_mode` Flag Switches Architectures
Instead of duplicating codebases, all three architectures execute over **one parameterized LangGraph topology** controlled by `PipelineConfig(mode="hybrid" | "arch2" | "arch3")`:

| Mode | `use_reflex_gate` | `critic_policy` | Graph Path Executed |
| :--- | :---: | :---: | :--- |
| **`hybrid`** *(Default)* | `True` | `"on_alert"` | `Reflex Gate` → (if triggered) `VLM` → `Qdrant Re-ID` → `Policy` → (if alert) `Critic` → `Index` |
| **`arch2`** | `True` | `"never"` | `Reflex Gate` → (if triggered) `VLM` → `Qdrant Re-ID` → `Policy` → `Index` |
| **`arch3`** | `False` | `"always"` | `Perception (VLM)` → `Qdrant Re-ID` → `Policy` → `Critic` (every frame) → `Index` |

*Note on `arch3`:* Even when no candidate alert is drafted by `Policy`, `critic_policy="always"` runs a verification pass over `Perception + Policy` to double-check missed hazards or false negatives, cleanly demonstrating the accuracy-vs-cost trade-off against `arch2` and `hybrid`.

---

## 3. Core Data Schemas (Pydantic)
* **`FrameTelemetryPacket`**: `run_id`, `frame_index`, `timestamp_sec`, `clock_time` (`"00:01"`), `zone` (`"main_gate"`, `"garage"`, `"perimeter"`), `lat`, `lon`, `altitude_m`, `image_b64` (optional), `simulated_description` (optional).
* **`VisionObservation`**: `objects` (`list[DetectedObject]` with `label`, `color`, `attributes`), `activity`, `caption`, `confidence`, `risk_cues`.
* **`AlertDecision`**: `alert_id`, `severity` (`INFO` | `WATCH` | `CRITICAL`), `rule_triggered`, `message` (e.g., `"Person loitering at main gate, 00:01."`), `recommendation`, `critic_status` (`SKIPPED` | `CONFIRMED` | `SUPPRESSED`), `critic_rationale`.
* **`RunMetrics`**: `run_id`, `pipeline_mode`, `total_frames`, `frames_gated_out`, `vlm_calls`, `critic_calls`, `total_tokens`, `avg_latency_ms`, `total_duration_ms`, `alerts_confirmed`, `alerts_suppressed`.

---

## 4. Dual Storage Design (Render 512 MB Safe)

### Qdrant Engine (`drone_frames` collection)
* **Vector:** Semantic embedding of `"{zone} | {clock_time} | {caption} | {objects}"` (via `GoogleGenerativeAIEmbeddings`, with deterministic lightweight fallback vector in offline/test mode).
* **Indexed Payloads:** `run_id`, `frame_index`, `timestamp_sec`, `clock_time`, `zone`, `object_labels`, `entities`, `severity`, `critic_status`, `caption`.
* **Three Roles in One Engine:**
  1. **Frame-by-Frame Hybrid Search:** Combine semantic vector search with payload filters (`zone`, `timestamp_sec` range, `object_labels`).
  2. **Entity Re-Identification:** Filtered similarity lookup (`run_id` + `same_day` + `object_type`) catches repeat visits even when VLM phrasing shifts (`"blue Ford F150"` vs. `"dark blue pickup truck"`).
  3. **Critic Temporal Context:** Retrieves the trailing $K$ frames in the same `zone` so the Critic checks continuity before confirming an alert.

### SQLite (`data/drone_ops.db`)
* Stores structured relational tables (`patrol_runs`, `frame_logs`, `alerts`, `run_metrics`, `entity_sightings`) for exact time-series aggregation, SQLite auditability, and side-by-side benchmark comparisons across `hybrid`, `arch2`, and `arch3`.

---

## 5. Scalability & Production Path (Report Reference)
* **Edge vs. Cloud Split:** In production, the Fast Reflex Gate (`Path A`) runs directly on the drone dock / Jetson edge node; only motion/anomaly keyframes travel over LTE/5G to the cloud LangGraph cluster.
* **Collection Partitioning:** Qdrant shards by `property_id` / `tenant_id` with payload indexes on `timestamp_sec` and `zone` + TTL archival policies.
* **Render Free-Tier Fit:** Keeping vector search in Qdrant Cloud and vision/LLM inference on external APIs limits container RAM to ~140–180 MB (comfortably under Render's 512 MB cap).
