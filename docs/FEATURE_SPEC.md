# Feature Specification: Drone Security Analyst Agent

## 1. Value Proposition (For a Property Owner)
A docked autonomous security drone generates hours of video and continuous telemetry every day, far too much for a human to review manually. **The Drone Security Analyst Agent** transforms raw drone video frames and telemetry into a **24/7 autonomous security analyst** that:
* **Detects threats in real time** (e.g., someone loitering near the main gate at midnight) and immediately provides actionable recommendations.
* **Remembers activity across the entire patrol and day** (e.g., recognizing that a *"blue Ford F150 entered twice today"*).
* **Makes visual history instantly searchable** so a property owner can query past frames by time, zone, object, or natural language without scrubbing through video.

---

## 2. Key Requirements

### Requirement 1: Multimodal Telemetry & Video Frame Ingestion
* Ingest paired drone telemetry (`timestamp`, `zone`, `latitude`, `longitude`, `altitude_m`, `drone_status`) and video frames (from **real video files** via OpenCV keyframe sampling or **simulated frame+telemetry scenarios**).
* Extract structured observations per analyzed frame: detected objects (type, color, make/model when visible), activity description, zone context, and natural-language caption.
* Example log output: `"Blue Ford F150 spotted at garage, 12:00."`

### Requirement 2: Stateful Temporal Reasoning, Alerting & Recommendations
* Maintain cross-frame and cross-session memory across the entire patrol:
  * **Repeat entity tracking:** Detect recurring vehicles/persons across timestamps (e.g., *"blue Ford F150 entered twice today"*).
  * **Dwell / loitering tracking:** Track consecutive presence of people in sensitive zones during curfew hours.
* Raise real-time security and safety alerts using deterministic telemetry/curfew rules combined with contextual agent verification and actionable recommendations.
* Example alert output: `"Person loitering at main gate, 00:01."`
* Generate a **one-sentence AI summary** at the end of each patrol session.

### Requirement 3: Frame-by-Frame Hybrid Indexing & Analyst Q&A
* Index every analyzed frame in **Qdrant** (semantic embedding + structured payload metadata) alongside **SQLite** (relational audit logs and run metrics).
* Support fast, grounded queries by:
  * **Time window** (e.g., `00:00` to `01:00`)
  * **Object / entity / zone** (e.g., `"show all truck events"`, `zone="main_gate"`)
  * **Semantic natural language** (e.g., `"delivery vehicle near garage"`)
* Provide a **Follow-up Q&A Agent** backed by tool-calling over the frame index (e.g., *"What objects were in the video?"*, *"Which alerts were suppressed vs. confirmed?"*).

---

## 3. Configurable Pipeline Modes (`pipeline_mode` Flag)
To empirically measure latency, token cost, and alert precision trade-offs, the system exposes a `pipeline_mode` flag via configuration/CLI/API and UI toggle:

| Mode Flag | Pipeline Behavior | Purpose |
| :--- | :--- | :--- |
| `hybrid` *(Default)* | **Arch 2 Fast Reflex Gate + Deep LangGraph + Qdrant Re-ID + Conditional Critic** (Critic runs *only* when a candidate alert is raised). | Best production balance: minimal tokens on routine frames, high precision on alerts. |
| `arch2` | **Dual-Path Reflex + Deep LangGraph + Qdrant Re-ID** (No Critic verification). | Lowest latency & token overhead; baseline for measuring false-positive rate without a Critic. |
| `arch3` | **Full Multi-Agent Critic Pipeline** (Reflex gate bypassed; Perception → Correlation → Policy → Critic runs on *every* frame). | Maximum scrutiny baseline for measuring token/latency cost vs. accuracy gains. |

---

## 4. Benchmark Metrics Captured Per Run
Every patrol run records standardized telemetry & quality metrics to compare `hybrid`, `arch2`, and `arch3` side-by-side:
* `total_frames` vs. `frames_gated_out` (noise reduction %)
* `vlm_calls` and `critic_calls`
* `total_tokens` & `estimated_cost_usd`
* `avg_frame_latency_ms` & `total_run_ms`
* `alerts_candidate`, `alerts_confirmed`, `alerts_suppressed_by_critic`
* On labeled benchmark scenarios: `precision`, `recall`, `false_positive_rate`, and `true_positive_rate`
