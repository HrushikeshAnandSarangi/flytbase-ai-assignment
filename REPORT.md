# Drone Security Analyst Agent — Engineering Report

**Role:** Agentic AI Engineer — Hiring Assignment  
**System:** Autonomous Docked-Drone Security & Telemetry Analyst  

---

## 1. Executive Summary & Feature Specification

### Value to a Property Owner
A docked security drone patrolling a fixed property every day generates continuous telemetry and hours of video footage—far too much for a property owner or security operator to review manually. The **Drone Security Analyst Agent** turns raw drone video frames and flight telemetry into an always-on autonomous security analyst that:
1. **Raises immediate, verified alerts** with actionable recommendations when genuine threats or hardware safety emergencies occur (such as a person loitering near the main gate at midnight or a sudden battery/altitude drop).
2. **Maintains temporal memory across the entire patrol**, correlating events across hours and property zones (such as recognizing that a blue Ford F-150 entered twice in one day, even when described slightly differently across sightings).
3. **Indexes every analyzed frame** in a searchable multimodal store so an owner can instantly query past events by time window, zone, object type, or natural language—and ask follow-up questions in plain English.

### Core Requirements
1. **Multimodal Telemetry & Video Frame Ingestion:** Align incoming drone telemetry (timestamp, zone, GPS coordinates, altitude, battery, signal strength) with video frames from either uploaded/recorded video streams or simulated text-and-telemetry feeds, extracting structured objects, activities, and natural-language captions.
2. **Stateful Temporal Reasoning, Safety Bypass & Alerting:** Track entity presence (`ENTERED` / `EXITED` visit state) and timestamp-based dwell durations across frames, enforce deterministic flight-safety rules with zero verification lag, and verify ambiguous visual alerts before notifying operators.
3. **Frame-by-Frame Hybrid Indexing & Conversational Q&A:** Store frame embeddings alongside structured metadata so operators can run exact time/zone/object filters, semantic queries, and tool-grounded follow-up Q&A—topped with a one-sentence patrol summary and live Operations Dashboard.

---

## 2. Approach, System Architecture & Design

### Design Philosophy
A naive drone-monitoring agent sends every captured video frame straight to a Vision-Language Model (VLM). At scale, that wastes tokens on empty static perimeter views, misses stationary loiterers if a naive motion gate drops still frames, and introduces single-frame false positives (headlight glare, tree shadows, stray animals).

To solve all three constraints while staying within a lightweight **512 MB** cloud deployment footprint, the system combines:
* **Deterministic Telemetry Safety Bypass:** Hardware and flight-corridor checks (low battery, signal/link loss, altitude breach, geofence drift) evaluate on every incoming packet before any gating or vision model runs, emitting immediate `CRITICAL` safety alerts without waiting for visual verification.
* **State-Aware Reflex Gate:** Drops static low-motion frames *only* when no entity is currently tracked as present in that zone and the periodic heartbeat window has not elapsed. Once a person or vehicle is present in a zone, the gate enforces fixed 3-second sampling even when pixel motion drops near zero—catching stationary midnight loiterers via timestamp dwell (`last_seen_timestamp - first_seen_timestamp`).
* **Entity Visit State Machine & Semantic Re-Identification:** Tracks each detected object across `absent` and `present` states (`ENTERED` / `EXITED`) and queries a vector store for prior same-day sightings so phrasing drift (e.g., `"blue Ford F150 truck"` at `09:15` vs. `"dark blue pickup truck"` at `14:30`) resolves to the same returning vehicle.
* **Conditional Critic Verification:** Evaluates candidate visual alerts against trailing frames in the same zone to suppress one-frame lighting or wildlife noise while skipping redundant checks on routine clear frames.

### System Architecture Flowchart

```mermaid
flowchart TD
    IN["Input: Video Upload (OpenCV Keyframes) OR Simulated Frame + Telemetry Stream"] --> Q["Async Patrol Queue + Server-Sent Events Stream"]
    Q --> SAFETY["Deterministic Telemetry Safety Check<br/>• Battery <= 20% / Signal Loss<br/>• Altitude Breach / Off-Route Geofence"]

    SAFETY -->|"Safety Violation"| EMIT_SAFE["Immediate Safety Alert<br/>(Bypasses Reflex Gate & Critic)"]
    SAFETY -->|"Telemetry Nominal"| MODE{"Selected Pipeline Architecture"}

    MODE -->|"Dual-Path Reflex Modes"| REFLEX["Path A: State-Aware Reflex Gate<br/>• Motion delta >= threshold OR<br/>• Active entity in zone (3s sample) OR<br/>• 10s heartbeat"]
    MODE -->|"Multi-Agent Critic-Verified Pipeline"| VLM

    REFLEX -->|"Static & No Active Entity"| DROP["Skip VLM & Log Heartbeat"]
    REFLEX -->|"Triggered"| VLM["Vision-Language Analyzer<br/>(Structured Objects, Activity, Caption)"]

    VLM --> REID["Entity Visit State & Vector Re-ID<br/>• Absent <-> Present (ENTERED / EXITED)<br/>• Dwell = last_seen - first_seen"]
    REID --> POLICY["Contextual Security Policy Router<br/>• Midnight loitering, repeat vehicle entry"]

    POLICY -->|"No Alert"| INDEX
    POLICY -->|"Event-Driven Dual-Path Reflex Pipeline"| RAISE["Emit Alert + AI Recommendation"]
    POLICY -->|"Conditional / Full Critic Modes"| CRITIC["Critic / Verifier Agent<br/>• Retrieves trailing zone frames<br/>• Confirms continuity or suppresses noise"]

    CRITIC -->|"Confirmed"| RAISE
    CRITIC -->|"Single-Frame Noise"| SUPPRESS["Suppress / Downgrade False Positive"]

    EMIT_SAFE --> INDEX["Dual Storage Indexer<br/>• Qdrant Vector + Payload Index<br/>• SQLite Relational Logs & Metrics"]
    RAISE --> INDEX
    SUPPRESS --> INDEX
    INDEX --> SUMMARY["One-Sentence Patrol Summarizer"]

    INDEX --> QA["Tool-Calling Analyst Q&A Agent<br/>• Time-range, object, semantic & alert tools"]
```

---

## 3. Architectural Options & Metric-Wise Trade-Offs

Rather than committing blindly to one pipeline topology, the system implements **three selectable architectures** behind a runtime configuration switch so latency, token cost, gating savings, and alert accuracy could be measured side by side:

1. **Event-Driven Dual-Path Reflex Pipeline:** Uses the State-Aware Reflex Gate to filter static frames, extracts structured observations, tracks entity visits and dwell times, and emits policy alerts directly without Critic verification.
2. **Multi-Agent Critic-Verified Pipeline:** Bypasses the Reflex Gate entirely and runs Perception, Temporal Correlation, Policy, and Critic Verification on every single frame to maximize scrutiny.
3. **Dual-Path Reflex with Conditional Critic Pipeline *(Default)*:** Combines the State-Aware Reflex Gate for routine/static efficiency with the Critic Verifier invoked *only* when a candidate visual alert triggers.

### Qualitative Trade-Offs Across the Three Architectures

| Dimension | Event-Driven Dual-Path Reflex Pipeline | Multi-Agent Critic-Verified Pipeline | Dual-Path Reflex with Conditional Critic Pipeline *(Default)* |
| :--- | :--- | :--- | :--- |
| **Core Mechanism** | State-Aware Reflex Gate + Single-pass VLM + Rules | No Reflex Gate; Perception + Critic on every frame | State-Aware Reflex Gate + Critic on candidate visual alerts only |
| **Advantages** | Lowest token usage and lowest visual alert latency; filters static background frames aggressively. | Highest per-frame scrutiny; suppresses single-frame VLM hallucinations and checks routine frames for missed risks. | Matches full-critic precision while keeping routine-frame token overhead near the dual-path reflex baseline. |
| **Disadvantages** | Emits unverified false positives on ambiguous single-frame lighting/shadow anomalies. | Highest token consumption, highest end-to-end latency, and redundant Critic calls on empty frames. | Slightly more conditional graph routing and requires tuning the Reflex Gate sensitivity thresholds. |

### Empirical Live End-to-End Comparison (6 Labeled Scenarios, 28 Frames/Mode)
*Measured live using Gemini 3.5 Flash Lite, Gemini Embedding 001 (3,072-dim), Qdrant Cloud, and LangSmith across five labeled scenarios (stationary midnight loiterer, truck entering twice, daytime delivery negative control, telemetry safety emergencies, single-frame shadow trap) plus a synthetic OpenCV video clip:*

| Metric | Event-Driven Dual-Path Reflex Pipeline | Multi-Agent Critic-Verified Pipeline | Dual-Path Reflex with Conditional Critic Pipeline *(Default)* |
| :--- | :---: | :---: | :---: |
| **Alert Precision** | 0.75 | **1.00** | **1.00** |
| **Alert Recall** | **1.00** | **1.00** | 0.667* |
| **False-Positive Rate** | 0.333 | **0.000** | **0.000** |
| **Qdrant Search Recall@5** | **1.00** | **1.00** | **1.00** |
| **Average Visual Alert Latency** | 3,430.97 ms | 8,418.46 ms | **2,204.51 ms** |
| **Telemetry Safety Alert Latency** | **2.57 ms** | **2.49 ms** | **2.58 ms** |
| **Frames Gated Out** | 6 / 28 (21.4%) | 0 / 28 (0.0%) | 6 / 28 (21.4%) |
| **VLM Calls** | 22 | 28 | 22 |
| **Critic Calls** | **0** | 28 | 12 |
| **Total Tokens Consumed** | **11,975** | 22,040 | 16,182 |
| **Estimated API Cost** | **\$0.001796** | \$0.003306 | \$0.002427 |

*\*Root-cause observation on Recall variance:* On the live stochastic run of the repeat-truck scenario, the Dual-Path Reflex with Conditional Critic Pipeline received a slightly different VLM object label (`"pickup"` vs. `"truck"`) on the returning frame, causing a strict `object_label` filter miss even though Qdrant search retrieval still scored `Recall@5 = 1.0`. In an isolated live verification run of the same scenario where the VLM emitted `"truck"`, semantic Re-ID merged both visits cleanly (`visit_count = 2`, `ENTERED -> EXITED -> ENTERED`).

### Empirical Live Comparison on Standard 24-Hour Property Patrol (9 Frames)

| Metric | Event-Driven Dual-Path Reflex Pipeline | Multi-Agent Critic-Verified Pipeline | Dual-Path Reflex with Conditional Critic Pipeline *(Default)* |
| :--- | :---: | :---: | :---: |
| **Frames Gated Out** | 2 / 9 | 0 / 9 | **2 / 9** |
| **VLM Calls / Critic Calls** | 7 / 0 | 9 / 9 | **7 / 4** |
| **Confirmed Alerts / Suppressed Noise** | 4 / 0 | 3 / 1 | **2 / 2** |
| **Total Tokens** | 2,164 | 4,878 | **3,360** *(31.1% fewer than full Critic)* |
| **Estimated Cost** | \$0.000325 | \$0.000732 | **\$0.000504** |
| **Total Patrol Run Latency** | 39,369.22 ms | 97,472.62 ms | **60,807.40 ms** *(37.6% faster than full Critic)* |
| **Average Alert Latency** | 2,072.45 ms | 7,280.30 ms | **4,254.65 ms** |

### Offline Deterministic Baseline (Reproducible Zero-Cost Suite, 28 Frames/Mode)
*Measured under deterministic structured extraction and in-memory Qdrant (`384`-dim domain-hashed vectors) for fast CI/regression checks:*

| Metric | Event-Driven Dual-Path Reflex Pipeline | Multi-Agent Critic-Verified Pipeline | Dual-Path Reflex with Conditional Critic Pipeline *(Default)* |
| :--- | :---: | :---: | :---: |
| **Precision / Recall / FP Rate** | 0.75 / 1.00 / 0.333 | 1.00 / 1.00 / 0.000 | **1.00 / 1.00 / 0.000** |
| **VLM Calls / Critic Calls / Gated** | 18 / 0 / 10 | 28 / 28 / 0 | **18 / 10 / 10** |
| **Total Tokens** | 2,578 | 7,212 | **4,048** *(43.9% fewer than full Critic)* |

### Gate Threshold Sensitivity Sweep (Live Hybrid Pipeline, 14 Frames)
Sweeping `(motion_delta_threshold, tracked_zone_sample_sec, frame_heartbeat_sec)` across the stationary midnight loiterer (8 frames) and the synthetic OpenCV clip (6 frames):

| `motion_delta_threshold` | `tracked_zone_sample_sec` | `frame_heartbeat_sec` | Frames Gated Out (%) | Alerts Missed (%) | Live VLM Calls |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.020` | `2.0s` | `5.0s` | 7.1% | 0.0% | 13 |
| **`0.045` *(Default)*** | **`3.0s`** | **`10.0s`** | **7.1%** | **0.0%** | **13** |
| `0.080` | `5.0s` | `15.0s` | **42.9%** | **0.0%** | **8** |

Because active-entity zones continue sampling at `tracked_zone_sample_sec` regardless of pixel motion, even the aggressive `0.080` motion threshold achieved **0.0% missed alerts** while cutting VLM calls from 13 down to 8 (**42.9% gated out**).

---

## 4. Assumptions & Tool Choices

### Key Assumptions
* **Drone & Property Model:** A single docked drone patrols named zones (`main_gate`, `garage`, `perimeter`) on a fixed property with curfew hours defined as `22:00`–`05:00` local time.
* **Dataset Strategy:** Because real 24-hour proprietary drone security footage was unavailable, evaluation combined realistic multi-zone simulated frame+telemetry streams (including negative controls, repeat visits, stationary loiterers, and telemetry failures) with a real OpenCV-generated MP4 video sequence decoded into JPEG frames and analyzed end-to-end by a multimodal VLM.
* **Deployment Ceiling:** Hosted on a **512 MB RAM** free-tier cloud container with an ephemeral local filesystem and 15-minute inactivity sleep, dictating API-based vision/embeddings and externalized vector persistence.

### Tool & Configuration Choices

| Layer | Chosen Tool / Config | Why Selected Over Alternatives |
| :--- | :--- | :--- |
| **Web Runtime** | **Python + FastAPI + Uvicorn + Vanilla Tailwind/JS Dashboard** | Native LangChain/LangGraph/LangSmith ecosystem at ~140–180 MB RAM (fits 512 MB cleanly). Chosen over Streamlit (heavier ~250 MB RAM and awkward SSE streaming) and Rust (ultra-low RAM, but lacks native LangGraph/LangSmith SDKs for rapid 48-hour iteration). |
| **Agent Orchestration** | **LangGraph (`StateGraph`) + LangChain** | Patrol monitoring requires cyclic state (`entity_visits`, `zone_person_streaks`, `last_analyzed_sec`) and conditional Critic routing, plus tool-calling ReAct loops for follow-up Q&A—cleaner and safer than stateless linear chains. |
| **Vision & Embeddings** | **Gemini 3.5 Flash Lite + Gemini Embedding 001 (3,072-dim)** | Provides multimodal vision, structured Pydantic extraction, tool calling, summarization, and embeddings under one free-tier key without exceeding 512 MB RAM (unlike local CLIP/BLIP PyTorch weights, which cause out-of-memory errors on 512 MB). |
| **Vector & Relational Index** | **Qdrant Cloud + SQLite** *(with automatic Qdrant `:memory:` degraded fallback)* | Qdrant Cloud uses **0 MB container RAM**, survives cloud container sleeps/redeploys, and combines semantic vector search with payload filters (`run_id`, `zone`, `timestamp_sec`, `object_labels`). SQLite handles exact relational audit logs and benchmark aggregations. |
| **Observability** | **LangSmith** | Captures trace waterfalls, per-node token usage, and latency across all three architectures without writing custom telemetry dashboards. |

---

## 5. Testing Strategy & Observed Results

### Testing Coverage (27 Automated Tests + Live End-to-End Suite)
1. **Unit & Contract Tests:** Verified configuration resolution, Pydantic schemas (`EntityVisitState`, `AlertEvent`, `RunMetrics`), curfew hour parsing, deterministic telemetry safety checks (`LOW_BATTERY`, `SIGNAL_LOSS`, `ALTITUDE_BREACH`, `GEOFENCE_BREACH`), and State-Aware Reflex Gate edge cases.
2. **Storage & Semantic Re-ID Tests:** Verified SQLite persistence and forward schema migrations, Qdrant time-range/object/zone filtering, trailing neighbor-frame context retrieval, and semantic synonym search (`"delivery vehicle"` matching `"blue Ford F150"`).
3. **OpenCV Video & Tool-Calling Q&A Tests:** Generated synthetic MP4 video clips, verified pixel-delta motion scoring (`< 0.01` on static frames vs. higher delta on object entry), and verified Analyst Q&A tool invocations (`search_frames_semantic`, `query_frames_by_time`, `get_patrol_alerts`, `get_patrol_summary_and_entities`).
4. **API, SSE & Degraded-Mode Tests:** Verified `/api/health`, live Server-Sent Events streaming, video upload error handling on corrupt bytes, and automatic fallback to in-memory Qdrant (`qdrant_memory_fallback`) when Qdrant Cloud is unreachable.
5. **6 Labeled Ground-Truth Scenarios:** Tested stationary midnight loitering, repeat vehicle entry across phrasing drift, daytime delivery negative control (`0` false alerts), mid-patrol telemetry emergencies (`< 3 ms` safety bypass), single-frame midnight shadow trap, and synthetic MP4 analysis.

### Representative Output Examples (Observed Live)
* **Frame & Visit Log:**
  * `"Blue ford f150 truck entered main gate, 00:00:02."`
  * `"Repeat vehicle entry: blue ford f150 truck entered garage again at 14:30 (visit #2 today)."`
  * `"[GATED] No significant motion at main_gate, 00:00:01 (static_low_motion_dropped)."`
* **Verified Security & Safety Alerts + Recommendations:**
  * `[CRITICAL | CONFIRMED]`: `"Person loitering at main gate, 00:01:07 (dwell 12s)."` → *Recommendation: "Activate perimeter floodlights at main gate, trigger audio deterrent, and notify on-duty security."*
  * `[CRITICAL | SAFETY BYPASS (2.58 ms)]`: `"Low drone battery (16%) at perimeter, 14:01."` → *Recommendation: "Abort patrol immediately and command Return-to-Dock for emergency recharge."*
  * `[INFO | CRITIC SUPPRESSED]`: `"Unverified motion event at perimeter, 00:15:00: Shadow resembling figure near perimeter fence."` → *Live Gemini Critic Rationale: "The caption and objects indicate a shadow resembling a human figure rather than an actual person... Without corroborating motion or physical presence in subsequent frames, this alert should be suppressed."*
* **One-Sentence AI Summary (Live Gemini):**
  * `"During the security patrol, a blue Ford F-150 truck made a repeat entry, and a critical alert was triggered at midnight by a person loitering near the main gate alongside a suspicious individual."`
* **Follow-Up Analyst Q&A (Live Gemini + Qdrant Cloud):**
  * *Question:* `"What vehicles entered the garage and how many times?"`
  * *Tools Invoked:* `search_frames_semantic`, `get_patrol_summary_and_entities`, `get_patrol_alerts`
  * *Grounded Answer:* Returned exact timestamps (`09:15`, `09:15:04`, `09:16` departure, `14:30` return) cited from indexed frames.

---

## 6. AI Tool Usage & Engineering Process

Rather than accepting single-prompt generated code, AI tools were directed as an engineering pair under explicit architectural constraints, continuous changelog/commit discipline, and empirical verification:

1. **Problem Decomposition & Architecture Synthesis:** Before writing code, three distinct architectures were designed and weighed against memory limits (`512 MB`), token budgets, and alert precision—leading to the **Dual-Path Reflex with Conditional Critic Pipeline** while retaining the other two modes behind a runtime flag for empirical benchmarking.
2. **Catching Blind Spots in Initial Logic:** Reviewing the initial motion-based Reflex Gate revealed two critical flaws: (a) a stationary midnight loiterer standing still after entering would be dropped by a pure pixel-delta gate, and (b) routing telemetry hardware failures through a visual Critic would add seconds of unnecessary delay. These were corrected by introducing the **State-Aware 3-second active-zone sampler** with timestamp dwell math and a **Deterministic Telemetry Safety Bypass** ahead of the gate.
3. **Fixing Real Live-API Failures Discovered During End-to-End Testing:**
   * Running live tests exposed `404 NOT_FOUND` errors on retired Gemini model names (`gemini-2.0-flash`, `gemini-2.5-flash`, `text-embedding-004`) and a `768` vs. `3,072` Qdrant vector dimension mismatch on `gemini-embedding-001`—both fixed and verified live.
   * Gemini 3.5 Flash Lite returned structured list content blocks rather than plain strings on summary/Q&A calls, requiring an explicit content-block normalizer.
   * Live Qdrant cosine similarity measurements between `"dark blue pickup truck"` and `"blue Ford F150 truck"` (`0.6935`) showed that the initial `0.72` Re-ID threshold was slightly too strict, prompting a measured adjustment to `0.62`.
   * Startup demo seeding was switched to deterministic mode so cloud health checks bind immediately without waiting on external LLM calls.

### New Tools Learned
* **LangGraph Stateful Cyclic Graphs:** Building multi-step per-frame loops (`recursion_limit` tuning, conditional routing, and state accumulation across frames) alongside ReAct tool-calling graphs.
* **Qdrant Hybrid Indexing & Semantic Re-ID:** Combining dense embeddings (`3,072`-dim) with indexed payload filters (`run_id`, `zone`, `object_labels`, `timestamp_sec`) and tuning similarity thresholds on real embeddings.
* **LangSmith Observability:** Inspecting trace waterfalls and token/latency attribution per graph node to quantify architectural trade-offs.

---

## 7. Scalability & Next Steps

* **Edge vs. Cloud Split (Untested Architectural Intent):** In production, the **Deterministic Telemetry Safety Check** and **State-Aware Reflex Gate** should execute directly on the drone dock / onboard edge compute (e.g., Jetson) so only triggered keyframes cross LTE/5G links—not executed on physical edge hardware in this prototype.
* **Distributed Streaming & Storage:** Replace the single-process in-memory `asyncio` queue with per-dock **Redis Streams or Kafka** topics feeding stateless VLM worker pools, with Critic verification and patrol summarization decoupled as downstream async consumers.
* **Hot vs. Cold Video Retention:** Keep only keyframes, structured logs, and vector embeddings in hot storage (Qdrant sharded by `property_id` + relational DB) while archiving raw video segments to object storage (S3/GCS) with lifecycle TTL policies.
* **Robustness Improvements:** Relax strict `object_label` matching during vehicle Re-ID (searching across all vehicle categories `truck`/`van`/`car`/`pickup`) to eliminate stochastic VLM taxonomy drift, and add operator feedback buttons (`Confirm` / `False Alarm`) to fine-tune Critic prompts over time.
