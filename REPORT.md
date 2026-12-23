# Drone Security Analyst Agent — Engineering Report

## 1. Executive Summary & Feature Specification

**Value to a Property Owner:** A docked security drone generates hours of daily footage and continuous flight telemetry that cannot be reviewed manually. The **Drone Security Analyst Agent** turns those streams into an automated property analyst that raises immediate, verified alerts with recommended actions, tracks repeat visitors across the day, and provides a searchable frame-by-frame index with plain-English follow-up Q&A.

**Key Findings:**
* **Precision vs. Cost:** Adding conditional Critic verification raised alert precision from **`0.75` to `1.00`** (`0.000` false-positive rate) while using **`26.6%` fewer tokens** and **`57.1%` fewer Critic calls** than running the Critic on every frame.
* **Sub-5ms Hardware Safety:** Routing battery, signal, altitude, and geofence checks ahead of the gate and Critic kept safety alert latency at **`2.49–3.07 ms`** (`>1,000×` faster than VLM-backed alerts).
* **Real Overhead Footage:** Evaluated on 20 frames of a real overhead Mixkit drone clip (`1280×720`, `22.65s`), the agent achieved **`100%` vehicle detection**, **`42.9%` small-pedestrian detection** (`71.4%` combined object accuracy), **`0` hallucinated objects**, and **`1.00` Search Recall@5**.

### Core Requirements
1. **Multimodal Ingestion:** Align telemetry (`timestamp`, `zone`, GPS, `altitude`, `battery`, `signal`) with uploaded/real aerial video keyframes and simulated scenarios, rendering bounding boxes on alerted and analyzed video frames.
2. **Stateful Reasoning & Safety Bypass:** Maintain `absent <-> present` visit states (`ENTERED` / `EXITED`) and timestamp dwell durations across frames, while bypassing visual verification on deterministic flight-safety hazards.
3. **Hybrid Frame Indexing & Q&A:** Index analyzed frames in Qdrant (semantic vectors + payload filters) and SQLite for time/zone/object search, follow-up tool-calling Q&A, and one-sentence patrol summaries.

---

## 2. System Architecture & Design

```mermaid
flowchart TD
    IN["Input: Real/Uploaded Video (OpenCV Keyframes) OR Simulated Stream"] --> Q["Async Queue + Server-Sent Events"]
    Q --> SAFETY["Deterministic Telemetry Safety Check<br/>(Battery <= 20%, Signal Loss, Altitude, Geofence)"]

    SAFETY -->|"Safety Violation"| EMIT_SAFE["Immediate Safety Alert (<3ms)<br/>(Bypasses Gate & Critic)"]
    SAFETY -->|"Nominal"| MODE{"Selected Pipeline Mode"}

    MODE -->|"Dual-Path Reflex Modes"| REFLEX["Path A: State-Aware Reflex Gate<br/>(Motion >= threshold OR Active Entity 3s OR 10s Heartbeat)"]
    MODE -->|"Multi-Agent Critic-Verified Pipeline"| VLM

    REFLEX -->|"Static & No Active Entity"| DROP["Skip VLM & Log Heartbeat"]
    REFLEX -->|"Triggered"| VLM["Vision-Language Analyzer<br/>(Objects, Bounding Boxes, Caption)"]

    VLM --> REID["Entity Visit State & Cross-Vehicle Re-ID<br/>(Absent <-> Present; Dwell = last_seen - first_seen)"]
    REID --> POLICY["Security Policy Router"]

    POLICY -->|"Event-Driven Dual-Path Reflex Pipeline"| RAISE["Emit Alert + Annotated Frame"]
    POLICY -->|"Conditional / Full Critic Modes"| CRITIC["Critic Agent (Checks Trailing Zone Frames)"]

    CRITIC -->|"Confirmed"| RAISE
    CRITIC -->|"Single-Frame Noise"| SUPPRESS["Suppress False Positive"]

    EMIT_SAFE --> INDEX["Qdrant (Vectors + Payloads) & SQLite (Logs + Annotated Alerts)"]
    RAISE --> INDEX
    SUPPRESS --> INDEX
    INDEX --> QA["Tool-Calling Analyst Q&A + 1-Sentence Summary"]
```

* **State-Aware Reflex Gate:** Drops low-motion frames *only* when no entity is currently present in that zone and the heartbeat window has not elapsed. Once a person or vehicle is present, fixed 3-second sampling continues even if the subject stands completely still, allowing timestamp dwell (`last_seen - first_seen`) to catch stationary midnight loiterers.
* **Cross-Vehicle Semantic Re-Identification:** Matches returning vehicles across all vehicle categories (`truck`, `pickup`, `van`, `car`, `suv`, `sedan`) using Qdrant cosine similarity (`0.60` threshold) so phrasing drift (`"blue Ford F150"` vs. `"dark blue pickup truck"`) increments `visit_count`.

---

## 3. Architectural Trade-Offs & Empirical Results

Three selectable architectures were built and compared:
1. **Event-Driven Dual-Path Reflex Pipeline:** State-Aware Reflex Gate + VLM + Policy Rules (no Critic). Lowest token cost, but emits single-frame false positives.
2. **Multi-Agent Critic-Verified Pipeline:** Bypasses the Reflex Gate and runs Perception + Critic on every frame. Maximum scrutiny, highest cost and latency.
3. **Dual-Path Reflex with Conditional Critic Pipeline *(Default)*:** State-Aware Reflex Gate + Critic invoked *only* on candidate visual alerts. Balances low routine-frame overhead with verified alert precision.

### Live End-to-End 6-Scenario Comparison (Gemini 3.5 Flash Lite + Qdrant Cloud + LangSmith)
*Evaluated across 5 labeled scenarios (stationary midnight loiterer, truck entering twice, daytime delivery negative control, telemetry safety emergencies, single-frame shadow trap) plus a video clip (28 frames/mode in the 6-scenario suite).*  
*Statistical note:* Because these numbers come from single stochastic runs over 9 to 42 frames, small latency and alert-count differences between modes are indicative under external API variance rather than statistically significant.

| Metric | Event-Driven Dual-Path Reflex Pipeline | Multi-Agent Critic-Verified Pipeline | Dual-Path Reflex with Conditional Critic Pipeline *(Default)* |
| :--- | :---: | :---: | :---: |
| **Alert Precision** | 0.75 | **1.00** | **1.00** |
| **Alert Recall** *(Pre-fix / Post-fix)* | **1.00** | **1.00** | 0.667* / **Recovered** |
| **False-Positive Rate** | 0.333 | **0.000** | **0.000** |
| **Qdrant Search Recall@5** | **1.00** | **1.00** | **1.00** |
| **Avg Visual Alert Latency** | 3,431 ms | 8,418 ms | **2,205 ms** |
| **Telemetry Safety Latency** | **2.57 ms** | **2.49 ms** | **2.58 ms** |
| **Frames Gated Out** | 6 / 28 | 0 / 28 | 6 / 28 |
| **VLM Calls / Critic Calls** | 22 / **0** | 28 / 28 | 22 / 12 |
| **Total Tokens / Est. Cost** | **11,975** (\$0.0018) | 22,040 (\$0.0033) | 16,182 (\$0.0024) |

*\*Recall fix & verification:* The initial `0.667` recall in the default mode occurred because a strict `object_label` filter missed a returning truck labeled `"pickup"` instead of `"truck"`. Expanding Re-ID filtering across all vehicle labels restored repeat-entry detection on live re-verification (`visit_count = 2`, `ENTERED -> EXITED -> ENTERED`, `CONFIRMED`).

### Live 9-Frame Standard 24-Hour Patrol Comparison
* **Event-Driven Dual-Path Reflex Pipeline:** `2/9` gated, `7` VLM, `0` Critic, `4` confirmed alerts, `2,164` tokens, `39.4s` total.
* **Multi-Agent Critic-Verified Pipeline:** `0/9` gated, `9` VLM, `9` Critic, `3` confirmed (`1` suppressed), `4,878` tokens, `97.5s` total.
* **Dual-Path Reflex with Conditional Critic Pipeline:** `2/9` gated, `7` VLM, `4` Critic, `2` confirmed (`2` suppressed), **`3,360` tokens** (`31.1%` fewer than full Critic), `60.8s` total.

### Real Overhead Footage Evaluation (20 Hand-Labeled Mixkit Frames)
Unlike the earlier synthetic OpenCV test clip, the primary video benchmark uses a **real Mixkit overhead drone clip** (`1280×720`, `22.65s`, plaza intersection with moving cars, motorcycles, and pedestrians around a circular fountain) sampled across 20 frames. On the completed live Event-Driven Dual-Path Reflex run:
* **Frames Analyzed / Gated:** `7` analyzed, `13` gated out (`65%` reduction)
* **Vehicle Detection Rate:** **`100.0%`** (all analyzed frames)
* **Pedestrian Detection Rate:** **`42.9%`** (top-down pedestrians near the fountain are small relative to vehicles, highlighting an expected aerial resolution trade-off)
* **Combined Object-Label Accuracy:** **`71.4%`** | **Hallucinated Objects:** **`0`** | **Search Recall@5:** **`1.00`**

---

## 4. Representative Outputs & Dashboard Evidence

* **Logs & Repeat Visits:** `"Blue ford f150 truck entered main gate, 00:00:02."` / `"Repeat vehicle entry: blue ford f150 truck entered garage again at 14:30 (visit #2 today)."`
* **Alerts & Recommendations:** `[CRITICAL | CONFIRMED]`: `"Person loitering at main gate, 00:01:07 (dwell 12s)."` → *"Activate perimeter floodlights at main gate, trigger audio deterrent, and notify on-duty security."*
* **Critic Suppression:** `[INFO | SUPPRESSED]`: `"Shadow resembling figure near perimeter fence"` suppressed with rationale noting lack of corroborating presence across subsequent frames.
* **One-Sentence AI Summary:** *"During the security patrol, a blue Ford F-150 truck made a repeat entry, and a critical alert was triggered at midnight by a person loitering near the main gate alongside a suspicious individual."*

> **[Insert Screenshot 1: Deployed Dashboard showing Live Alert Card with Bounding-Boxed Video Frame & Provider/Storage Badges]**
>
> **[Insert Screenshot 2: Analyst Follow-Up Q&A Panel showing Grounded Answer, Tools Used, and Cited Frame Timestamps]**
>
> **[Insert Screenshot 3: LangSmith Trace Waterfall showing Patrol Graph Nodes, Token Usage, and Latency]**

---

## 5. Assumptions & Tool Choices

### Key Assumptions
* **Property & Curfew Model:** A single docked drone patrols named zones (`main_gate`, `garage`, `perimeter`, `plaza_intersection`) on a fixed property, with curfew hours defined as `22:00`–`05:00` local time.
* **Dataset Strategy:** Because 24-hour proprietary dock footage was unavailable, testing combined multi-zone simulated telemetry-and-frame scenarios (covering negative controls, repeat visits, stationary loiterers, and hardware faults) with a real 22.65-second overhead Mixkit aerial clip.
* **Hosting Envelope:** Target deployment runs inside a **512 MB RAM** cloud container with an ephemeral local disk and 15-minute inactivity sleep, requiring API-based vision/embeddings and externalized vector storage.

### Tool Choices

| Layer | Chosen Tool | Rationale Over Alternatives |
| :--- | :--- | :--- |
| **Web & UI Runtime** | **Python + FastAPI + Uvicorn + Vanilla Tailwind/JS** | Native LangChain/LangGraph/LangSmith support at ~140–180 MB RAM (fits 512 MB). Chosen over Streamlit (~250 MB RAM, awkward SSE streaming) and Rust (low RAM, but lacks native LangGraph/LangSmith SDKs for 48-hour delivery). |
| **Agent Orchestration** | **LangGraph + LangChain** | Supports cyclic per-frame state (`entity_visits`, `zone_person_streaks`), conditional Critic routing, and tool-calling ReAct Q&A cleanly compared to stateless linear chains. |
| **Vision & Embeddings** | **Gemini 3.5 Flash Lite + Gemini Embedding 001 (3,072-dim)** | Provides multimodal bounding-box/object extraction, Critic verification, summarization, and embeddings under one key without exceeding 512 MB RAM (local CLIP/BLIP PyTorch weights OOM on 512 MB). |
| **Vector & Relational Index** | **Qdrant Cloud + SQLite** *(with in-memory Qdrant fallback)* | Qdrant Cloud uses 0 MB container RAM, persists across container restarts, and runs combined semantic + payload-filtered search (`zone`, `time`, `object_labels`). SQLite tracks structured audit logs and run metrics. |
| **Observability** | **LangSmith** | Captures trace waterfalls, per-node token usage, and latencies across all three architectures. |

---

## 6. Testing & Validation

* **28 Automated Tests:** Verified configuration resolution, Pydantic schemas, deterministic telemetry safety rules (`LOW_BATTERY`, `SIGNAL_LOSS`, `ALTITUDE_BREACH`, `GEOFENCE_BREACH`), State-Aware Reflex Gate 3-second active-zone sampling, SQLite migrations, Qdrant time/object/semantic filtering and cross-vehicle Re-ID, OpenCV video/bounding-box annotation, tool-calling Q&A, Server-Sent Events streaming, corrupt video error handling (`400`), and automatic degraded-mode Qdrant fallback.
* **6 Labeled Ground-Truth Scenarios:** Evaluated stationary midnight loitering, repeat vehicle entry across phrasing drift, daytime delivery negative control (`0` false alerts), mid-patrol telemetry safety emergencies (`<3 ms` bypass), single-frame midnight shadow trap, and 20 hand-labeled frames from the real Mixkit overhead clip.

---

## 7. Scalability & Limitations of the Current Architecture

### Back-of-the-Envelope Scalability
Using our measured live numbers (`~544` tokens per analyzed frame for VLM only; `~735` tokens/frame with Conditional Critic; `65%` frames gated out on the 20-frame Mixkit clip):
* **Daily Token & Cost Estimate per Dock (1 keyframe every 3s = `28,800` candidate frames/day):**
  * *Without Reflex Gate (Event-Driven VLM only):* `28,800 × 544` = **`15.67M` tokens/day** (~**\$2.35/day** or **\$70.50/month per dock** at `\$0.15/1M` tokens). With full per-frame Critic (`~787` tokens/frame): **`22.67M` tokens/day** (~**\$3.40/day**).
  * *With State-Aware Reflex Gate (`65%` gated out, Conditional Critic):* `10,080 × 735` = **`7.41M` tokens/day** (~**\$1.11/day** or **\$33.30/month per dock**—a **53–67% cost reduction**, higher during quiet overnight hours).
* **Worker Concurrency:** At our observed `~5.6s` average live VLM latency per triggered frame and `35%` pass-through (`1` VLM call every `~8.6s` effective per dock), a single async Python worker node (`~180 MB` RAM, `20` concurrent async I/O slots) handles **`~25–35` docked drones concurrently** while keeping deterministic safety alerts at `<3 ms`.
* **Production Evolution:** Deploy the State-Aware Reflex Gate and Safety Bypass on the drone dock edge (untested hardware intent), replace the single-process async queue with per-dock **Redis Streams / Kafka** topics, shard Qdrant collections by `property_id`, and archive raw video to object storage with TTL policies while keeping keyframes hot.

### Limitations of the Current Architecture
1. **Small-Object Recall at High Altitude (`42.9%` pedestrian rate):** Single-pass VLM inference on full-frame overhead shots misses small pedestrians near trees/fountains; production deployments need tiled high-res crops or a lightweight edge person detector.
2. **Sequential Per-Frame Loop:** Frames within a patrol execute sequentially (`~5.6s` per VLM call), making long un-gated multi-minute clips slow compared to parallel worker queues.
3. **Global Camera Motion Inflates Pixel Deltas:** Drone panning across the Mixkit clip produced `~0.038–0.041` whole-frame deltas even on routine traffic; optical-flow stabilization is needed when the drone is translating rather than hovering.
4. **Ephemeral Relational History on Free Hosting:** While Qdrant Cloud persists indexed vectors across container restarts, local SQLite logs and in-memory queue state reset when free-tier containers rebuild (requiring a managed Postgres store in production).
5. **Text-Driven Re-Identification Limits:** Cross-vehicle Re-ID matches descriptions and colors (`"blue Ford F150"` vs. `"dark blue pickup"`), which cannot distinguish two identical-looking vehicles without license-plate OCR or visual appearance embeddings.

---

## 8. AI Tool Usage, Learnings & Honest Process Notes

* **How Work Was Directed:** I chose to build all three selectable architectures behind one runtime flag so we could compare accuracy vs. token cost empirically rather than guessing. I also enforced continuous changelog updates and per-feature git commits.
* **What AI-Assisted Review & User Iteration Changed:**
  * An AI-assisted architecture review caught two design flaws before final testing: (1) a pure pixel-delta gate drops a stationary midnight loiterer after initial entry, and (2) sending hardware failures through a visual Critic delays emergency safety alerts. I approved adding the 3-second active-zone state sampler with timestamp dwell math and the pre-gate Telemetry Safety Bypass.
  * When I inspected the early live runs, I directed three further changes: replacing the synthetic test clip with real overhead Mixkit footage, fixing the cross-vehicle label filter (`pickup` vs. `truck`) that caused the `0.667` recall drop, and adding bounding-box overlays onto alerted video frames in the dashboard.
* **Live API Bugs Uncovered & Fixed:** Live end-to-end runs exposed retired Gemini model names (`gemini-2.0-flash`, `gemini-2.5-flash`, `text-embedding-004` returning `404`), a `768` vs. `3,072` Qdrant vector dimension mismatch on `gemini-embedding-001`, Gemini 3.x returning structured content-block lists instead of plain strings, `0.6935` cosine similarity missing the initial `0.72` Re-ID threshold (retuned to `0.60`), and `16 MB` LangSmith multipart timeouts from raw base64 images inside state snapshots (resolved by redacting images from trace payloads and adding `35s` request timeouts).
* **Tools Learned:** LangGraph stateful cyclic workflows, Qdrant hybrid vector+payload indexing, and LangSmith trace inspection.

---

## Appendix: Offline Baseline & Gate Threshold Sweep

* **Offline Deterministic Baseline Note:** The offline suite uses a deterministic text-echo extractor and `384`-dim hashed vectors to test **policy rules, gating, and graph routing** in CI—not VLM perception accuracy. Across 28 frames/mode, Event-Driven Dual-Path scored `0.75` precision / `1.00` recall (`2,578` tokens), Multi-Agent Critic scored `1.00` / `1.00` (`7,212` tokens), and Dual-Path with Conditional Critic scored `1.00` / `1.00` (`4,048` tokens, `43.9%` fewer tokens than full Critic).

### Live Gate Threshold Sweep (14 Frames: Stationary Loiterer + Synthetic Clip)
| `motion_delta_threshold` | `tracked_zone_sample_sec` | `frame_heartbeat_sec` | Frames Gated Out (%) | Alerts Missed (%) | Live VLM Calls |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.020` | `2.0s` | `5.0s` | 7.1% | 0.0% | 13 |
| **`0.045` *(Default)*** | **`3.0s`** | **`10.0s`** | **7.1%** | **0.0%** | **13** |
| `0.080` | `5.0s` | `15.0s` | **42.9%** | **0.0%** | **8** |
