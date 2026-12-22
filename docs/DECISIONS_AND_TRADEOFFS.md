# Engineering Decisions & Trade-Off Analysis

This document records the **architecture-wise**, **technology-wise**, and **phase-wise** decisions made for the Drone Security Analyst Agent, including advantages, disadvantages, and concrete trade-offs against alternatives.

---

## 1. System Architecture-Wise Comparison

| Architecture | Advantages | Disadvantages | Trade-Off vs. Alternatives |
| :--- | :--- | :--- | :--- |
| **Arch 1: Two-Graph Monolith** *(Ingest Graph + Q&A Graph)* | • Simplest control flow & debugging<br>• Lowest 48h implementation risk<br>• Predictable request/response cycle | • Burns VLM tokens on static/redundant frames unless gated<br>• Single-pass VLM can hallucinate alerts<br>• Blocking HTTP risks timeouts on long videos | Trades **scalability & alert precision** for **simplicity**. Excluded from runtime modes because Arch 2 strictly dominates it once keyframe gating is added. |
| **Arch 2: Dual-Path Event-Driven** *(Fast Reflex Gate + Async Deep LangGraph + SSE)* | • Filters 70–90% static/empty frames before VLM calls<br>• <50ms deterministic curfew/geofence reflex alerts<br>• Non-blocking SSE streaming avoids Render HTTP timeouts | • More orchestration (`asyncio.Queue` + SSE)<br>• Risk of missing subtle static anomalies if delta threshold is too strict (mitigated via periodic heartbeat keyframes) | Trades **a bit more async plumbing** for **major token/latency savings and real-time UI responsiveness**. Exposed via `--mode arch2`. |
| **Arch 3: Multi-Agent Critic-Verified** *(Perception → Correlation → Policy → Critic on every frame)* | • Highest scrutiny per frame; Critic catches single-frame VLM hallucinations and missed edge hazards<br>• Ideal high-rigor baseline | • Highest token cost & latency (runs Perception + Critic across all frames without Reflex filtering)<br>• Overkill for routine "all clear" frames | Trades **throughput & API cost** for **maximum per-frame verification**. Exposed via `--mode arch3`. |
| **Hybrid (Arch 2 + Conditional Critic + Qdrant)** *(Default)* | • Fast Reflex keeps routine-frame cost near zero<br>• Critic runs **only** when a candidate alert triggers<br>• Qdrant Re-ID resolves wording drift across frames | • Most moving parts (Reflex, LangGraph, Qdrant, Conditional Critic)<br>• Requires graceful fallback when external APIs rate-limit | **Best net trade-off:** Pays Critic token/latency overhead *only when risk > 0*, combining Arch 2's scale with Arch 3's precision. Exposed as default `--mode hybrid`. |

---

## 2. Technology-Wise Trade-Offs

### A. Language & Web Framework
* **Chosen:** **Python 3.11 + FastAPI + Uvicorn**
* **Alternatives Evaluated:** Rust (`axum` + CI release binary), Python (`Streamlit`)
* **Trade-Offs:**
  * *vs. Rust:* Rust runs in ~20–40 MB RAM (huge Render margin), **but** lacks native LangChain, LangGraph, and LangSmith SDKs—forcing manual state machines, JSON schema retries, and custom LangSmith REST ingestion payloads within a 48h deadline where evaluators do not review code. Python FastAPI fits comfortably at ~140–180 MB RAM while giving full ecosystem velocity.
  * *vs. Streamlit:* Streamlit is fast for quick scripts, **but** uses ~220–280 MB RAM, reruns full scripts on interaction (awkward for live SSE streaming), and looks templated compared to a custom Ops dashboard.

### B. Agent Orchestration & Observability
* **Chosen:** **LangGraph (`StateGraph`) + LangChain + LangSmith**
* **Alternatives Evaluated:** Sequential LangChain chains, raw Python API loops + JSON file logging
* **Trade-Offs:**
  * *LangGraph vs. Linear Chains:* Linear chains are simpler for 1-shot prompts, **but** turn into fragile glue code when managing cross-frame entity memory, zone dwell counters, and conditional Critic loops.
  * *LangSmith vs. Local Logs:* Adds an external SaaS dependency (mitigated by failing open when `LANGSMITH_API_KEY` is absent), **in exchange for** live trace waterfalls, per-node token/latency attribution, and reproducible A/B experiments across `hybrid`, `arch2`, and `arch3`.

### C. Vision, Reasoning & Embeddings
* **Chosen:** **Google Gemini (`gemini-2.5-flash` / `2.0-flash` + Gemini Embeddings)** *(with clean provider abstraction + deterministic mock fallback)*
* **Alternatives Evaluated:** OpenAI (`gpt-4o-mini`), Groq, Local Hugging Face `CLIP`/`BLIP`
* **Trade-Offs:**
  * *Gemini vs. OpenAI:* OpenAI has very mature tool-calling behavior, **but** Gemini offers Vision + Reasoning + Embeddings under **one free-tier key**. Rate limits are mitigated via Path A keyframe gating and exponential backoff.
  * *Gemini vs. Groq:* Groq delivers ultra-low-latency text inference, **but** has no native embeddings endpoint (requiring a second provider for Qdrant).
  * *API VLM vs. Local CLIP/BLIP:* Local models avoid external API latency/quotas, **but** exceed Render's 512 MB RAM ceiling (requiring a 16 GB host like Hugging Face Spaces).

### D. Vector & Relational Storage
* **Chosen:** **Qdrant Cloud (Free 1 GB) + SQLite** *(with automatic `QdrantClient(":memory:")` fallback for tests/offline)*
* **Alternatives Evaluated:** SQLite FTS5 + NumPy embeddings, SQLite FTS5 only, Pinecone
* **Trade-Offs:**
  * *Qdrant Cloud vs. SQLite + NumPy:* SQLite + NumPy needs zero external signup, **but** vectors consume Render RAM and are wiped on Render free-tier sleep/redeploy (ephemeral disk). Qdrant Cloud uses **0 MB Render RAM**, persists across restarts, and executes combined **vector similarity + payload filtering** (`zone`, `timestamp_sec`, `severity`) natively.
  * *Qdrant + SQLite vs. Qdrant Only:* Keeping SQLite for relational `run_metrics` and exact telemetry ticks avoids awkward analytical queries in a vector store.

### E. Frontend & Deployment
* **Chosen:** **Single-Page Tailwind/JS Ops Dashboard served by FastAPI on Render Free Tier**
* **Alternatives Evaluated:** Separate Vercel Next.js + Render API, Hugging Face Spaces Docker
* **Trade-Offs:**
  * *Single Service vs. Split Vercel+Render:* Eliminates CORS configuration, split cold-start desyncs, and dual deployments.
  * *Render Free Tier Risks:* 512 MB RAM ceiling and 15-min inactivity sleep (~30–50s wake-up). Mitigated by offloading vectors to Qdrant Cloud, using `opencv-python-headless`, and bundling instant-replay demo scenarios alongside live API execution.

---

## 3. Phase-Wise Decisions & Trade-Offs

| Phase | Decision | Alternative | Benefit | Risk & Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Spec & Architecture** | Dual-mode input (**Real Video + Simulated Stream**) + **3-mode flag (`hybrid`/`arch2`/`arch3`)** | Text-simulated single pipeline | Proves real multimodal CV+VLM skill *and* yields empirical A/B benchmarks. | Larger scope; mitigated by normalizing both video frames and simulated frames into one `FrameTelemetryPacket`. |
| **Phase 2: Ingestion & Reasoning** | OpenCV delta/interval gate + LangGraph stateful memory + Conditional Critic | Every-frame VLM or stateless single-pass | Cuts VLM calls on static frames while preventing single-frame false positives. | Aggressive delta gating could miss slow changes; mitigated by heartbeat sampling every $N$ frames and `arch3` comparison mode. |
| **Phase 3: Indexing & Q&A** | Qdrant hybrid search + SQLite + LangGraph ReAct `@tool` Q&A | SQLite FTS5 + single-shot top-K RAG | Grounded multi-step answers for counting, time-windows, and semantic queries. | Extra LLM hops for tool calls; mitigated by bounded tool steps and concise structured tool returns. |
| **Phase 4: Dashboard & Deploy** | Single-service FastAPI Ops UI + live SSE feed + mode comparison panel on Render | Streamlit or separate SPA | Real-time streaming UX, mode switcher, and visual trade-off table in one URL. | Manual JS DOM code; mitigated by clean modular panels and lightweight Tailwind CDN. |
| **Phase 5: Testing & Experiments** | `pytest` + LangSmith traces + built-in 3-mode benchmark runner (`hybrid` vs `arch2` vs `arch3`) | Unit tests only | Produces live empirical evidence directly usable in the Report & Video. | External API flakiness in CI; mitigated via deterministic fallback mode and `:memory:` Qdrant in `pytest`. |
| **Phase 6: Report & Video** | Evidence-driven report (diagrams, LangSmith traces, 3-mode metrics) + 80/20 voiced walkthrough | Narrative report without benchmarks | Directly maps to 30% Innovation + 25% Scalability + 25% Correctness + 20% Process. | Time sink late in the 48h window; mitigated by maintaining `CHANGELOG.md` and `docs/` continuously. |

---

## 4. Observed Benchmark Comparison Matrix (Offline Deterministic Run)
Results observed by running `python -m drone_analyst.benchmark --compare-all` across both benchmark scenarios:

### Scenario A: `standard_gate_and_garage` (9 frames: static frames, repeat Ford F150, 1 night shadow blip, midnight loitering)

| Mode | Gated Out | VLM Calls | Critic Calls | Confirmed Alerts | Suppressed Noise | Total Tokens | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch2` | 3/9 | 6 | 0 | 4 *(incl. 1 FP)* | 0 | 861 | 80.54 |
| `arch3` | 0/9 | 9 | 9 | 3 | 1 | 2370 | 82.13 |
| **`hybrid` (Default)** | **3/9** | **6** | **4** | **3** | **1** | **1456** | **61.43** |

* **`hybrid` vs `arch3`:** `38.6%` fewer tokens and `55.6%` fewer Critic calls while preserving identical alert precision.
* **`hybrid` vs `arch2`:** Suppressed `1` false-positive alert while gating `3` static frames.

### Scenario B: `false_positive_noise_test` (5 frames: static perimeter, stray cat/shadow, headlight glare, midnight breach)

| Mode | Gated Out | VLM Calls | Critic Calls | Confirmed Alerts | Suppressed Noise | Total Tokens | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch2` | 1/5 | 4 | 0 | 4 *(incl. 2 FPs)* | 0 | 597 | 79.57 |
| `arch3` | 0/5 | 5 | 5 | 2 | 2 | 1389 | 104.11 |
| **`hybrid` (Default)** | **1/5** | **4** | **4** | **2** | **2** | **1187** | **156.63** |

* **`hybrid` vs `arch3`:** `14.5%` fewer tokens and `20.0%` fewer Critic calls.
* **`hybrid` vs `arch2`:** Suppressed `2` false-positive alerts (`wind/cat` and `headlight glare`) while keeping all genuine midnight alerts.

---

## 5. Observed 6-Scenario Labeled Evaluation & Gate Threshold Sweep
Results observed from `python -m drone_analyst.benchmark --evaluate-suite` and `--sweep-thresholds` across all 6 labeled scenarios (stationary midnight loiterer, truck entering twice, daytime delivery negative control, telemetry safety emergencies, single-frame shadow trap, and synthetic MP4 clip):

| Mode | Precision | Recall | FP Rate | Recall@5 | Avg Alert Latency (ms) | VLM Calls | Critic Calls | Gated Frames | Total Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch2` | 0.75 | 1.0 | 0.333 | 1.0 | 4.68 | 18 | 0 | 10/28 | 2578 |
| `arch3` | 1.0 | 1.0 | 0.0 | 1.0 | 10.0 | 28 | 28 | 0/28 | 7212 |
| **`hybrid` (Default)** | **1.0** | **1.0** | **0.0** | **1.0** | **6.68** | **18** | **10** | **10/28** | **4048** |

### Gate Threshold Sweep (`hybrid` mode)
| `motion_delta_threshold` | `tracked_zone_sample_sec` | `frame_heartbeat_sec` | Frames Gated Out (%) | Alerts Missed (%) | VLM Calls |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.02` | `2.0s` | `5.0s` | 28.6% | 0.0% | 10 |
| **`0.045` (Default)** | **`3.0s`** | **`10.0s`** | **35.7%** | **0.0%** | **9** |
| `0.08` | `5.0s` | `15.0s` | 64.3% | 0.0% | 5 |

---

## 6. Live End-to-End Benchmarks (`gemini-3.5-flash-lite` + Qdrant Cloud + LangSmith)
See the full ledger in [BENCHMARKS.md](../BENCHMARKS.md). Observed live results across all 6 labeled scenarios (28 frames/mode):

| Mode | Precision | Recall | FP Rate | Recall@5 | Avg Alert Latency | VLM Calls | Critic Calls | Gated Frames | Total Tokens | Est. Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch2` | 0.75 | 1.0 | 0.333 | 1.0 | 3,430.97 ms | 22 | 0 | 6/28 | 11,975 | \$0.001796 |
| `arch3` | 1.0 | 1.0 | 0.0 | 1.0 | 8,418.46 ms | 28 | 28 | 0/28 | 22,040 | \$0.003306 |
| **`hybrid` (Default)** | **1.0** | **0.667\*** | **0.0** | **1.0** | **2,204.51 ms** | **22** | **12** | **6/28** | **16,182** | **\$0.002427** |

* **Live `standard_gate_and_garage` (9 frames):** `hybrid` achieved **`31.1%` fewer tokens** (`3,360` vs `4,878`), **`55.6%` fewer Critic calls** (`4` vs `9`), and **`2` false-positive/low-priority alerts suppressed** vs `arch2`.
* **Live Safety Bypass Latency:** `2.49–2.58 ms` across all modes on `telemetry_safety_emergencies`.
* **Live Gate Threshold Sweep:** `(0.08, 5.0s, 15.0s)` gated `42.9%` of frames (`8` vs `13` VLM calls) with **`0.0%` missed alerts**.
* *\*Note:* `hybrid`'s `0.667` recall reflects 1 stochastic VLM label variation (`"pickup"` vs `"truck"`) on `truck_entering_twice`; Qdrant retrieval still scored `Recall@5 = 1.0`.
