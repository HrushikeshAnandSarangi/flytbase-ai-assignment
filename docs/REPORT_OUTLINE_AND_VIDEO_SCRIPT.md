# Submission Guide: Report Outline & 5–8 Min Video Script

Use this guide when creating your **PDF/Google Doc Report** and recording your **5–8 minute voiced walkthrough**.

---

## Part A: Report Structure (PDF / Google Doc via Public Drive Link)

1. **Feature Spec & Property-Owner Value**
   * Summarize [FEATURE_SPEC.md](FEATURE_SPEC.md): automated 24/7 patrol monitoring, real-time alert recommendations, cross-patrol entity memory, and natural-language frame search.
2. **System Architecture & Design Decisions**
   * Include the Mermaid diagram from [ARCHITECTURE.md](ARCHITECTURE.md).
   * Explain why **Dual-Path Reflex + LangGraph + Conditional Critic (`hybrid`)** beats naive every-frame VLM polling and why **Qdrant** replaces brute-force search (hybrid vector+payload filters + fuzzy Re-ID).
3. **Tool Choices & Trade-Offs (with Evidence)**
   * Pull directly from [DECISIONS_AND_TRADEOFFS.md](DECISIONS_AND_TRADEOFFS.md):
     * Python/FastAPI + LangGraph vs. Rust / linear chains (48h velocity + native LangSmith within 512 MB Render cap).
     * Gemini Flash vs. OpenAI / local CLIP/BLIP (Render RAM constraint).
     * Qdrant Cloud + SQLite vs. SQLite-only / local vectors (Render ephemeral disk persistence + semantic Re-ID).
4. **Empirical Mode Benchmarks (`arch2` vs `arch3` vs `hybrid`)**
   * Paste the observed comparison tables from `DECISIONS_AND_TRADEOFFS.md` (and screenshot your live Render UI table + LangSmith trace waterfall).
5. **Testing & Validation**
   * Detail the `18` automated `pytest` cases covering schemas, Qdrant hybrid search & phrasing-drift Re-ID, OpenCV video ingestion, LangGraph multi-mode alerts, and FastAPI/SSE endpoints.
6. **AI Tool Usage & Process**
   * Document concretely how you broke down the problem, directed your AI coding agent (rules for commit/push + `CHANGELOG.md`, architectural trade-off evaluation, adding the `pipeline_mode` benchmark flags, catching UTF-16 `README.md` and reflex-gate edge cases).
7. **Next Steps & Production Scalability**
   * Edge deployment of Path A Reflex Gate onto the drone dock / Jetson, Qdrant collection sharding per `property_id`, live RTSP WebRTC ingestion, and human-in-the-loop alert feedback tuning.

---

## Part B: 5–8 Minute Voiced Video Walkthrough Script

### Minute 0:00 – 1:15 (~20% Process)
* Show your workspace, `docs/FEATURE_SPEC.md`, `docs/ARCHITECTURE.md`, and `CHANGELOG.md`.
* Explain how you started: framed the problem around a docked drone's real constraints (don't burn VLM tokens on static frames, don't lose context across a 24h patrol, and avoid single-frame alert hallucinations).
* Show how you compared architectures (`arch2`, `arch3`, `hybrid`) and added the `pipeline_mode` flag so trade-offs could be measured empirically.

### Minute 1:15 – 6:30 (~80% Live Demo on Deployed Render URL)
1. **Live SSE Patrol (`hybrid` mode):** Run `standard_gate_and_garage` live; point out static frames gated out, repeat `"blue Ford F150"` detection (`2x`), 1-frame noise alert suppressed by Critic, and confirmed `"Person loitering at main gate"` alert + recommendation.
2. **One-Sentence Summary & Qdrant Frame Search:** Show `"Show all truck events"` and semantic query `"delivery vehicle"` returning Qdrant hits with similarity scores + timestamps.
3. **LangGraph Follow-Up Q&A:** Ask `"What objects were in the video?"` and `"Were any midnight alerts confirmed or suppressed?"` — highlight the tool badges (`get_patrol_alerts`, `search_frames_semantic`).
4. **Video Upload / Synthetic MP4 + Custom Telemetry Test:** Click **Generate & Analyze Sample MP4** (or upload a clip) and run a custom dynamic midnight scenario in Tab 3.
5. **3-Mode Trade-Off Comparison & LangSmith:** Click **Compare All 3 Modes**, walk through the live `arch2` vs `arch3` vs `hybrid` table, and briefly show a LangSmith trace waterfall (if configured).

### Minute 6:30 – 7:15 (Wrap-Up & Scale)
* Summarize how Path A moves to the drone dock edge in production and why Qdrant + LangGraph scales cleanly across multi-drone property fleets.
