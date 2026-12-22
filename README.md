# FlytBase Drone Security Analyst Agent

Autonomous property-monitoring **Drone Security Analyst Agent** built with **FastAPI**, **LangChain**, **LangGraph**, **LangSmith**, **Qdrant**, and **SQLite**—optimized for **Render (512 MB RAM)**.

## Key Capabilities
- **Multi-Mode Architecture (`pipeline_mode` Flag):**
  - `hybrid` *(default)*: Path A Fast Reflex Gate + Stateful LangGraph + Qdrant Re-ID + **Conditional Critic** on candidate alerts.
  - `arch2`: Dual-Path Reflex + Deep LangGraph + Qdrant Re-ID (no Critic verification).
  - `arch3`: Full Multi-Agent Critic Pipeline on every frame (bypassing Reflex Gate).
- **Multimodal Ingestion:** OpenCV keyframe/motion-delta sampler for uploaded/synthetic MP4s **plus** simulated frame+telemetry scenario streams.
- **Qdrant Hybrid Frame Index:** Vector similarity + payload filtering (`zone`, `timestamp_sec`, `object_labels`, `severity`) + semantic entity Re-ID (`"blue Ford F150"` ≈ `"blue pickup truck"`).
- **LangGraph Analyst Q&A Agent:** Tool-calling ReAct / offline-grounded agent answering follow-up questions with timestamp citations.
- **Live Ops Dashboard + SSE:** Real-time frame streaming, alerts & AI recommendations, frame search, Q&A chat, and 3-mode trade-off comparison table.

---

## Local Quickstart

```bash
uv venv .venv
uv pip install -e ".[dev]"
copy .env.example .env   # optional: add GOOGLE_API_KEY, QDRANT_URL/KEY, LANGSMITH_API_KEY
.\.venv\Scripts\uvicorn.exe drone_analyst.app:app --reload --port 8000
```

Open `http://localhost:8000`. *(Runs cleanly even without API keys via deterministic fallback + Qdrant `:memory:`.)*

### Run Tests & 3-Mode CLI Benchmarks
```bash
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe -m drone_analyst.benchmark --compare-all --scenario standard_gate_and_garage
.\.venv\Scripts\python.exe -m drone_analyst.benchmark --mode hybrid --scenario midnight_intrusion_stress
```

---

## Deploy to Render (Free Tier / 512 MB)
1. Push repo to GitHub (includes [`render.yaml`](render.yaml)).
2. In Render Dashboard: **New + → Blueprint** (or **Web Service**), connect this repo.
3. Set Environment Variables (from [`.env.example`](.env.example)):
   - `GOOGLE_API_KEY` *(for Gemini Vision, Reasoning & Embeddings)*
   - `QDRANT_URL` & `QDRANT_API_KEY` *(Qdrant Cloud 1 GB Free Cluster for persistence across sleeps)*
   - `LANGSMITH_API_KEY` & `LANGSMITH_TRACING=true` *(optional, for live trace waterfalls)*
4. Render serves the dashboard and API at `https://<your-service>.onrender.com`.

---

## Documentation
- [End-to-End & Accuracy Benchmarks](BENCHMARKS.md)
- [Feature Specification](docs/FEATURE_SPEC.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Decisions & Trade-Off Analysis](docs/DECISIONS_AND_TRADEOFFS.md)
- [Report Outline & 5–8 Min Video Script](docs/REPORT_OUTLINE_AND_VIDEO_SCRIPT.md)
- [Changelog](CHANGELOG.md)
