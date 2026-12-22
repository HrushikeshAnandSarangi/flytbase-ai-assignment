# Changelog

All notable changes to the **FlytBase Drone Security Analyst Agent** project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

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
