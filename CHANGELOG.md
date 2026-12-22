# Changelog

All notable changes to the **FlytBase Drone Security Analyst Agent** project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.0] - 2026-12-23
### Added
- Created `docs/FEATURE_SPEC.md` defining property-owner value proposition, 3 core requirements, expected output formats, and `pipeline_mode` flag semantics (`hybrid` default, `arch2`, `arch3`).
- Created `docs/ARCHITECTURE.md` detailing the unified FastAPI + LangChain + LangGraph + LangSmith + Qdrant + SQLite architecture, mode-flag graph routing, data schemas, and Render 512 MB memory design.
- Created `docs/DECISIONS_AND_TRADEOFFS.md` capturing architecture-wise, technology-wise, and phase-wise advantages, disadvantages, trade-offs, and benchmark metric definitions.
- Initialized `CHANGELOG.md` to track every feature, bugfix, and experiment across phases.
