"""3-mode architecture benchmark runner and CLI (--mode hybrid|arch2|arch3 or --compare-all)."""

import argparse
from typing import Any
import uuid

from drone_analyst.config import PipelineMode, Settings, get_settings
from drone_analyst.embeddings import EmbeddingService
from drone_analyst.graphs.patrol_graph import PatrolRunner
from drone_analyst.llm import AnalystLLMService
from drone_analyst.storage.qdrant_store import QdrantFrameIndex
from drone_analyst.storage.sqlite_store import SQLiteOpsStore
from drone_analyst.telemetry import BUILTIN_SCENARIOS, build_packets_from_scenario


def run_three_mode_benchmark(
    runner: PatrolRunner,
    scenario_id: str = "standard_gate_and_garage",
) -> dict[str, Any]:
    """Run a single scenario across arch2, arch3, and hybrid, returning comparative metrics."""
    modes: list[PipelineMode] = ["arch2", "arch3", "hybrid"]
    results_by_mode: dict[str, dict[str, Any]] = {}

    for mode in modes:
        run_id = f"bench-{mode}-{uuid.uuid4().hex[:6]}"
        packets = build_packets_from_scenario(scenario_id, run_id=run_id)
        res = runner.run(packets, scenario_name=scenario_id, pipeline_mode=mode)
        results_by_mode[mode] = res.metrics.model_dump()

    m2 = results_by_mode["arch2"]
    m3 = results_by_mode["arch3"]
    mh = results_by_mode["hybrid"]

    token_savings_vs_arch3_pct = (
        round(((m3["total_tokens"] - mh["total_tokens"]) / max(m3["total_tokens"], 1)) * 100.0, 1)
    )
    critic_savings_vs_arch3_pct = (
        round(((m3["critic_calls"] - mh["critic_calls"]) / max(m3["critic_calls"], 1)) * 100.0, 1)
    )
    noise_suppressed_vs_arch2 = mh["alerts_suppressed_by_critic"] - m2["alerts_suppressed_by_critic"]

    return {
        "scenario_id": scenario_id,
        "modes": results_by_mode,
        "tradeoff_summary": {
            "hybrid_token_savings_vs_arch3_pct": token_savings_vs_arch3_pct,
            "hybrid_critic_savings_vs_arch3_pct": critic_savings_vs_arch3_pct,
            "hybrid_false_positives_suppressed_vs_arch2": noise_suppressed_vs_arch2,
            "hybrid_frames_gated_out": mh["frames_gated_out"],
        },
    }


def format_markdown_table(benchmark: dict[str, Any]) -> str:
    """Format benchmark results into a clean Markdown table for docs/reports."""
    lines = [
        f"### Benchmark: `{benchmark['scenario_id']}`",
        "",
        "| Mode | Gated Out | VLM Calls | Critic Calls | Confirmed Alerts | Suppressed Noise | Total Tokens | Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode in ("arch2", "arch3", "hybrid"):
        m = benchmark["modes"][mode]
        lines.append(
            f"| `{mode}` | {m['frames_gated_out']}/{m['total_frames']} | {m['vlm_calls']} | "
            f"{m['critic_calls']} | {m['alerts_confirmed']} | {m['alerts_suppressed_by_critic']} | "
            f"{m['total_tokens']} | {m['total_run_ms']} |"
        )
    s = benchmark["tradeoff_summary"]
    lines.append("")
    lines.append(
        f"- **Hybrid vs Arch3:** `{s['hybrid_token_savings_vs_arch3_pct']}%` fewer tokens and "
        f"`{s['hybrid_critic_savings_vs_arch3_pct']}%` fewer Critic calls."
    )
    lines.append(
        f"- **Hybrid vs Arch2:** suppressed `{s['hybrid_false_positives_suppressed_vs_arch2']}` false-positive candidate alert(s) "
        f"while gating `{s['hybrid_frames_gated_out']}` static frame(s)."
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="FlytBase Drone Security Analyst Benchmark CLI")
    parser.add_argument(
        "--scenario",
        default="standard_gate_and_garage",
        choices=list(BUILTIN_SCENARIOS.keys()),
    )
    parser.add_argument("--mode", default="hybrid", choices=["hybrid", "arch2", "arch3"])
    parser.add_argument("--compare-all", action="store_true", help="Run arch2, arch3, and hybrid comparison")
    args = parser.parse_args()

    settings: Settings = get_settings()
    embedder = EmbeddingService(settings)
    qdrant = QdrantFrameIndex(settings, embedder)
    sqlite_store = SQLiteOpsStore(settings.sqlite_db_path)
    llm = AnalystLLMService(settings)
    runner = PatrolRunner(settings, llm, qdrant, sqlite_store)

    try:
        if args.compare_all:
            bench = run_three_mode_benchmark(runner, scenario_id=args.scenario)
            print(format_markdown_table(bench))
        else:
            run_id = f"cli-{args.mode}-{uuid.uuid4().hex[:6]}"
            packets = build_packets_from_scenario(args.scenario, run_id=run_id)
            res = runner.run(packets, scenario_name=args.scenario, pipeline_mode=args.mode)
            print(res.metrics.model_dump_json(indent=2))
    finally:
        sqlite_store.close()


if __name__ == "__main__":
    main()
