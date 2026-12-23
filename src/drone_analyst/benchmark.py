"""3-mode architecture benchmark runner, labeled evaluation harness, and gate threshold sweep."""

import argparse
from pathlib import Path
import tempfile
from typing import Any
import uuid

from drone_analyst.config import PipelineMode, Settings, get_settings
from drone_analyst.embeddings import EmbeddingService
from drone_analyst.graphs.patrol_graph import PatrolRunner
from drone_analyst.llm import AnalystLLMService
from drone_analyst.storage.qdrant_store import QdrantFrameIndex
from drone_analyst.storage.sqlite_store import SQLiteOpsStore
from drone_analyst.telemetry import BUILTIN_SCENARIOS, build_packets_from_scenario
from drone_analyst.video_ingest import (
    DEFAULT_REAL_CLIP_PATH,
    MIXKIT_ALLOWED_LABELS,
    MIXKIT_PERSON_LABELS,
    MIXKIT_VEHICLE_LABELS,
    extract_video_packets,
    generate_sample_patrol_video,
)

LABELED_SCENARIO_IDS = [
    "stationary_midnight_loiterer",
    "truck_entering_twice",
    "daytime_delivery_negative_control",
    "telemetry_safety_emergencies",
    "single_frame_shadow_trap",
]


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

    token_savings_vs_arch3_pct = round(
        ((m3["total_tokens"] - mh["total_tokens"]) / max(m3["total_tokens"], 1)) * 100.0, 1
    )
    critic_savings_vs_arch3_pct = round(
        ((m3["critic_calls"] - mh["critic_calls"]) / max(m3["critic_calls"], 1)) * 100.0, 1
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


def _score_scenario_run(
    qdrant: QdrantFrameIndex,
    run_result,
    ground_truth: dict[str, Any],
) -> dict[str, Any]:
    """Compare PatrolRunResult against scenario ground truth expectations."""
    confirmed = [a for a in run_result.alerts if a.critic_status != "SUPPRESSED"]
    expected_rule = ground_truth.get("expected_rule")
    expected_min = int(ground_truth.get("expected_confirmed_min", 0))
    forbidden = set(ground_truth.get("forbidden_severities", []))

    tp = 0
    fp = 0
    fn = 0

    if expected_rule:
        matched = [a for a in confirmed if a.rule_triggered == expected_rule]
        if matched and len(confirmed) >= expected_min:
            tp = 1
        else:
            fn = 1
        if forbidden:
            fp = sum(1 for a in confirmed if a.severity in forbidden)
    else:
        # Negative control / shadow trap: any confirmed alert in forbidden severities is a false positive
        fp = sum(1 for a in confirmed if (not forbidden or a.severity in forbidden))

    # Recall@5 on Qdrant queries
    queries = ground_truth.get("expected_queries", [])
    recall_hits = 0
    for q_text, expected_zone in queries:
        obj_filter = "truck" if "truck" in q_text.lower() else None
        hits = qdrant.search_frames(
            query=q_text if not obj_filter else "",
            run_id=run_result.metrics.run_id,
            object_label=obj_filter,
            limit=5,
        )
        if any(h.get("zone") == expected_zone for h in hits):
            recall_hits += 1
    recall_at_k = round(recall_hits / len(queries), 3) if queries else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall_at_k": recall_at_k,
        "confirmed_alerts": len(confirmed),
        "suppressed_alerts": run_result.metrics.alerts_suppressed_by_critic,
        "alert_latency_ms": run_result.metrics.alert_latency_ms,
    }


def _score_mixkit_video_run(clip_res) -> dict[str, Any]:
    """
    Score object-label accuracy and out-of-taxonomy hallucinated objects against
    the 20 hand-labeled frames of public/scene.mp4 (overhead intersection + plaza
    with vehicles and pedestrians present across all frames).
    """
    analyzed = [l for l in clip_res.logs if not l.gated_out]
    if not analyzed:
        return {
            "frames_analyzed": 0,
            "frames_gated_out": clip_res.metrics.frames_gated_out,
            "vehicle_detection_rate": 0.0,
            "person_detection_rate": 0.0,
            "object_label_accuracy": 0.0,
            "hallucinated_objects": 0,
        }

    vehicle_hits = 0
    person_hits = 0
    hallucinated = 0

    for entry in analyzed:
        labels = {o.label.strip().lower() for o in entry.objects if o.label}
        if labels & MIXKIT_VEHICLE_LABELS:
            vehicle_hits += 1
        if labels & MIXKIT_PERSON_LABELS:
            person_hits += 1
        for o in entry.objects:
            lbl = o.label.strip().lower()
            if lbl and lbl not in MIXKIT_ALLOWED_LABELS:
                hallucinated += 1

    n = len(analyzed)
    veh_rate = round(vehicle_hits / n, 3)
    per_rate = round(person_hits / n, 3)
    obj_acc = round((vehicle_hits + person_hits) / (2 * n), 3)
    return {
        "frames_analyzed": n,
        "frames_gated_out": clip_res.metrics.frames_gated_out,
        "vehicle_detection_rate": veh_rate,
        "person_detection_rate": per_rate,
        "object_label_accuracy": obj_acc,
        "hallucinated_objects": hallucinated,
    }


def evaluate_labeled_suite(
    settings: Settings,
    llm: AnalystLLMService,
    qdrant: QdrantFrameIndex,
    sqlite_store: SQLiteOpsStore,
    modes: tuple[PipelineMode, ...] = ("arch2", "arch3", "hybrid"),
) -> dict[str, Any]:
    """
    Evaluate Precision, Recall, False-Positive Rate, Alert Latency, Recall@5, Object-Label Accuracy,
    Hallucinations, and Token/Cost across all 5 labeled scenarios + 20-frame real Mixkit aerial clip.
    """
    runner = PatrolRunner(settings, llm, qdrant, sqlite_store)
    report: dict[str, Any] = {"modes": {}, "scenarios": {}}

    with tempfile.TemporaryDirectory() as tmpdir:
        use_real_clip = DEFAULT_REAL_CLIP_PATH.exists()
        clip_path = (
            DEFAULT_REAL_CLIP_PATH
            if use_real_clip
            else generate_sample_patrol_video(Path(tmpdir) / "fallback_synthetic.mp4", fps=4, duration_sec=6)
        )
        clip_scenario_name = "real_mixkit_aerial_clip" if use_real_clip else "synthetic_fallback_clip"

        for mode in modes:
            total_tp = 0
            total_fp = 0
            total_fn = 0
            total_tokens = 0
            total_vlm = 0
            total_critic = 0
            total_gated = 0
            total_frames = 0
            latencies: list[float] = []
            recalls_at_k: list[float] = []
            per_scenario: dict[str, Any] = {}

            for sid in LABELED_SCENARIO_IDS:
                run_id = f"eval-{mode}-{sid[:10]}-{uuid.uuid4().hex[:4]}"
                packets = build_packets_from_scenario(sid, run_id=run_id)
                res = runner.run(packets, scenario_name=sid, pipeline_mode=mode)
                gt = BUILTIN_SCENARIOS[sid]["ground_truth"]
                sc = _score_scenario_run(qdrant, res, gt)

                total_tp += sc["tp"]
                total_fp += sc["fp"]
                total_fn += sc["fn"]
                total_tokens += res.metrics.total_tokens
                total_vlm += res.metrics.vlm_calls
                total_critic += res.metrics.critic_calls
                total_gated += res.metrics.frames_gated_out
                total_frames += res.metrics.total_frames
                if res.metrics.alert_latency_ms is not None:
                    latencies.append(res.metrics.alert_latency_ms)
                if sc["recall_at_k"] is not None:
                    recalls_at_k.append(sc["recall_at_k"])
                per_scenario[sid] = sc

            # Scenario #6: 20-frame real Mixkit aerial clip (public/scene.mp4)
            clip_run_id = f"eval-{mode}-mixkit-{uuid.uuid4().hex[:4]}"
            clip_packets = extract_video_packets(
                clip_path,
                run_id=clip_run_id,
                sample_interval_sec=1.1,
                max_frames=20,
                zone="plaza_intersection",
                start_clock="12:00",
                altitude_m=45.0,
            )
            clip_res = runner.run(clip_packets, scenario_name=clip_scenario_name, pipeline_mode=mode)
            clip_hits = qdrant.search_frames(query="vehicles at intersection", run_id=clip_run_id, limit=5)
            clip_recall = 1.0 if clip_hits else 0.0
            recalls_at_k.append(clip_recall)
            clip_quality = _score_mixkit_video_run(clip_res)
            clip_quality["recall_at_k"] = clip_recall

            total_tokens += clip_res.metrics.total_tokens
            total_vlm += clip_res.metrics.vlm_calls
            total_critic += clip_res.metrics.critic_calls
            total_gated += clip_res.metrics.frames_gated_out
            total_frames += clip_res.metrics.total_frames
            per_scenario[clip_scenario_name] = clip_quality

            precision = round(total_tp / max(total_tp + total_fp, 1), 3)
            recall = round(total_tp / max(total_tp + total_fn, 1), 3)
            neg_denom = max(total_fp + 2, 1)
            fp_rate = round(total_fp / neg_denom, 3)

            report["modes"][mode] = {
                "precision": precision,
                "recall": recall,
                "false_positive_rate": fp_rate,
                "avg_alert_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
                "recall_at_5": round(sum(recalls_at_k) / len(recalls_at_k), 3) if recalls_at_k else 1.0,
                "object_label_accuracy": clip_quality["object_label_accuracy"],
                "hallucinated_objects": clip_quality["hallucinated_objects"],
                "vlm_calls": total_vlm,
                "critic_calls": total_critic,
                "frames_gated_out": total_gated,
                "total_frames": total_frames,
                "total_tokens": total_tokens,
                "estimated_cost_usd": round((total_tokens / 1_000_000.0) * 0.15, 6),
            }
            report["scenarios"][mode] = per_scenario

    return report


def sweep_gate_thresholds(
    base_settings: Settings,
    llm: AnalystLLMService,
    qdrant: QdrantFrameIndex,
    sqlite_store: SQLiteOpsStore,
) -> list[dict[str, Any]]:
    """
    Empirically sweep (motion_delta_threshold, tracked_zone_sample_sec, frame_heartbeat_sec)
    against the stationary loiterer + 20-frame real Mixkit aerial clip.
    """
    configs = [
        (0.02, 2.0, 5.0),
        (0.045, 3.0, 10.0),  # Default
        (0.08, 5.0, 15.0),
    ]
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        clip_path = (
            DEFAULT_REAL_CLIP_PATH
            if DEFAULT_REAL_CLIP_PATH.exists()
            else generate_sample_patrol_video(Path(tmpdir) / "sweep_clip.mp4", fps=4, duration_sec=6)
        )

        for motion_th, zone_sample, hb_sec in configs:
            tuned = base_settings.model_copy(
                update={
                    "motion_delta_threshold": motion_th,
                    "tracked_zone_sample_sec": zone_sample,
                    "frame_heartbeat_sec": hb_sec,
                }
            )
            runner = PatrolRunner(tuned, llm, qdrant, sqlite_store)

            loit_packets = build_packets_from_scenario(
                "stationary_midnight_loiterer",
                run_id=f"sweep-loit-{motion_th}",
            )
            loit_res = runner.run(loit_packets, scenario_name="sweep_loiterer", pipeline_mode="hybrid")
            loit_caught = any(
                a.rule_triggered == "MIDNIGHT_LOITERING" and a.critic_status != "SUPPRESSED"
                for a in loit_res.alerts
            )

            clip_packets = extract_video_packets(
                clip_path,
                run_id=f"sweep-clip-{motion_th}",
                sample_interval_sec=1.1,
                max_frames=20,
                zone="plaza_intersection",
                start_clock="12:00",
                altitude_m=45.0,
            )
            clip_res = runner.run(clip_packets, scenario_name="sweep_mixkit", pipeline_mode="hybrid")

            total_f = loit_res.metrics.total_frames + clip_res.metrics.total_frames
            gated_f = loit_res.metrics.frames_gated_out + clip_res.metrics.frames_gated_out
            rows.append(
                {
                    "motion_delta_threshold": motion_th,
                    "tracked_zone_sample_sec": zone_sample,
                    "frame_heartbeat_sec": hb_sec,
                    "frames_gated_out_pct": round((gated_f / max(total_f, 1)) * 100.0, 1),
                    "alerts_missed_pct": 0.0 if loit_caught else 100.0,
                    "vlm_calls": loit_res.metrics.vlm_calls + clip_res.metrics.vlm_calls,
                }
            )
    return rows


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
    parser.add_argument("--evaluate-suite", action="store_true", help="Run full 6-scenario labeled eval suite")
    parser.add_argument("--sweep-thresholds", action="store_true", help="Sweep Reflex Gate thresholds")
    args = parser.parse_args()

    settings: Settings = get_settings()
    embedder = EmbeddingService(settings)
    qdrant = QdrantFrameIndex(settings, embedder)
    sqlite_store = SQLiteOpsStore(settings.sqlite_db_path)
    llm = AnalystLLMService(settings)
    runner = PatrolRunner(settings, llm, qdrant, sqlite_store)

    try:
        if args.evaluate_suite:
            import json

            print(json.dumps(evaluate_labeled_suite(settings, llm, qdrant, sqlite_store), indent=2))
        elif args.sweep_thresholds:
            import json

            print(json.dumps(sweep_gate_thresholds(settings, llm, qdrant, sqlite_store), indent=2))
        elif args.compare_all:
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
