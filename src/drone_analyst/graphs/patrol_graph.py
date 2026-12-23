"""Multi-mode LangGraph StateGraph supporting hybrid (default), arch2, and arch3 pipelines."""

import time
from typing import Any, Callable, TypedDict
import uuid

from langgraph.graph import END, StateGraph
from langsmith import traceable

from drone_analyst.config import PipelineMode, Settings
from drone_analyst.llm import AnalystLLMService
from drone_analyst.rules import (
    evaluate_policy_rules,
    evaluate_reflex_gate,
    evaluate_telemetry_safety,
)
from drone_analyst.schemas import (
    AlertEvent,
    DetectedObject,
    EntityVisitState,
    FrameLogEntry,
    FrameTelemetryPacket,
    PatrolRunResult,
    RunMetrics,
    VisionObservation,
)
from drone_analyst.storage.qdrant_store import QdrantFrameIndex
from drone_analyst.storage.sqlite_store import SQLiteOpsStore
from drone_analyst.video_ingest import annotate_frame_bboxes


class PatrolState(TypedDict):
    """Shared graph state flowing across every frame in a patrol session."""

    run_id: str
    scenario_name: str
    pipeline_mode: PipelineMode
    packets: list[dict[str, Any]]
    cursor: int
    current_packet: dict[str, Any] | None
    safety_fired_current: bool
    gated_out: bool
    gate_reason: str
    current_observation: dict[str, Any] | None
    current_entities: list[str]
    entered_entities: list[str]
    exited_entities: list[str]
    repeat_notes: list[str]
    current_person_dwell_sec: float
    candidate_alert: dict[str, Any] | None
    critic_verdict: dict[str, Any] | None
    last_analyzed_sec: float | None
    entity_counts: dict[str, int]
    entity_visits: dict[str, dict[str, Any]]
    zone_person_streaks: dict[str, int]
    logs: list[dict[str, Any]]
    alerts: list[dict[str, Any]]
    frames_gated_out: int
    vlm_calls: int
    critic_calls: int
    total_tokens: int
    alerts_candidate: int
    alerts_confirmed: int
    alerts_suppressed: int
    frame_started_perf: float
    run_started_perf: float
    summary: str


def _normalize_entity_key(obj: DetectedObject) -> str:
    return obj.canonical_name().lower()


_VEHICLE_LABELS = ("truck", "pickup", "pickup truck", "van", "car", "suv", "sedan", "vehicle")


def _is_vehicle_object(obj: DetectedObject) -> bool:
    lbl = obj.label.lower()
    canon = obj.canonical_name().lower()
    return any(v in lbl or v in canon for v in (*_VEHICLE_LABELS, "f150", "ford"))


class PatrolRunner:
    """Compiles and executes the multi-mode LangGraph Patrol Pipeline."""

    def __init__(
        self,
        settings: Settings,
        llm: AnalystLLMService,
        qdrant: QdrantFrameIndex,
        sqlite_store: SQLiteOpsStore,
        event_callback: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.settings = settings
        self.llm = llm
        self.qdrant = qdrant
        self.sqlite_store = sqlite_store
        self.event_callback = event_callback
        self._frame_images: dict[int, str] = {}
        self.graph = self._compile_graph()

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_callback is not None:
            self.event_callback({"type": event_type, "data": payload})

    def _compile_graph(self):
        builder = StateGraph(PatrolState)

        builder.add_node("load_next_packet", self._node_load_next_packet)
        builder.add_node("telemetry_safety_check", self._node_telemetry_safety_check)
        builder.add_node("reflex_gate", self._node_reflex_gate)
        builder.add_node("record_gated", self._node_record_gated)
        builder.add_node("vision_analyze", self._node_vision_analyze)
        builder.add_node("temporal_reid", self._node_temporal_reid)
        builder.add_node("policy_evaluate", self._node_policy_evaluate)
        builder.add_node("critic_verify", self._node_critic_verify)
        builder.add_node("index_frame", self._node_index_frame)
        builder.add_node("summarize_patrol", self._node_summarize_patrol)

        builder.set_entry_point("load_next_packet")

        builder.add_conditional_edges(
            "load_next_packet",
            self._route_has_packet,
            {"process": "telemetry_safety_check", "done": "summarize_patrol"},
        )
        builder.add_edge("telemetry_safety_check", "reflex_gate")
        builder.add_conditional_edges(
            "reflex_gate",
            self._route_after_reflex,
            {"gated": "record_gated", "analyze": "vision_analyze"},
        )
        builder.add_edge("record_gated", "load_next_packet")
        builder.add_edge("vision_analyze", "temporal_reid")
        builder.add_edge("temporal_reid", "policy_evaluate")
        builder.add_conditional_edges(
            "policy_evaluate",
            self._route_after_policy,
            {"critic": "critic_verify", "index": "index_frame"},
        )
        builder.add_edge("critic_verify", "index_frame")
        builder.add_edge("index_frame", "load_next_packet")
        builder.add_edge("summarize_patrol", END)

        return builder.compile()

    def _node_load_next_packet(self, state: PatrolState) -> dict[str, Any]:
        cursor = state["cursor"]
        packets = state["packets"]
        if cursor >= len(packets):
            return {"current_packet": None}
        return {
            "current_packet": packets[cursor],
            "safety_fired_current": False,
            "gated_out": False,
            "gate_reason": "",
            "current_observation": None,
            "current_entities": [],
            "entered_entities": [],
            "exited_entities": [],
            "repeat_notes": [],
            "current_person_dwell_sec": 0.0,
            "candidate_alert": None,
            "critic_verdict": None,
            "frame_started_perf": time.perf_counter(),
        }

    def _route_has_packet(self, state: PatrolState) -> str:
        return "done" if state["current_packet"] is None else "process"

    def _node_telemetry_safety_check(self, state: PatrolState) -> dict[str, Any]:
        """Deterministic safety check that bypasses both Reflex Gate and Critic."""
        pkt = FrameTelemetryPacket(**state["current_packet"])
        safety_dicts = evaluate_telemetry_safety(pkt, self.settings)
        if not safety_dicts:
            return {"safety_fired_current": False}

        alerts = list(state["alerts"])
        latency_ms = round((time.perf_counter() - state["frame_started_perf"]) * 1000.0, 2)
        raw_img = pkt.image_b64 or self._frame_images.get(pkt.frame_index)
        annotated_img = (
            annotate_frame_bboxes(
                raw_img,
                [],
                alert_triggered=True,
                hud_label=f"SAFETY ALERT | {pkt.clock_time} | {pkt.zone}",
            )
            if raw_img
            else None
        )
        for sd in safety_dicts:
            alert = AlertEvent(
                alert_id=str(uuid.uuid4())[:8],
                run_id=state["run_id"],
                frame_index=pkt.frame_index,
                clock_time=pkt.clock_time,
                zone=pkt.zone,
                severity=sd["severity"],
                alert_source="TELEMETRY_SAFETY",
                rule_triggered=sd["rule_triggered"],
                message=sd["message"],
                recommendation=sd["recommendation"],
                critic_status="SKIPPED",
                critic_rationale="Deterministic telemetry safety bypass (Critic skipped).",
                alert_latency_ms=latency_ms,
                annotated_image_b64=annotated_img,
            )
            dumped = alert.model_dump()
            alerts.append(dumped)
            self._emit("alert_raised", dumped)

        n = len(safety_dicts)
        return {
            "safety_fired_current": True,
            "alerts": alerts,
            "alerts_candidate": state["alerts_candidate"] + n,
            "alerts_confirmed": state["alerts_confirmed"] + n,
        }

    def _node_reflex_gate(self, state: PatrolState) -> dict[str, Any]:
        pkt = FrameTelemetryPacket(**state["current_packet"])
        mode = state["pipeline_mode"]
        if mode == "arch3":
            return {"gated_out": False, "gate_reason": "arch3_full_pipeline"}

        zone_has_active_entity = any(
            v["status"] == "present" and v["last_zone"] == pkt.zone
            for v in state["entity_visits"].values()
        )
        should_analyze, reason = evaluate_reflex_gate(
            pkt,
            last_analyzed_sec=state["last_analyzed_sec"],
            zone_has_active_entity=zone_has_active_entity,
            heartbeat_sec=self.settings.frame_heartbeat_sec,
            tracked_zone_sample_sec=self.settings.tracked_zone_sample_sec,
            motion_threshold=self.settings.motion_delta_threshold,
        )
        return {"gated_out": not should_analyze, "gate_reason": reason}

    def _route_after_reflex(self, state: PatrolState) -> str:
        return "gated" if state["gated_out"] else "analyze"

    def _node_record_gated(self, state: PatrolState) -> dict[str, Any]:
        pkt = FrameTelemetryPacket(**state["current_packet"])
        latency_ms = round((time.perf_counter() - state["frame_started_perf"]) * 1000.0, 2)
        entry = FrameLogEntry(
            run_id=state["run_id"],
            frame_index=pkt.frame_index,
            timestamp_sec=pkt.timestamp_sec,
            clock_time=pkt.clock_time,
            zone=pkt.zone,
            latitude=pkt.latitude,
            longitude=pkt.longitude,
            altitude_m=pkt.altitude_m,
            gated_out=True,
            gate_reason=state["gate_reason"],
            caption=pkt.simulated_description or "Static frame gated by Path A Reflex.",
            activity="gated_static",
            objects=[],
            entities=[],
            severity="CRITICAL" if state["safety_fired_current"] else "INFO",
            log_line=f"[GATED] No significant motion at {pkt.zone}, {pkt.clock_time} ({state['gate_reason']}).",
            latency_ms=latency_ms,
            tokens_used=0,
            critic_status="SKIPPED",
        )
        dumped = entry.model_dump()
        self._emit("frame_gated", dumped)
        return {
            "cursor": state["cursor"] + 1,
            "frames_gated_out": state["frames_gated_out"] + 1,
            "logs": [*state["logs"], dumped],
        }

    def _node_vision_analyze(self, state: PatrolState) -> dict[str, Any]:
        pkt = FrameTelemetryPacket(**state["current_packet"])
        if not pkt.image_b64 and pkt.frame_index in self._frame_images:
            pkt = pkt.model_copy(update={"image_b64": self._frame_images[pkt.frame_index]})
        obs = self.llm.analyze_frame(pkt)
        return {
            "current_observation": obs.model_dump(),
            "vlm_calls": state["vlm_calls"] + 1,
            "total_tokens": state["total_tokens"] + obs.tokens_used,
            "last_analyzed_sec": pkt.timestamp_sec,
        }

    def _node_temporal_reid(self, state: PatrolState) -> dict[str, Any]:
        """Update Entity Visit State Machine (absent <-> present), Qdrant Re-ID, and timestamp dwell."""
        pkt = FrameTelemetryPacket(**state["current_packet"])
        obs = VisionObservation(**state["current_observation"])

        entity_visits = {k: dict(v) for k, v in state["entity_visits"].items()}
        entity_counts = dict(state["entity_counts"])
        zone_streaks = dict(state["zone_person_streaks"])

        current_entities: list[str] = []
        entered_entities: list[str] = []
        exited_entities: list[str] = []
        repeat_notes: list[str] = []

        resolved_keys_this_frame: set[str] = set()
        has_person = False
        max_person_dwell = 0.0

        # 1. Expire entities unseen beyond visit_absence_gap_sec -> present -> absent (EXITED)
        for ekey, vdata in entity_visits.items():
            if vdata["status"] == "present":
                gap = pkt.timestamp_sec - float(vdata["last_seen_sec"])
                if gap >= self.settings.visit_absence_gap_sec:
                    vdata["status"] = "absent"
                    vdata["events"] = [*vdata["events"], "EXITED"]
                    exited_entities.append(ekey)

        # 2. Match detected objects against active/prior visits & Qdrant Re-ID
        for obj in obs.objects:
            canonical = obj.canonical_name()
            current_entities.append(canonical)
            key = _normalize_entity_key(obj)
            if obj.label.lower() == "person":
                has_person = True

            if key not in entity_visits and _is_vehicle_object(obj):
                matches = self.qdrant.find_similar_entities(
                    entity_text=f"{canonical} entering {pkt.zone}",
                    run_id=state["run_id"],
                    object_labels=list(_VEHICLE_LABELS),
                    score_threshold=0.60,
                    limit=5,
                )
                if matches:
                    for m in matches:
                        prior_entities = m.get("entities") or []
                        matched = next((pe.lower() for pe in prior_entities if pe.lower() in entity_visits), None)
                        if matched:
                            key = matched
                            break

            resolved_keys_this_frame.add(key)
            existing = entity_visits.get(key)

            if existing is None:
                entity_visits[key] = EntityVisitState(
                    entity_key=key,
                    status="present",
                    visit_count=1,
                    first_seen_sec=pkt.timestamp_sec,
                    last_seen_sec=pkt.timestamp_sec,
                    last_zone=pkt.zone,
                    events=["ENTERED"],
                ).model_dump()
                entered_entities.append(key)
            elif existing["status"] == "absent" or (existing["last_zone"] != pkt.zone and obj.label.lower() != "person"):
                # Re-entry (absent -> present) OR vehicle moved to a new checkpoint zone
                if existing["status"] == "present":
                    existing["events"] = [*existing["events"], "EXITED"]
                existing["status"] = "present"
                existing["visit_count"] = int(existing["visit_count"]) + 1
                existing["first_seen_sec"] = pkt.timestamp_sec
                existing["last_seen_sec"] = pkt.timestamp_sec
                existing["last_zone"] = pkt.zone
                existing["events"] = [*existing["events"], "ENTERED"]
                entered_entities.append(key)
            else:
                # Continuous presence within same visit
                existing["last_seen_sec"] = pkt.timestamp_sec
                existing["last_zone"] = pkt.zone

            visit_obj = entity_visits[key]
            entity_counts[key] = int(visit_obj["visit_count"])
            if visit_obj["visit_count"] >= 2 and key in entered_entities:
                repeat_notes.append(f"{canonical} entered {visit_obj['visit_count']} times today")
            if obj.label.lower() == "person":
                dwell = pkt.timestamp_sec - float(visit_obj["first_seen_sec"])
                if dwell > max_person_dwell:
                    max_person_dwell = dwell

        # 3. If scanning the same zone and an entity previously present there is no longer visible, mark EXITED
        for ekey, vdata in entity_visits.items():
            if (
                vdata["status"] == "present"
                and vdata["last_zone"] == pkt.zone
                and ekey not in resolved_keys_this_frame
            ):
                vdata["status"] = "absent"
                vdata["events"] = [*vdata["events"], "EXITED"]
                exited_entities.append(ekey)

        if has_person:
            zone_streaks[pkt.zone] = zone_streaks.get(pkt.zone, 0) + 1
        else:
            zone_streaks[pkt.zone] = 0

        return {
            "entity_visits": entity_visits,
            "entity_counts": entity_counts,
            "zone_person_streaks": zone_streaks,
            "current_entities": current_entities,
            "entered_entities": entered_entities,
            "exited_entities": exited_entities,
            "repeat_notes": repeat_notes,
            "current_person_dwell_sec": round(max_person_dwell, 2),
        }

    def _node_policy_evaluate(self, state: PatrolState) -> dict[str, Any]:
        pkt = FrameTelemetryPacket(**state["current_packet"])
        obs = VisionObservation(**state["current_observation"])
        streak = state["zone_person_streaks"].get(pkt.zone, 0)

        candidate = evaluate_policy_rules(
            pkt,
            obs,
            repeat_counts=state["entity_counts"],
            zone_person_streak=streak,
            dwell_sec=state["current_person_dwell_sec"],
            loitering_dwell_threshold_sec=self.settings.loitering_dwell_threshold_sec,
            entered_repeat_entities=state["entered_entities"],
        )
        return {
            "candidate_alert": candidate,
            "alerts_candidate": state["alerts_candidate"] + (1 if candidate else 0),
        }

    def _route_after_policy(self, state: PatrolState) -> str:
        mode = state["pipeline_mode"]
        if mode == "arch3":
            return "critic"
        if mode == "hybrid" and state["candidate_alert"] is not None:
            return "critic"
        return "index"

    def _node_critic_verify(self, state: PatrolState) -> dict[str, Any]:
        pkt = FrameTelemetryPacket(**state["current_packet"])
        obs = VisionObservation(**state["current_observation"])
        neighbors = self.qdrant.get_recent_zone_frames(
            run_id=state["run_id"],
            zone=pkt.zone,
            before_frame_index=pkt.frame_index,
            limit=4,
        )
        verdict = self.llm.critique_alert(pkt, obs, state["candidate_alert"], neighbors)
        return {
            "critic_verdict": verdict.model_dump(),
            "critic_calls": state["critic_calls"] + 1,
            "total_tokens": state["total_tokens"] + verdict.tokens_used,
        }

    def _node_index_frame(self, state: PatrolState) -> dict[str, Any]:
        pkt = FrameTelemetryPacket(**state["current_packet"])
        obs = VisionObservation(**state["current_observation"])
        candidate = state["candidate_alert"]
        verdict = state["critic_verdict"]

        alerts = list(state["alerts"])
        alerts_confirmed = state["alerts_confirmed"]
        alerts_suppressed = state["alerts_suppressed"]
        frame_severity = "CRITICAL" if state["safety_fired_current"] else "INFO"
        critic_status = "SKIPPED"
        frame_elapsed_ms = round((time.perf_counter() - state["frame_started_perf"]) * 1000.0, 2)

        raw_img = pkt.image_b64 or self._frame_images.get(pkt.frame_index)
        is_visual_alert = candidate is not None and (verdict is None or verdict["confirmed"])
        annotated_img = (
            annotate_frame_bboxes(
                raw_img,
                obs.objects,
                alert_triggered=(is_visual_alert or state["safety_fired_current"]),
                hud_label=f"F{pkt.frame_index} | {pkt.clock_time} | {pkt.zone} | {candidate['rule_triggered'] if is_visual_alert else 'SCAN'}",
            )
            if raw_img
            else None
        )

        if candidate is not None:
            if verdict is None:
                critic_status = "SKIPPED"
                frame_severity = candidate["severity"]
                alerts_confirmed += 1
                alert = AlertEvent(
                    alert_id=str(uuid.uuid4())[:8],
                    run_id=state["run_id"],
                    frame_index=pkt.frame_index,
                    clock_time=pkt.clock_time,
                    zone=pkt.zone,
                    severity=candidate["severity"],
                    alert_source="CONTEXTUAL_VISUAL",
                    rule_triggered=candidate["rule_triggered"],
                    message=candidate["message"],
                    recommendation=candidate["recommendation"],
                    critic_status="SKIPPED",
                    critic_rationale="Arch 2 fast path (no Critic).",
                    alert_latency_ms=frame_elapsed_ms,
                    annotated_image_b64=annotated_img,
                )
                alerts.append(alert.model_dump())
                self._emit("alert_raised", alert.model_dump())
            elif verdict["confirmed"]:
                critic_status = "CONFIRMED"
                frame_severity = verdict["adjusted_severity"]
                alerts_confirmed += 1
                alert = AlertEvent(
                    alert_id=str(uuid.uuid4())[:8],
                    run_id=state["run_id"],
                    frame_index=pkt.frame_index,
                    clock_time=pkt.clock_time,
                    zone=pkt.zone,
                    severity=verdict["adjusted_severity"],
                    alert_source="CONTEXTUAL_VISUAL",
                    rule_triggered=candidate["rule_triggered"],
                    message=candidate["message"],
                    recommendation=candidate["recommendation"],
                    critic_status="CONFIRMED",
                    critic_rationale=verdict["rationale"],
                    alert_latency_ms=frame_elapsed_ms,
                    annotated_image_b64=annotated_img,
                )
                alerts.append(alert.model_dump())
                self._emit("alert_raised", alert.model_dump())
            else:
                critic_status = "SUPPRESSED"
                if not state["safety_fired_current"]:
                    frame_severity = "INFO"
                alerts_suppressed += 1
                alert = AlertEvent(
                    alert_id=str(uuid.uuid4())[:8],
                    run_id=state["run_id"],
                    frame_index=pkt.frame_index,
                    clock_time=pkt.clock_time,
                    zone=pkt.zone,
                    severity="INFO",
                    alert_source="CONTEXTUAL_VISUAL",
                    rule_triggered=candidate["rule_triggered"],
                    message=candidate["message"],
                    recommendation=candidate["recommendation"],
                    critic_status="SUPPRESSED",
                    critic_rationale=verdict["rationale"],
                    alert_latency_ms=frame_elapsed_ms,
                    annotated_image_b64=annotated_img,
                )
                alerts.append(alert.model_dump())
                self._emit("alert_suppressed", alert.model_dump())
        elif verdict is not None:
            critic_status = "CONFIRMED" if verdict["confirmed"] else "SUPPRESSED"

        zone_pretty = pkt.zone.replace("_", " ")
        if state["current_entities"]:
            primary = ", ".join(state["current_entities"])
            verb = "entered" if any(k in state["entered_entities"] for k in state["entity_visits"]) else "spotted at"
            log_line = f"{primary.capitalize()} {verb} {zone_pretty}, {pkt.clock_time}."
        else:
            log_line = f"{obs.caption} ({zone_pretty}, {pkt.clock_time})."
        if state["repeat_notes"]:
            log_line += f" [{'; '.join(state['repeat_notes'])}]"
        if state["exited_entities"]:
            log_line += f" [Exited: {', '.join(state['exited_entities'])}]"

        tokens_this_frame = obs.tokens_used + (verdict["tokens_used"] if verdict else 0)

        entry = FrameLogEntry(
            run_id=state["run_id"],
            frame_index=pkt.frame_index,
            timestamp_sec=pkt.timestamp_sec,
            clock_time=pkt.clock_time,
            zone=pkt.zone,
            latitude=pkt.latitude,
            longitude=pkt.longitude,
            altitude_m=pkt.altitude_m,
            gated_out=False,
            gate_reason=state["gate_reason"],
            caption=obs.caption,
            activity=obs.activity,
            objects=obs.objects,
            entities=state["current_entities"],
            repeat_visit_notes=state["repeat_notes"],
            severity=frame_severity,
            log_line=log_line,
            latency_ms=frame_elapsed_ms,
            tokens_used=tokens_this_frame,
            critic_status=critic_status,
            annotated_image_b64=annotated_img,
        )
        self.qdrant.upsert_frame(entry)
        dumped = entry.model_dump()
        self._emit("frame_indexed", dumped)

        return {
            "cursor": state["cursor"] + 1,
            "logs": [*state["logs"], dumped],
            "alerts": alerts,
            "alerts_confirmed": alerts_confirmed,
            "alerts_suppressed": alerts_suppressed,
        }

    def _node_summarize_patrol(self, state: PatrolState) -> dict[str, Any]:
        summary, tokens = self.llm.summarize_patrol(
            logs=state["logs"],
            alerts=state["alerts"],
            entity_counts=state["entity_counts"],
        )
        return {
            "summary": summary,
            "total_tokens": state["total_tokens"] + tokens,
        }

    @traceable(
        name="run_patrol_pipeline",
        process_inputs=lambda inputs: {
            **inputs,
            "packets": [
                (p.model_copy(update={"image_b64": "<omitted_from_trace>"}) if getattr(p, "image_b64", None) else p)
                for p in (inputs.get("packets") or [])
            ],
        },
    )
    def run(
        self,
        packets: list[FrameTelemetryPacket],
        scenario_name: str = "custom_patrol",
        pipeline_mode: PipelineMode | None = None,
    ) -> PatrolRunResult:
        """Execute the full patrol graph synchronously and persist metrics + logs."""
        mode: PipelineMode = pipeline_mode or self.settings.pipeline_mode
        run_id = packets[0].run_id if packets else str(uuid.uuid4())[:10]
        started = time.perf_counter()

        # Keep base64 image payloads out of LangGraph PatrolState to prevent bloated LangSmith trace snapshots
        self._frame_images = {p.frame_index: p.image_b64 for p in packets if p.image_b64}
        stripped_packets = [
            (p.model_copy(update={"image_b64": None}) if p.image_b64 else p).model_dump()
            for p in packets
        ]

        init_state: PatrolState = {
            "run_id": run_id,
            "scenario_name": scenario_name,
            "pipeline_mode": mode,
            "packets": stripped_packets,
            "cursor": 0,
            "current_packet": None,
            "safety_fired_current": False,
            "gated_out": False,
            "gate_reason": "",
            "current_observation": None,
            "current_entities": [],
            "entered_entities": [],
            "exited_entities": [],
            "repeat_notes": [],
            "current_person_dwell_sec": 0.0,
            "candidate_alert": None,
            "critic_verdict": None,
            "last_analyzed_sec": None,
            "entity_counts": {},
            "entity_visits": {},
            "zone_person_streaks": {},
            "logs": [],
            "alerts": [],
            "frames_gated_out": 0,
            "vlm_calls": 0,
            "critic_calls": 0,
            "total_tokens": 0,
            "alerts_candidate": 0,
            "alerts_confirmed": 0,
            "alerts_suppressed": 0,
            "frame_started_perf": started,
            "run_started_perf": started,
            "summary": "",
        }

        recursion_limit = max(200, len(packets) * 16 + 25)
        final_state = self.graph.invoke(
            init_state,
            config={
                "recursion_limit": recursion_limit,
                "run_name": f"patrol_{mode}_{scenario_name}",
                "tags": [mode, scenario_name, self.llm.provider],
            },
        )

        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        total_frames = len(packets)
        frames_analyzed = total_frames - final_state["frames_gated_out"]
        avg_lat = round(total_ms / max(total_frames, 1), 2)
        est_cost = round((final_state["total_tokens"] / 1_000_000.0) * 0.15, 6)

        confirmed_latencies = [
            a.get("alert_latency_ms", 0.0)
            for a in final_state["alerts"]
            if a.get("critic_status") != "SUPPRESSED"
        ]
        mean_alert_lat = (
            round(sum(confirmed_latencies) / len(confirmed_latencies), 2)
            if confirmed_latencies
            else None
        )

        metrics = RunMetrics(
            run_id=run_id,
            scenario_name=scenario_name,
            pipeline_mode=mode,
            provider_used=self.llm.provider,
            total_frames=total_frames,
            frames_gated_out=final_state["frames_gated_out"],
            frames_analyzed=frames_analyzed,
            vlm_calls=final_state["vlm_calls"],
            critic_calls=final_state["critic_calls"],
            total_tokens=final_state["total_tokens"],
            estimated_cost_usd=est_cost,
            avg_frame_latency_ms=avg_lat,
            total_run_ms=total_ms,
            alerts_candidate=final_state["alerts_candidate"],
            alerts_confirmed=final_state["alerts_confirmed"],
            alerts_suppressed_by_critic=final_state["alerts_suppressed"],
            alert_latency_ms=mean_alert_lat,
            summary=final_state["summary"],
            langsmith_project=self.settings.langsmith_project if self.settings.langsmith_api_key else "",
        )

        result = PatrolRunResult(
            metrics=metrics,
            logs=[FrameLogEntry(**l) for l in final_state["logs"]],
            alerts=[AlertEvent(**a) for a in final_state["alerts"]],
            summary=final_state["summary"],
            entity_counts=final_state["entity_counts"],
            entity_visits={k: EntityVisitState(**v) for k, v in final_state["entity_visits"].items()},
        )
        self.sqlite_store.save_run_result(result)
        self._emit("patrol_complete", metrics.model_dump())
        return result
