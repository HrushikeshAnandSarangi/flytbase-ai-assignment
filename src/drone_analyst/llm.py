"""LangChain + LangSmith LLM/VLM service with structured extraction and deterministic offline fallback."""

import os
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable

from drone_analyst.config import Settings
from drone_analyst.schemas import CriticVerdict, DetectedObject, FrameTelemetryPacket, VisionObservation


def extract_text_content(content: Any) -> str:
    """Normalize LangChain message content (str or list of content blocks) to clean plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return " ".join(p.strip() for p in parts if p.strip()).strip()
    return str(content).strip()


def configure_langsmith_env(settings: Settings) -> bool:
    """Propagate LangSmith environment settings if an API key is configured."""
    if settings.langsmith_api_key and settings.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
        return True
    return False


def _mock_vision_extract(packet: FrameTelemetryPacket) -> VisionObservation:
    """Deterministic structured vision extractor for offline mode, tests, and API fallback."""
    desc = (packet.simulated_description or "").strip()
    if not desc and packet.image_b64:
        desc = f"Aerial frame captured at {packet.zone} ({packet.clock_time}) with motion delta {packet.motion_score or 0.0:.2f}."
    lower = desc.lower()

    objects: list[DetectedObject] = []
    color = "unknown"
    for c in ("blue", "white", "black", "dark", "red", "silver", "gray", "green"):
        if re.search(rf"\b{c}\b", lower):
            color = c
            break

    if "f150" in lower or "truck" in lower or "pickup" in lower:
        make = "Ford F150" if "f150" in lower else ("pickup" if "pickup" in lower else "")
        objects.append(DetectedObject(label="truck", color=color, make_model=make, confidence=0.95))
    elif "van" in lower:
        make = "cargo van" if "cargo" in lower else ("delivery van" if "delivery" in lower else "van")
        objects.append(DetectedObject(label="van", color=color, make_model=make, confidence=0.92))
    elif "car" in lower or "sedan" in lower or "suv" in lower:
        objects.append(DetectedObject(label="car", color=color, make_model="", confidence=0.90))

    if any(w in lower for w in ("person", "individual", "man", "woman", "intruder", "loiter", "figure")):
        p_conf = 0.42 if any(w in lower for w in ("shadow", "resembling", "unclear", "faint")) else 0.94
        objects.append(DetectedObject(label="person", color=color, make_model="", confidence=p_conf))

    if any(w in lower for w in ("cat", "dog", "animal", "wildlife", "bird")):
        objects.append(DetectedObject(label="animal", color=color, make_model="", confidence=0.82))

    risk_cues: list[str] = []
    for cue in (
        "loiter",
        "climbing",
        "keypad",
        "headlights off",
        "idling",
        "flicker",
        "shadow",
        "glare",
        "wind",
        "cat",
        "resembling",
    ):
        if cue in lower:
            risk_cues.append(cue)

    activity = "routine scan"
    if "loiter" in lower or "keypad" in lower or "door handle" in lower:
        activity = "loitering near entrance"
    elif "still" in lower or "stationary" in lower:
        activity = "standing stationary"
    elif "entering" in lower or "pulling into" in lower:
        activity = "entering property"
    elif "idling" in lower:
        activity = "idling suspiciously"
    elif "stopped" in lower or "drops parcel" in lower or "leaves" in lower:
        activity = "brief stop"
    elif "flicker" in lower or "glare" in lower or "shadow" in lower:
        activity = "transient lighting or foliage motion"

    caption = desc or f"Drone scan at {packet.zone} ({packet.clock_time})"
    est_tokens = max(90, len(caption.split()) * 8 + 60)
    obs_conf = 0.42 if any(w in lower for w in ("shadow", "resembling", "unclear")) else (0.92 if objects else 0.78)
    return VisionObservation(
        objects=objects,
        activity=activity,
        caption=caption,
        risk_cues=risk_cues,
        confidence=obs_conf,
        tokens_used=est_tokens,
    )


def _mock_critic_verify(
    packet: FrameTelemetryPacket,
    observation: VisionObservation,
    candidate_alert: dict[str, Any] | None,
    neighbor_frames: list[dict[str, Any]],
) -> CriticVerdict:
    """Deterministic Critic/Verifier for offline tests and fallback."""
    if candidate_alert is None:
        return CriticVerdict(
            confirmed=False,
            adjusted_severity="INFO",
            rationale="Critic verified frame as routine with no missed hazards.",
            tokens_used=110,
        )

    rule = candidate_alert["rule_triggered"]
    blob = f"{observation.caption} {' '.join(observation.risk_cues)}".lower()

    if rule == "PERIMETER_MOTION_CANDIDATE":
        return CriticVerdict(
            confirmed=False,
            adjusted_severity="INFO",
            rationale=(
                "Suppressed transient environmental noise (glare/foliage/wildlife) with no sustained "
                "human or vehicle intrusion across neighboring frames."
            ),
            tokens_used=145,
        )

    if rule == "CURFEW_PERSON_DETECTED" and len(neighbor_frames) == 0 and "loiter" not in blob:
        return CriticVerdict(
            confirmed=True,
            adjusted_severity="WATCH",
            rationale="Single-frame curfew sighting; kept at WATCH pending multi-frame confirmation.",
            tokens_used=135,
        )

    return CriticVerdict(
        confirmed=True,
        adjusted_severity=candidate_alert["severity"],
        rationale=(
            f"Confirmed {rule} backed by aligned telemetry ({packet.clock_time}, {packet.zone}) "
            f"and {len(neighbor_frames)} contextual frame(s)."
        ),
        tokens_used=150,
    )


class AnalystLLMService:
    """LangChain multimodal VLM, Critic, and Summarizer service."""

    def __init__(self, settings: Settings, provider_override: str | None = None):
        self.settings = settings
        configure_langsmith_env(settings)
        self.provider = settings.resolve_provider(provider_override)
        self._chat_model = self._build_chat_model(self.provider)

    def _build_chat_model(self, provider: str):
        if provider == "gemini" and self.settings.google_api_key:
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=self.settings.gemini_model,
                google_api_key=self.settings.google_api_key,
                timeout=35.0,
                max_retries=2,
            )
        if provider == "openai" and self.settings.openai_api_key:
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=self.settings.openai_model,
                api_key=self.settings.openai_api_key,
                temperature=0.1,
                timeout=35.0,
                max_retries=2,
            )
        return None

    @property
    def chat_model(self):
        return self._chat_model

    @traceable(
        name="vlm_analyze_frame",
        process_inputs=lambda inputs: {
            **inputs,
            "packet": (
                inputs["packet"].model_copy(update={"image_b64": "<omitted_from_trace>"})
                if hasattr(inputs.get("packet"), "model_copy") and getattr(inputs.get("packet"), "image_b64", None)
                else inputs.get("packet")
            ),
        },
    )
    def analyze_frame(self, packet: FrameTelemetryPacket) -> VisionObservation:
        """Analyze a drone frame + telemetry packet using LangChain structured output."""
        if self._chat_model is None:
            return _mock_vision_extract(packet)

        prompt_text = (
            "You are a Drone Security Analyst Vision model. Analyze this drone frame and telemetry.\n"
            f"Telemetry: time={packet.clock_time}, zone={packet.zone}, alt={packet.altitude_m}m, "
            f"lat={packet.latitude}, lon={packet.longitude}, status={packet.drone_status}.\n"
        )
        if packet.simulated_description:
            prompt_text += f"Simulated frame sensor observation: {packet.simulated_description}\n"
        if packet.image_b64:
            prompt_text += (
                "For each visible object, include normalized bounding box coordinates "
                "`bbox: [ymin, xmin, ymax, xmax]` on a 0..1000 scale when visually locatable. "
            )
        prompt_text += (
            "Extract all visible objects (use canonical singular labels such as 'person', 'car', 'truck', "
            "'van', 'motorcycle', 'bicycle', 'animal' with color and make_model when visible; in overhead "
            "aerial frames inspect streets, crosswalks, and plazas carefully for both vehicles and pedestrians), "
            "concise activity, natural-language caption, and any risk cues."
        )

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        if packet.image_b64:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{packet.image_b64}"},
                }
            )

        try:
            structured = self._chat_model.with_structured_output(VisionObservation, include_raw=True)
            resp = structured.invoke([HumanMessage(content=content)])
            parsed: VisionObservation = resp["parsed"]
            raw = resp.get("raw")
            usage = getattr(raw, "usage_metadata", None) or {}
            parsed.tokens_used = int(usage.get("total_tokens", 280))
            return parsed
        except Exception:
            return _mock_vision_extract(packet)

    @traceable(name="critic_verify_alert")
    def critique_alert(
        self,
        packet: FrameTelemetryPacket,
        observation: VisionObservation,
        candidate_alert: dict[str, Any] | None,
        neighbor_frames: list[dict[str, Any]],
    ) -> CriticVerdict:
        """Verify whether a candidate alert is supported by multi-frame evidence."""
        if self._chat_model is None:
            return _mock_critic_verify(packet, observation, candidate_alert, neighbor_frames)

        neighbor_summary = "\n".join(
            f"- Frame {nf.get('frame_index')} ({nf.get('clock_time')}): {nf.get('caption')}"
            for nf in neighbor_frames
        ) or "No prior frames in this zone."

        system = SystemMessage(
            content=(
                "You are a Security Alert Critic Agent. Suppress false positives (lighting glare, "
                "wind foliage, harmless wildlife) and confirm genuine intrusions, midnight loitering, "
                "or telemetry anomalies using neighboring frame context."
            )
        )
        human = HumanMessage(
            content=(
                f"Current Frame {packet.frame_index} ({packet.clock_time}, zone={packet.zone}, alt={packet.altitude_m}m):\n"
                f"Caption: {observation.caption}\n"
                f"Objects: {[o.canonical_name() for o in observation.objects]}\n"
                f"Candidate Alert: {candidate_alert}\n"
                f"Prior Frames in Zone:\n{neighbor_summary}\n"
                "Return confirmed=True/False, adjusted_severity, and rationale."
            )
        )
        try:
            structured = self._chat_model.with_structured_output(CriticVerdict, include_raw=True)
            resp = structured.invoke([system, human])
            verdict: CriticVerdict = resp["parsed"]
            raw = resp.get("raw")
            usage = getattr(raw, "usage_metadata", None) or {}
            verdict.tokens_used = int(usage.get("total_tokens", 210))
            return verdict
        except Exception:
            return _mock_critic_verify(packet, observation, candidate_alert, neighbor_frames)

    @traceable(name="patrol_one_sentence_summary")
    def summarize_patrol(
        self,
        logs: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
        entity_counts: dict[str, int],
    ) -> tuple[str, int]:
        """Generate a concise one-sentence AI summary of the patrol session."""
        active_logs = [l for l in logs if not l.get("gated_out")]
        confirmed_alerts = [a for a in alerts if a.get("critic_status") != "SUPPRESSED"]

        if self._chat_model is None:
            repeats = [f"{k} ({v}x)" for k, v in entity_counts.items() if v >= 2]
            repeat_clause = f", including repeat sightings of {', '.join(repeats)}" if repeats else ""
            if confirmed_alerts:
                top_alert = confirmed_alerts[0]["message"].rstrip(".")
                return (
                    f"Analyzed {len(active_logs)} key frames across the patrol{repeat_clause}, "
                    f"raising {len(confirmed_alerts)} security alert(s) highlighted by: {top_alert}.",
                    85,
                )
            return (
                f"Completed routine patrol across {len(logs)} frames ({len(active_logs)} analyzed){repeat_clause} "
                "with no confirmed security threats.",
                75,
            )

        digest = "\n".join(f"- {l.get('log_line')}" for l in active_logs[:25])
        alert_digest = "\n".join(f"- [{a.get('severity')}] {a.get('message')}" for a in confirmed_alerts) or "None"
        prompt = (
            "Write exactly ONE concise sentence summarizing this drone security patrol, "
            "mentioning key repeated vehicles/entities and any confirmed alerts.\n"
            f"Entity counts: {entity_counts}\n"
            f"Key Logs:\n{digest}\n"
            f"Confirmed Alerts:\n{alert_digest}"
        )
        try:
            msg = self._chat_model.invoke([HumanMessage(content=prompt)])
            usage = getattr(msg, "usage_metadata", None) or {}
            text = extract_text_content(msg.content).replace("\n", " ")
            return text, int(usage.get("total_tokens", 120))
        except Exception:
            return (
                f"Patrol analyzed {len(active_logs)} of {len(logs)} frames with {len(confirmed_alerts)} confirmed alert(s).",
                60,
            )
