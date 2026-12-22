"""Fast Reflex Gate and deterministic security/safety policy rules."""

from drone_analyst.schemas import AlertSeverity, FrameTelemetryPacket, VisionObservation

_STATIC_KEYWORDS = ("static empty", "no motion", "clear empty", "all clear", "empty fence", "empty driveway")
_NOISE_CUES = ("flicker", "shadow", "glare", "wind", "cat", "wildlife", "stray", "tree")
_LOITER_CUES = ("loiter", "lingering", "keypad", "climbing", "door handle", "backpack", "prowling", "access panel")


def parse_hour(clock_time: str) -> int:
    """Extract integer hour (0..23) from HH:MM or HH:MM:SS strings."""
    try:
        return int(clock_time.strip().split(":")[0]) % 24
    except Exception:
        return 12


def is_curfew_hour(clock_time: str) -> bool:
    """Return True during property curfew window (22:00 - 05:00)."""
    hr = parse_hour(clock_time)
    return hr >= 22 or hr <= 5


def evaluate_reflex_gate(
    packet: FrameTelemetryPacket,
    last_analyzed_sec: float | None,
    heartbeat_sec: float = 10.0,
    motion_threshold: float = 0.045,
) -> tuple[bool, str]:
    """
    Path A Fast Reflex Gate (<50ms): decide whether a frame warrants an expensive VLM call.
    Returns (should_analyze, reason).
    """
    desc = (packet.simulated_description or "").lower()
    curfew = is_curfew_hour(packet.clock_time)
    telemetry_anomaly = packet.altitude_m < 5.0 or "WARNING" in packet.drone_status.upper()

    if telemetry_anomaly:
        return True, "telemetry_anomaly"

    effective_last = last_analyzed_sec if last_analyzed_sec is not None else 0.0

    # Explicit static/no-motion check when motion score is low
    if packet.motion_score is not None and packet.motion_score < motion_threshold:
        if any(k in desc for k in _STATIC_KEYWORDS) or not desc:
            if packet.frame_index > 0 and (packet.timestamp_sec - effective_last) < heartbeat_sec:
                return False, "static_low_motion_dropped"
            if any(k in desc for k in _STATIC_KEYWORDS):
                return False, "static_scene_gated"

    if packet.frame_index == 0:
        if any(k in desc for k in _STATIC_KEYWORDS) and (packet.motion_score or 0.0) < motion_threshold:
            return False, "initial_static_scene_gated"
        return True, "initial_frame"

    if packet.motion_score is not None and packet.motion_score >= motion_threshold:
        return True, f"motion_delta_{packet.motion_score:.3f}"

    if curfew and desc and not any(k in desc for k in _STATIC_KEYWORDS):
        return True, "curfew_activity"

    if (packet.timestamp_sec - effective_last) >= heartbeat_sec:
        return True, "heartbeat_interval"

    if desc and not any(k in desc for k in _STATIC_KEYWORDS):
        return True, "simulated_activity"

    return False, "gated_static"


def evaluate_policy_rules(
    packet: FrameTelemetryPacket,
    observation: VisionObservation,
    repeat_counts: dict[str, int],
    zone_person_streak: int,
) -> dict | None:
    """
    Evaluate security and safety rules over aligned telemetry + VLM observation + temporal state.
    Returns candidate alert dict or None.
    """
    curfew = is_curfew_hour(packet.clock_time)
    labels = {o.label.lower() for o in observation.objects}
    text_blob = f"{observation.caption} {observation.activity} {' '.join(observation.risk_cues)}".lower()
    zone_pretty = packet.zone.replace("_", " ")

    # 1. Drone safety / telemetry anomaly
    if packet.altitude_m < 5.0 or "WARNING" in packet.drone_status.upper():
        return {
            "severity": "CRITICAL",
            "rule_triggered": "DRONE_TELEMETRY_ANOMALY",
            "message": f"Drone altitude anomaly ({packet.altitude_m:.1f}m) near {zone_pretty}, {packet.clock_time}.",
            "recommendation": "Command drone to safe hover altitude (15m+) or initiate Return-to-Dock check.",
        }

    # 2. Midnight / curfew person loitering
    if "person" in labels and curfew:
        has_loiter_cue = any(c in text_blob for c in _LOITER_CUES)
        if zone_person_streak >= 2 or has_loiter_cue:
            return {
                "severity": "CRITICAL",
                "rule_triggered": "MIDNIGHT_LOITERING",
                "message": f"Person loitering at {zone_pretty}, {packet.clock_time}.",
                "recommendation": (
                    f"Activate perimeter floodlights at {zone_pretty}, trigger audio deterrent, "
                    "and notify on-duty security."
                ),
            }
        return {
            "severity": "WATCH",
            "rule_triggered": "CURFEW_PERSON_DETECTED",
            "message": f"Person detected at {zone_pretty} during curfew, {packet.clock_time}.",
            "recommendation": f"Keep drone locked on {zone_pretty} to verify whether subject departs or loiters.",
        }

    # 3. Suspicious idling / headlights-off vehicle at night
    if ({"truck", "van", "car"} & labels) and curfew and ("headlights off" in text_blob or "idling" in text_blob):
        return {
            "severity": "CRITICAL",
            "rule_triggered": "CURFEW_SUSPICIOUS_VEHICLE",
            "message": f"Suspicious vehicle idling at {zone_pretty}, {packet.clock_time}.",
            "recommendation": f"Capture high-zoom plate snapshot at {zone_pretty} and dispatch guard check.",
        }

    # 4. Transient glare/wildlife/noise candidate (tests Critic suppression in hybrid/arch3 vs raw alert in arch2)
    if any(cue in text_blob for cue in _NOISE_CUES):
        return {
            "severity": "WATCH",
            "rule_triggered": "PERIMETER_MOTION_CANDIDATE",
            "message": f"Unverified motion event at {zone_pretty}, {packet.clock_time}: {observation.caption}",
            "recommendation": "Verify consecutive frames before dispatching security personnel.",
        }

    # 5. Repeat vehicle entry notification (cross-video context)
    for entity_name, count in repeat_counts.items():
        if count >= 2 and any(v in entity_name.lower() for v in ("truck", "f150", "van", "car", "vehicle")):
            return {
                "severity": "INFO",
                "rule_triggered": "REPEAT_VEHICLE_ENTRY",
                "message": f"Repeat vehicle activity: {entity_name} spotted again at {zone_pretty}, {packet.clock_time} (visit #{count}).",
                "recommendation": "Log repeat visit against approved visitor/delivery schedule.",
            }

    return None
