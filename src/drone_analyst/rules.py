"""Deterministic Telemetry Safety Check, State-Aware Reflex Gate, and Security Policy Rules."""

import math
from typing import Any

from drone_analyst.config import Settings
from drone_analyst.schemas import FrameTelemetryPacket, VisionObservation

_STATIC_KEYWORDS = (
    "static empty",
    "no motion",
    "clear empty",
    "all clear",
    "empty fence",
    "empty driveway",
    "empty garage",
)
_NOISE_CUES = ("flicker", "shadow", "glare", "wind", "cat", "wildlife", "stray", "tree", "resembling")
_LOITER_CUES = ("loiter", "lingering", "keypad", "climbing", "door handle", "backpack", "prowling", "access panel")
_VEHICLE_KEYWORDS = ("truck", "pickup", "f150", "ford", "van", "car", "suv", "sedan", "vehicle")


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


def _haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def evaluate_telemetry_safety(packet: FrameTelemetryPacket, settings: Settings) -> list[dict[str, Any]]:
    """
    Deterministic Telemetry Safety Check executed on EVERY packet prior to gating or VLM.
    Returns immediate TELEMETRY_SAFETY alerts that bypass the Critic.
    """
    zone_pretty = packet.zone.replace("_", " ")
    alerts: list[dict[str, Any]] = []

    if packet.battery_pct <= settings.low_battery_pct:
        alerts.append(
            {
                "severity": "CRITICAL",
                "alert_source": "TELEMETRY_SAFETY",
                "rule_triggered": "LOW_BATTERY",
                "message": (
                    f"Low drone battery ({packet.battery_pct:.0f}%) at {zone_pretty}, {packet.clock_time}."
                ),
                "recommendation": "Abort patrol immediately and command Return-to-Dock for emergency recharge.",
            }
        )

    if packet.link_lost or packet.signal_strength_pct < settings.min_signal_pct:
        reason = "link lost" if packet.link_lost else f"weak signal ({packet.signal_strength_pct:.0f}%)"
        alerts.append(
            {
                "severity": "CRITICAL",
                "alert_source": "TELEMETRY_SAFETY",
                "rule_triggered": "SIGNAL_LOSS",
                "message": f"Drone communication hazard ({reason}) at {zone_pretty}, {packet.clock_time}.",
                "recommendation": "Switch to backup telemetry relay and initiate autonomous Return-to-Dock.",
            }
        )

    is_patrol = "PATROL" in packet.drone_status.upper() or "WARNING" in packet.drone_status.upper()
    if is_patrol and (
        packet.altitude_m < settings.min_altitude_m
        or packet.altitude_m > settings.max_altitude_m
        or packet.altitude_m < 5.0
        or "WARNING" in packet.drone_status.upper()
    ):
        alerts.append(
            {
                "severity": "CRITICAL",
                "alert_source": "TELEMETRY_SAFETY",
                "rule_triggered": "ALTITUDE_BREACH",
                "message": (
                    f"Drone altitude anomaly/breach ({packet.altitude_m:.1f}m) near {zone_pretty}, "
                    f"{packet.clock_time}."
                ),
                "recommendation": "Command drone back within safe 5m-120m corridor or initiate Return-to-Dock.",
            }
        )

    dist_m = _haversine_meters(
        settings.home_latitude,
        settings.home_longitude,
        packet.latitude,
        packet.longitude,
    )
    off_route = bool(packet.expected_zone and packet.zone != packet.expected_zone)
    if off_route or dist_m > settings.max_geofence_radius_m or "OFF_ROUTE" in packet.drone_status.upper():
        detail = (
            f"off-route zone '{packet.zone}' != '{packet.expected_zone}'"
            if off_route
            else f"{dist_m:.0f}m outside {settings.max_geofence_radius_m:.0f}m geofence"
        )
        alerts.append(
            {
                "severity": "CRITICAL",
                "alert_source": "TELEMETRY_SAFETY",
                "rule_triggered": "GEOFENCE_BREACH",
                "message": f"Drone geofence breach ({detail}) at {packet.clock_time}.",
                "recommendation": "Re-lock GPS waypoint corridor and verify wind/compass drift.",
            }
        )

    return alerts


def evaluate_reflex_gate(
    packet: FrameTelemetryPacket,
    last_analyzed_sec: float | None,
    zone_has_active_entity: bool = False,
    heartbeat_sec: float = 10.0,
    tracked_zone_sample_sec: float = 3.0,
    motion_threshold: float = 0.045,
) -> tuple[bool, str]:
    """
    Path A State-Aware Reflex Gate:
    Drops a frame ONLY if motion < threshold AND zone has NO active present entity AND
    time since last sample < heartbeat_sec.
    """
    desc = (packet.simulated_description or "").lower()
    curfew = is_curfew_hour(packet.clock_time)
    effective_last = last_analyzed_sec if last_analyzed_sec is not None else 0.0
    elapsed = packet.timestamp_sec - effective_last

    # State-aware tracking: if an entity is currently present in this zone, sample at fixed 3s
    # interval even when motion_score ~ 0 (catches stationary loiterers).
    if zone_has_active_entity:
        if packet.motion_score is not None and packet.motion_score >= motion_threshold:
            return True, f"active_entity_motion_{packet.motion_score:.3f}"
        if elapsed >= tracked_zone_sample_sec:
            return True, "active_entity_zone_sample"
        if any(k in desc for k in _STATIC_KEYWORDS):
            return True, "active_entity_exit_check"
        return False, "active_entity_interval_wait"

    # No active entity in zone: apply exact State-Aware Reflex Gate rule
    if packet.motion_score is not None:
        if packet.motion_score >= motion_threshold:
            return True, f"motion_delta_{packet.motion_score:.3f}"
        if packet.frame_index == 0:
            if any(k in desc for k in _STATIC_KEYWORDS):
                return False, "initial_static_scene_gated"
            return True, "initial_frame"
        if elapsed >= heartbeat_sec and not any(k in desc for k in _STATIC_KEYWORDS):
            return True, "heartbeat_interval"
        return False, "static_low_motion_dropped"

    # Text-only packets (motion_score is None)
    if packet.frame_index == 0:
        if any(k in desc for k in _STATIC_KEYWORDS):
            return False, "initial_static_scene_gated"
        return True, "initial_frame"

    if curfew and desc and not any(k in desc for k in _STATIC_KEYWORDS):
        return True, "curfew_activity"

    if elapsed >= heartbeat_sec:
        return True, "heartbeat_interval"

    if desc and not any(k in desc for k in _STATIC_KEYWORDS):
        return True, "simulated_activity"

    return False, "gated_static"


def evaluate_policy_rules(
    packet: FrameTelemetryPacket,
    observation: VisionObservation,
    repeat_counts: dict[str, int],
    zone_person_streak: int,
    dwell_sec: float = 0.0,
    loitering_dwell_threshold_sec: float = 10.0,
    entered_repeat_entities: list[str] | None = None,
) -> dict[str, Any] | None:
    """
    Evaluate contextual visual security rules over VLM observation + entity visit/dwell state.
    Returns candidate CONTEXTUAL_VISUAL alert dict or None.
    """
    curfew = is_curfew_hour(packet.clock_time)
    labels = {o.label.lower() for o in observation.objects}
    text_blob = f"{observation.caption} {observation.activity} {' '.join(observation.risk_cues)}".lower()
    zone_pretty = packet.zone.replace("_", " ")

    # 1. Low-confidence / transient glare/wildlife/shadow trap (Critic suppresses in hybrid/arch3)
    if observation.confidence < 0.6 or any(cue in text_blob for cue in _NOISE_CUES):
        return {
            "severity": "WATCH",
            "alert_source": "CONTEXTUAL_VISUAL",
            "rule_triggered": "PERIMETER_MOTION_CANDIDATE",
            "message": f"Unverified motion event at {zone_pretty}, {packet.clock_time}: {observation.caption}",
            "recommendation": "Verify consecutive frames before dispatching security personnel.",
        }

    # 2. Midnight / curfew person loitering (timestamp dwell OR multi-frame streak OR loiter cue)
    if "person" in labels and curfew:
        has_loiter_cue = any(c in text_blob for c in _LOITER_CUES)
        if dwell_sec >= loitering_dwell_threshold_sec or zone_person_streak >= 2 or has_loiter_cue:
            dwell_note = f" (dwell {dwell_sec:.0f}s)" if dwell_sec >= loitering_dwell_threshold_sec else ""
            return {
                "severity": "CRITICAL",
                "alert_source": "CONTEXTUAL_VISUAL",
                "rule_triggered": "MIDNIGHT_LOITERING",
                "message": f"Person loitering at {zone_pretty}, {packet.clock_time}{dwell_note}.",
                "recommendation": (
                    f"Activate perimeter floodlights at {zone_pretty}, trigger audio deterrent, "
                    "and notify on-duty security."
                ),
            }
        return {
            "severity": "WATCH",
            "alert_source": "CONTEXTUAL_VISUAL",
            "rule_triggered": "CURFEW_PERSON_DETECTED",
            "message": f"Person detected at {zone_pretty} during curfew, {packet.clock_time}.",
            "recommendation": f"Keep drone locked on {zone_pretty} to monitor dwell duration.",
        }

    # 3. Suspicious idling / headlights-off vehicle at night
    if ({"truck", "pickup", "van", "car", "suv", "vehicle"} & labels) and curfew and ("headlights off" in text_blob or "idling" in text_blob):
        return {
            "severity": "CRITICAL",
            "alert_source": "CONTEXTUAL_VISUAL",
            "rule_triggered": "CURFEW_SUSPICIOUS_VEHICLE",
            "message": f"Suspicious vehicle idling at {zone_pretty}, {packet.clock_time}.",
            "recommendation": f"Capture high-zoom plate snapshot at {zone_pretty} and dispatch guard check.",
        }

    # 4. Repeat vehicle entry notification (fires on new ENTERED visit >= 2)
    repeat_targets = entered_repeat_entities or []
    for entity_name in repeat_targets:
        cnt = repeat_counts.get(entity_name.lower(), 0)
        if cnt >= 2 and any(v in entity_name.lower() for v in _VEHICLE_KEYWORDS):
            return {
                "severity": "INFO",
                "alert_source": "CONTEXTUAL_VISUAL",
                "rule_triggered": "REPEAT_VEHICLE_ENTRY",
                "message": (
                    f"Repeat vehicle entry: {entity_name} entered {zone_pretty} again at "
                    f"{packet.clock_time} (visit #{cnt} today)."
                ),
                "recommendation": "Log repeat visit against approved visitor/delivery schedule.",
            }

    return None
