"""Unit tests for Telemetry Safety Bypass, State-Aware Reflex Gate, and Policy Rules."""

from drone_analyst.config import Settings
from drone_analyst.rules import evaluate_policy_rules, evaluate_reflex_gate, evaluate_telemetry_safety
from drone_analyst.schemas import DetectedObject, FrameTelemetryPacket, VisionObservation


def test_telemetry_safety_checks_cover_battery_signal_altitude_and_geofence():
    settings = Settings(_env_file=None)

    pkt = FrameTelemetryPacket(
        run_id="r-safe",
        frame_index=1,
        timestamp_sec=5.0,
        clock_time="14:00",
        zone="east_field",
        expected_zone="perimeter",
        latitude=37.4300,  # > 250m from home_latitude 37.4220
        longitude=-122.0841,
        altitude_m=135.0,
        battery_pct=16.0,
        signal_strength_pct=18.0,
        link_lost=True,
    )
    alerts = evaluate_telemetry_safety(pkt, settings)
    rules = {a["rule_triggered"] for a in alerts}
    assert rules == {"LOW_BATTERY", "SIGNAL_LOSS", "ALTITUDE_BREACH", "GEOFENCE_BREACH"}
    assert all(a["alert_source"] == "TELEMETRY_SAFETY" for a in alerts)
    assert all(a["severity"] == "CRITICAL" for a in alerts)


def test_state_aware_reflex_gate_keeps_sampling_stationary_entity_at_3s():
    stationary_pkt = FrameTelemetryPacket(
        run_id="r-stat",
        frame_index=3,
        timestamp_sec=9.0,
        clock_time="00:01",
        zone="main_gate",
        motion_score=0.005,
        simulated_description="Static view of main gate.",
    )
    # Without active entity -> gated out
    should_no_entity, _ = evaluate_reflex_gate(
        stationary_pkt,
        last_analyzed_sec=6.0,
        zone_has_active_entity=False,
        heartbeat_sec=10.0,
        tracked_zone_sample_sec=3.0,
    )
    assert should_no_entity is False

    # With active entity present -> sampled at 3s despite motion=0.005
    should_with_entity, reason = evaluate_reflex_gate(
        stationary_pkt,
        last_analyzed_sec=6.0,
        zone_has_active_entity=True,
        heartbeat_sec=10.0,
        tracked_zone_sample_sec=3.0,
    )
    assert should_with_entity is True
    assert reason == "active_entity_zone_sample"


def test_policy_dwell_loitering_and_daytime_negative_control():
    curfew_pkt = FrameTelemetryPacket(
        run_id="r1",
        frame_index=4,
        timestamp_sec=15.0,
        clock_time="00:01",
        zone="main_gate",
    )
    obs_person = VisionObservation(
        objects=[DetectedObject(label="person")],
        activity="standing stationary",
        caption="Person standing still at main gate",
        confidence=0.92,
    )
    alert = evaluate_policy_rules(
        curfew_pkt,
        obs_person,
        repeat_counts={"person": 1},
        zone_person_streak=1,
        dwell_sec=12.0,
        loitering_dwell_threshold_sec=10.0,
    )
    assert alert is not None
    assert alert["rule_triggered"] == "MIDNIGHT_LOITERING"
    assert alert["severity"] == "CRITICAL"

    # Negative control: daytime delivery van brief stop
    day_pkt = FrameTelemetryPacket(
        run_id="r2",
        frame_index=0,
        timestamp_sec=0.0,
        clock_time="12:00",
        zone="main_gate",
    )
    obs_van = VisionObservation(
        objects=[DetectedObject(label="van", color="white", make_model="delivery van")],
        activity="brief stop",
        caption="White delivery van stops briefly",
        confidence=0.94,
    )
    day_alert = evaluate_policy_rules(
        day_pkt,
        obs_van,
        repeat_counts={"white delivery van": 1},
        zone_person_streak=0,
        dwell_sec=4.0,
        entered_repeat_entities=[],
    )
    assert day_alert is None
