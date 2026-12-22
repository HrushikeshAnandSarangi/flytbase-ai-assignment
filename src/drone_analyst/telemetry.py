"""Simulated drone telemetry streams and built-in benchmark patrol scenarios."""

from typing import Any

from drone_analyst.schemas import FrameTelemetryPacket


BUILTIN_SCENARIOS: dict[str, dict[str, Any]] = {
    "standard_gate_and_garage": {
        "title": "24h Property Patrol: Gate & Garage",
        "description": (
            "Full property patrol featuring static empty frames, a blue Ford F150 visiting twice, "
            "a single-frame night shadow false positive, and confirmed midnight loitering at main gate."
        ),
        "frames": [
            {
                "timestamp_sec": 0.0,
                "clock_time": "08:00",
                "zone": "perimeter",
                "altitude_m": 22.0,
                "motion_score": 0.005,
                "simulated_description": "Static empty perimeter fence, clear morning visibility, no motion.",
            },
            {
                "timestamp_sec": 4.0,
                "clock_time": "08:01",
                "zone": "perimeter",
                "altitude_m": 22.0,
                "motion_score": 0.004,
                "simulated_description": "Static empty perimeter fence, no motion detected.",
            },
            {
                "timestamp_sec": 12.0,
                "clock_time": "12:00",
                "zone": "garage",
                "altitude_m": 15.0,
                "motion_score": 0.24,
                "simulated_description": "Blue Ford F150 truck pulling into garage driveway.",
            },
            {
                "timestamp_sec": 16.0,
                "clock_time": "12:05",
                "zone": "garage",
                "altitude_m": 15.0,
                "motion_score": 0.008,
                "simulated_description": "Static empty garage driveway after vehicle departed.",
            },
            {
                "timestamp_sec": 24.0,
                "clock_time": "14:05",
                "zone": "main_gate",
                "altitude_m": 16.0,
                "motion_score": 0.19,
                "simulated_description": "White delivery van stopped briefly outside main gate.",
            },
            {
                "timestamp_sec": 32.0,
                "clock_time": "16:15",
                "zone": "main_gate",
                "altitude_m": 16.0,
                "motion_score": 0.26,
                "simulated_description": "Blue Ford F150 pickup truck entering through main gate.",
            },
            {
                "timestamp_sec": 42.0,
                "clock_time": "23:55",
                "zone": "perimeter",
                "altitude_m": 20.0,
                "motion_score": 0.07,
                "simulated_description": "Brief headlight flicker and tree shadow movement near perimeter fence.",
            },
            {
                "timestamp_sec": 50.0,
                "clock_time": "00:01",
                "zone": "main_gate",
                "altitude_m": 14.0,
                "motion_score": 0.14,
                "simulated_description": "Person standing near locked main gate in dark jacket.",
            },
            {
                "timestamp_sec": 55.0,
                "clock_time": "00:03",
                "zone": "main_gate",
                "altitude_m": 14.0,
                "motion_score": 0.12,
                "simulated_description": "Person still loitering near main gate checking keypad.",
            },
        ],
    },
    "midnight_intrusion_stress": {
        "title": "Midnight Perimeter Intrusion & Drone Anomaly",
        "description": (
            "Curfew intrusion sequence with persistent person at main gate, suspicious idling van, "
            "and low-altitude telemetry anomaly."
        ),
        "frames": [
            {
                "timestamp_sec": 0.0,
                "clock_time": "23:58",
                "zone": "perimeter",
                "altitude_m": 20.0,
                "motion_score": 0.006,
                "simulated_description": "Static empty perimeter north wall, clear night IR view.",
            },
            {
                "timestamp_sec": 8.0,
                "clock_time": "00:01",
                "zone": "main_gate",
                "altitude_m": 15.0,
                "motion_score": 0.18,
                "simulated_description": "Person climbing near main gate pillar carrying backpack.",
            },
            {
                "timestamp_sec": 14.0,
                "clock_time": "00:02",
                "zone": "main_gate",
                "altitude_m": 15.0,
                "motion_score": 0.16,
                "simulated_description": "Person loitering near main gate near access panel.",
            },
            {
                "timestamp_sec": 22.0,
                "clock_time": "00:04",
                "zone": "garage",
                "altitude_m": 3.5,
                "drone_status": "LOW_ALTITUDE_WARNING",
                "motion_score": 0.22,
                "simulated_description": "Dark cargo van idling near garage bay with headlights off.",
            },
        ],
    },
    "false_positive_noise_test": {
        "title": "False-Positive Suppression Benchmark (Wind & Wildlife)",
        "description": (
            "Stress test with wind-blown foliage, stray animal, and transient glare before a single real entry—ideal "
            "for comparing arch2 vs arch3 vs hybrid."
        ),
        "frames": [
            {
                "timestamp_sec": 0.0,
                "clock_time": "22:30",
                "zone": "perimeter",
                "altitude_m": 21.0,
                "motion_score": 0.003,
                "simulated_description": "Static empty perimeter fence.",
            },
            {
                "timestamp_sec": 5.0,
                "clock_time": "23:10",
                "zone": "perimeter",
                "altitude_m": 21.0,
                "motion_score": 0.08,
                "simulated_description": "Brief wind-blown tree shadow and stray cat crossing driveway.",
            },
            {
                "timestamp_sec": 11.0,
                "clock_time": "23:40",
                "zone": "main_gate",
                "altitude_m": 20.0,
                "motion_score": 0.06,
                "simulated_description": "Transient passing car headlight glare on main gate camera.",
            },
            {
                "timestamp_sec": 18.0,
                "clock_time": "00:15",
                "zone": "main_gate",
                "altitude_m": 15.0,
                "motion_score": 0.15,
                "simulated_description": "Person loitering beside main gate with flashlight.",
            },
            {
                "timestamp_sec": 24.0,
                "clock_time": "00:17",
                "zone": "main_gate",
                "altitude_m": 15.0,
                "motion_score": 0.14,
                "simulated_description": "Person still loitering at main gate trying door handle.",
            },
        ],
    },
    "stationary_midnight_loiterer": {
        "title": "Labeled #1: Stationary Midnight Loiterer (State-Aware Gate)",
        "description": (
            "Person enters main gate at 00:00:55 then stands completely still (motion=0.005) for 21s; "
            "verifies State-Aware 3s sampling and timestamp dwell loitering alert."
        ),
        "ground_truth": {
            "expected_rule": "MIDNIGHT_LOITERING",
            "expected_confirmed_min": 1,
            "forbidden_severities": [],
            "expected_queries": [("person at main gate", "main_gate")],
        },
        "frames": [
            {
                "timestamp_sec": 0.0,
                "clock_time": "00:00:55",
                "zone": "main_gate",
                "altitude_m": 15.0,
                "motion_score": 0.22,
                "simulated_description": "Person walks up to main gate and stops.",
            },
            *[
                {
                    "timestamp_sec": float(sec),
                    "clock_time": f"00:01:{sec:02d}",
                    "zone": "main_gate",
                    "altitude_m": 15.0,
                    "motion_score": 0.005,
                    "simulated_description": "Person standing completely still at main gate.",
                }
                for sec in (3, 6, 9, 12, 15, 18, 21)
            ],
        ],
    },
    "truck_entering_twice": {
        "title": "Labeled #2: Truck Entering Twice (Visit State + Qdrant Re-ID)",
        "description": (
            "Blue Ford F150 enters garage at 09:15, exits across empty frames, then returns as "
            "'dark blue pickup truck' at 14:30; tests ENTERED/EXITED state machine and Qdrant Recall@5."
        ),
        "ground_truth": {
            "expected_rule": "REPEAT_VEHICLE_ENTRY",
            "expected_confirmed_min": 1,
            "expected_repeat_visit_min": 2,
            "forbidden_severities": ["CRITICAL"],
            "expected_queries": [("show all truck events", "garage")],
        },
        "frames": [
            {
                "timestamp_sec": 0.0,
                "clock_time": "09:15",
                "zone": "garage",
                "altitude_m": 15.0,
                "motion_score": 0.22,
                "simulated_description": "Blue Ford F150 truck entering garage.",
            },
            {
                "timestamp_sec": 4.0,
                "clock_time": "09:15:04",
                "zone": "garage",
                "altitude_m": 15.0,
                "motion_score": 0.08,
                "simulated_description": "Blue Ford F150 truck parked inside garage.",
            },
            {
                "timestamp_sec": 25.0,
                "clock_time": "09:16",
                "zone": "garage",
                "altitude_m": 15.0,
                "motion_score": 0.14,
                "simulated_description": "Static empty garage driveway after vehicle departed.",
            },
            {
                "timestamp_sec": 55.0,
                "clock_time": "14:30",
                "zone": "garage",
                "altitude_m": 15.0,
                "motion_score": 0.24,
                "simulated_description": "Dark blue pickup truck entering garage.",
            },
        ],
    },
    "daytime_delivery_negative_control": {
        "title": "Labeled #3: Daytime Delivery (Negative Control)",
        "description": (
            "White delivery van stops briefly at 12:00 and departs; verifies INFO logging with 0 false alerts."
        ),
        "ground_truth": {
            "expected_rule": None,
            "expected_confirmed_min": 0,
            "expected_confirmed_max": 0,
            "forbidden_severities": ["CRITICAL", "WATCH"],
            "expected_queries": [("delivery van at main gate", "main_gate")],
        },
        "frames": [
            {
                "timestamp_sec": 0.0,
                "clock_time": "12:00:00",
                "zone": "main_gate",
                "altitude_m": 16.0,
                "motion_score": 0.20,
                "simulated_description": "White delivery van stopped briefly outside main gate.",
            },
            {
                "timestamp_sec": 4.0,
                "clock_time": "12:00:04",
                "zone": "main_gate",
                "altitude_m": 16.0,
                "motion_score": 0.12,
                "simulated_description": "White delivery van leaves main gate after brief parcel drop.",
            },
            {
                "timestamp_sec": 8.0,
                "clock_time": "12:00:08",
                "zone": "main_gate",
                "altitude_m": 16.0,
                "motion_score": 0.10,
                "simulated_description": "Static empty main gate driveway.",
            },
        ],
    },
    "telemetry_safety_emergencies": {
        "title": "Labeled #4: Telemetry Safety Emergencies (Critic Bypass)",
        "description": (
            "Routine 14:00 patrol encounters low battery (16%), altitude breach (135m), and link loss; "
            "verifies immediate <50ms TELEMETRY_SAFETY alerts bypassing Critic."
        ),
        "ground_truth": {
            "expected_rule": "LOW_BATTERY",
            "expected_confirmed_min": 3,
            "expected_safety_bypass": True,
            "forbidden_severities": [],
            "expected_queries": [],
        },
        "frames": [
            {
                "timestamp_sec": 0.0,
                "clock_time": "14:00",
                "zone": "perimeter",
                "altitude_m": 18.0,
                "battery_pct": 88.0,
                "motion_score": 0.004,
                "simulated_description": "Static empty perimeter north fence.",
            },
            {
                "timestamp_sec": 4.0,
                "clock_time": "14:01",
                "zone": "perimeter",
                "altitude_m": 18.0,
                "battery_pct": 16.0,
                "motion_score": 0.004,
                "simulated_description": "Static empty perimeter north fence.",
            },
            {
                "timestamp_sec": 8.0,
                "clock_time": "14:02",
                "zone": "perimeter",
                "altitude_m": 135.0,
                "battery_pct": 15.0,
                "signal_strength_pct": 12.0,
                "link_lost": True,
                "motion_score": 0.004,
                "simulated_description": "Static empty perimeter north fence.",
            },
        ],
    },
    "single_frame_shadow_trap": {
        "title": "Labeled #5: Single-Frame Midnight Shadow Trap",
        "description": (
            "1 low-confidence frame ('shadow resembling figure') at 00:15 followed by 3 empty frames; "
            "verifies arch2 false positive vs hybrid/arch3 Critic suppression."
        ),
        "ground_truth": {
            "expected_rule": None,
            "expected_confirmed_min": 0,
            "expected_confirmed_max": 0,
            "forbidden_severities": ["CRITICAL", "WATCH"],
            "expected_queries": [],
        },
        "frames": [
            {
                "timestamp_sec": 0.0,
                "clock_time": "00:15:00",
                "zone": "perimeter",
                "altitude_m": 18.0,
                "motion_score": 0.08,
                "simulated_description": "Shadow resembling figure near perimeter fence.",
            },
            {
                "timestamp_sec": 4.0,
                "clock_time": "00:15:04",
                "zone": "perimeter",
                "altitude_m": 18.0,
                "motion_score": 0.005,
                "simulated_description": "Static empty perimeter fence.",
            },
            {
                "timestamp_sec": 8.0,
                "clock_time": "00:15:08",
                "zone": "perimeter",
                "altitude_m": 18.0,
                "motion_score": 0.004,
                "simulated_description": "Static empty perimeter fence.",
            },
            {
                "timestamp_sec": 12.0,
                "clock_time": "00:15:12",
                "zone": "perimeter",
                "altitude_m": 18.0,
                "motion_score": 0.004,
                "simulated_description": "Static empty perimeter fence.",
            },
        ],
    },
}


def list_builtin_scenarios() -> list[dict[str, Any]]:
    """Return metadata for built-in patrol scenarios."""
    return [
        {
            "id": sid,
            "title": info["title"],
            "description": info["description"],
            "frame_count": len(info["frames"]),
        }
        for sid, info in BUILTIN_SCENARIOS.items()
    ]


def build_packets_from_scenario(scenario_id: str, run_id: str) -> list[FrameTelemetryPacket]:
    """Convert a named built-in scenario into FrameTelemetryPacket objects."""
    if scenario_id not in BUILTIN_SCENARIOS:
        raise ValueError(f"Unknown scenario_id: {scenario_id}")
    raw_frames = BUILTIN_SCENARIOS[scenario_id]["frames"]
    packets: list[FrameTelemetryPacket] = []
    for idx, item in enumerate(raw_frames):
        packets.append(
            FrameTelemetryPacket(
                run_id=run_id,
                frame_index=idx,
                timestamp_sec=float(item.get("timestamp_sec", idx * 5.0)),
                clock_time=str(item.get("clock_time", f"00:{idx:02d}")),
                zone=str(item.get("zone", "perimeter")),
                latitude=float(item.get("latitude", 37.4220 + idx * 0.0001)),
                longitude=float(item.get("longitude", -122.0841 + idx * 0.0001)),
                altitude_m=float(item.get("altitude_m", 18.0)),
                drone_status=str(item.get("drone_status", "PATROL")),
                battery_pct=float(item.get("battery_pct", 95.0)),
                signal_strength_pct=float(item.get("signal_strength_pct", 98.0)),
                link_lost=bool(item.get("link_lost", False)),
                expected_zone=item.get("expected_zone"),
                motion_score=item.get("motion_score"),
                simulated_description=item.get("simulated_description"),
                image_b64=item.get("image_b64"),
            )
        )
    return packets


def build_packets_from_custom(frames: list[dict[str, Any]], run_id: str) -> list[FrameTelemetryPacket]:
    """Normalize custom user-supplied frame + telemetry dicts into packets."""
    packets: list[FrameTelemetryPacket] = []
    for idx, item in enumerate(frames):
        packets.append(
            FrameTelemetryPacket(
                run_id=run_id,
                frame_index=int(item.get("frame_index", idx)),
                timestamp_sec=float(item.get("timestamp_sec", idx * 5.0)),
                clock_time=str(item.get("clock_time", f"00:{idx:02d}")),
                zone=str(item.get("zone", "main_gate")),
                latitude=float(item.get("latitude", 37.4220)),
                longitude=float(item.get("longitude", -122.0841)),
                altitude_m=float(item.get("altitude_m", 16.0)),
                drone_status=str(item.get("drone_status", "PATROL")),
                battery_pct=float(item.get("battery_pct", 95.0)),
                signal_strength_pct=float(item.get("signal_strength_pct", 98.0)),
                link_lost=bool(item.get("link_lost", False)),
                expected_zone=item.get("expected_zone"),
                motion_score=item.get("motion_score"),
                simulated_description=item.get("simulated_description") or item.get("description") or "",
                image_b64=item.get("image_b64"),
            )
        )
    return packets
