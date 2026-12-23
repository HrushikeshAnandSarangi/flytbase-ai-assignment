"""OpenCV video frame extractor with motion delta scoring and telemetry alignment."""

import base64
from pathlib import Path

import cv2
import numpy as np

from drone_analyst.schemas import FrameTelemetryPacket

DEFAULT_REAL_CLIP_PATH = Path("public/scene.mp4")

MIXKIT_ALLOWED_LABELS = frozenset(
    {
        "car",
        "truck",
        "pickup",
        "pickup truck",
        "van",
        "suv",
        "sedan",
        "vehicle",
        "person",
        "pedestrian",
        "motorcycle",
        "motorbike",
        "scooter",
        "bicycle",
        "bus",
    }
)

MIXKIT_VEHICLE_LABELS = frozenset(
    {"car", "truck", "pickup", "pickup truck", "van", "suv", "sedan", "vehicle", "bus"}
)

MIXKIT_PERSON_LABELS = frozenset({"person", "pedestrian"})


def _format_clock(start_hour: int, start_min: int, offset_sec: float) -> str:
    total_mins = (start_hour * 60 + start_min + int(offset_sec // 60)) % (24 * 60)
    hh = total_mins // 60
    mm = total_mins % 60
    ss = int(offset_sec % 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def extract_video_packets(
    video_path: str | Path,
    run_id: str,
    sample_interval_sec: float = 1.0,
    max_frames: int = 30,
    zone: str = "main_gate",
    start_clock: str = "00:00",
    altitude_m: float = 16.0,
    max_width: int = 640,
) -> list[FrameTelemetryPacket]:
    """
    Sample frames from a video file at `sample_interval_sec`, compute normalized
    motion deltas against the prior sampled frame, and align simulated telemetry.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    if fps <= 0:
        fps = 24.0
    step_frames = max(1, int(round(fps * sample_interval_sec)))

    try:
        hh_str, mm_str = start_clock.split(":")[:2]
        start_hour, start_min = int(hh_str) % 24, int(mm_str) % 60
    except Exception:
        start_hour, start_min = 0, 0

    packets: list[FrameTelemetryPacket] = []
    prev_gray: np.ndarray | None = None
    raw_idx = 0
    sampled_idx = 0

    try:
        while sampled_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            if raw_idx % step_frames == 0:
                h, w = frame.shape[:2]
                if w > max_width:
                    scale = max_width / float(w)
                    frame = cv2.resize(frame, (max_width, max(1, int(h * scale))))

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
                if prev_gray is None:
                    motion_score = 0.0
                else:
                    diff = cv2.absdiff(gray_blur, prev_gray)
                    motion_score = round(float(np.mean(diff) / 255.0), 4)
                prev_gray = gray_blur

                ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                img_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok_jpg else None

                t_sec = round(raw_idx / fps, 2)
                clock_time = _format_clock(start_hour, start_min, t_sec)
                packets.append(
                    FrameTelemetryPacket(
                        run_id=run_id,
                        frame_index=sampled_idx,
                        timestamp_sec=t_sec,
                        clock_time=clock_time,
                        zone=zone,
                        latitude=37.4220 + sampled_idx * 0.00005,
                        longitude=-122.0841 + sampled_idx * 0.00005,
                        altitude_m=altitude_m,
                        drone_status="PATROL",
                        image_b64=img_b64,
                        motion_score=motion_score,
                    )
                )
                sampled_idx += 1
            raw_idx += 1
    finally:
        cap.release()

    return packets


def generate_sample_patrol_video(output_path: str | Path, fps: int = 4, duration_sec: int = 6) -> Path:
    """Create a synthetic MP4 clip with static frames followed by moving vehicle & person frames."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    width, height = 320, 180
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create video writer for {out}")

    total_frames = fps * duration_sec
    try:
        for i in range(total_frames):
            frame = np.full((height, width, 3), (24, 30, 38), dtype=np.uint8)
            # Draw static gate line
            cv2.rectangle(frame, (20, 130), (300, 145), (70, 80, 95), -1)

            t = i / fps
            if 2.0 <= t < 4.0:
                # High-contrast moving blue truck so OpenCV frame delta cleanly triggers (>0.045)
                x = int(20 + (t - 2.0) * 85)
                cv2.rectangle(frame, (x, 45), (x + 145, 130), (240, 140, 40), -1)
                cv2.rectangle(frame, (x + 100, 60), (x + 140, 92), (235, 245, 255), -1)
                cv2.circle(frame, (x + 30, 132), 14, (200, 200, 200), -1)
                cv2.circle(frame, (x + 115, 132), 14, (200, 200, 200), -1)
                cv2.putText(frame, "BLUE FORD F150 TRUCK", (x + 4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
            elif t >= 4.0:
                # High-contrast person figure near gate
                px = 160 + int((t - 4.0) * 28)
                cv2.circle(frame, (px, 60), 16, (240, 240, 245), -1)
                cv2.rectangle(frame, (px - 26, 78), (px + 26, 136), (220, 225, 240), -1)
                cv2.putText(frame, "PERSON AT GATE", (px - 52, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 225, 255), 1)

            writer.write(frame)
    finally:
        writer.release()

    return out
