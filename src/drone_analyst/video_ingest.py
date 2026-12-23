"""OpenCV video frame extractor with motion delta scoring and telemetry alignment."""

import base64
from pathlib import Path

import cv2
import numpy as np

from drone_analyst.schemas import DetectedObject, FrameTelemetryPacket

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


def annotate_frame_bboxes(
    image_b64: str,
    objects: list[DetectedObject],
    alert_triggered: bool = False,
    hud_label: str = "",
) -> str:
    """
    Draw bounding boxes onto a base64 JPEG frame using Gemini normalized [ymin, xmin, ymax, xmax]
    coordinates (0..1000) or lightweight OpenCV contour fallback when coordinates are absent.
    """
    raw = base64.b64decode(image_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return image_b64

    h, w = frame.shape[:2]
    drawn = 0

    for obj in objects:
        if obj.bbox and len(obj.bbox) == 4:
            ymin, xmin, ymax, xmax = obj.bbox
            x1 = max(0, min(w - 1, int(xmin * w / 1000.0)))
            y1 = max(0, min(h - 1, int(ymin * h / 1000.0)))
            x2 = max(x1 + 2, min(w - 1, int(xmax * w / 1000.0)))
            y2 = max(y1 + 2, min(h - 1, int(ymax * h / 1000.0)))

            lbl_lower = obj.label.lower()
            if alert_triggered:
                color = (94, 63, 244)  # Rose alert BGR
            elif lbl_lower in MIXKIT_PERSON_LABELS:
                color = (129, 185, 16)  # Emerald BGR
            else:
                color = (246, 130, 59)  # Blue/cyan vehicle BGR

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            tag = f"{obj.canonical_name()} {obj.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ty = max(th + 4, y1)
            cv2.rectangle(frame, (x1, ty - th - 4), (min(w - 1, x1 + tw + 6), ty + 2), color, -1)
            cv2.putText(frame, tag, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            drawn += 1

    # Fallback contour boxes if objects were detected without coordinates
    if drawn == 0 and objects:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 160)
        dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = sorted(
            (cv2.boundingRect(c) for c in contours),
            key=lambda b: b[2] * b[3],
            reverse=True,
        )
        color = (94, 63, 244) if alert_triggered else (246, 130, 59)
        for idx, (bx, by, bw, bh) in enumerate([b for b in boxes if 14 <= b[2] <= w * 0.6 and 14 <= b[3] <= h * 0.6][: len(objects)]):
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, 2)
            tag = objects[idx].canonical_name()
            cv2.putText(frame, tag, (bx, max(12, by - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    if hud_label:
        bar_color = (60, 30, 180) if alert_triggered else (20, 28, 40)
        cv2.rectangle(frame, (0, 0), (w, 22), bar_color, -1)
        cv2.putText(frame, hud_label[:90], (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok_jpg else image_b64
