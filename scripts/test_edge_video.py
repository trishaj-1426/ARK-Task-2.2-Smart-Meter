"""Record sparse LiteRT lock/motion/re-detection events for a supplied video or camera."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "edge"))
from litert_detector import LiteRTDetector

NAMES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "A", "V", "U", "-"]


def source_arg(value):
    return int(value) if value.isdigit() else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/meter_yolo11n_int8.tflite")
    parser.add_argument("--source", required=True, help="Recorded video path or camera index, e.g. 0")
    parser.add_argument("--output", default="results/video_test")
    parser.add_argument("--redetect-every", type=int, default=15)
    parser.add_argument("--shift-limit", type=float, default=6.0)
    parser.add_argument("--response-min", type=float, default=0.10)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means read to end")
    args = parser.parse_args()
    if args.redetect_every < 1 or args.shift_limit <= 0 or args.max_frames < 0:
        parser.error("redetect interval and shift limit must be positive; max-frames cannot be negative")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    detector = LiteRTDetector(args.model, NAMES, conf=args.conf, iou=0.30, threads=args.threads)
    cap = cv2.VideoCapture(source_arg(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video/camera source: {args.source}")

    writer = None
    frame_log_file = (out / "frame_log.csv").open("w", newline="", encoding="utf-8")
    frame_log = csv.writer(frame_log_file)
    frame_log.writerow(["frame", "tracking_state", "trigger", "dx", "dy", "phase_response",
                        "lock_count", "boxes_json"])
    previous_gray = None
    locks = []
    events = []
    processed = yolo_calls = tracked_frames = motion_redetections = 0
    inference_ms = []
    shift_samples = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        while args.max_frames == 0 or processed < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            if writer is None:
                fps = fps if np.isfinite(fps) and fps > 0 else 25.0
                writer = cv2.VideoWriter(str(out / "annotated.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError("Could not create annotated.mp4; check the OpenCV video codec support.")

            start = time.perf_counter()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            reason = None
            dx = dy = response = None
            if not locks:
                reason = "no_lock"
            elif processed % args.redetect_every == 0:
                reason = "periodic"
            elif previous_gray is not None:
                (dx, dy), response = cv2.phaseCorrelate(previous_gray.astype(np.float32), gray.astype(np.float32))
                finite = np.isfinite([dx, dy, response]).all()
                if not finite or response < args.response_min:
                    reason = "weak_motion_response"
                elif max(abs(dx), abs(dy)) > args.shift_limit:
                    reason = "camera_shift"
                else:
                    shifted = [(cid, conf, [b[0]+dx, b[1]+dy, b[2]+dx, b[3]+dy])
                               for cid, conf, b in locks]
                    if any(b[0] < 0 or b[1] < 0 or b[2] > width or b[3] > height
                           for _, _, b in shifted):
                        reason = "lock_out_of_frame"
                    else:
                        locks = shifted
                        tracked_frames += 1
                        shift_samples.append([float(dx), float(dy), float(response)])

            if reason is not None:
                det_start = time.perf_counter()
                try:
                    locks = detector.detect(frame)
                    elapsed = (time.perf_counter()-det_start)*1000
                    yolo_calls += 1
                    inference_ms.append(elapsed)
                    if reason in {"camera_shift", "weak_motion_response", "lock_out_of_frame"}:
                        motion_redetections += 1
                    events.append({"frame": processed, "event": "yolo_redetect", "reason": reason,
                                   "detections": len(locks), "dx": dx, "dy": dy,
                                   "phase_response": response, "inference_ms": round(elapsed, 3)})
                except Exception as exc:
                    locks = []
                    events.append({"frame": processed, "event": "yolo_error", "reason": reason,
                                   "error": str(exc)})

            previous_gray = gray
            for cid, conf, box in locks:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 220, 30), 2)
                cv2.putText(frame, f"{NAMES[cid]} {conf:.2f}", (x1, max(14, y1-4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 220, 30), 1, cv2.LINE_AA)
            cv2.putText(frame, f"frame={processed} lock={len(locks)} redetect={reason or 'tracked'}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
            frame_log.writerow([processed, "redetected" if reason is not None else "tracked", reason or "",
                                dx, dy, response, len(locks), json.dumps([
                                    {"class_id": cid, "confidence": conf, "xyxy": box}
                                    for cid, conf, box in locks])])
            writer.write(frame)
            processed += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        frame_log_file.close()

    report = {
        "source": args.source, "frames_processed": processed, "yolo_calls": yolo_calls,
        "tracked_frames": tracked_frames, "motion_triggered_redetections": motion_redetections,
        "redetect_every": args.redetect_every, "shift_limit_px": args.shift_limit,
        "phase_response_min": args.response_min,
        "mean_yolo_invocation_ms": float(np.mean(inference_ms)) if inference_ms else None,
        "accepted_shift_count": len(shift_samples), "accepted_shifts_preview": shift_samples[:100],
        "frame_log": "frame_log.csv",
        "events": events,
        "limits": "This script logs heuristic behavior for review; it has no ground-truth camera pose or reading oracle. Results alone do not establish robust continuous recovery or target-device performance."
    }
    (out / "video_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("frames_processed", "yolo_calls", "tracked_frames",
                                               "motion_triggered_redetections", "accepted_shift_count",
                                               "mean_yolo_invocation_ms")}, indent=2))
    print(f"Annotated video and event report saved to {out}")


if __name__ == "__main__":
    main()
