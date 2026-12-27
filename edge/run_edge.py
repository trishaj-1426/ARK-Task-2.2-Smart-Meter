"""Sparse LiteRT detections, camera-shift recovery, and segment brightness monitoring."""
import argparse
import time

import cv2
import numpy as np
from litert_detector import LiteRTDetector
from segment_monitor import segment_reading

NAMES = ["0","1","2","3","4","5","6","7","8","9",".","A","V","U","-"]

def source_value(value):
    return int(value) if value.isdigit() else value

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--redetect-every", type=int, default=15)
    parser.add_argument("--shift-limit", type=float, default=6.0)
    parser.add_argument("--response-min", type=float, default=0.10)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.redetect_every < 1:
        parser.error("--redetect-every must be positive")
    detector = LiteRTDetector(args.model, NAMES, conf=args.conf, iou=0.30, threads=args.threads)
    cap = cv2.VideoCapture(source_value(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera/video source: {args.source}")

    locks, previous, index = [], None, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            start = time.perf_counter()
            frame_h, frame_w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            force = not locks or index % args.redetect_every == 0

            if previous is not None and locks and not force:
                (dx, dy), response = cv2.phaseCorrelate(
                    previous.astype(np.float32), gray.astype(np.float32))
                good_shift = (np.isfinite([dx, dy, response]).all()
                              and response >= args.response_min
                              and max(abs(dx), abs(dy)) <= args.shift_limit)
                if good_shift:
                    shifted = [(cid, conf, [b[0]+dx, b[1]+dy, b[2]+dx, b[3]+dy])
                               for cid, conf, b in locks]
                    in_frame = all(b[0] >= 0 and b[1] >= 0 and b[2] <= frame_w and b[3] <= frame_h
                                   for _, _, b in shifted)
                    if in_frame:
                        locks = shifted
                    else:
                        force = True
                else:
                    force = True

            if force:
                try:
                    locks = detector.detect(frame)
                except Exception as exc:
                    locks = []
                    print(f"LiteRT detection failed on frame {index}: {exc}")
            previous = gray

            readings = []
            ordered = sorted(locks, key=lambda item: (item[2][0]+item[2][2])/2)
            for cid, conf, box in ordered:
                if cid == 10:
                    state = {"symbol": ".", "bits": "dot"}
                elif cid == 12:
                    state = {"symbol": "V?", "bits": "unsupported"}
                else:
                    state = segment_reading(frame, box)
                readings.append(state["symbol"])
                x1, y1, x2, y2 = map(int, box)
                color = (40,220,40) if state["symbol"] not in {"?", "V?"} else (0,170,255)
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 1)
                text = f"{NAMES[cid]} {conf:.2f} CV:{state['symbol']} {state['bits']}"
                cv2.putText(frame, text, (x1,max(14,y1-4)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.38, color, 1, cv2.LINE_AA)

            processing_fps = 1.0 / max(time.perf_counter()-start, 1e-9)
            cv2.putText(frame, f"reading={''.join(readings)} process={processing_fps:.1f} FPS",
                        (10,24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0,255,255), 2, cv2.LINE_AA)
            cv2.imshow("ARK sparse YOLO + segment monitor (q to quit)", frame)
            index += 1
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()