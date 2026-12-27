"""Brightness sampling in approximate seven-segment zones."""
import cv2
import numpy as np

# Order: top, upper-right, lower-right, bottom, lower-left, upper-left, middle.
ZONES = [
    (0.25, 0.04, 0.75, 0.20), (0.70, 0.17, 0.94, 0.47),
    (0.70, 0.53, 0.94, 0.83), (0.25, 0.80, 0.75, 0.96),
    (0.06, 0.53, 0.30, 0.83), (0.06, 0.17, 0.30, 0.47),
    (0.25, 0.43, 0.75, 0.59),
]
PATTERNS = {
    "0":"1111110", "1":"0110000", "2":"1101101", "3":"1111001",
    "4":"0110011", "5":"1011011", "6":"1011111", "7":"1110000",
    "8":"1111111", "9":"1111011", "A":"1110111", "U":"0111110",
    "-":"0000001",
}

def segment_reading(frame, box, threshold=250, active_fraction=0.30, target_aspect=0.65):
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a BGR image with three channels.")
    coords = np.asarray(box, dtype=np.float32)
    if coords.shape != (4,) or not np.isfinite(coords).all():
        return {"levels": [], "bits": "", "symbol": "?", "distance": None, "confidence": 0.0}
    h_frame, w_frame = frame.shape[:2]
    x1, y1, x2, y2 = map(int, np.rint(coords))
    x1, x2 = int(np.clip(x1, 0, w_frame)), int(np.clip(x2, 0, w_frame))
    y1, y2 = int(np.clip(y1, 0, h_frame)), int(np.clip(y2, 0, h_frame))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return {"levels": [], "bits": "", "symbol": "?", "distance": None, "confidence": 0.0}
    source_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    source_pixel_std = float(np.std(source_gray))
    # YOLO boxes are tight around each character. Pad narrow glyph boxes on the
    # left so the right-hand strokes of a cropped '1' map to right-side zones.
    if target_aspect > 0 and crop.shape[1] / crop.shape[0] < target_aspect:
        padded_width = max(crop.shape[1], int(round(crop.shape[0] * target_aspect)))
        canvas = np.zeros((crop.shape[0], padded_width, 3), dtype=crop.dtype)
        canvas[:, padded_width-crop.shape[1]:] = crop
        crop = canvas
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    levels = []
    for xa, ya, xb, yb in ZONES:
        px1, px2 = int(xa*w), max(int(xa*w)+1, int(xb*w))
        py1, py2 = int(ya*h), max(int(ya*h)+1, int(yb*h))
        patch = gray[py1:min(h,py2), px1:min(w,px2)]
        levels.append(float(np.mean(patch > threshold)) if patch.size else 0.0)
    bits = "".join("1" if v >= active_fraction else "0" for v in levels)
    level_array = np.asarray(levels, dtype=np.float32)
    # Zone variation alone is low for valid all-on digits like 8. Check local
    # pixel contrast as well, while rejecting uniformly bright/dark blank crops.
    zone_contrast = float(np.std(level_array)) / 0.12
    pixel_contrast = source_pixel_std / 40.0
    contrast = min(1.0, max(zone_contrast, pixel_contrast))
    if bits == "0000000":
        return {"levels": [round(v,3) for v in levels], "bits": bits, "symbol": "?", "distance": None,
                "confidence": round(contrast, 3)}
    distances = [(sum(a != b for a,b in zip(bits, pattern)), symbol)
                 for symbol, pattern in PATTERNS.items()]
    best = min(distance for distance, _ in distances)
    winners = [symbol for distance, symbol in distances if distance == best]
    # Refuse ties and larger mismatches rather than guessing a digit from a weak crop.
    symbol = winners[0] if best <= 1 and len(winners) == 1 else "?"
    target = np.asarray([int(bit) for bit in PATTERNS[symbol]], dtype=np.float32) if symbol != "?" else None
    pattern_fit = 1.0 - float(np.mean(np.abs(level_array-target))) if target is not None else 0.0
    confidence = pattern_fit * contrast
    if symbol != "?" and confidence < 0.40:
        symbol = "?"
    return {"levels": [round(v,3) for v in levels], "bits": bits,
            "symbol": symbol, "distance": int(best), "confidence": round(confidence, 3)}
