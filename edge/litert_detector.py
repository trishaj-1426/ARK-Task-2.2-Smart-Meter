"""LiteRT runner and YOLO11 detector-output decoder."""
from pathlib import Path

import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError as exc:
        raise RuntimeError("Install ai-edge-litert or tflite-runtime for inference.") from exc


class LiteRTDetector:
    """Run one-image YOLO LiteRT models and return class-aware, source-frame boxes."""

    def __init__(self, model_path, class_names, conf=0.25, iou=0.30, threads=2):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"LiteRT model not found: {model_path}")
        if not class_names:
            raise ValueError("At least one class name is required.")
        if not 0.0 <= conf <= 1.0 or not 0.0 <= iou <= 1.0:
            raise ValueError("Confidence and IoU thresholds must be between 0 and 1.")

        self.class_names = list(class_names)
        self.conf, self.iou = float(conf), float(iou)
        self.interpreter = Interpreter(model_path=str(model_path), num_threads=threads)
        self.interpreter.allocate_tensors()
        inputs = self.interpreter.get_input_details()
        outputs = self.interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(f"Expected one image input and one output, got {len(inputs)} and {len(outputs)}.")
        self.input, self.output = inputs[0], outputs[0]
        shape = self.input["shape"].tolist()
        if len(shape) != 4 or shape[0] != 1:
            raise ValueError(f"Expected a static batch-1 image input, got {shape}.")
        if shape[1] == 3:
            self.nchw = True
            self.height, self.width = shape[2], shape[3]
        elif shape[3] == 3:
            self.nchw = False
            self.height, self.width = shape[1], shape[2]
        else:
            raise ValueError(f"Expected three channel NCHW or NHWC input, got {shape}.")
        if self.height <= 0 or self.width <= 0:
            raise ValueError(f"Dynamic input shapes are not supported: {shape}.")

    def _input_tensor(self, frame):
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise ValueError("Expected a non-empty BGR image with three channels.")
        h, w = frame.shape[:2]
        scale = min(self.width / w, self.height / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = self._resize(frame, nw, nh)
        canvas = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        left, top = (self.width - nw) // 2, (self.height - nh) // 2
        canvas[top:top+nh, left:left+nw] = resized
        rgb = self._bgr_to_rgb(canvas).astype(np.float32) / 255.0
        tensor = rgb.transpose(2, 0, 1)[None] if self.nchw else rgb[None]
        dtype = np.dtype(self.input["dtype"])
        if np.issubdtype(dtype, np.integer):
            qscale, zero = self.input["quantization"]
            if not qscale:
                raise ValueError("Quantized input has no per-tensor quantization scale.")
            limits = np.iinfo(dtype)
            tensor = np.clip(np.rint(tensor / qscale + zero), limits.min, limits.max).astype(dtype)
        else:
            tensor = tensor.astype(dtype, copy=False)
        return tensor, (scale, left, top, w, h)

    @staticmethod
    def _resize(frame, width, height):
        import cv2
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _bgr_to_rgb(frame):
        import cv2
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _dequantize(array, detail):
        if not np.issubdtype(array.dtype, np.integer):
            return array.astype(np.float32, copy=False)
        q = detail.get("quantization_parameters", {})
        scales = np.asarray(q.get("scales", []), dtype=np.float32)
        zeros = np.asarray(q.get("zero_points", []), dtype=np.float32)
        if scales.size == 0:
            scale, zero = detail.get("quantization", (0.0, 0))
            if not scale:
                raise ValueError("Integer output has no quantization scale.")
            return (array.astype(np.float32) - zero) * scale
        if scales.size == 1:
            return (array.astype(np.float32) - zeros[0]) * scales[0]
        axis = int(q["quantized_dimension"])
        view = [1] * array.ndim
        view[axis] = scales.size
        return (array.astype(np.float32) - zeros.reshape(view)) * scales.reshape(view)

    @staticmethod
    def _iou_one(box, boxes):
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])
        inter = np.maximum(0.0, x2-x1) * np.maximum(0.0, y2-y1)
        area_a = max(0.0, box[2]-box[0]) * max(0.0, box[3]-box[1])
        area_b = np.maximum(0.0, boxes[:, 2]-boxes[:, 0]) * np.maximum(0.0, boxes[:, 3]-boxes[:, 1])
        return inter / np.maximum(area_a + area_b - inter, 1e-9)

    def _nms(self, detections):
        kept = []
        for cid in sorted({d[0] for d in detections}):
            group = [d for d in detections if d[0] == cid]
            order = np.argsort([-d[1] for d in group])
            boxes = np.asarray([d[2] for d in group], dtype=np.float32)
            while order.size:
                best = int(order[0])
                kept.append(group[best])
                if order.size == 1:
                    break
                rest = order[1:]
                overlap = self._iou_one(boxes[best], boxes[rest])
                order = rest[overlap <= self.iou]

        # Different classes can describe the same physical character. Suppress
        # only near-identical cross-class boxes, keeping the more confident one.
        cross_class_kept = []
        for detection in sorted(kept, key=lambda d: d[1], reverse=True):
            competing = [d for d in cross_class_kept if d[0] != detection[0]]
            if competing:
                overlap = self._iou_one(
                    np.asarray(detection[2], dtype=np.float32),
                    np.asarray([d[2] for d in competing], dtype=np.float32),
                )
                if np.any(overlap > 0.50):
                    continue
            cross_class_kept.append(detection)
        return cross_class_kept

    def _to_source_box(self, xyxy, transform, normalized=False):
        scale, left, top, src_w, src_h = transform
        box = np.asarray(xyxy, dtype=np.float32).copy()
        if normalized:
            box[[0, 2]] *= self.width
            box[[1, 3]] *= self.height
        box[[0, 2]] = (box[[0, 2]] - left) / scale
        box[[1, 3]] = (box[[1, 3]] - top) / scale
        box[[0, 2]] = np.clip(box[[0, 2]], 0, src_w)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, src_h)
        if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
            return None
        return box.tolist()

    def _decode(self, raw, transform):
        array = np.asarray(raw, dtype=np.float32)
        if array.ndim == 3:
            if array.shape[0] != 1:
                raise ValueError(f"Only batch-1 outputs are supported, got {array.shape}.")
            array = array[0]
        if array.ndim != 2:
            raise ValueError(f"Unsupported YOLO output shape: {np.asarray(raw).shape}")

        detections = []
        # Decoded rows use xyxy, score, class and still pass through unletterboxing and NMS.
        if array.shape[1] == 6:
            for row in array:
                if not np.isfinite(row).all():
                    continue
                x1, y1, x2, y2, score, raw_cid = row
                cid = int(raw_cid)
                if score < self.conf or not 0 <= cid < len(self.class_names):
                    continue
                normalized = max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0
                box = self._to_source_box([x1, y1, x2, y2], transform, normalized)
                if box is not None:
                    detections.append((cid, float(score), box))
            return self._nms(detections)

        feature_count = 4 + len(self.class_names)
        if array.shape[0] == feature_count:
            rows = array.T
        elif array.shape[1] == feature_count:
            rows = array
        else:
            raise ValueError(f"Expected {feature_count} output channels for {len(self.class_names)} classes, got {array.shape}.")

        scale, left, top, src_w, src_h = transform
        for row in rows:
            if not np.isfinite(row).all():
                continue
            class_scores = row[4:]
            cid = int(np.argmax(class_scores))
            score = float(class_scores[cid])
            if score < self.conf:
                continue
            cx, cy, bw, bh = map(float, row[:4])
            # This exported YOLO11 LiteRT raw head uses normalized xywh coordinates.
            cx, bw = cx * self.width, bw * self.width
            cy, bh = cy * self.height, bh * self.height
            x1 = (cx - bw/2 - left) / scale
            y1 = (cy - bh/2 - top) / scale
            x2 = (cx + bw/2 - left) / scale
            y2 = (cy + bh/2 - top) / scale
            box = np.asarray([x1, y1, x2, y2], dtype=np.float32)
            box[[0, 2]] = np.clip(box[[0, 2]], 0, src_w)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, src_h)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            detections.append((cid, score, box.tolist()))
        return self._nms(detections)

    def detect(self, frame):
        tensor, transform = self._input_tensor(frame)
        self.interpreter.set_tensor(self.input["index"], tensor)
        self.interpreter.invoke()
        raw = self._dequantize(self.interpreter.get_tensor(self.output["index"]), self.output)
        return self._decode(raw, transform)
