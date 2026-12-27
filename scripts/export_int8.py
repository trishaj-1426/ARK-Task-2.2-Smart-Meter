"""Export a trained Ultralytics detector to calibrated INT8 LiteRT/TFLite and compare it."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import tempfile

import numpy as np
import yaml
from ultralytics import YOLO

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def metrics(model_path, data_yaml, imgsz, batch):
    model = YOLO(str(model_path))
    result = model.val(data=str(data_yaml), imgsz=imgsz, batch=batch, device="cpu", plots=False, verbose=False)
    return model, {"precision": float(result.box.mp), "recall": float(result.box.mr),
                   "mAP50": float(result.box.map50), "mAP50_95": float(result.box.map)}

def pairs_from_prediction(predictions):
    pairs = {}
    for result in predictions:
        boxes = result.boxes
        if boxes is None:
            pairs[str(result.path)] = []
            continue
        xyxy, conf, cls = boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy().astype(int)
        pairs[str(result.path)] = [{"xyxy": b.tolist(), "confidence": float(c), "class_id": int(k)}
                                   for b, c, k in zip(xyxy, conf, cls)]
    return pairs

def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    ab = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / max(aa + ab - inter, 1e-9)

def output_agreement(fp, qt):
    matched, overlaps, fp_count, qt_count = 0, [], 0, 0
    for key, a in fp.items():
        b = qt.get(key, [])
        fp_count, qt_count = fp_count + len(a), qt_count + len(b)
        used = set()
        for da in sorted(a, key=lambda x: x["confidence"], reverse=True):
            choices = [(iou(da["xyxy"], db["xyxy"]), j) for j, db in enumerate(b)
                       if j not in used and da["class_id"] == db["class_id"]]
            if choices:
                score, idx = max(choices)
                if score >= 0.5:
                    used.add(idx)
                    matched += 1
                    overlaps.append(score)
    return {"fp32_detections": fp_count, "int8_detections": qt_count,
            "same_class_iou50_matches": matched,
            "matched_fraction_of_fp32": matched / max(fp_count, 1),
            "mean_iou_of_matches": float(np.mean(overlaps)) if overlaps else None}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="models/best.pt")
    p.add_argument("--data", default="dataset/data.yaml")
    p.add_argument("--output-dir", default="artifacts/int8_export")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=1)
    args = p.parse_args()
    checkpoint, data_yaml = Path(args.checkpoint).resolve(), Path(args.data).resolve()
    if not checkpoint.is_file() or not data_yaml.is_file():
        raise FileNotFoundError("Checkpoint or data.yaml was not found.")
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    before_hash = sha256(checkpoint)
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8-sig"))
    dataset_root = Path(cfg.get("path", "."))
    if not dataset_root.is_absolute():
        dataset_root = (Path.cwd() / dataset_root).resolve()
    train_dir, val_dir = dataset_root / cfg["train"], dataset_root / cfg["val"]
    calib = sorted(x for x in train_dir.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"})
    val_images = sorted(x for x in val_dir.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not calib or not val_images:
        raise RuntimeError("Calibration train images and validation images are both required.")
    cfg["path"] = str(dataset_root)
    runtime_yaml = out / "runtime_data.yaml"
    runtime_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Calibration uses {len(calib)} actual images from the train split: {train_dir}")
    fp_model = YOLO(str(checkpoint))
    fp_result = fp_model.val(data=str(runtime_yaml), imgsz=args.imgsz, batch=args.batch, device="cpu", plots=False, verbose=False)
    fp_metrics = {"precision": float(fp_result.box.mp), "recall": float(fp_result.box.mr),
                  "mAP50": float(fp_result.box.map50), "mAP50_95": float(fp_result.box.map)}
    fp_preds = pairs_from_prediction(fp_model.predict([str(x) for x in val_images], imgsz=args.imgsz,
                                                       conf=0.25, iou=0.3, device="cpu", verbose=False))
    with tempfile.TemporaryDirectory(prefix="export_stage_", dir=out) as temp:
        staged = Path(temp) / "best.pt"
        shutil.copy2(checkpoint, staged)
        YOLO(str(staged)).export(format="tflite", int8=True, data=str(runtime_yaml), fraction=1.0, split="train", imgsz=args.imgsz, batch=1, device="cpu")
        candidates = [x for x in Path(temp).rglob("*.tflite") if "int8" in x.stem.lower()]
        if not candidates:
            raise RuntimeError("No INT8-named TFLite file was returned by the exporter.")
        exported = out / "meter_yolo11n_int8.tflite"
        shutil.copy2(candidates[0], exported)
    if sha256(checkpoint) != before_hash:
        raise RuntimeError("Original checkpoint hash changed unexpectedly.")
    qt_model, qt_metrics = metrics(exported, runtime_yaml, args.imgsz, args.batch)
    qt_preds = pairs_from_prediction(qt_model.predict([str(x) for x in val_images], imgsz=args.imgsz,
                                                       conf=0.25, iou=0.3, device="cpu", verbose=False))
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tflite_runtime.interpreter import Interpreter
    interpreter = Interpreter(model_path=str(exported))
    interpreter.allocate_tensors()
    tensor_details = interpreter.get_tensor_details()
    dtypes = sorted({np.dtype(d["dtype"]).name for d in tensor_details})
    int8_count = sum(np.dtype(d["dtype"]) == np.dtype(np.int8) for d in tensor_details)
    if int8_count == 0:
        raise RuntimeError("No INT8 tensors found; refusing to report quantization success.")
    report = {
        "checkpoint": str(checkpoint), "checkpoint_sha256_unchanged": before_hash,
        "class_names": fp_model.names, "calibration_split": str(train_dir),
        "calibration_images_available": len(calib), "calibration_fraction": 1.0,
        "validation_images": len(val_images), "validation_metrics_fp32": fp_metrics,
        "validation_metrics_int8": qt_metrics, "validation_output_agreement": output_agreement(fp_preds, qt_preds),
        "checkpoint_size_bytes": checkpoint.stat().st_size, "int8_tflite_path": str(exported),
        "int8_tflite_size_bytes": exported.stat().st_size,
        "size_reduction_fraction": 1 - exported.stat().st_size / checkpoint.stat().st_size,
        "interpreter_tensor_dtypes": dtypes, "int8_tensor_count": int(int8_count),
        "note": "Class 12 (V) has no examples and is not learned or evaluated."
    }
    (out / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()


