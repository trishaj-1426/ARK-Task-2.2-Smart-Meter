"""Reproducible YOLO11n fine-tuning for the ARK smart-meter dataset."""
from pathlib import Path
import argparse
import json
import random

import numpy as np
import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="meter_yolo11n_seed42")
    args = parser.parse_args()

    data = Path(args.data).resolve()
    if not data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    model = YOLO(args.model)  # pretrained transfer-learning checkpoint
    results = model.train(
        data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device="cpu", workers=0, seed=args.seed, deterministic=True,
        patience=20, project=args.project, name=args.name, exist_ok=False,
        plots=True, save=True, val=True, verbose=True,
    )
    run_dir = Path(results.save_dir)
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Best checkpoint was not created: {best}")

    # Re-evaluate the best checkpoint and persist the requested final metrics.
    val_model = YOLO(str(best))
    metrics = val_model.val(data=str(data), imgsz=args.imgsz, batch=args.batch, device="cpu")
    report = {
        "model": args.model, "best_checkpoint": str(best), "dataset_yaml": str(data),
        "epochs_requested": args.epochs, "image_size": args.imgsz, "batch": args.batch,
        "seed": args.seed, "device": "cpu", "class_names": val_model.names,
        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
        "best_checkpoint_bytes": best.stat().st_size,
    }
    (run_dir / "final_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
