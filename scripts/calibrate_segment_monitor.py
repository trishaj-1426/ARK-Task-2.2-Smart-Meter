"""Tune segment-monitor thresholds on train labels and report held-out validation."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edge"))
from segment_monitor import PATTERNS, segment_reading

SUPPORTED = set(PATTERNS)
CLASS_NAMES = {i: str(i) for i in range(10)} | {10: ".", 11: "A", 12: "V", 13: "U", 14: "-"}


def instances(root, split, crop_dir):
    rows = []
    labels_dir = root / "labels" / split
    images_dir = root / "images" / split
    for label_path in sorted(labels_dir.glob("*.txt")):
        image_path = next((images_dir / (label_path.stem + ext) for ext in (".jpg", ".jpeg", ".png")
                           if (images_dir / (label_path.stem + ext)).is_file()), None)
        if image_path is None:
            raise FileNotFoundError(f"No image matches {label_path}")
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"Could not read {image_path}")
        h, w = frame.shape[:2]
        for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            cid = int(fields[0])
            cx, cy, bw, bh = map(float, fields[1:5])
            x1, y1 = int(round((cx-bw/2)*w)), int(round((cy-bh/2)*h))
            x2, y2 = int(round((cx+bw/2)*w)), int(round((cy+bh/2)*h))
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                raise ValueError(f"Empty annotation crop {label_path}:{line_no}")
            name = CLASS_NAMES.get(cid, str(cid))
            class_dir = crop_dir / split / f"{cid:02d}_{name.replace('.', 'dot')}"
            class_dir.mkdir(parents=True, exist_ok=True)
            crop_name = f"{label_path.stem}_{line_no:02d}.png"
            cv2.imwrite(str(class_dir / crop_name), crop)
            rows.append({"split": split, "image": image_path.name, "crop": str((class_dir/crop_name).as_posix()),
                         "class_id": cid, "true_label": name, "frame": frame, "box": [x1,y1,x2,y2],
                         "crop_array": crop})
    return rows


def score(rows, threshold, active_fraction, target_aspect):
    usable = [r for r in rows if r["true_label"] in SUPPORTED]
    correct = 0
    decisions = []
    for r in usable:
        result = segment_reading(r["crop_array"], [0, 0, r["crop_array"].shape[1], r["crop_array"].shape[0]],
                                 threshold=threshold, active_fraction=active_fraction,
                                 target_aspect=target_aspect)
        pred = result["symbol"]
        correct += pred == r["true_label"]
        decisions.append((r, result))
    return correct / max(1, len(usable)), decisions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--output", default="results/segment_calibration_rerun")
    parser.add_argument("--thresholds", default="180,190,200,210,220,230,240,250")
    parser.add_argument("--active-fractions", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7")
    parser.add_argument("--target-aspects", default="0.45,0.55,0.65,0.75")
    args = parser.parse_args()
    root, out = Path(args.dataset).resolve(), Path(args.output).resolve()
    if out.exists():
        raise FileExistsError(f"Output already exists; choose another directory: {out}")
    if not (root / "data.yaml").is_file():
        raise FileNotFoundError(f"Dataset YAML missing from {root}")
    with (root / "data.yaml").open(encoding="utf-8") as f:
        yaml.safe_load(f)
    out.mkdir(parents=True)
    train = instances(root, "train", out / "crops")
    val = instances(root, "val", out / "crops")
    thresholds = [int(v) for v in args.thresholds.split(",")]
    fractions = [float(v) for v in args.active_fractions.split(",")]
    aspects = [float(v) for v in args.target_aspects.split(",")]
    grid = []
    for threshold in thresholds:
        for fraction in fractions:
            for aspect in aspects:
                accuracy, _ = score(train, threshold, fraction, aspect)
                grid.append({"threshold": threshold, "active_fraction": fraction,
                             "target_aspect": aspect, "train_accuracy": accuracy})
    # Deterministic tie break: choose the higher threshold, then stronger active fraction.
    best = max(grid, key=lambda r: (r["train_accuracy"], r["threshold"], r["active_fraction"],
                                    -abs(r["target_aspect"]-0.55)))
    _, val_decisions = score(val, best["threshold"], best["active_fraction"], best["target_aspect"])

    per_class = {}
    for label in sorted(SUPPORTED):
        group = [(r, result) for r, result in val_decisions if r["true_label"] == label]
        per_class[label] = {"count": len(group), "correct": sum(res["symbol"] == label for _, res in group),
                            "accuracy": sum(res["symbol"] == label for _, res in group) / len(group) if group else None}
    for cid in range(15):
        if CLASS_NAMES[cid] not in SUPPORTED:
            per_class[CLASS_NAMES[cid]] = {"count": sum(r["class_id"] == cid for r in val),
                                           "correct": None, "accuracy": None,
                                           "note": "No segment pattern or no validation examples."}
    n_correct = sum(result["symbol"] == row["true_label"] for row, result in val_decisions)
    report = {"dataset": str(root), "train_crop_count": len(train), "validation_crop_count": len(val),
              "train_supported_count": sum(r["true_label"] in SUPPORTED for r in train),
              "validation_supported_count": len(val_decisions), "selection_split": "train only",
              "selected_parameters": best, "validation_accuracy_supported_classes": n_correct/max(1,len(val_decisions)),
              "validation_per_class": per_class, "grid": grid,
              "caveat": "Validation labels were evaluated only after selecting parameters on train; small split limits conclusions."}
    (out / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (out / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "crop", "true_label", "predicted_label", "pattern_distance", "confidence", "levels"])
        for row, result in val_decisions:
            writer.writerow([row["image"], row["crop"], row["true_label"], result["symbol"], result["distance"],
                             result.get("confidence"), json.dumps(result["levels"])])

    # Review sheet: held-out labelled crops, model prediction and segment evidence.
    cols = 6
    rows_n = int(np.ceil(len(val_decisions) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(15, 2.8*rows_n), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (row, result) in zip(axes.flat, val_decisions):
        crop = cv2.cvtColor(row["crop_array"], cv2.COLOR_BGR2RGB)
        ax.imshow(crop)
        conf = result.get("confidence")
        ax.set_title(f"true={row['true_label']} pred={result['symbol']} conf={conf if conf is not None else 'n/a'}\n"
                     f"dist={result['distance']} bits={result['bits']}", fontsize=8)
    fig.suptitle("Held-out validation crops: ground truth vs calibrated segment heuristic")
    fig.tight_layout()
    fig.savefig(out / "validation_review.png", dpi=150)
    plt.close(fig)
    print(json.dumps({k: report[k] for k in ("train_crop_count", "validation_crop_count", "selected_parameters",
                                               "validation_accuracy_supported_classes", "validation_per_class")}, indent=2))
    print(f"Crops, review sheet and report saved to {out}")


if __name__ == "__main__":
    main()
