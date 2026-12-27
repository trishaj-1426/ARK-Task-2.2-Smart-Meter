"""Read-only audit of an ARK YOLO dataset."""
from pathlib import Path
import argparse
import yaml

EXPECTED = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "A", "V", "U", "-"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="?", default="dataset/data.yaml")
    args = parser.parse_args()
    yaml_path = Path(args.data).resolve()
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8-sig"))
    root = Path(cfg.get("path", "."))
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    names = cfg.get("names")
    if isinstance(names, list):
        names = dict(enumerate(names))
    if names != dict(enumerate(EXPECTED)):
        raise SystemExit(f"Class mapping mismatch: {names!r}")
    issues, counts = [], {}
    for split in ("train", "val"):
        image_dir, label_dir = root / cfg[split], root / "labels" / split
        images = {p.stem for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
        labels = {p.stem for p in label_dir.glob("*.txt")}
        missing, orphan = sorted(images - labels), sorted(labels - images)
        if missing or orphan:
            issues.append(f"{split}: missing labels={missing}; orphan labels={orphan}")
        row_count = 0
        for label in sorted(label_dir.glob("*.txt")):
            for line_no, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
                if not line.strip():
                    continue
                parts = line.split()
                try:
                    cid = int(parts[0])
                    x, y, w, h = map(float, parts[1:])
                except Exception:
                    issues.append(f"Malformed row {label}:{line_no}")
                    continue
                row_count += 1
                counts[cid] = counts.get(cid, 0) + 1
                if len(parts) != 5 or cid not in range(15) or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    issues.append(f"Invalid class/box {label}:{line_no}: {line}")
                elif x-w/2 < -1e-6 or x+w/2 > 1+1e-6 or y-h/2 < -1e-6 or y+h/2 > 1+1e-6:
                    issues.append(f"Box extends beyond image {label}:{line_no}: {line}")
        print(f"{split}: {len(images)} images, {len(labels)} labels, {row_count} boxes")
    absent = [i for i in range(15) if counts.get(i, 0) == 0]
    print("Class box counts:", {f"{i}:{names[i]}": counts.get(i, 0) for i in range(15)})
    print("Classes with no annotation examples:", absent)
    if issues:
        raise SystemExit("\n".join(issues))
    print("Dataset structure and annotation rows passed checks.")

if __name__ == "__main__":
    main()
