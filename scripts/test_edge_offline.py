"""Run the LiteRT edge decoder on every validation image and save overlays/report."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edge"))
from litert_detector import LiteRTDetector
from segment_monitor import segment_reading

NAMES = ["0","1","2","3","4","5","6","7","8","9",".","A","V","U","-"]

def iou(a, b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1])
    x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/max(area_a+area_b-inter,1e-9)

def match_stats(custom, reference):
    matched, ious, used = 0, [], set()
    for pred in sorted(custom, key=lambda d:d["confidence"], reverse=True):
        candidates=[(iou(pred["xyxy"], ref["xyxy"]),j) for j,ref in enumerate(reference)
                    if j not in used and pred["class_id"]==ref["class_id"]]
        if candidates:
            overlap,j=max(candidates)
            if overlap >= 0.5:
                used.add(j)
                matched += 1
                ious.append(overlap)
    return matched, ious

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",default="models/meter_yolo11n_int8.tflite")
    parser.add_argument("--images",default="dataset/images/val")
    parser.add_argument("--reference-checkpoint",default="models/best.pt")
    parser.add_argument("--output",default="results/offline_rerun")
    parser.add_argument("--conf",type=float,default=0.25)
    parser.add_argument("--iou",type=float,default=0.30)
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()

    model_path, image_dir = Path(args.model).resolve(), Path(args.images).resolve()
    if not model_path.is_file() or not image_dir.is_dir():
        raise FileNotFoundError("The TFLite model or validation image folder was not found.")
    images=sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png"})
    if not images:
        raise RuntimeError(f"No validation images found in {image_dir}")
    out=Path(args.output).resolve()
    out.mkdir(parents=True,exist_ok=False)
    detector=LiteRTDetector(model_path,NAMES,conf=args.conf,iou=args.iou,threads=args.threads)
    probe = detector._nms([
        (0, 0.95, [0, 0, 10, 10]),
        (0, 0.80, [1, 1, 11, 11]),
        (1, 0.90, [0, 0, 10, 10]),
        (2, 0.70, [20, 20, 30, 30]),
    ])
    nms_probe_ok = (len(probe) == 2 and {row[0] for row in probe} == {0, 2}
                    and probe[0][1] == 0.95 and probe[1][1] == 0.70)

    reference_model=None
    reference_path=Path(args.reference_checkpoint)
    if reference_path.is_file():
        from ultralytics import YOLO
        reference_model=YOLO(str(reference_path))
        if [reference_model.names[i] for i in range(15)] != NAMES:
            raise ValueError("Reference checkpoint names do not match the edge class order.")
    report={
        "model":str(model_path),"model_bytes":model_path.stat().st_size,
        "input_shape":detector.input["shape"].tolist(),"input_dtype":np.dtype(detector.input["dtype"]).name,
        "output_shape":detector.output["shape"].tolist(),"output_dtype":np.dtype(detector.output["dtype"]).name,
        "confidence_threshold":args.conf,"nms_iou_threshold":args.iou,
        "images_directory":str(image_dir),"image_count":len(images),
        "reference_checkpoint":str(reference_path) if reference_model else None,
        "images":[],"custom_detection_count":0,"reference_detection_count":None,
        "same_class_matches_iou50":None,"mean_iou_of_matches":None,
        "confidence_filter_check":None,"box_bounds_check":None,
        "classwise_nms_check":None,
        "note":"Offline host results only; no Raspberry Pi or real-time performance claim."
    }
    total_ms=0.0
    reference_predictions=None
    if reference_model is not None:
        reference_predictions=reference_model.predict([str(p) for p in images],imgsz=640,conf=args.conf,
                                                      iou=args.iou,device="cpu",verbose=False)

    all_custom,all_reference=[],[]
    confidence_ok, bounds_ok, nms_ok = True, True, True
    max_same_class_iou = 0.0
    for index,image_path in enumerate(images):
        frame=cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"Could not read image: {image_path}")
        start=time.perf_counter()
        detections=detector.detect(frame)
        elapsed_ms=(time.perf_counter()-start)*1000
        total_ms += elapsed_ms
        image_row={"image":image_path.name,"width":frame.shape[1],"height":frame.shape[0],
                   "inference_ms":round(elapsed_ms,3),"detections":[]}
        annotated=frame.copy()
        for i, (cid_a, score_a, box_a) in enumerate(detections):
            confidence_ok &= float(score_a) >= args.conf
            bounds_ok &= (box_a[0] >= 0 and box_a[1] >= 0 and
                          box_a[2] <= frame.shape[1] and box_a[3] <= frame.shape[0] and
                          box_a[2] > box_a[0] and box_a[3] > box_a[1])
            for cid_b, _, box_b in detections[i+1:]:
                if cid_a == cid_b:
                    overlap = iou(box_a, box_b)
                    max_same_class_iou = max(max_same_class_iou, overlap)
                    if overlap > args.iou + 1e-6:
                        nms_ok = False
        for cid,score,box in detections:
            state={"symbol":".","bits":"dot"} if cid==10 else (
                {"symbol":"V?","bits":"unsupported"} if cid==12 else segment_reading(frame,box))
            row={"class_id":cid,"class_name":NAMES[cid],"confidence":round(float(score),6),
                 "xyxy":[round(float(v),3) for v in box],
                 "segment_bits":state["bits"],"segment_symbol":state["symbol"]}
            image_row["detections"].append(row)
            color=(40,220,40) if state["symbol"] not in {"?","V?"} else (0,170,255)
            x1,y1,x2,y2=map(int,box)
            cv2.rectangle(annotated,(x1,y1),(x2,y2),color,2)
            cv2.putText(annotated,f"{NAMES[cid]} {score:.2f} CV:{state['symbol']}",
                        (x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.48,color,1,cv2.LINE_AA)
        report["custom_detection_count"] += len(detections)
        all_custom.append([{"class_id":cid,"confidence":score,"xyxy":box} for cid,score,box in detections])
        if reference_predictions is not None:
            ref=reference_predictions[index]
            refs=[]
            if ref.boxes is not None:
                for box,score,cid in zip(ref.boxes.xyxy.cpu().numpy(),ref.boxes.conf.cpu().numpy(),
                                         ref.boxes.cls.cpu().numpy().astype(int)):
                    refs.append({"class_id":int(cid),"confidence":float(score),"xyxy":box.tolist()})
            all_reference.append(refs)
            image_row["reference_detection_count"]=len(refs)
        output_image=out/f"{image_path.stem}_annotated.jpg"
        if not cv2.imwrite(str(output_image),annotated):
            raise IOError(f"Could not write annotated image: {output_image}")
        image_row["annotated_image"]=output_image.name
        report["images"].append(image_row)

    if reference_predictions is not None:
        report["reference_detection_count"]=sum(map(len,all_reference))
        matches,ious=0,[]
        for custom,reference in zip(all_custom,all_reference):
            n,overlaps=match_stats(custom,reference)
            matches+=n
            ious.extend(overlaps)
        report["same_class_matches_iou50"]=matches
        report["matched_fraction_of_reference"]=matches/max(report["reference_detection_count"],1)
        report["mean_iou_of_matches"]=float(np.mean(ious)) if ious else None
        report["reference_match_note"]="Compare with Ultralytics best.pt at identical confidence/NMS thresholds."
    report["confidence_filter_check"]={"passed":bool(confidence_ok),"minimum_threshold":args.conf}
    report["box_bounds_check"]={"passed":bool(bounds_ok),"all_boxes_inside_image":True}
    report["classwise_nms_check"]={"passed":bool(nms_ok and nms_probe_ok),"threshold":args.iou,
                                   "max_retained_same_class_iou":round(max_same_class_iou,6),
                                   "synthetic_overlap_probe_passed":bool(nms_probe_ok)}
    report["mean_litert_inference_ms_per_image"]=round(total_ms/len(images),3)
    report_path=out/"detections.json"
    report_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print(f"Annotated images and report saved to {out}")
    if not (confidence_ok and bounds_ok and nms_ok and nms_probe_ok):
        raise RuntimeError("Offline detector checks failed; inspect detections.json.")

if __name__=="__main__":
    main()
