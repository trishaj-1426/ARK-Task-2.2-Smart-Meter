# ARK Task 2.2 - Smart Meter Reading on the Edge

This package contains the existing trained detector, exported LiteRT/TFLite model, dataset copy, training and inference code, and measured reports. It is a reproducible project handoff; it does **not** claim a completed Raspberry Pi deployment or 30 FPS operation.

Run commands from this directory (`submission/ARK_Task_2_2`). `dataset/data.yaml` is a submission-only portable copy configured with `path: dataset`; the workspace's original dataset and YAML were not changed.

## Objective and architecture

The task is to read a stationary digital meter display from a camera while reducing the cost of running a neural network on every frame. This implementation retains the dataset's 15 character classes: digits `0`-`9`, decimal point, `A`, `V`, `U`, and minus. It does not relabel them as generic display/segment/dot classes.

The current hybrid pipeline works at character level:

1. YOLO11n locates character and decimal-point boxes in an image. `edge/litert_detector.py` first applies classwise NMS at the configured IoU, then suppresses competing different-class boxes when their IoU is greater than 0.50, retaining the higher-confidence box. This removes duplicate class interpretations of one physical character while leaving low-overlap neighboring characters and decimal points intact.
2. The edge code orders retained boxes by horizontal position. The calibrated brightness heuristic reads digit-like character crops; decimal points are handled as their own detector class. Unsupported `V` is rendered as `V?`.
3. `edge/run_edge.py` retains the detected coordinates between sparse YOLO calls and estimates global frame translation with OpenCV phase correlation. It triggers detection periodically or when its motion/lock checks fail.
4. `edge/litert_detector.py` invokes the exported model through LiteRT and decodes its output. NumPy/OpenCV perform the surrounding image processing.

CNN convolution kernels scan image pixels to form feature maps that respond to local patterns such as edges. Deeper layers combine those features into character shapes. Transfer learning starts from pretrained YOLO11n weights and fine-tunes them on the meter annotations instead of learning all visual features from random initialization. INT8 quantization represents internal tensors with 8-bit values to reduce model storage and computation; the included TFLite file has float32 input/output tensors but contains 427 internal INT8 tensors.

This is not a separately trained full-display detector: it detects individual characters. Camera locking uses global translation and has not been verified under camera movement. No measured Pi performance is available.

## Package map

```text
ARK_Task_2_2/
|-- dataset/                         # 48 train + 12 validation images and YOLO labels
|-- edge/                            # LiteRT detector, segment monitor, camera loop
|-- models/
|   |-- best.pt                      # Fine-tuned FP32 checkpoint
|   `-- meter_yolo11n_int8.tflite    # Exported model
|-- notebooks/                       # Colab INT8 export notebook
|-- scripts/                         # Dataset, inference, calibration and video checks
|-- results/
|   |-- training/                    # Metrics, CSV, curves and confusion matrices
|   |-- int8/                         # Independent local model evaluation report
|   |-- offline_inference/            # Earlier classwise-only comparison outputs (pre duplicate suppression)
|   `-- segment_calibration/          # Validation crop sheet, CSV and JSON report
|-- docs/                             # Detailed status and remaining limitations
|-- reference/                        # Original task brief
|-- train.py
|-- yolo11n.pt                        # Pretrained base checkpoint
|-- requirements-*.txt
`-- README.md
```

The curated package excludes virtual environments, ZIP archives, generated cache files, `last.pt`, and exploratory calibration/offline output versions. The original workspace files remain in place. Local audit outputs, including backups and external sample images, are kept under `test-results/` and are not part of the submission package.

## Dataset and training

The copied dataset follows the Ultralytics layout:

```text
dataset/
|-- images/train/   # 48 images
|-- images/val/     # 12 images
|-- labels/train/   # Matching YOLO text annotations
|-- labels/val/     # Matching YOLO text annotations
`-- data.yaml       # 15 class IDs, path: dataset
```

The data YAML keeps IDs 0-14 and their original names. There are 149 training boxes and 38 validation boxes. The source dataset has no `V` examples. The validation split has no `A`, `U`, or minus examples, so those classes cannot be evaluated here.

To create a separate training environment and reproduce training (this command is documented only; this handoff did not start another training run):

```powershell
py -3.13 -m venv .train-venv
.\.train-venv\Scripts\python.exe -m pip install --upgrade pip
.\.train-venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.train-venv\Scripts\python.exe train.py --data dataset/data.yaml --model yolo11n.pt --epochs 100 --imgsz 640 --batch 4 --seed 42 --project runs/train --name meter_yolo11n_seed42
```

The training script enables deterministic settings and uses CPU execution, `patience=20`, validation, and plotted results. The completed run stopped at epoch 64. Its best checkpoint and curves are included; the run is not repeated by this README.

## INT8 export and LiteRT

The included `models/meter_yolo11n_int8.tflite` came from the completed Colab export and was independently loaded and evaluated locally. The Colab notebook is provided at `notebooks/ARK_Task_2_2_INT8_Export.ipynb`; it requests Google Drive authorization, loads the checkpoint and dataset, configures calibration with the dataset training split (`fraction=1.0`), validates and saves the artifact. Running it again requires your Google account authorization and a Colab runtime.

The local project did not contain the completed Colab JSON/log, so the calibration images and exact calibration run cannot be independently confirmed from that export log. The downloaded model itself passed local LiteRT allocation and inference checks. `scripts/export_int8.py` is included for the existing CLI workflow, but the prior Windows exporter failed; use the Colab notebook for export in this project.

Measured model and validation results:

| Metric | FP32 `best.pt` | INT8 TFLite |
|---|---:|---:|
| File size | 5,490,650 bytes | 3,180,623 bytes |
| Precision | 0.8895 | 0.8837 |
| Recall | 0.9789 | 0.9807 |
| mAP50 | 1.0000 | 1.0000 |
| mAP50-95 | 0.8051 | 0.8005 |

These model-level detection metrics are from 12 validation images (38 annotated boxes), a small sample. The saved independent comparison used the earlier classwise-only post-processing: at confidence 0.25 and NMS IoU 0.30, both models produced 42 detections; all 42 INT8 detections matched same-class FP32 detections at IoU >= 0.50, with mean IoU 0.9861. The final edge pipeline applies the additional cross-class duplicate suppression described above. After that correction, all 38 annotated boxes remained matched (0 false positives, 0 misses), and all 12 complete validation readings matched their labels. The TFLite file is 42.07% smaller than the checkpoint file; this is a file-size comparison, not a claim that the model graph shrank by that percentage.

## Setup for image inference

Python 3.13.7 was used in the tested local environment. Create an isolated runtime environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-edge.txt
```

To run a single image and print its interpreted character string, from the package root:

```powershell
.\.venv\Scripts\python.exe -c "import sys,cv2; sys.path.insert(0,'edge'); from litert_detector import LiteRTDetector; from segment_monitor import segment_reading; names=['0','1','2','3','4','5','6','7','8','9','.','A','V','U','-']; im=cv2.imread('dataset/images/val/frame_0003.jpg'); ds=sorted(LiteRTDetector('models/meter_yolo11n_int8.tflite',names).detect(im),key=lambda d:(d[2][0]+d[2][2])/2); print(''.join('.' if cid==10 else '?' if cid==12 else segment_reading(im,box)['symbol'] for cid,_,box in ds))"
```

Verified output for the included validation image `frame_0003.jpg` is `8.1`. Its annotation contains `8`, `.`, and `1` in that order. This verifies one image through detection and the segment heuristic; it is not a broad meter-reading accuracy claim.

To generate annotated outputs and a machine-readable report for all 12 validation images:

```powershell
.\.venv\Scripts\python.exe scripts/test_edge_offline.py --model models/meter_yolo11n_int8.tflite --images dataset/images/val --reference-checkpoint models/best.pt --output results/offline_rerun
```

The output directory must not already exist. The command above loads `models/best.pt` as the FP32 reference, so install both dependency sets first (in a separate evaluation environment if preferred):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-edge.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
```

For LiteRT-only detection reports with just `requirements-edge.txt`, add `--reference-checkpoint no_reference.pt` instead.

The packaged `results/offline_inference/` report is the earlier classwise-only model comparison described above. Its model, image-directory, and checkpoint paths have been normalized to package-relative paths without changing detections. The corrected pipeline's 12-image rerun produced 12/12 correct complete readings; its report and annotated images are local audit outputs under `test-results/`, not submission artifacts. Confidence filtering, output bounds, and the updated duplicate-suppression checks passed.

## Segment calibration results

Training crops only selected grayscale threshold 250, active fraction 0.30 and narrow-crop target aspect 0.65. At these fixed settings, 29/29 supported digit crops in validation were decoded correctly. Per-class counts are `0` 3/3, `1` 5/5, `2` 4/4, `3` 2/2, `4` 2/2, `5` 3/3, `6` 1/1, `7` 2/2, `8` 5/5, and `9` 2/2. Training crop accuracy was 113/126 (89.7%). The validation result is small and image-specific; `A`, `U`, and minus have no validation examples, dot uses the detector class, and `V` is unsupported. Synthetic checks reject uniform blank and ambiguous crops as `?`.

The sheet at `results/segment_calibration/validation_review.png` shows true label, predicted label and confidence for each validation crop. The CSV/JSON contain the corresponding per-crop and per-class detail.

## Camera/video inference

`edge/run_edge.py` accepts a camera index or video path. The loop uses OpenCV display calls (`cv2.imshow`), but `requirements-edge.txt` installs headless OpenCV for image/runtime use. For a desktop GUI camera session, use a separate environment and install the GUI wheel instead:

```powershell
py -3.13 -m venv .camera-venv
.\.camera-venv\Scripts\python.exe -m pip install -r requirements-camera.txt
.\.camera-venv\Scripts\python.exe edge/run_edge.py --model models/meter_yolo11n_int8.tflite --source 0
```

For an existing video, `--source path\to\video.mp4` can replace `0`. The separate logger saves per-frame boxes, shift estimates, redetection events and annotated video:

```powershell
.\.camera-venv\Scripts\python.exe scripts/test_edge_video.py --model models/meter_yolo11n_int8.tflite --source path\to\video.mp4 --output results/video_test --redetect-every 15 --max-frames 300
```

No camera/video sequence was available for this handoff, so camera operation, coordinate lock quality, shift detection and re-detection recovery remain unverified. The phase-correlation method assumes global translation and is not a robust tracker for rotation, scale changes, occlusion or scene changes. Headless Raspberry Pi use also needs a display-free loop adaptation before this `imshow` camera application can be used as-is.

## Requirements checklist against ARK Task 2.2 (PDF pages 2-5)

| PDF deliverable / objective | Submission status |
|---|---|
| Dataset hierarchy, YOLO labels and 15 class names | Included; copied dataset verified as 48 train and 12 validation image/label pairs. No relabeling performed. |
| Pretrained YOLO transfer-learning training code | Included (`train.py`, `yolo11n.pt`, training requirements); completed run artifacts included. |
| Loss curves, validation metrics and final checkpoint | Included under `results/training/` and `models/best.pt`. |
| INT8 TFLite/LiteRT model | Included and locally load/inference checked. Colab export log/calibration provenance is not independently available. |
| LiteRT lightweight inference code | Included (`edge/`); offline inference tested on all validation images. |
| Hybrid sparse detection/classical segment monitoring | Implemented at character level and documented; digit heuristic evaluated on the small held-out crop split. |
| Camera-motion detection and automatic YOLO recovery | Code path and test harness included, but no video/camera recovery test was run. |
| Convolution, transfer learning, quantization and architecture write-up | Included in this README and `docs/ARK_Task_2_2_Status.md`. |
| Stationary-camera 30 FPS objective / Raspberry Pi deployment | Not verified. No FPS or Raspberry Pi deployment claim is made. |

## Remaining limitations

- Only 12 validation images and 38 boxes are available; the validation split has no `A`, `U`, or minus samples, while the complete dataset has no `V` samples.
- The 29/29 segment result is specific to annotated crops in this small split; field lighting, glare, blur, changed meter geometry and partial occlusion are untested.
- The exported model's completed Colab calibration log was unavailable locally, despite the notebook documenting train-split calibration.
- A separately supplied red-display sample did not decode successfully: the detector returned overlapping/misclassified character boxes, and the brightness heuristic returned unknown symbols for the red segments. The 12/12 result applies to the included validation split and does not establish support for other display styles.
- Camera/video operation, coordinate locking and automatic recovery have not been tested on a real camera or representative recording.
- Raspberry Pi compatibility and the 30 FPS continuous-monitoring objective are unverified. Windows-host per-image LiteRT timings varied across runs (about 70-182 ms); these are not camera FPS or Pi results.
- `edge/run_edge.py` uses a GUI display window; the included headless runtime requirements alone do not satisfy that GUI dependency.
- The system reads per-character detections; it does not identify a whole-display ROI independently.
