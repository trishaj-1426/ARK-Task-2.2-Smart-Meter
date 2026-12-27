# ARK Task 2.2 Submission Status

All paths below are relative to the submission package root.

## Dataset and training

- The packaged dataset has 48 train images/labels and 12 validation images/labels, using 15 original YOLO classes (IDs 0-14).
- The source contains no `V` annotations. Validation contains no `A`, `U`, or minus examples.
- YOLO11n transfer learning completed on CPU; the run stopped at epoch 64 under the 20-epoch patience rule. Training args, curves, CSV and validation metrics are in `results/training/`.
- Best checkpoint: `models/best.pt` (5,490,650 bytes).
- FP32 validation metrics: precision 0.8895, recall 0.9789, mAP50 1.0000, mAP50-95 0.8051 (12 images, 38 boxes).

## INT8 LiteRT/TFLite

- Model: `models/meter_yolo11n_int8.tflite` (3,180,623 bytes).
- Locally loaded with ai-edge-litert 2.4.1. Float32 input `[1,3,640,640]`, float32 output `[1,19,8400]`, 427 internal INT8 tensors.
- Historical independent model validation with classwise-only NMS: precision 0.8837, recall 0.9807, mAP50 1.0000, mAP50-95 0.8005. Both models produced 42 detections; all INT8 boxes matched FP32 at same class and IoU >= 0.50; mean IoU 0.9861. This model-level comparison predates the final edge duplicate-suppression pass.
- The completed Colab export log was unavailable. The notebook documents calibration from the actual dataset train split, but the exact calibration inputs used for the saved TFLite artifact are not independently confirmed.
- Local machine-specific hashes and measurements are in `results/int8/local_validation_report.json`.

## Edge and interpreted value

- `edge/` provides LiteRT detection, brightness-based symbol reading, and a sparse camera loop with phase-correlation translation checks.
- `edge/litert_detector.py` applies classwise NMS, then suppresses different-class boxes with IoU greater than 0.50, keeping the higher-confidence detection. This removes duplicate class interpretations of the same character before reading assembly.
- The packaged `results/offline_inference/` report is an earlier classwise-only comparison and records 42 detections from both INT8 and FP32. After cross-class duplicate suppression, the 12-image end-to-end validation produced 12/12 correct complete readings, matching all 38 annotated boxes with no false positives or misses; all 9 decimal-point boxes remained.
- On `dataset/images/val/frame_0003.jpg`, sorted detections and segment decoding printed `8.1`, matching that image's annotations.
- Segment threshold selection used training crops only. Held-out accuracy was 29/29 supported digit crops; train crop accuracy was 113/126. Results are limited by the small, correlated split. `A`, `U`, and minus lack validation examples; `V` is unsupported. Dot is handled by its own detector class.
- Synthetic tests reject blank and ambiguous crops as unknown. This is not evidence of robustness on varied real meters or lighting.
- A separately supplied red-display sample did not decode: the detector produced overlapping/misclassified character boxes, while the brightness heuristic returned unknown symbols for the red segments. Other display styles are not verified.

## Outstanding verification

- No camera/video test was available. Coordinate lock, camera-shift response and automatic YOLO re-detection are unverified; `scripts/test_edge_video.py` is provided for future tests.
- No Raspberry Pi deployment or 30 FPS performance measurement was performed. Windows-host per-image LiteRT timings varied across runs (about 70-182 ms) and are not camera FPS.
- `edge/run_edge.py` uses `cv2.imshow`; headless-only OpenCV does not provide the GUI it expects.
