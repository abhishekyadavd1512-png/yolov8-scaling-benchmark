# YOLOv8 Scaling Benchmark

How much accuracy does each step up in YOLOv8 size buy, and what does it cost in speed?
All five YOLOv8 sizes (n, s, m, l, x) are measured on the full COCO val2017 set (5,000 images) on an Apple M5, with GPU (MPS) and CPU latency, input-size sweeps and recall by object size.

Final project for ECE 655 (Advanced GPU Programming and Deep Learning), George Mason University, Fall 2026.

![mAP vs latency](figures/B_map_vs_latency.png)

## Results (COCO val2017, 640×640, Apple M5)

| Model | Params | GFLOPs | mAP50-95 | mAP50 | GPU ms | CPU ms | GPU speed-up |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 3.2 M | 8.9 | 36.95 | 51.93 | 12.0 | 26.5 | 2.2× |
| YOLOv8s | 11.2 M | 28.8 | 44.49 | 61.05 | 13.7 | 48.9 | 3.6× |
| YOLOv8m | 25.9 M | 79.3 | 49.82 | 66.42 | 24.2 | 103.8 | 4.3× |
| YOLOv8l | 43.7 M | 165.7 | 52.45 | 69.02 | 50.4 | 182.1 | 3.6× |
| YOLOv8x | 68.2 M | 258.5 | 53.52 | 70.23 | 68.9 | 237.9 | 3.5× |

Latency is the median wall-clock time per image at batch 1 (300 images on GPU, 100 on CPU), including pre- and post-processing. All five mAP values are within 0.45 points of the published Ultralytics numbers.

**Key findings**

- Going from n to s adds 7.5 mAP points for 1.7 ms; going from l to x adds 1.1 points for 18.5 ms. YOLOv8s and YOLOv8m are the sweet spot on this hardware.
- Input size matters as much as model size: YOLOv8s at 480 (41.8 mAP, 14.7 ms) beats YOLOv8n at 800 (37.1 mAP, 14.9 ms). Gains stop above 640.
- Small objects are where size pays off: recall on objects under 32×32 pixels doubles from 21.9 % (n) to 44.1 % (x), while large-object recall only rises from 76.5 % to 87.1 %.
- Each image yields 8,400 candidate boxes at 640; on average 35.2 pass the confidence threshold and 5.0 survive NMS.
- On a throttling laptop, Ultralytics' NMS time limit can silently drop detections: the first v8x run scored 46.72 % with 50 NMS timeouts; rerunning at batch 4 gave 53.52 % with none. The code counts these timeouts.

| | |
|---|---|
| ![Input size](figures/C_imgsz.png) | ![Recall by object size](figures/D_recall_by_size.png) |

## Repository layout

```
code/       experiment scripts (A–D) and shared helpers
results/    raw JSON behind every table and plot
logs/       console output of every run
figures/    plots used in the report and this README
report/     LaTeX source and the 12-page PDF report
```

| Script | What it does |
|---|---|
| `YOLOCommon.py` | Device selection (CUDA → MPS → CPU), COCO download, accuracy and latency measurement |
| `YOLOA_Anatomy.py` | Model family table, Detect-head hooks, candidates before and after NMS |
| `YOLOB_SizeBenchmark.py` | mAP plus GPU and CPU latency for n/s/m/l/x |
| `YOLOC_ImageSize.py` | Input sizes 320/480/640/800 for n/s/m |
| `YOLOD_Examples.py` | Recall by object size and side-by-side example detections |

## Running it

```bash
pip install -r requirements.txt
cd code
./run_YOLO.sh YOLOA_Anatomy YOLOB_SizeBenchmark YOLOC_ImageSize YOLOD_Examples
```

The first run downloads the YOLOv8 weights and COCO val2017 (about 1 GB) into `cache/`. `run_YOLO.sh` uses macOS `caffeinate` to keep the machine awake; on Linux, run each script with `python` directly. To rerun one size with a smaller batch, e.g. `python YOLOB_SizeBenchmark.py x 4`.

Measured with PyTorch 2.14.0 (MPS), Ultralytics 8.4.220, seed 17. The code uses CUDA automatically when it is available.

## Report

[report/YOLOv8_Scaling_Benchmark_Report.pdf](report/YOLOv8_Scaling_Benchmark_Report.pdf) explains how YOLOv8 works and walks through every experiment.

## Author

Abhishek Yadav Devaraja
