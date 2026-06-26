# Benchmark Report

Filled automatically after running the benchmark.

## Environment

- Device: 12th Gen Intel(R) Core(TM) i7-12650H
- OS: Ubuntu 24.04.4 LTS
- Python version: 3.12.3
- Setup command: `./setup_linux.sh`
- Detector model: models/plate_detector.onnx
- Images processed: 3
- Notes: CPU inference running in a single-threaded configuration. Optimized using direct text recognition.

## Command

```bash
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 \
/usr/bin/time -v python benchmark.py --images data/images --gt data/ground_truth.csv --detector-model models/plate_detector.onnx --threads 1
```

## Results

```text
ANPR Benchmark Report
Images processed: 3

Runtime:
Average total time/image: 133.4 ms
Median total time/image: 138.0 ms
Average detection time: 113.9 ms
Average OCR time: 19.5 ms

Memory:
Peak RAM usage: 185.1 MB
Target RAM limit: 1024 MB
Preferred target: 500 MB
Status: PASS

CPU:
ONNX intra-op threads: 1
ONNX inter-op threads: 1
OpenCV threads: 1

Accuracy:
Exact plate accuracy: 100.0%
Character-level accuracy: 100.0%
Failed detections: 0
Empty OCR outputs: 0
```

## Detailed Per-Image Results

| Image | BBox | Ground Truth | Prediction | Exact Match | Char Acc | RAM (MB) | Cores | Total Time (ms) |
|---|---|---|---|---|---|---|---|---|
| Cars80.png | [92,145,195,47] | BAD231 | BAD231 | ✅ | 100.0% | 170.3 | 1 Core (1 Th) | 115.0 |
| multi_cars.jpg | [638,146,173,84] | EATHE, MH01AV8866 | EATHE, MH01AV8866 | ✅ | 100.0% | 185.1 | 1 Core (1 Th) | 147.1 |
| Pasted image.png | [554,188,47,29] | - | 5BRZ490, 5LCS777 | N/A | N/A | 184.2 | 1 Core (1 Th) | 138.0 |

## Interview Explanation

Memory is measured in two ways: internally with Python `psutil` RSS and externally with Linux `/usr/bin/time -v`, which gives the maximum resident set size for the full process. CPU usage is limited by setting ONNXRuntime and OpenCV thread counts to one, then verified with `top` or `htop`.
