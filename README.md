# Edge-Optimized ANPR System

Image-only Automatic Number Plate Recognition for Raspberry Pi-class edge devices.

The runtime is designed to stay light:

- ONNXRuntime CPU inference for plate detection
- RapidOCR ONNXRuntime for OCR
- OpenCV headless for image processing
- Single-thread settings for one CPU core
- `psutil` plus `/usr/bin/time -v` for RAM verification

## Linux Setup

Use Linux, WSL2, Ubuntu, or 64-bit Raspberry Pi OS with Python 3.9 to 3.12. Python 3.11 or 3.12 is recommended. Do not use Python 3.13 yet because some ML wheels may not be available. Do not use 32-bit Raspberry Pi OS; ONNXRuntime wheels are intended for 64-bit Linux targets.

One-command setup:

```bash
chmod +x setup_linux.sh
./setup_linux.sh
```

You can also run it without changing permissions:

```bash
bash setup_linux.sh
```

Manual setup:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install --only-binary=:all: -r requirements.txt
python verify_environment.py --skip-model
```

If `python` is Python 3.13, install Python 3.11 or 3.12 first. On Ubuntu:

```bash
sudo apt update
sudo apt install python3.11 python3.11-venv
PYTHON=python3.11 ./setup_linux.sh
```

The setup script intentionally uses `--only-binary=:all:` so installation fails early if a package would need to compile on the device.

## Windows Setup

Use standard Python 3.9 to 3.12 (64-bit). Python 3.11 or 3.12 is recommended. Do not use Python 3.13 yet.

**One-command setup:**
Double-click or run the following in CMD or PowerShell:
```cmd
setup_windows.bat
```

**Manual setup (CMD):**
```cmd
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python verify_environment.py --skip-model
```

**Manual setup (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python verify_environment.py --skip-model
```

To run inference on Windows:
* **CMD:**
  ```cmd
  .venv\Scripts\python main.py --image samples/car.jpg --visualize-dir outputs
  ```
* **PowerShell:**
  ```powershell
  & .\.venv\Scripts\python.exe main.py --image samples/car.jpg --visualize-dir outputs
  ```

To run the benchmark on Windows:
* **CMD:**
  ```cmd
  .venv\Scripts\python benchmark.py --images data/images --gt data/ground_truth.csv --threads 1
  ```
* **PowerShell:**
  ```powershell
  & .\.venv\Scripts\python.exe benchmark.py --images data/images --gt data/ground_truth.csv --threads 1
  ```

## Detector Model

Put an open-source YOLO-style license plate detector exported to ONNX at:

```text
models/plate_detector.onnx
```

You can also pass another path with `--detector-model`.

After adding the model, verify the full runtime:

```bash
source .venv/bin/activate
python verify_environment.py --model models/plate_detector.onnx
```

The detector parser supports common YOLO ONNX outputs:

- `[1, N, 6]` / `[N, 6]` with `x1, y1, x2, y2, confidence, class`
- YOLOv8-style `[1, 4 + classes, N]` or `[N, 4 + classes]` with `cx, cy, w, h, class_scores...`

If exporting with Ultralytics, use CPU-friendly settings and keep the input size small, usually 640 or lower:

```bash
yolo export model=your_plate_detector.pt format=onnx imgsz=640 simplify=True
```

Training is intentionally out of scope for this project. The assignment target is optimized edge deployment and measurement.

## Single Image Inference

```bash
source .venv/bin/activate
python main.py --image samples/car.jpg --detector-model models/plate_detector.onnx
```

With visualization:

```bash
python main.py --image samples/car.jpg --detector-model models/plate_detector.onnx --visualize-dir outputs
```

## Folder Inference

```bash
source .venv/bin/activate
python main.py --images data/images --detector-model models/plate_detector.onnx
```

## Benchmark

Ground-truth CSV format:

```csv
image,plate_text
car1.jpg,MH12AB1234
car2.jpg,DL01XY9876
```

Run:

```bash
source .venv/bin/activate
python benchmark.py --images data/images --gt data/ground_truth.csv --detector-model models/plate_detector.onnx --threads 1
```

The benchmark reports:

- images processed
- average and median inference time
- detection time
- OCR time
- peak Python RSS memory
- exact plate accuracy
- character-level accuracy
- failed detections
- empty OCR outputs
- configured thread count

Predictions and labels are normalized before scoring by uppercasing and removing spaces, hyphens, and punctuation.

## Proving RAM Usage

Internal RAM is measured with `psutil` RSS. For OS-level proof on Linux or Raspberry Pi, run:

```bash
/usr/bin/time -v python benchmark.py --images data/images --gt data/ground_truth.csv --detector-model models/plate_detector.onnx --threads 1
```

Show this line:

```text
Maximum resident set size (kbytes): <value>
```

Convert it to MB:

```text
MB = kbytes / 1024
```

## Proving Single-Core Execution

The code sets:

- ONNXRuntime `intra_op_num_threads = 1`
- ONNXRuntime `inter_op_num_threads = 1`
- OpenCV thread count to 1

Recommended Linux command:

```bash
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 \
/usr/bin/time -v python benchmark.py --images data/images --gt data/ground_truth.csv --detector-model models/plate_detector.onnx --threads 1
```

During the run, verify with:

```bash
top -H -p <PID>
```

On a 4-core Raspberry Pi, one fully used core appears near 100% CPU. A process using all cores can approach 400%.

## Implemented Optimizations

- No PyTorch runtime dependency
- No full PaddleOCR runtime dependency
- `opencv-python-headless` instead of GUI OpenCV
- ONNXRuntime CPU provider only
- Single-thread inference settings
- Model sessions loaded once and reused
- OCR runs only on cropped plate regions
- No video pipeline or frame buffering
- Optional visualization only when requested

## Files

- `detector.py`: YOLO-style ONNX detector
- `ocr.py`: RapidOCR wrapper
- `anpr_pipeline.py`: detection plus OCR pipeline
- `main.py`: inference CLI
- `benchmark.py`: speed, memory, and accuracy benchmark
- `metrics.py`: normalization and accuracy helpers
- `BENCHMARK.md`: report template and interview demo notes
