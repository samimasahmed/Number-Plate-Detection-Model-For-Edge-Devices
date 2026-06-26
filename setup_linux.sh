#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON:-python3}"

"$PYTHON_BIN" - <<'PY'
import platform
import sys

version = sys.version_info
if not ((3, 9) <= version[:2] < (3, 13)):
    raise SystemExit(
        f"Use Python 3.9-3.12. Found {platform.python_version()}. "
        "Install python3.11-venv or python3.12-venv and rerun."
    )
machine = platform.machine().lower()
if machine not in {"x86_64", "amd64", "aarch64", "arm64"}:
    raise SystemExit(
        f"Unsupported CPU architecture for prebuilt ML wheels: {platform.machine()}. "
        "Use 64-bit Linux x86_64 or 64-bit Raspberry Pi OS/aarch64."
    )
print(f"Using Python {platform.python_version()} at {sys.executable}")
PY

"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install --only-binary=:all: -r requirements.txt

python verify_environment.py --skip-model
python -m py_compile detector.py ocr.py anpr_pipeline.py metrics.py main.py benchmark.py verify_environment.py

cat <<'EOF'

Setup complete.

Next steps:
1. Put your detector at models/plate_detector.onnx
2. Put test images in data/images or samples
3. Run:
   source .venv/bin/activate
   python main.py --image samples/car.jpg --detector-model models/plate_detector.onnx

For benchmark:
   python benchmark.py --images data/images --gt data/ground_truth.csv --detector-model models/plate_detector.onnx --threads 1
EOF
