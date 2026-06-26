"""Validate the Windows/Linux/Python environment before running ANPR."""

import argparse
import platform
import sys
from pathlib import Path


MIN_VERSION = (3, 9)
MAX_VERSION = (3, 13)


def fail(message: str) -> int:
    print(f"ERROR: {message}")
    return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check ANPR runtime dependencies")
    parser.add_argument("--skip-model", action="store_true", help="Do not require models/plate_detector.onnx")
    parser.add_argument("--model", default="models/plate_detector.onnx", help="Detector model path to check")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    version = sys.version_info[:3]
    system = platform.system()
    machine = platform.machine()
    executable = sys.executable

    print("ANPR Environment Check")
    print(f"Python: {platform.python_version()} ({executable})")
    print(f"Platform: {system} {machine}")

    if not (MIN_VERSION <= sys.version_info[:2] < MAX_VERSION):
        return fail("Use Python 3.9, 3.10, 3.11, or 3.12. Python 3.13 is not supported by all ML wheels yet.")

    lower_exe = executable.lower()
    if "msys" in lower_exe or "cygwin" in lower_exe:
        return fail("MSYS/Cygwin Python is not supported. Use native Windows Python (python.org), normal Linux Python, or Raspberry Pi OS Python.")

    supported_machines = {"x86_64", "amd64", "aarch64", "arm64"}
    if machine.lower() not in supported_machines:
        return fail(
            f"Unsupported CPU architecture for prebuilt ML wheels: {machine}. "
            "Use 64-bit Windows amd64, 64-bit Linux x86_64, or 64-bit Raspberry Pi OS/aarch64."
        )

    try:
        import cv2
        import numpy as np
        import onnxruntime as ort
        import psutil
        from rapidocr_onnxruntime import RapidOCR
    except Exception as exc:
        return fail(f"Dependency import failed: {exc}")

    cv2.setNumThreads(1)
    providers = ort.get_available_providers()

    print(f"numpy: {np.__version__}")
    print(f"opencv-python-headless: {cv2.__version__}")
    print(f"onnxruntime: {ort.__version__}")
    print(f"onnxruntime providers: {providers}")
    print(f"psutil: {psutil.__version__}")
    print(f"rapidocr_onnxruntime: import OK ({RapidOCR.__name__})")
    print(f"OpenCV threads after setNumThreads(1): {cv2.getNumThreads()}")

    if "CPUExecutionProvider" not in providers:
        return fail("ONNXRuntime CPUExecutionProvider is not available.")

    if cv2.getNumThreads() != 1:
        return fail("OpenCV did not accept single-thread configuration.")

    model = Path(args.model)
    if not args.skip_model and not model.exists():
        return fail(f"Detector model missing: {model}. Add the ONNX model or run with --skip-model for setup-only checks.")

    print("Environment status: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
