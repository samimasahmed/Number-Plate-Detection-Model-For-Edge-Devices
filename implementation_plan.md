# Edge-Optimized ANPR System Implementation Plan

## Goal Description
Develop a highly efficient Automatic Number Plate Recognition (ANPR) system optimized for an edge device (e.g., Raspberry Pi with 2 GB RAM, utilizing only 1 CPU core). The system must take images as input, consume less than 1 GB (preferably < 500 MB) of RAM, and maximize both speed and accuracy using purely open-source components.

## Proposed Architecture

1. **License Plate Detection (YOLOv8n via ONNXRuntime)**:
   - We will use a pre-trained YOLOv8 Nano model specifically trained for license plate detection.
   - To avoid the massive memory overhead of PyTorch (which can easily consume 500MB+ RAM just by importing), we will export the model to the ONNX format.
   - Inference will be performed using `onnxruntime`, which is highly optimized, lightweight, and supports strict single-thread execution to meet our 1 CPU core constraint.

2. **Optical Character Recognition (OCR) (RapidOCR / PaddleOCR via ONNX)**:
   - Instead of Tesseract, we will use **RapidOCR** (`rapidocr-onnxruntime`), which is a highly optimized, PyTorch-free port of PaddleOCR's ultra-lightweight mobile models (v4).
   - PaddleOCR is significantly more accurate than Tesseract for "in-the-wild" text like license plates, handling skewed text and varied lighting much better.
   - Because `rapidocr-onnxruntime` uses ONNX as its backend (just like our YOLO model), it completely avoids the massive memory footprint of deep learning frameworks while delivering state-of-the-art accuracy. The OCR models are tiny (~15 MB).

3. **Benchmarking Suite & Memory Verification**:
   - **Internal Measurement**: We will use `psutil` to track the exact Resident Set Size (RSS) of the Python process at its peak.
   - **External Measurement**: Instructions will be provided to run the script using the Linux `/usr/bin/time -v` command to independently verify the Maximum Resident Set Size at the OS level.
   - The `time` module will capture inference latency per image (broken down into Detection and OCR times).
   - Accuracy will be calculated by comparing predictions against a ground-truth CSV file (Word-level and Character-level accuracy).

## Open Questions

> [!WARNING]
> **Dataset**: Do you have a specific dataset or sample images you'd like to use for the benchmark, or should I write the benchmarking script to accept any standard folder structure with a ground-truth CSV and generate sample images for testing?

## Proposed Changes

### Core System
#### [NEW] detector.py
Handles YOLOv8n ONNX model loading, image preprocessing (resizing to standard YOLO input sizes), and non-max suppression to extract the license plate bounding box using `onnxruntime`.

#### [NEW] ocr.py
Responsible for passing the cropped plate to `rapidocr-onnxruntime`. RapidOCR handles its own internal preprocessing and runs inference on a single core via ONNX.

#### [NEW] anpr_pipeline.py
Combines the detector and OCR modules into a single, cohesive inference pipeline. Configures `onnxruntime` to run strictly on a single CPU thread to simulate the Pi's constraint.

### Benchmarking and Utilities
#### [NEW] benchmark.py
A dedicated script to iterate over a directory of test images. It isolates the memory measurement via `psutil` per image, tracks inference time, and compares outputs to ground-truth to generate the final performance report.

#### [NEW] main.py
A CLI script for users to test single images or folders easily and visualize the output bounding boxes.

### Documentation
#### [NEW] README.md
Contains setup instructions (downloading the ONNX model, setting up the Python environment) and a detailed breakdown of all implemented edge optimizations.

#### [NEW] requirements.txt
Minimal dependencies: `onnxruntime`, `opencv-python-headless`, `rapidocr-onnxruntime`, `numpy`, `psutil`.

## Verification Plan

### Automated Tests
- Run `python benchmark.py --images ./data/images --gt ./data/ground_truth.csv`.
- The script will output a comprehensive report detailing average inference time, max memory consumption (verifying it is < 500MB), and accuracy metrics.

### Manual Verification
- We will test `main.py` on a few sample car images to ensure the pipeline correctly identifies and reads the plate, visually confirming the bounding box and extracted text.
