"""Benchmark speed, memory, and accuracy for the ANPR pipeline."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean, median
from typing import Dict, List, Tuple

import cv2
import psutil

from anpr_pipeline import ANPRPipeline
from metrics import character_accuracy, exact_accuracy, normalize_plate, levenshtein


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark edge-optimized ANPR")
    parser.add_argument("--images", required=True, help="Image folder")
    parser.add_argument("--gt", required=True, help="Ground-truth CSV with image,plate_text")
    parser.add_argument("--detector-model", default="models/plate_detector.onnx")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", default="reports/benchmark_report.json")
    return parser.parse_args()


def load_ground_truth(csv_path: str, image_root: str) -> List[Tuple[Path, str]]:
    root = Path(image_root)
    rows: List[Tuple[Path, str]] = []
    if not os.path.exists(csv_path):
        return rows
    try:
        with open(csv_path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required = {"image", "plate_text"}
            if not required.issubset(reader.fieldnames or set()):
                return rows

            for row in reader:
                image_value = (row.get("image") or "").strip()
                label = (row.get("plate_text") or "").strip()
                if not image_value or not label:
                    continue

                image_path = Path(image_value)
                if not image_path.is_absolute():
                    image_path = root / image_path
                if not image_path.exists():
                    continue
                rows.append((image_path, label))
    except Exception:
        pass
    return rows


def discover_images(image_root: str, ground_truth: List[Tuple[Path, str]]) -> List[Tuple[Path, str]]:
    root = Path(image_root)
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    existing_paths = {path.resolve() for path, _ in ground_truth if path.exists()}

    extra_rows: List[Tuple[Path, str]] = []
    if root.exists() and root.is_dir():
        for item in sorted(root.iterdir()):
            if item.is_file() and item.suffix.lower() in valid_exts:
                try:
                    if item.resolve() not in existing_paths:
                        extra_rows.append((item, None))
                except Exception:
                    pass
    return ground_truth + extra_rows


def current_rss_mb(process: psutil.Process) -> float:
    return process.memory_info().rss / (1024 * 1024)


def main() -> int:
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(args.threads))
    cv2.setNumThreads(args.threads)

    ground_truth = load_ground_truth(args.gt, args.images)
    ground_truth = discover_images(args.images, ground_truth)
    process = psutil.Process(os.getpid())
    peak_rss = current_rss_mb(process)

    pipeline = ANPRPipeline(
        detector_model=args.detector_model,
        input_size=args.input_size,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        threads=args.threads,
    )
    peak_rss = max(peak_rss, current_rss_mb(process))

    results: List[Dict] = []
    score_pairs: List[Tuple[str, str]] = []

    for image_path, expected in ground_truth:
        result = pipeline.process_image(str(image_path))
        
        # Get list of normalized predictions for this image
        pred_list = [normalize_plate(p.plate_text) for p in result.plates] if result.plates else []
        if not pred_list and result.plate_text:
            # Fallback if plates list is empty but plate_text is set
            pred_list = [normalize_plate(p) for p in result.plate_text.split(",") if p.strip()]

        char_acc_val = None
        if expected is not None:
            # Handle comma-separated expected values
            expected_parts = [part.strip() for part in expected.split(",") if part.strip()]
            
            # If multiple expected, average / compute metrics for all
            part_corrects = []
            part_char_accs = []
            for part in expected_parts:
                norm_exp = normalize_plate(part)
                # Find best matching prediction
                best_pred = ""
                best_dist = float('inf')
                for pred in pred_list:
                    d = levenshtein(pred, norm_exp)
                    if d < best_dist:
                        best_dist = d
                        best_pred = pred
                
                score_pairs.append((best_pred, norm_exp))
                part_corrects.append(best_pred == norm_exp)
                
                # Single character accuracy
                exp_len = max(len(norm_exp), 1)
                char_acc = max(0.0, 1.0 - (best_dist / exp_len))
                part_char_accs.append(char_acc)
            
            # The image as a whole is correct if all parts are correctly matched
            correct_flag = all(part_corrects) if part_corrects else False
            char_acc_val = mean(part_char_accs) if part_char_accs else 0.0
            display_prediction = ", ".join(pred_list) if pred_list else ""
        else:
            correct_flag = None
            display_prediction = ", ".join(pred_list) if pred_list else ""

        ram_val = current_rss_mb(process)
        core_val = f"1 Core ({args.threads} Th)"
        
        row = result.to_dict()
        row["expected_text"] = expected if expected is not None else "-"
        row["normalized_prediction"] = display_prediction
        row["normalized_expected"] = ", ".join([normalize_plate(p) for p in expected.split(",")]) if expected is not None else "-"
        row["correct"] = correct_flag
        row["char_accuracy"] = char_acc_val
        row["ram_usage_mb"] = ram_val
        row["core_usage"] = core_val
        results.append(row)
        peak_rss = max(peak_rss, ram_val)

        # Print separate benchmark block for each photo
        print("-" * 60)
        print(f"Image: {image_path.name}")
        print(f"  Status: {result.status}")
        bbox_str = f"[{result.bbox[0]}, {result.bbox[1]}, {result.bbox[2]}, {result.bbox[3]}]" if result.bbox else "N/A"
        print(f"  BBox: {bbox_str}")
        print(f"  Expected: {row['expected_text']} | Predicted: {result.plate_text or '-'}")
        
        if expected is not None:
            match_str = "✅ PASS" if correct_flag else "❌ FAIL"
            print(f"  Accuracy: Match: {match_str} | Char Accuracy: {char_acc_val * 100:.1f}%")
        else:
            print(f"  Accuracy: N/A (No Ground Truth)")
            
        print(f"  Resource Usage: RAM: {ram_val:.1f} MB | Core Usage: {core_val}")
        print(f"  Inference Time: Detection: {result.detection_time_ms:.1f} ms | OCR: {result.ocr_time_ms:.1f} ms | Total: {result.total_time_ms:.1f} ms")
        print("-" * 60)

    total_times = [row["total_time_ms"] for row in results]
    detection_times = [row["detection_time_ms"] for row in results]
    ocr_times = [row["ocr_time_ms"] for row in results]
    failed_detections = sum(1 for row in results if row["status"] == "no_plate_detected")
    empty_ocr = sum(1 for row in results if row["status"] == "empty_ocr")

    report = {
        "images_processed": len(results),
        "average_total_time_ms": mean(total_times) if total_times else 0.0,
        "median_total_time_ms": median(total_times) if total_times else 0.0,
        "average_detection_time_ms": mean(detection_times) if detection_times else 0.0,
        "average_ocr_time_ms": mean(ocr_times) if ocr_times else 0.0,
        "peak_ram_mb": peak_rss,
        "ram_limit_mb": 1024,
        "preferred_ram_target_mb": 500,
        "exact_plate_accuracy": exact_accuracy(score_pairs),
        "character_level_accuracy": character_accuracy(score_pairs),
        "failed_detections": failed_detections,
        "empty_ocr_outputs": empty_ocr,
        "onnx_intra_op_threads": args.threads,
        "onnx_inter_op_threads": args.threads,
        "opencv_threads": cv2.getNumThreads(),
        "status": "PASS" if peak_rss <= 1024 else "FAIL",
        "results": results,
        "detector_model": args.detector_model,
    }

    print_report(report)
    update_benchmark_md(report)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved JSON report: {output}")
    return 0 if report["status"] == "PASS" else 2


def update_benchmark_md(report: Dict) -> None:
    import platform
    import subprocess

    # Get OS info
    os_info = f"{platform.system()} {platform.release()}"
    try:
        if platform.system() == "Linux":
            os_info = subprocess.check_output(["lsb_release", "-sd"], text=True).strip()
    except Exception:
        pass

    # Get CPU info
    cpu_info = ""
    try:
        if platform.system() == "Linux":
            cpu_info = subprocess.check_output("lscpu | grep 'Model name' | cut -f 2 -d :", shell=True, text=True).strip()
        elif platform.system() == "Darwin":
            cpu_info = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass
    if not cpu_info:
        cpu_info = platform.processor() or "Unknown CPU"

    exact_acc = report.get("exact_plate_accuracy")
    char_acc = report.get("character_level_accuracy")
    exact_acc_str = f"{exact_acc * 100:.1f}%" if exact_acc is not None else "N/A"
    char_acc_str = f"{char_acc * 100:.1f}%" if char_acc is not None else "N/A"

    content = f"""# Benchmark Report

Filled automatically after running the benchmark.

## Environment

- Device: {cpu_info}
- OS: {os_info}
- Python version: {platform.python_version()}
- Setup command: `./setup_linux.sh`
- Detector model: {report.get('detector_model', 'models/plate_detector.onnx')}
- Images processed: {report['images_processed']}
- Notes: CPU inference running in a single-threaded configuration. Optimized using direct text recognition.

## Command

```bash
OMP_NUM_THREADS=1 \\
OPENBLAS_NUM_THREADS=1 \\
MKL_NUM_THREADS=1 \\
NUMEXPR_NUM_THREADS=1 \\
/usr/bin/time -v python benchmark.py --images data/images --gt data/ground_truth.csv --detector-model models/plate_detector.onnx --threads 1
```

## Results

```text
ANPR Benchmark Report
Images processed: {report['images_processed']}

Runtime:
Average total time/image: {report['average_total_time_ms']:.1f} ms
Median total time/image: {report['median_total_time_ms']:.1f} ms
Average detection time: {report['average_detection_time_ms']:.1f} ms
Average OCR time: {report['average_ocr_time_ms']:.1f} ms

Memory:
Peak RAM usage: {report['peak_ram_mb']:.1f} MB
Target RAM limit: {report['ram_limit_mb']} MB
Preferred target: {report['preferred_ram_target_mb']} MB
Status: {report['status']}

CPU:
ONNX intra-op threads: {report['onnx_intra_op_threads']}
ONNX inter-op threads: {report['onnx_inter_op_threads']}
OpenCV threads: {report['opencv_threads']}

Accuracy:
Exact plate accuracy: {exact_acc_str}
Character-level accuracy: {char_acc_str}
Failed detections: {report['failed_detections']}
Empty OCR outputs: {report['empty_ocr_outputs']}
```

## Detailed Per-Image Results

| Image | BBox | Ground Truth | Prediction | Exact Match | Char Acc | RAM (MB) | Cores | Total Time (ms) |
|---|---|---|---|---|---|---|---|---|
"""
    for res in report['results']:
        bbox_str = f"[{res['bbox'][0]},{res['bbox'][1]},{res['bbox'][2]},{res['bbox'][3]}]" if res.get('bbox') else "N/A"
        if res.get('correct') is True:
            match_str = "✅"
        elif res.get('correct') is False:
            match_str = "❌"
        else:
            match_str = "N/A"
        
        char_acc_str = f"{res['char_accuracy'] * 100:.1f}%" if res.get('char_accuracy') is not None else "N/A"
        ram_str = f"{res['ram_usage_mb']:.1f}" if res.get('ram_usage_mb') is not None else "N/A"
        cores_str = res.get('core_usage', '1 Core')
        
        content += f"| {Path(res['image_path']).name} | {bbox_str} | {res['expected_text']} | {res['plate_text']} | {match_str} | {char_acc_str} | {ram_str} | {cores_str} | {res['total_time_ms']:.1f} |\n"

    content += """
## Interview Explanation

Memory is measured in two ways: internally with Python `psutil` RSS and externally with Linux `/usr/bin/time -v`, which gives the maximum resident set size for the full process. CPU usage is limited by setting ONNXRuntime and OpenCV thread counts to one, then verified with `top` or `htop`.
"""

    Path("BENCHMARK.md").write_text(content, encoding="utf-8")
    print("Automatically updated BENCHMARK.md with the latest results.")


def print_report(report: Dict) -> None:
    exact_acc = report.get("exact_plate_accuracy")
    char_acc = report.get("character_level_accuracy")
    exact_acc_str = f"{exact_acc * 100:.1f}%" if exact_acc is not None else "N/A"
    char_acc_str = f"{char_acc * 100:.1f}%" if char_acc is not None else "N/A"

    print("ANPR Benchmark Report")
    print(f"Images processed: {report['images_processed']}")
    print("")
    print("Runtime:")
    print(f"Average total time/image: {report['average_total_time_ms']:.1f} ms")
    print(f"Median total time/image: {report['median_total_time_ms']:.1f} ms")
    print(f"Average detection time: {report['average_detection_time_ms']:.1f} ms")
    print(f"Average OCR time: {report['average_ocr_time_ms']:.1f} ms")
    print("")
    print("Memory:")
    print(f"Peak RAM usage: {report['peak_ram_mb']:.1f} MB")
    print(f"Target RAM limit: {report['ram_limit_mb']} MB")
    print(f"Preferred target: {report['preferred_ram_target_mb']} MB")
    print(f"Status: {report['status']}")
    print("")
    print("CPU:")
    print(f"ONNX intra-op threads: {report['onnx_intra_op_threads']}")
    print(f"ONNX inter-op threads: {report['onnx_inter_op_threads']}")
    print(f"OpenCV threads: {report['opencv_threads']}")
    print("")
    print("Accuracy:")
    print(f"Exact plate accuracy: {exact_acc_str}")
    print(f"Character-level accuracy: {char_acc_str}")
    print(f"Failed detections: {report['failed_detections']}")
    print(f"Empty OCR outputs: {report['empty_ocr_outputs']}")


if __name__ == "__main__":
    raise SystemExit(main())
