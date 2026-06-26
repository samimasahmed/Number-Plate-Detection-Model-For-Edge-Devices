"""Command line interface for image-only ANPR inference."""

import argparse
import json
from pathlib import Path
from typing import Iterable, List

from anpr_pipeline import ANPRPipeline


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Edge-optimized image ANPR inference")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Path to one image")
    source.add_argument("--images", help="Path to a folder of images")
    parser.add_argument("--detector-model", default="models/plate_detector.onnx")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output-json", help="Optional JSON output path")
    parser.add_argument("--visualize-dir", help="Optional folder for annotated images")
    return parser.parse_args()


def iter_images(path: str) -> List[Path]:
    root = Path(path)
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def print_result(result: dict) -> None:
    plates = result.get("plates", [])
    if len(plates) > 1:
        for idx, p in enumerate(plates, start=1):
            print(
                f"{result['image_path']} | Plate {idx} | plate={p['plate_text']} | "
                f"det_conf={p['detection_confidence']:.3f} | ocr_conf={p['ocr_confidence']:.3f} | "
                f"ocr_time_ms={p['ocr_time_ms']:.1f}"
            )
        print(f"{result['image_path']} | Summary | status={result['status']} | total_ms={result['total_time_ms']:.1f}")
    else:
        print(
            f"{result['image_path']} | status={result['status']} | plate={result['plate_text'] or '-'} | "
            f"det_conf={result['detection_confidence']:.3f} | ocr_conf={result['ocr_confidence']:.3f} | "
            f"total_ms={result['total_time_ms']:.1f}"
        )


def main() -> int:
    args = parse_args()
    image_paths = [Path(args.image)] if args.image else iter_images(args.images)
    if not image_paths:
        print("No images found.")
        return 1

    pipeline = ANPRPipeline(
        detector_model=args.detector_model,
        input_size=args.input_size,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        threads=args.threads,
    )

    results = []
    for image_path in image_paths:
        result = pipeline.process_image(str(image_path))
        result_dict = result.to_dict()
        results.append(result_dict)
        print_result(result_dict)

        if args.visualize_dir:
            output_path = Path(args.visualize_dir) / image_path.name
            pipeline.draw_result(str(image_path), result, str(output_path))

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
