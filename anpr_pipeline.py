"""End-to-end image ANPR pipeline."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import List, Optional, Tuple

import cv2
import numpy as np

from detector import Detection, PlateDetector
from ocr import OCRResult, PlateOCR


@dataclass
class PlateDetail:
    plate_text: str
    detection_confidence: float
    ocr_confidence: float
    bbox: Tuple[int, int, int, int]
    ocr_time_ms: float


@dataclass
class ANPRResult:
    image_path: str
    plate_text: str
    detection_confidence: float
    ocr_confidence: float
    bbox: Optional[Tuple[int, int, int, int]]
    detection_time_ms: float
    ocr_time_ms: float
    total_time_ms: float
    status: str
    all_plates: Optional[list] = None
    all_bboxes: Optional[list] = None
    plates: List[PlateDetail] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class ANPRPipeline:
    def __init__(
        self,
        detector_model: str = "models/plate_detector.onnx",
        input_size: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        threads: int = 1,
    ) -> None:
        cv2.setNumThreads(threads)
        self.threads = threads
        self.detector = PlateDetector(
            detector_model,
            input_size=input_size,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            threads=threads,
        )
        self.ocr = PlateOCR(threads=threads)

    def process_frame(self, image: np.ndarray, image_path: str = "") -> ANPRResult:
        start_total = perf_counter()
        if image is None or image.size == 0:
            return ANPRResult(
                image_path=image_path,
                plate_text="",
                detection_confidence=0.0,
                ocr_confidence=0.0,
                bbox=None,
                detection_time_ms=0.0,
                ocr_time_ms=0.0,
                total_time_ms=(perf_counter() - start_total) * 1000,
                status="unreadable_image",
            )

        start_detection = perf_counter()
        detections = self.detector.detect(image)
        detection_time = (perf_counter() - start_detection) * 1000

        if not detections:
            return ANPRResult(
                image_path=image_path,
                plate_text="",
                detection_confidence=0.0,
                ocr_confidence=0.0,
                bbox=None,
                detection_time_ms=detection_time,
                ocr_time_ms=0.0,
                total_time_ms=(perf_counter() - start_total) * 1000,
                status="no_plate_detected",
            )

        all_plates = []
        all_bboxes = []
        all_det_confs = []
        all_ocr_confs = []
        plates = []

        start_ocr = perf_counter()
        for det in detections:
            crop = crop_detection(image, det)
            start_ocr_single = perf_counter()
            ocr_result = self.ocr.read(crop)
            ocr_time_single = (perf_counter() - start_ocr_single) * 1000
            
            clean_text = ocr_result.text.strip()
            if len(clean_text) >= 4:
                all_plates.append(clean_text)
                all_bboxes.append(det.bbox)
                all_det_confs.append(det.confidence)
                all_ocr_confs.append(ocr_result.confidence)
                plates.append(PlateDetail(
                    plate_text=clean_text,
                    detection_confidence=det.confidence,
                    ocr_confidence=ocr_result.confidence,
                    bbox=det.bbox,
                    ocr_time_ms=ocr_time_single,
                ))
        ocr_time = (perf_counter() - start_ocr) * 1000

        if not all_plates:
            best = detections[0]
            return ANPRResult(
                image_path=image_path,
                plate_text="",
                detection_confidence=best.confidence,
                ocr_confidence=0.0,
                bbox=best.bbox,
                detection_time_ms=detection_time,
                ocr_time_ms=ocr_time,
                total_time_ms=(perf_counter() - start_total) * 1000,
                status="empty_ocr",
            )

        plate_text = ", ".join(all_plates)
        avg_det_conf = sum(all_det_confs) / len(all_det_confs)
        avg_ocr_conf = sum(all_ocr_confs) / len(all_ocr_confs)

        return ANPRResult(
            image_path=image_path,
            plate_text=plate_text,
            detection_confidence=avg_det_conf,
            ocr_confidence=avg_ocr_conf,
            bbox=all_bboxes[0],
            detection_time_ms=detection_time,
            ocr_time_ms=ocr_time,
            total_time_ms=(perf_counter() - start_total) * 1000,
            status="ok",
            all_plates=all_plates,
            all_bboxes=all_bboxes,
            plates=plates,
        )

    def process_image(self, image_path: str) -> ANPRResult:
        image = cv2.imread(str(image_path))
        return self.process_frame(image, image_path)

    def draw_result(self, image_path: str, result: ANPRResult, output_path: str) -> None:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        if result.all_bboxes and result.all_plates:
            for bbox, text in zip(result.all_bboxes, result.all_plates):
                x, y, w, h = bbox
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    image,
                    text,
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
        elif result.bbox:
            x, y, w, h = result.bbox
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = result.plate_text or result.status
            cv2.putText(
                image,
                label,
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), image)


def crop_detection(image, detection: Detection):
    x, y, w, h = detection.bbox
    return image[y : y + h, x : x + w]
