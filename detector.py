"""YOLO-style ONNX license plate detector optimized for CPU inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]
    confidence: float
    class_id: int = 0


class PlateDetector:
    """Runs a YOLO-style ONNX detector and returns plate bounding boxes."""

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        threads: int = 1,
    ) -> None:
        model = Path(model_path)
        if not model.exists():
            raise FileNotFoundError(
                f"Detector model not found: {model}. Put an ONNX plate detector at this path "
                "or pass --detector-model."
            )

        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.threads = threads

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(model),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, image: np.ndarray) -> List[Detection]:
        blob, scale, pad = self._preprocess(image)
        outputs = self.session.run(None, {self.input_name: blob})
        boxes, scores, class_ids = self._parse_outputs(outputs[0], image.shape[:2], scale, pad)

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, self.iou_threshold)
        if len(indices) == 0:
            return []

        flat_indices = np.array(indices).reshape(-1).tolist()
        detections = [
            Detection(
                bbox=tuple(int(v) for v in boxes[i]),
                confidence=float(scores[i]),
                class_id=int(class_ids[i]),
            )
            for i in flat_indices
        ]
        detections.sort(key=lambda item: item.confidence, reverse=True)
        return detections

    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        resized, scale, pad = letterbox(image, self.input_size)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(blob), scale, pad

    def _parse_outputs(
        self,
        output: np.ndarray,
        image_shape: Tuple[int, int],
        scale: float,
        pad: Tuple[int, int],
    ) -> Tuple[List[List[int]], List[float], List[int]]:
        predictions = np.squeeze(output)

        if predictions.ndim != 2:
            predictions = predictions.reshape(-1, predictions.shape[-1])

        # Ultralytics YOLOv8 ONNX often returns [features, boxes].
        if predictions.shape[0] < predictions.shape[1] and predictions.shape[0] in (5, 6, 84, 85):
            predictions = predictions.T

        boxes: List[List[int]] = []
        scores: List[float] = []
        class_ids: List[int] = []

        for row in predictions:
            if row.shape[0] < 5:
                continue

            if row.shape[0] == 6:
                x1, y1, x2, y2, conf, cls = row[:6]
                score = float(conf)
                class_id = int(cls)
                xyxy = [float(x1), float(y1), float(x2), float(y2)]
            else:
                class_scores = row[4:]
                class_id = int(np.argmax(class_scores))
                score = float(class_scores[class_id])
                cx, cy, w, h = [float(v) for v in row[:4]]
                xyxy = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]

            if score < self.conf_threshold:
                continue

            x1, y1, x2, y2 = scale_box(xyxy, image_shape, scale, pad)
            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(score)
            class_ids.append(class_id)

        return boxes, scores, class_ids


def letterbox(image: np.ndarray, size: int) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    new_width, new_height = int(round(width * scale)), int(round(height * scale))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - new_width) // 2
    pad_y = (size - new_height) // 2
    canvas[pad_y : pad_y + new_height, pad_x : pad_x + new_width] = resized
    return canvas, scale, (pad_x, pad_y)


def scale_box(
    box: Sequence[float],
    image_shape: Tuple[int, int],
    scale: float,
    pad: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    pad_x, pad_y = pad
    height, width = image_shape
    x1 = int(round((box[0] - pad_x) / scale))
    y1 = int(round((box[1] - pad_y) / scale))
    x2 = int(round((box[2] - pad_x) / scale))
    y2 = int(round((box[3] - pad_y) / scale))
    return (
        max(0, min(width - 1, x1)),
        max(0, min(height - 1, y1)),
        max(0, min(width, x2)),
        max(0, min(height, y2)),
    )
