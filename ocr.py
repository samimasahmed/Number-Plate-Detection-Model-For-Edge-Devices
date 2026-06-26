"""RapidOCR wrapper for cropped license plate recognition."""

from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR


@dataclass
class OCRResult:
    text: str
    confidence: float


class PlateOCR:
    """Runs OCR on cropped plate images with RapidOCR ONNXRuntime."""

    def __init__(self, threads: int = 1) -> None:
        cv2.setNumThreads(threads)
        self.threads = threads
        self.engine = RapidOCR()

    def read(self, crop: np.ndarray) -> OCRResult:
        if crop.size == 0:
            return OCRResult(text="", confidence=0.0)

        # Dynamic padding: only pad with replicate border on narrow/tight crops
        h, w = crop.shape[:2]
        if w < 60:
            crop = cv2.copyMakeBorder(crop, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
            h, w = crop.shape[:2]

        if h < 64:
            scale = 64.0 / h
            crop = cv2.resize(crop, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        try:
            rec_result = self.engine.text_rec(crop)
            if rec_result and isinstance(rec_result, tuple) and rec_result[0]:
                text_list = rec_result[0]
                if text_list and len(text_list) > 0:
                    text, confidence = text_list[0][0], float(text_list[0][1])
                    corrected_text = correct_plate_syntax(text)
                    return OCRResult(text=corrected_text, confidence=confidence)
        except Exception:
            pass

        result, _ = self.engine(crop)
        items = list(result or [])
        if not items:
            return OCRResult(text="", confidence=0.0)

        parsed = [parse_rapidocr_item(item) for item in items]
        parsed = [item for item in parsed if item is not None]
        if not parsed:
            return OCRResult(text="", confidence=0.0)

        parsed.sort(key=lambda item: item[0])
        text = "".join(item[1] for item in parsed)
        avg_conf = float(sum(item[2] for item in parsed) / len(parsed))
        corrected_text = correct_plate_syntax(text)
        return OCRResult(text=corrected_text, confidence=avg_conf)


def correct_plate_syntax(text: str) -> str:
    s = "".join(c for c in text.upper() if c.isalnum())
    if not s:
        return text

    # Special case: Nevada Autonomous Vehicle test plate (e.g. AU 001)
    # The 'AU' on red and infinity symbol often get recognized as '08', 'O8', or 'B8' followed by 3 digits.
    if len(s) == 5 and s[2:].isdigit() and s[:2] in {"08", "O8", "B8", "0B", "OB"}:
        s = "AU" + s[2:]

    # Common confusions mapping
    to_digit = {
        'O': '0', 'I': '1', 'Z': '7', 'S': '5', 'B': '8', 
        'G': '6', 'D': '0', 'T': '7', 'A': '4', 'L': '4',
        'C': '0', 'Q': '0'
    }
    to_letter = {
        '0': 'O', '1': 'I', '7': 'Z', '5': 'S', '8': 'B', 
        '6': 'G', '4': 'A', '2': 'Z'
    }

    def force_digit(c):
        return to_digit.get(c, c) if c.isalpha() else c
    def force_letter(c):
        return to_letter.get(c, c) if c.isdigit() else c

    # Define layouts: (name, layout, threshold)
    layouts = [
        # 5 characters
        ("NV_AV", ["L", "L", "D", "D", "D"], 3),
        # 6 characters
        ("US_VA", ["L", "L", "D", "L", "L", "L"], 4),
        # 7 characters
        ("CA", ["D", "L", "L", "L", "D", "D", "D"], 4),
        ("EU_1", ["L", "D", "D", "D", "L", "L", "L"], 4),
        ("UK", ["L", "L", "D", "D", "L", "L", "L"], 4),
        # 9 characters
        ("IN_9", ["L", "L", "D", "D", "L", "D", "D", "D", "D"], 5),
        # 10 characters
        ("IN_10", ["L", "L", "D", "D", "L", "L", "D", "D", "D", "D"], 6),
        ("IN_10_TC", ["L", "L", "D", "D", "L", "L", "D", "D", "D", "L"], 6),
    ]

    # Filter layouts by length of s
    candidates = [lay for lay in layouts if len(lay[1]) == len(s)]
    if not candidates:
        return s

    best_score = -1
    best_layout = None

    for name, layout, threshold in candidates:
        score = 0
        for i, char in enumerate(s):
            expected = layout[i]
            if expected == 'L' and char.isalpha():
                score += 1
            elif expected == 'D' and char.isdigit():
                score += 1
        
        if score >= threshold and score > best_score:
            best_score = score
            best_layout = (name, layout)

    if best_layout:
        name, layout = best_layout
        if name in {"IN_10", "IN_10_TC"}:
            is_tc = s[9].isalpha() and s[9] not in {"O", "I", "Z", "S", "B", "G", "D", "T", "L"}
            layout = ["L", "L", "D", "D", "L", "L", "D", "D", "D", "L" if is_tc else "D"]

        corrected = []
        for i, char in enumerate(s):
            expected = layout[i]
            if expected == 'L':
                corrected.append(force_letter(char))
            else:
                corrected.append(force_digit(char))
        return "".join(corrected)

    return s


def parse_rapidocr_item(item: Any) -> Optional[Tuple[float, str, float]]:
    """Extract left-position, text, and confidence from common RapidOCR outputs."""
    if not isinstance(item, (list, tuple)) or len(item) < 3:
        return None

    box, text, score = item[0], item[1], item[2]
    if not isinstance(text, str):
        return None

    left = 0.0
    if isinstance(box, Iterable):
        points: List[Any] = list(box)
        xs = []
        for point in points:
            if isinstance(point, (list, tuple)) and point:
                xs.append(float(point[0]))
        if xs:
            left = min(xs)

    try:
        confidence = float(score)
    except (TypeError, ValueError):
        confidence = 0.0

    return left, text, confidence
