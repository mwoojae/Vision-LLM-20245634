"""YOLO 탐지·추적."""
from __future__ import annotations

import os
from collections import Counter

os.environ["YOLO_AUTOINSTALL"] = "False"    # 패키지를 마음대로 설치하지 못하게 한다 (실습 4-H와 같음)

from ultralytics import YOLO  # noqa: E402

from config import KOREAN_NAMES, YOLO_DIR, Config  # noqa: E402
from events import Detection  # noqa: E402


class Detector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model = YOLO(str(YOLO_DIR / cfg.detect_model), task="detect")
        self.classes = [i for i, n in self.model.names.items() if n in KOREAN_NAMES]

    def __call__(self, frame) -> list[Detection]:
        cfg = self.cfg
        result = self.model.track(frame, persist=True, tracker="bytetrack.yaml", classes=self.classes,
                                  conf=cfg.min_confidence, imgsz=cfg.image_size, verbose=False)[0]
        boxes = result.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        return [
            Detection(self.model.names[int(c)], tuple(b), s, i)
            for b, c, s, i in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), ids)
        ]


def describe(detections) -> str:
    """Gemma에게 알려 줄 탐지 요약. 예: '사람 2명, 컵 1개'"""
    counts = Counter(d.name for d in detections)
    return ", ".join(f"{KOREAN_NAMES[n]} {c}{'명' if n == 'person' else '개'}"
                     for n, c in counts.items()) or "없음"
