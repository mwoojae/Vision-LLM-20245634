"""후보 물건이 얼마나 잘 잡히는지 거리와 방향을 바꿔 가며 잰다.

    ../.venv/bin/python measure_objects.py              8개 전부
    ../.venv/bin/python measure_objects.py cup mouse     일부만

안내대로 물건을 놓고 Enter를 누르면 3초 동안 잰다. s를 치면 건너뛰고 q를 치면 끝낸다.
결과는 logs/objects.csv에 쌓인다. 사진은 저장하지 않는다.
"""
import csv
import os
import sys
import time
from collections import Counter, defaultdict

os.environ["YOLO_AUTOINSTALL"] = "False"
import numpy as np
from ultralytics import YOLO

from config import KOREAN_NAMES, YOLO_DIR, Config
from main import Camera

CANDIDATES = ["cell phone", "cup", "bottle", "book", "scissors", "remote", "mouse", "backpack"]
DISTANCES = ["0.5m", "1m", "2m"]
POSES = ["평소 놓는 방향", "90도 돌리거나 눕혀서"]
SECONDS = 3.0


def measure(model, camera, cfg, target):
    """(기준값 이상으로 잡힌 비율, 평균 신뢰도, 같은 자리에서 헷갈린 이름)"""
    camera.read()                       # Enter를 누르기 전의 프레임은 버린다
    best, others, end = [], Counter(), time.monotonic() + SECONDS
    while time.monotonic() < end:
        frame, _ = camera.read()
        if frame is None:
            break
        boxes = model.predict(frame, conf=0.1, imgsz=cfg.image_size, verbose=False)[0].boxes
        found = [(model.names[int(c)], float(s)) for c, s in zip(boxes.cls.tolist(), boxes.conf.tolist())]
        best.append(max((s for n, s in found if n == target), default=0.0))
        others.update({n for n, s in found if n != target and s >= cfg.min_confidence and n != "person"})
    if not best:
        raise SystemExit("카메라에서 화면이 오지 않습니다.")
    rate = float(np.mean(np.array(best) >= cfg.min_confidence))
    return rate, float(np.mean(best)), " ".join(n for n, _ in others.most_common(3))


def main():
    names = sys.argv[1:] or CANDIDATES
    if unknown := set(names) - set(CANDIDATES):
        raise SystemExit(f"후보에 없는 이름: {', '.join(unknown)}")
    cfg = Config()
    camera = Camera(cfg)
    model = YOLO(str(YOLO_DIR / cfg.detect_model), task="detect")
    cfg.log_dir.mkdir(exist_ok=True)
    path, rates = cfg.log_dir / "objects.csv", defaultdict(list)
    new = not path.exists()
    try:
        with path.open("a", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            if new:
                writer.writerow(["시각", "물건", "거리", "방향", "탐지율", "평균 신뢰도", "함께 잡힌 이름"])
            for name in names:
                for distance in DISTANCES:
                    for pose in POSES:
                        answer = input(f"\n[{KOREAN_NAMES[name]}] {distance}, {pose} → 놓고 Enter: ").strip().lower()
                        if answer == "q":
                            return
                        if answer == "s":
                            continue
                        rate, score, other = measure(model, camera, cfg, name)
                        print(f"  탐지율 {rate:.0%}, 평균 신뢰도 {score:.2f}" + (f", 함께 잡힘: {other}" if other else ""))
                        rates[name].append(rate)
                        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), name, distance, pose,
                                         round(rate, 3), round(score, 3), other])
                        file.flush()
    finally:
        camera.close()
        print("\n물건별 평균 탐지율 (가장 나쁜 조건)")
        for name, values in sorted(rates.items(), key=lambda x: -np.mean(x[1])):
            print(f"  {KOREAN_NAMES[name]:6} {np.mean(values):4.0%}  ({min(values):.0%})")


if __name__ == "__main__":
    main()
