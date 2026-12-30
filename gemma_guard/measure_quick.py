"""휴대폰, 컵, 물병만 짧게 재는 도구. 화면을 보며 물건을 놓고 스페이스를 누른다.

    ../.venv/bin/python measure_quick.py

스페이스: 재기   s: 건너뛰기   q: 끝내기
같은 화면을 세 방법으로 비교한다: 지금 설정(전체), 가운데 확대(노란 네모), 양자화 전 모델(.pt)
결과는 logs/quick.csv에 쌓인다. 사진은 저장하지 않는다.
"""
import csv
import os
import time

os.environ["YOLO_AUTOINSTALL"] = "False"
import cv2
import numpy as np
from ultralytics import YOLO

from config import YOLO_DIR, Config
from main import Camera, Overlay

TARGETS = ["cell phone", "cup", "bottle"]
LEVELS = (0.2, 0.25, 0.3, 0.35, 0.4)
STEPS = [
    ("빈 책상", "세 물건을 모두 치우기", []),
    ("0.5m 휴대폰 앞면", "휴대폰을 화면이 위로 오게 (0.5m)", ["cell phone"]),
    ("0.5m 휴대폰 뒤집음", "휴대폰을 뒤집어서 (0.5m)", ["cell phone"]),
    ("0.5m 컵+물병 나란히", "컵과 물병을 붙여 세우기 (0.5m)", ["cup", "bottle"]),
    ("0.5m 셋 다", "셋 다 한 뼘씩 떼어 놓기 (0.5m)", TARGETS),
    ("1m 휴대폰 앞면", "휴대폰을 화면이 위로 오게 (1m)", ["cell phone"]),
    ("1m 휴대폰 뒤집음", "휴대폰을 뒤집어서 (1m)", ["cell phone"]),
    ("1m 컵+물병 나란히", "컵과 물병을 붙여 세우기 (1m)", ["cup", "bottle"]),
]


def zoom_area(frame):
    """가운데 2/3. 같은 640 입력에 넣으면 물건이 1.5배 크게 보인다."""
    height, width = frame.shape[:2]
    return width // 6, height // 6, width - width // 6, height - height // 6


def scores(model, frame):
    """클래스별 최고 신뢰도"""
    boxes = model.predict(frame, conf=0.05, imgsz=640, verbose=False)[0].boxes
    best = {}
    for c, s in zip(boxes.cls.tolist(), boxes.conf.tolist()):
        name = model.names[int(c)]
        best[name] = max(best.get(name, 0.0), float(s))
    return best


def measure(frames, engine, original):
    """{방법: [프레임별 {이름: 신뢰도}]}"""
    x1, y1, x2, y2 = zoom_area(frames[0])
    return {"전체": [scores(engine, f) for f in frames],
            "확대": [scores(engine, f[y1:y2, x1:x2].copy()) for f in frames],
            "원본모델": [scores(original, f) for f in frames[::3]]}


def main():
    cfg = Config()
    engine = YOLO(str(YOLO_DIR / cfg.detect_model), task="detect")
    original = YOLO(str(YOLO_DIR / "yolo11n.pt"), task="detect")
    camera, overlay, empty = Camera(cfg), Overlay(cfg), {}
    cfg.log_dir.mkdir(exist_ok=True)
    path = cfg.log_dir / "quick.csv"
    new = not path.exists()
    try:
        with path.open("a", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            if new:
                writer.writerow(["시각", "조건", "방법", "물건", "놓았는지", "평균 신뢰도",
                                 *[f"{v} 이상 비율" for v in LEVELS], "새로 나타난 다른 이름"])
            for number, (label, guide, present) in enumerate(STEPS, 1):
                title = overlay._render(f"[{number}/{len(STEPS)}] {guide} → 스페이스")
                while True:
                    frame, _ = camera.read()
                    if frame is None:
                        raise SystemExit("카메라에서 화면이 오지 않습니다.")
                    view = frame.copy()
                    boxes = engine.predict(frame, conf=0.2, imgsz=640, verbose=False)[0].boxes
                    for box, c, s in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
                        name = engine.names[int(c)]
                        a, b = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
                        color = (0, 200, 0) if name in TARGETS else (150, 150, 150)
                        cv2.rectangle(view, a, b, color, 2)
                        cv2.putText(view, f"{name} {s:.2f}", (a[0], max(a[1] - 6, 60)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    x1, y1, x2, y2 = zoom_area(frame)
                    cv2.rectangle(view, (x1, y1), (x2, y2), (0, 220, 255), 1)
                    view[:40] = title
                    cv2.imshow("measure", view)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord(" "), ord("s"), ord("q")):
                        break
                if key == ord("q"):
                    return
                if key == ord("s"):
                    continue
                frames, end = [], time.monotonic() + 2.0
                while time.monotonic() < end:
                    frame, _ = camera.read()
                    if frame is None:
                        break
                    frames.append(frame)
                result = measure(frames, engine, original)
                print(f"\n[{label}]")
                for method, rows in result.items():
                    mean = {n: float(np.mean([r.get(n, 0) for r in rows])) for n in {k for r in rows for k in r}}
                    if not present:
                        empty[method] = mean
                    others = sorted((n for n in mean if n not in TARGETS and n != "person"
                                     and mean[n] >= 0.15 and mean[n] > empty.get(method, {}).get(n, 0) + 0.1),
                                    key=lambda n: -mean[n])
                    others = " ".join(f"{n}({mean[n]:.2f})" for n in others[:3])
                    for name in present or TARGETS:
                        values = np.array([r.get(name, 0.0) for r in rows])
                        rates = [round(float((values >= v).mean()), 2) for v in LEVELS]
                        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), label, method, name,
                                         "예" if present else "아니요", round(float(values.mean()), 3), *rates, others])
                        print(f"  {method:5} {name:10} 평균 {values.mean():.2f}, 0.25 이상 {rates[1]:.0%}, 0.4 이상 {rates[4]:.0%}"
                              + (f"  새로 보인 것: {others}" if others else ""))
                file.flush()
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
