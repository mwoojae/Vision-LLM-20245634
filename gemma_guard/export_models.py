"""YOLO 가중치를 받아 이 젯슨에 맞는 TensorRT 엔진으로 바꾼다. 젯슨에서 한 번만 실행한다.

    python export_models.py             내려받기 + TensorRT FP16 변환
    python export_models.py --no-export 내려받기만 (GPU가 없는 PC에서 시험할 때)
"""
import argparse
import urllib.request

from ultralytics import YOLO

from config import MODELS, Config

URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/{}.pt"

parser = argparse.ArgumentParser()
parser.add_argument("--no-export", action="store_true")
args = parser.parse_args()

cfg = Config()
MODELS.mkdir(exist_ok=True)
for name in (cfg.detect_model, cfg.pose_model):
    weights = MODELS / f"{name}.pt"
    if not weights.exists():
        print(f"{weights.name} 내려받는 중")
        temporary = weights.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(name), temporary)
        temporary.rename(weights)
    if not args.no_export:
        # half=True: 숫자를 16비트로 저장해 빠르고 메모리를 덜 쓴다
        YOLO(str(weights)).export(format="engine", half=True, imgsz=cfg.image_size, device=0)
print("완료:", ", ".join(sorted(p.name for p in MODELS.iterdir())))
