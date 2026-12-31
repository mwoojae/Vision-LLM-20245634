"""질문 끝 → 첫 음성까지의 시간을 같은 질문으로 10번씩 잰다. (먼저 ./start_gemma.sh)

    ../.venv/bin/python measure_latency.py 이름표            세 경우 모두 (약 3분)
    ../.venv/bin/python measure_latency.py 이름표 질문만     한 경우만 (약 1분)

카메라와 YOLO를 켠 채, 마이크 대신 같은 음성 파일을 넣는다. 나머지는 main.py와 같은 코드를 지난다.
  질문만       물건 질문 하나
  알림 겹침    녹음하는 동안 "두고 가셨어요" 알림이 생긴 경우
  인식 중 알림 질문을 알아듣는 동안(녹음이 끝나고 1.5초 뒤) 알림이 생긴 경우
결과는 logs/speed.csv에 쌓인다. 실제 기록(memory.db)은 건드리지 않는다.
"""
import csv
import statistics
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

import voice
from config import Config
from detector import Detector
from events import EventEngine
from gemma import Gemma
from main import Brain, Camera, Scene
from memory import Memory
from voice import ALARM, STT_RATE, Recorder, Speaker, save_wav

QUESTION, ALERT, COUNT = "내 휴대폰 어디 뒀어?", "휴대폰을 두고 가셨어요.", 10


class Times:
    """main.Log 대신 시간을 모은다."""

    def __init__(self):
        self.first, self.event = None, threading.Event()

    def latency(self, stage, seconds):
        if stage == "질문 끝→첫 음성":
            self.first = seconds
            self.event.set()


def question_audio(path, speaker):
    """질문 음성. 처음 한 번만 만들어 두고 계속 같은 파일을 쓴다."""
    if not path.exists():
        from scipy.signal import resample_poly
        sound, rate = speaker.synthesize(QUESTION)
        audio = resample_poly(np.frombuffer(sound, np.int16) / 32768, STT_RATE, rate)
        save_wav(str(path), np.concatenate([audio, np.zeros(STT_RATE // 4)]), STT_RATE)
    with wave.open(str(path)) as file:
        return np.frombuffer(file.readframes(file.getnframes()), np.int16).astype(np.float32) / 32768


def main():
    label, cfg, times, scene = (sys.argv[1:] or ["측정"])[0], Config(), Times(), Scene()
    cfg.log_dir.mkdir(exist_ok=True)
    gemma = Gemma(cfg)
    if not gemma.alive():
        raise SystemExit("먼저 ./start_gemma.sh로 Gemma 서버를 켜 주세요.")
    memory = Memory(Path(tempfile.mkdtemp()) / "memory.db")
    row = memory.add("cell phone", "placed", time.time() - 600, (0.1, 0.7, 0.2, 0.9), "왼쪽 앞쪽")
    memory.set_around(row, "노트북 옆")

    speaker = Speaker(cfg)
    audio = question_audio(cfg.log_dir / "question.wav", speaker)
    speaker.start()
    brain = Brain(cfg, gemma, scene, speaker, times, memory)
    brain.start()

    heard, stt = [], []
    original = voice.transcribe

    def transcribe(*args):
        begin = time.perf_counter()
        heard.append(original(*args))
        stt.append(time.perf_counter() - begin)
        return heard[-1]
    voice.transcribe = transcribe

    camera, detector, engine, running, frames = Camera(cfg), Detector(cfg), EventEngine(cfg), [True], [0]

    def watch():
        while running[0]:
            frame, now = camera.read()
            if frame is None:
                break
            found = detector(frame)
            engine.update(found, now, (frame.shape[1], frame.shape[0]), frame)
            scene.update(frame, found, {"cell phone": "visible"})
            frames[0] += 1
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    while frames[0] < 60:
        time.sleep(0.1)

    try:
        with (cfg.log_dir / "speed.csv").open("a", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            for scenario in sys.argv[2:] or ("질문만", "알림 겹침", "인식 중 알림"):
                results, begin, seen = [], time.monotonic(), frames[0]
                heard.clear(), stt.clear()
                for _ in range(COUNT):
                    recorder = Recorder(cfg, speaker, brain.ask)

                    def record():
                        if scenario == "알림 겹침":
                            speaker.say(ALERT, ALARM)
                        time.sleep(0.5)
                        if scenario == "인식 중 알림":
                            threading.Timer(1.5, speaker.say, (ALERT, ALARM)).start()
                        return audio
                    recorder._record = record
                    speaker.cache.clear()           # 같은 답을 다시 쓰면 합성 시간이 0이 된다
                    times.event.clear()
                    recorder.toggle()
                    if not times.event.wait(40):
                        raise SystemExit("40초 안에 답이 나오지 않았습니다.")
                    results.append(times.first)
                    writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), label, scenario, round(times.first, 3), heard[-1], round(stt[-1], 3)])
                    if scenario == "질문만":        # 나머지 말은 끊고 다음으로
                        time.sleep(0.2)
                        speaker.hold(True)
                        speaker.hold(False)
                    speaker.queue.join()
                    time.sleep(0.3)
                fps = (frames[0] - seen) / (time.monotonic() - begin)
                print(f"\n== {label} / {scenario}: 중앙값 {statistics.median(results):.2f}초 "
                      f"({min(results):.2f}~{max(results):.2f}), 음성 인식 {statistics.median(stt):.2f}초, 탐지 초당 {fps:.0f}장")
                print("  ", " ".join(f"{r:.2f}" for r in results))
                print("   음성 인식:", " ".join(f"{r:.2f}" for r in stt))
                print("   인식:", sorted(set(heard)), "\n")
    finally:
        running[0] = False
        watcher.join(timeout=5)
        camera.close()


if __name__ == "__main__":
    main()
