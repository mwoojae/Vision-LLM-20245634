"""물건 기억 비서 실행 파일.

    python main.py                       카메라 + 음성
    python main.py --source test.mp4     녹화 영상으로 시험
    python main.py --no-audio            마이크·스피커 없이 키보드로 질문

화면 창에서  스페이스 또는 v: 녹음 시작 / 다시 누르면 끝   q: 종료
"""
from __future__ import annotations

import argparse
import csv
import itertools
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import CSI_PIPELINE, KOREAN_NAMES, Config
from detector import Detector, describe
from events import EventEngine, alert_text, center, distance_to_box
from gemma import Gemma, GemmaError
from memory import LOCATED, Memory, answer, clean_neighbor, has_time_or_place, place_name
from voice import ALARM, ANSWER, KeyPress, Listener, Recorder, Speaker

EVENT_NAMES = {"placed": "내려놓음", "moved": "자리 옮김", "seen": "처음 봄", "picked": "집어 감", "left": "두고 나감",
               "ambiguous": "두 개 보임"}


# ------------------------------------------------------------------ 공유 상태
class Scene:
    """카메라 쪽과 답하는 쪽이 함께 보는 '지금 상황'."""

    def __init__(self):
        self.lock = threading.Lock()
        self.frame, self.detections, self.status = None, [], {}

    def update(self, frame, detections, status):
        with self.lock:
            self.frame, self.detections, self.status = frame, detections, status

    def snapshot(self):
        with self.lock:
            return self.frame, f"[탐지 결과] {describe(self.detections)}", dict(self.status)


class Log:
    """실행 기록을 CSV로 남긴다. 발표에 쓸 실측값은 latency.csv에서 얻는다."""

    def __init__(self, folder: Path):
        folder.mkdir(exist_ok=True)
        self.folder, self.lock = folder, threading.Lock()

    def write(self, name, header, *row):
        path = self.folder / name
        with self.lock:
            new = not path.exists()
            with path.open("a", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                if new:
                    writer.writerow(["시각", *header])
                writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), *row])

    def latency(self, stage, seconds):
        self.write("latency.csv", ["단계", "밀리초"], stage, round(seconds * 1000, 1))


# ------------------------------------------------------------------ 질문과 주변 설명 처리
class Brain(threading.Thread):
    """질문에 답한다. 물건의 시각과 위치는 기록에서 바로 답하고, 나머지만 Gemma에게 묻는다."""

    def __init__(self, cfg, gemma, scene, speaker, log, memory):
        super().__init__(daemon=True)
        self.cfg, self.gemma, self.scene, self.speaker = cfg, gemma, scene, speaker
        self.log, self.memory = log, memory
        self.queue, self.order = queue.PriorityQueue(), itertools.count()

    def ask(self, question, stt_seconds=0.0):
        asked = time.perf_counter()
        first = lambda: self.log.latency("질문 끝→첫 음성", stt_seconds + time.perf_counter() - asked)
        number, text = self.speaker.begin_question(), None
        try:
            text = answer(question, self.memory, self.scene.snapshot()[2], self.cfg.watched, time.time())
            if text:                                # 기록으로 답할 수 있으면 Gemma를 기다리지 않는다
                self.speaker.say(text, ANSWER, first)
            else:
                self.queue.put((0, next(self.order), self._answer_by_look, (question, first, number)))
        except Exception:
            self.speaker.end_question(number)
            raise
        if text:
            self.speaker.end_question(number)

    def describe(self, row_id, event, frame, detections):
        self.queue.put((1, next(self.order), self._neighbor, (row_id, event, frame, detections)))

    def run(self):
        while True:
            _, _, job, args = self.queue.get()
            try:
                job(*args)
            except Exception as error:
                print(f"[Gemma] 처리 실패: {error}")
            finally:
                self.queue.task_done()

    def _answer_by_look(self, question, first, number):
        try:
            self._look(question, first)
        finally:
            self.speaker.end_question(number)

    def _look(self, question, first):
        frame, facts, _ = self.scene.snapshot()
        if frame is None:
            self.speaker.say("아직 카메라 화면이 없습니다.", ANSWER)
            return
        spoken = False
        try:
            for sentence in self.gemma.ask(question, frame, facts):
                if has_time_or_place(sentence):     # 시각과 위치는 기록에서만 말한다
                    print(f"[Gemma] 시각·위치가 섞여 버린 문장: {sentence}")
                    continue
                self.speaker.say(sentence, ANSWER, None if spoken else first)
                spoken = True
            if not spoken:
                self.speaker.say("사진만으로는 답하기 어렵습니다.", ANSWER, first)
        except GemmaError as error:
            print(f"[Gemma] {error}")
            self.speaker.say(f"지금은 자세히 답할 수 없습니다. 화면에서 찾은 것은 {facts.removeprefix('[탐지 결과] ')}입니다.", ANSWER)

    def _neighbor(self, row_id, event, frame, detections):
        reach = 0.25 * frame.shape[1]
        close = {KOREAN_NAMES[d.name] for d in detections if d.name not in ("person", event.name)
                 and distance_to_box(center(event.box), d.box) < reach}
        begin = time.perf_counter()
        said = self.gemma.neighbor(KOREAN_NAMES[event.name], frame, event.box, ", ".join(sorted(close)))
        text = clean_neighbor(said, event.name)
        self.log.latency("주변 설명", time.perf_counter() - begin)
        print(f"[주변] {KOREAN_NAMES[event.name]}: {text or f'기록하지 않음 ({said})'}")
        if text:
            self.memory.set_around(row_id, text)


# ------------------------------------------------------------------ 화면 그리기
def find_font(size):
    for path in ("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "C:/Windows/Fonts/malgunbd.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size, index=1 if path.endswith(".ttc") else 0)   # 1: 한국어
    return ImageFont.load_default(size)


class Overlay:
    def __init__(self, cfg):
        self.cfg, self.font = cfg, find_font(22)
        self.banner, self.until = None, 0.0
        self.record_text = self.record_strip = None

    def alert(self, text, now):
        self.banner, self.until = self._render(text), now + 5.0

    def _render(self, text, color=(30, 90, 170)):
        """OpenCV는 한글을 못 그리므로 배너만 Pillow로 한 번 그려 두고 재사용한다."""
        image = Image.new("RGB", (self.cfg.width, 40), color)
        ImageDraw.Draw(image).text((12, 6), text, font=self.font, fill="white")
        return np.asarray(image)[:, :, ::-1]

    def draw(self, frame, detections, now, fps, status=(), recording=None):
        view = frame.copy()
        height, width = view.shape[:2]
        for det in detections:
            x1, y1, x2, y2 = map(int, det.box)
            color = (255, 160, 0) if det.name == "person" else (0, 170, 90)
            label = det.name if det.track_id is None else f"{det.name} #{det.track_id}"
            if det.name in status and status[det.name]:
                label += " [2?]" if status[det.name] == "ambiguous" else " [saved]"
            cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
            cv2.putText(view, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(view, f"{fps:.1f} FPS", (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if self.banner is not None and now < self.until:
            strip = self.banner[:, :width]
            view[:strip.shape[0], :strip.shape[1]] = strip
        if recording:
            if recording != self.record_text:
                self.record_text, self.record_strip = recording, self._render(recording, (200, 0, 0))
            view[-90:-50, :] = self.record_strip[:, :width]
            if recording.startswith("●"):           # 녹음 중에는 화면 전체에 빨간 테두리
                cv2.rectangle(view, (3, 3), (width - 4, height - 4), (0, 0, 255), 8)
        return view


# ------------------------------------------------------------------ 카메라
class Camera:
    """항상 가장 최근 프레임만 준다. 처리가 늦어도 화면이 밀리지 않는다."""

    def __init__(self, cfg):
        source = cfg.source
        if source == "csi":
            source = CSI_PIPELINE.format(width=cfg.width, height=cfg.height, flip=cfg.flip)
        self.live = source.isdigit() or "!" in source
        if source.isdigit():
            self.capture = cv2.VideoCapture(int(source))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        elif "!" in source:
            self.capture = cv2.VideoCapture(source, cv2.CAP_GSTREAMER)
        else:
            self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise SystemExit(f"카메라나 영상을 열 수 없습니다: {cfg.source}")
        self.size = (cfg.width, cfg.height)
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.count, self.ended = 0, False
        self.latest, self.ready = None, threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True) if self.live else None
        if self.thread:
            self.thread.start()

    def _loop(self):
        while not self.ended:
            ok, frame = self.capture.read()
            with self.ready:
                self.latest = frame if ok else None
                self.ended = self.ended or not ok
                self.ready.notify()

    def read(self):
        """(프레임, 시각). 끝나면 (None, 0). 녹화 영상은 영상 속 시각을 써서 처리 속도와 무관하게 판정한다."""
        if self.live:
            with self.ready:
                self.ready.wait_for(lambda: self.latest is not None or self.ended, timeout=10)
                frame, self.latest = self.latest, None
            now = time.monotonic()
        else:
            ok, frame = self.capture.read()
            frame = frame if ok else None
            now = self.count / self.fps
            self.count += 1
        if frame is None:
            return None, 0.0
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = fit(frame, self.size)
        return frame, now

    def close(self):
        self.ended = True
        if self.thread:                             # 읽는 도중에 끄면 카메라 라이브러리가 비정상 종료한다
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                return
        self.capture.release()


def fit(frame, size):
    """비율을 유지한 채 크기를 맞추고 남는 곳은 검게 채운다. 비율이 바뀌면 몸통 각도가 틀어진다."""
    width, height = size
    scale = min(width / frame.shape[1], height / frame.shape[0])
    small = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
    canvas = np.zeros((height, width, 3), np.uint8)
    top, left = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
    canvas[top:top + small.shape[0], left:left + small.shape[1]] = small
    return canvas


def read_keyboard(brain):
    for line in sys.stdin:
        if line.strip():
            brain.ask(line.strip())


def read_enter(recorder):
    """화면 창이 없을 때는 터미널의 Enter로 녹음을 시작하고 끝낸다."""
    for _ in sys.stdin:
        recorder.toggle()
        time.sleep(0.3)
        print(f"[음성] {recorder.label() or '대기'}")


# ------------------------------------------------------------------ 실행
def record(events, now, size, memory, brain, frame, detections):
    """이벤트를 기록하고, 새로 놓인 물건은 Gemma에게 주변 설명을 맡긴다."""
    width, height = size
    for event in events:
        print(f"[이벤트] {EVENT_NAMES[event.kind]}: {KOREAN_NAMES[event.name]}")
        if event.kind == "ambiguous":
            continue
        box = (event.box[0] / width, event.box[1] / height, event.box[2] / width, event.box[3] / height)
        at = time.time() - max(now - event.time, 0)
        row_id = memory.add(event.name, event.kind, at, box, place_name(box))
        if event.kind in LOCATED:
            brain.describe(row_id, event, frame, detections)


def run(cfg: Config, audio=True):
    log, scene, gemma = Log(cfg.log_dir), Scene(), Gemma(cfg)
    memory = Memory(cfg.log_dir / "memory.db")
    if not gemma.alive():
        print("[Gemma] 서버가 꺼져 있습니다. 기억과 답변은 되지만 주변 설명은 없습니다. (./start_gemma.sh)")

    detector, overlay = Detector(cfg), Overlay(cfg)
    engine = EventEngine(cfg, memory.restore(cfg.watched))
    speaker = Speaker(cfg, audio)
    brain = Brain(cfg, gemma, scene, speaker, log, memory)
    listener = recorder = None
    speaker.start()
    brain.start()
    if not audio:
        threading.Thread(target=read_keyboard, args=(brain,), daemon=True).start()
    elif cfg.voice_mode == "wake":
        listener = Listener(cfg, speaker, brain.ask)
        speaker.after_answer = listener.wake
        listener.start()
    else:
        recorder = Recorder(cfg, speaker, brain.ask)
        where = "화면 창에서 스페이스를" if cfg.show_window else "터미널에서 Enter를"
        print(f"[음성] {where} 누르면 녹음을 시작하고, 다시 누르면 끝냅니다.")
        if not cfg.show_window:
            threading.Thread(target=read_enter, args=(recorder,), daemon=True).start()

    camera, fps, previous, frames, key_press = Camera(cfg), 0.0, time.perf_counter(), 0, KeyPress()
    try:
        while True:
            frame, now = camera.read()
            if frame is None:
                break
            begin = time.perf_counter()
            detections = detector(frame)
            size = frame.shape[1], frame.shape[0]
            events = engine.update(detections, now, size, frame)
            frames += 1
            if frames % 100 == 0:                   # 첫 프레임의 준비 시간은 빼고 가끔만 기록
                log.latency("YOLO+이벤트 (프레임당)", time.perf_counter() - begin)
                log.latency("프레임 간격", 1 / max(fps, 1e-6))
            status = engine.status()
            record(events, now, size, memory, brain, frame, detections)
            scene.update(frame, detections, status)
            if text := alert_text(events):
                speaker.say(text, ALARM)
                overlay.alert(text, now)

            current = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(current - previous, 1e-6) if fps else 1 / max(current - previous, 1e-6)
            previous = current
            if cfg.show_window:
                cv2.imshow("Gemma Guard", overlay.draw(frame, detections, now, fps, status,
                                                       recorder.label() if recorder else None))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return
                if key in (ord("v"), ord(" ")) and key_press.pressed(time.monotonic()):
                    if recorder:
                        recorder.toggle()
                    elif listener:
                        listener.wake()
                        print("[음성] 바로 질문하세요.")
        brain.queue.join()                          # 녹화 영상이 끝나면 남은 설명과 말을 마친다
        speaker.queue.join()
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
        if cfg.show_window:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="YOLO와 Gemma로 보고 듣고 말하는 물건 기억 비서")
    parser.add_argument("--source", help="csi, USB 카메라 번호, 영상 파일, GStreamer 문자열")
    parser.add_argument("--no-audio", action="store_true", help="음성 대신 키보드로 질문하고 글로 답 받기")
    parser.add_argument("--no-window", action="store_true", help="화면 창 없이 실행")
    parser.add_argument("--wake", action="store_true", help="키 대신 '젬마야'라고 불러서 질문")
    args = parser.parse_args()
    cfg = Config()
    if args.wake:
        cfg.voice_mode = "wake"
    if args.source:
        cfg.source = args.source
    cfg.show_window = not args.no_window
    run(cfg, audio=not args.no_audio)


if __name__ == "__main__":
    main()
