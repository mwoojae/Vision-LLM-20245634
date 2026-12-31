"""음성 입력(마이크 → 글자)과 음성 출력(글자 → 스피커)."""
from __future__ import annotations

import itertools
import queue
import re
import subprocess
import tempfile
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

from memory import speakable
from config import PIPER_PYTHON, PIPER_VOICE, WHISPER_CLI, WHISPER_MODEL, Config

STT_RATE = 16000        # Whisper가 받는 표본화율
BLOCK = 0.03            # 마이크를 30ms씩 읽는다

ALARM, ANSWER = 0, 1                # 말하는 우선순위. 작을수록 먼저


# ------------------------------------------------------------------ 호출어
def parse_wake(text, wake_words) -> str | None:
    """'젬마야, 뭐가 보여?' → '뭐가 보여?'  호출어만 있으면 '', 호출어가 없으면 None"""
    names = "|".join(map(re.escape, wake_words))
    match = re.match(rf"\W*(?:{names})(?:야|아|씨)?(?=\W|$)\W*(.*)", text.strip(), re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else None


# ------------------------------------------------------------------ 말 구간 찾기
class SpeechSegmenter:
    """소리 크기가 주변 소음보다 커지면 말의 시작, 조용해지면 끝으로 본다."""

    def __init__(self, silence_end, max_utterance, min_level=0.008, block=BLOCK):
        self.min_level = min_level
        self.end_blocks = round(silence_end / block)
        self.max_blocks = round(max_utterance / block)
        self.noise = 0.005                          # 주변 소음 크기의 추정값
        self.before = deque(maxlen=round(0.3 / block))      # 첫 음절이 잘리지 않게 0.3초를 보관
        self.reset()

    def reset(self):
        self.before.clear()
        self.blocks, self.loud, self.quiet, self.peak = [], 0, 0, 0.0

    def push(self, block):
        """블록 하나를 넣는다. 말이 끝났으면 전체 음성을, 아니면 None을 돌려준다."""
        level = float(np.sqrt(np.mean(block ** 2)))
        is_loud = level > max(self.noise * 3, self.min_level)

        if not self.blocks:
            self.before.append(block)
            if not is_loud:
                self.noise = 0.95 * self.noise + 0.05 * level
                self.loud = 0
                return None
            self.loud += 1
            if self.loud >= 3:                      # 90ms 이어져야 말로 인정 (딸깍 소리 제외)
                self.blocks, self.quiet = list(self.before), 0
            return None

        self.blocks.append(block)
        # 마이크 가까이에서 한 말보다 훨씬 작은 소리(옆 사람 대화)는 조용한 것으로 본다
        self.peak = max(self.peak * 0.995, level)
        is_loud = is_loud and level > self.peak * 0.3
        self.quiet = 0 if is_loud else self.quiet + 1
        too_long = len(self.blocks) >= self.max_blocks
        if self.quiet < self.end_blocks and not too_long:
            return None
        audio = np.concatenate(self.blocks)
        if too_long and self.quiet == 0:            # 계속 시끄러우면 소음 기준을 올린다
            self.noise = max(self.noise, level / 3)
        self.reset()
        return audio


# ------------------------------------------------------------------ 음성 인식
def save_wav(file, audio, rate):
    with wave.open(file, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def transcribe(audio, cfg: Config) -> str:
    """실습 6-C의 whisper-cli로 글자를 얻는다. 녹음은 임시 파일에만 두고 바로 지운다."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as file:
        save_wav(file, audio, STT_RATE)
        file.flush()
        result = subprocess.run(
            [str(WHISPER_CLI), "-m", str(WHISPER_MODEL), "-f", file.name, "-l", "ko", "-nt", "-np",
             "-t", str(cfg.stt_threads), "-bs", "1", "-bo", "1",        # 후보를 하나만 따져 빠르게
             "-ac", str(cfg.stt_audio_ctx), "--prompt", cfg.stt_prompt],
            capture_output=True, text=True, errors="replace", timeout=30, check=True)
    text = " ".join(result.stdout.split())
    return re.sub(r"\[[^\]]*\]|\([^)]*\)", "", text).strip()     # [음악], (박수) 같은 표시는 버린다


class Listener(threading.Thread):
    """마이크를 듣고, 젬마를 부른 말이면 on_question(질문, 인식 시간)을 부른다."""

    def __init__(self, cfg: Config, speaker, on_question):
        super().__init__(daemon=True)
        self.cfg, self.speaker, self.on_question = cfg, speaker, on_question
        self.awake_until = 0.0

    def wake(self):
        """호출어 없이 질문을 받는 상태로 만든다."""
        self.awake_until = time.monotonic() + self.cfg.awake_seconds

    def handle(self, audio, started):
        begin = time.perf_counter()
        text = transcribe(audio, self.cfg)
        if not text:
            return
        question = parse_wake(text, self.cfg.wake_words)
        if question is None and started < self.awake_until:
            question = text
        if question is None:
            return                                  # 젬마를 부르지 않은 말은 버린다
        print(f"[사용자] {text}")
        if question:
            self.on_question(question, time.perf_counter() - begin)
        else:
            self.speaker.say("네, 말씀하세요.", ANSWER)
            self.wake()

    def _record(self, blocks):
        """arecord가 보내는 소리를 30ms씩 잘라 넣는다. 마이크가 빠지면 다시 연결을 시도한다."""
        size = round(STT_RATE * BLOCK) * 2
        while True:
            with subprocess.Popen(["arecord", "-q", "-D", self.cfg.mic_device, "-f", "S16_LE", "-r", str(STT_RATE),
                                   "-c", "1", "-t", "raw"], stdout=subprocess.PIPE) as process:
                while len(data := process.stdout.read(size)) == size:
                    try:
                        blocks.put_nowait((time.monotonic(), np.frombuffer(data, np.int16).astype(np.float32) / 32768))
                    except queue.Full:
                        pass                        # 인식이 밀리면 새 소리는 버린다
            print("[음성] 마이크가 끊겼습니다. 3초 뒤 다시 시도합니다.")
            time.sleep(3)

    def run(self):
        blocks = queue.Queue(maxsize=400)
        threading.Thread(target=self._record, args=(blocks,), daemon=True).start()
        segmenter = SpeechSegmenter(self.cfg.silence_end, self.cfg.max_utterance, self.cfg.min_level)
        print("[음성] 듣는 중입니다. '젬마야'라고 불러 보세요.")
        while True:
            when, block = blocks.get()
            if self.speaker.was_speaking(when):     # 스피커에서 나온 자기 목소리는 듣지 않는다
                segmenter.reset()
                continue
            audio = segmenter.push(block)
            if audio is not None:
                try:
                    self.handle(audio, when - len(audio) / STT_RATE)
                except Exception as error:          # 한 번 실패해도 듣기는 계속한다
                    print(f"[음성] 인식 실패: {error}")


# ------------------------------------------------------------------ 키로 녹음
class Recorder:
    """키를 한 번 누르면 녹음을 시작하고, 다시 누르면 끝내고 글자로 바꾼다.

    말의 시작과 끝을 사람이 정하므로 주변이 시끄러워도 잘리지 않는다.
    """

    def __init__(self, cfg: Config, speaker, on_question):
        self.cfg, self.speaker, self.on_question = cfg, speaker, on_question
        self.state = "idle"             # idle / starting / recording / thinking
        self.lock = threading.Lock()
        self.stop, self.begin, self.number = threading.Event(), 0.0, 0

    def toggle(self):
        with self.lock:
            if self.state == "idle":
                self.state = "starting"
                self.stop.clear()
                self.number = self.speaker.begin_question()
                self.speaker.hold(True)             # 자기 목소리가 녹음되지 않게 말을 멈춘다
                threading.Thread(target=self._run, daemon=True).start()
            elif self.state == "recording":
                self.stop.set()

    def label(self) -> str | None:
        """화면에 보여 줄 글. 녹음 중이 아니면 None"""
        if self.state == "recording":
            left = max(self.cfg.max_utterance - (time.monotonic() - self.begin), 0)
            return f"● 녹음 중 - 다시 누르면 끝 ({left:.0f}초 남음)"
        return {"starting": "마이크 켜는 중...", "thinking": "질문을 알아듣는 중..."}.get(self.state)

    def _run(self):
        try:
            audio = self._record()
            self.state = "thinking"
            self.speaker.hold(False)
            begin = time.perf_counter()
            level = max((float(np.sqrt(np.mean(b ** 2))) for b in np.array_split(audio, max(len(audio) // 480, 1))
                         if len(b)), default=0.0)
            if len(audio) < 0.4 * STT_RATE or level < self.cfg.min_level:
                self.speaker.say("소리가 들리지 않았습니다. 다시 눌러서 말씀해 주세요.", ANSWER)
                return
            text = transcribe(audio, self.cfg)
            question = parse_wake(text, self.cfg.wake_words)
            question = text if question is None else question
            print(f"[사용자] {text}")
            if question:
                self.on_question(question, time.perf_counter() - begin)
            else:
                self.speaker.say("잘 알아듣지 못했습니다. 다시 말씀해 주세요.", ANSWER)
        except Exception as error:
            print(f"[음성] 녹음 실패: {error}")
            self.speaker.say("마이크를 쓸 수 없습니다.", ANSWER)
        finally:
            self.speaker.hold(False)
            self.speaker.end_question(self.number)  # 질문이 넘어갔으면 번호가 달라 아무 일도 하지 않는다
            self.state = "idle"

    def _record(self):
        size, data = round(STT_RATE * BLOCK) * 2, bytearray()
        limit = round(self.cfg.max_utterance * STT_RATE) * 2
        with subprocess.Popen(["arecord", "-q", "-D", self.cfg.mic_device, "-f", "S16_LE", "-r", str(STT_RATE),
                               "-c", "1", "-t", "raw", "-B", "100000", "-F", "20000"],
                              stdout=subprocess.PIPE) as process:
            try:
                extra = round(0.25 / BLOCK)         # 끝 키를 누른 뒤 0.25초를 더 받아 끝말이 잘리지 않게 한다
                while len(data) < limit and extra > 0:
                    block = process.stdout.read(size)
                    if len(block) < size:
                        break
                    if not data:                    # 소리가 실제로 들어올 때부터 '녹음 중'이다
                        self.state, self.begin = "recording", time.monotonic()
                    data += block
                    extra -= self.stop.is_set()
            finally:
                process.terminate()
        if not data:
            raise RuntimeError("마이크에서 소리가 오지 않습니다")
        return np.frombuffer(bytes(data), np.int16).astype(np.float32) / 32768


class KeyPress:
    """키를 누르고 있으면 같은 글자가 계속 들어온다. 한 번 누른 것은 한 번만 센다."""

    def __init__(self, quiet=0.6):
        self.quiet, self.last = quiet, -1e9

    def pressed(self, now) -> bool:
        first = now - self.last > self.quiet
        self.last = now
        return first


# ------------------------------------------------------------------ 음성 합성
class Speaker(threading.Thread):
    """말할 문장을 우선순위 순서로 하나씩 소리 낸다.

    알림은 대답보다 먼저 나오지만, 질문을 받아 답하는 동안에는 미뤘다가 답이 끝난 뒤에 말한다.
    """

    def __init__(self, cfg: Config, audio=True):
        super().__init__(daemon=True)
        self.cfg, self.audio = cfg, audio
        self.queue = queue.PriorityQueue()
        self.order = itertools.count()              # 우선순위가 같으면 먼저 들어온 문장부터
        self.busy_since, self.busy_until = None, 0.0
        self.cache = {}                             # 자주 쓰는 경보 문장의 소리를 보관
        self.free = threading.Event()               # 녹음 중에는 꺼 두어 말을 미룬다
        self.free.set()
        self.player = None
        self.question, self.asking = 0, False       # 마지막 질문 번호, 답하는 중인지
        self.later = []                             # 답이 끝날 때까지 미룬 알림
        self.after_answer = None                    # 대답 한 문장을 다 말한 뒤 부를 함수
        self.tts = self._load() if audio else None

    def _load(self):
        """Piper는 라이브러리 충돌을 피하려고 실습처럼 .piper_venv에서 따로 돌린다."""
        try:
            process = subprocess.Popen([str(PIPER_PYTHON), "-W", "ignore", str(Path(__file__).with_name("tts_worker.py")),
                                        str(PIPER_VOICE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.DEVNULL)
            if process.stdout.readline() != b"ready\n":
                raise RuntimeError("Piper가 시작되지 않았습니다")
            return process
        except (OSError, RuntimeError) as error:
            print(f"[음성] 소리 없이 글자로만 답합니다: {error}")
            return None

    def say(self, text, priority=ANSWER, on_start=None):
        print(f"[젬마] {text}")
        self.queue.put((priority, next(self.order), text, on_start))

    def begin_question(self) -> int:
        """지금부터 답이 끝날 때까지 알림을 미룬다. end_question에 넘길 번호를 돌려준다."""
        self.question += 1
        self.asking = True
        return self.question

    def end_question(self, number):
        """앞서 넣은 대답을 다 말한 뒤에 미룬 알림을 푼다. 그새 새 질문이 시작됐으면 풀지 않는다."""
        self.queue.put((ANSWER, next(self.order), None, number))

    def hold(self, on):
        """녹음하는 동안 말을 멈춘다. 말하던 중이면 끊는다."""
        if not on:
            self.free.set()
            return
        self.free.clear()
        player = self.player
        if player and player.poll() is None:
            player.terminate()

    def was_speaking(self, when) -> bool:
        """when 시각에 스피커가 울리고 있었는지. 끝난 뒤 0.3초의 울림까지 포함한다."""
        since = self.busy_since
        return (since is not None and when >= since) or when < self.busy_until

    def synthesize(self, text):
        """(16비트 음성, 표본화율)"""
        if text not in self.cache:
            self.tts.stdin.write(" ".join(speakable(text).split()).encode() + b"\n")
            self.tts.stdin.flush()
            header = self.tts.stdout.readline().split()
            if len(header) != 2:
                self.tts = None
                raise RuntimeError("Piper가 종료되었습니다")
            rate, size = map(int, header)
            if len(self.cache) >= 32:
                self.cache.pop(next(iter(self.cache)))
            self.cache[text] = self.tts.stdout.read(size), rate
        return self.cache[text]

    def run(self):
        while True:
            priority, _, text, on_start = self.queue.get()
            if text is None:                        # end_question이 넣은 표시
                if on_start == self.question:
                    self.asking = False
                    for alarm in self.later:
                        self.queue.put((ALARM, next(self.order), alarm, None))
                    self.later = []
                self.queue.task_done()
                continue
            try:
                finished = self._speak(text, on_start, priority)
                if not finished and priority == ALARM:      # 미뤘거나 녹음 때문에 끊긴 알림은 다시 말한다
                    if self.asking:
                        self.later.append(text)
                    else:
                        self.queue.put((priority, next(self.order), text, None))
            except Exception as error:
                print(f"[음성] 출력 실패: {error}")
            finally:
                if self.busy_since is not None:
                    self.busy_until = time.monotonic() + 0.3
                    self.busy_since = None
                if priority == ANSWER and self.after_answer:
                    self.after_answer()
                self.queue.task_done()

    def _speak(self, text, on_start, priority=ANSWER):
        """끝까지 말했으면 True. 첫 문장부터 소리 내고, 다음 문장은 그동안 만든다."""
        started = lambda: on_start() if on_start else None
        wait = lambda: priority == ALARM and self.asking
        if wait():
            return False
        if not self.tts:
            started()
            return True
        first, *rest = re.split(r"(?<=[.!?])\s+", text.strip())
        sound, rate = self.synthesize(first)
        self.free.wait()
        if wait():                                  # 소리를 만드는 사이에 질문이 시작됐다
            return False
        self.busy_since = time.monotonic()
        started()
        with subprocess.Popen(["aplay", "-q", "-D", self.cfg.speaker_device, "-f", "S16_LE", "-r", str(rate),
                               "-c", "1", "-t", "raw"], stdin=subprocess.PIPE) as self.player:
            if not self.free.is_set():              # 재생 직전에 녹음이 시작된 경우
                self.player.terminate()
            try:
                self.player.stdin.write(sound)
                self.player.stdin.flush()
                for sentence in rest:
                    if self.player.poll() is not None:
                        break
                    self.player.stdin.write(self.synthesize(sentence)[0])
                    self.player.stdin.flush()
                self.player.stdin.close()
            except BrokenPipeError:
                pass                                # 녹음을 시작해서 끊었다
        if self.player.returncode and self.free.is_set() and self.player.returncode > 0:
            raise RuntimeError("스피커로 소리를 낼 수 없습니다")
        return self.player.returncode == 0
