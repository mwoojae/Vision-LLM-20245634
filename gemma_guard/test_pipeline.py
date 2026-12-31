"""카메라·젯슨·모델 없이 돌리는 검사.   실행: ../.venv/bin/python test_pipeline.py"""
import json
import tempfile
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:                 # pytest를 새로 설치하지 않아도 돌아가게 꼭 필요한 기능만 흉내 낸다
    import contextlib
    import types

    @contextlib.contextmanager
    def _raises(kind):
        try:
            yield
        except kind:
            return
        raise AssertionError(f"{kind.__name__}가 나야 합니다")

    def _parametrize(names, values):
        def mark(function):
            function.cases = [dict(zip(names.split(","), v if isinstance(v, tuple) else (v,))) for v in values]
            return function
        return mark
    pytest = types.SimpleNamespace(fixture=lambda f: f, raises=_raises, mark=types.SimpleNamespace(parametrize=_parametrize))

from config import Config
from events import Detection, EventEngine, alert_text, with_josa
from gemma import Gemma, GemmaError, crop_around, split_sentences
from memory import Memory, answer, clean_neighbor, has_time_or_place, place_name, speakable
import voice
from voice import ALARM, ANSWER, KeyPress, Recorder, Speaker, SpeechSegmenter, parse_wake

SIZE, FPS = (640, 360), 10
LEFT, RIGHT, FAR = (100, 200, 160, 260), (400, 200, 460, 260), (300, 60, 360, 120)
PERSON_AWAY, PERSON_NEAR = (500, 0, 640, 150), (60, 150, 300, 360)


class World:
    """책상 화면을 그려 엔진에 넣는다. 탐지와 화면을 따로 정할 수 있어 'YOLO가 놓친 경우'도 만든다."""

    def __init__(self, cfg=None, restored=None, start=100.0):
        rng = np.random.default_rng(1)
        self.desk = np.kron(rng.integers(100, 150, (45, 80), np.uint8), np.ones((8, 8), np.uint8))
        self.cup = np.kron(rng.integers(0, 255, (6, 6), np.uint8), np.ones((10, 10), np.uint8))
        self.skin = np.kron(rng.integers(190, 255, (45, 80), np.uint8), np.ones((8, 8), np.uint8))
        self.engine, self.now, self.events, self.shake = EventEngine(cfg or Config(), restored), start, [], 0

    def run(self, seconds, cups=(), person=None, hand=None, unseen=(), moving_hand=True):
        """cups: 화면에 있고 탐지됨 / unseen: 화면에 있지만 탐지 안 됨 / hand: 사람으로 안 잡히는 손"""
        for _ in range(round(seconds * FPS)):
            frame = self.desk.copy()
            for x1, y1, x2, y2 in (*cups, *unseen):
                if (x2 - x1, y2 - y1) == (60, 60):
                    frame[y1:y2, x1:x2] = self.cup
            for cover in (person, hand):
                if cover:
                    x1, y1, x2, y2 = cover
                    self.shake += 1
                    shift = (self.shake * 8) % 64 if moving_hand else 0
                    frame[y1:y2, x1:x2] = np.roll(self.skin, shift, 1)[y1:y2, x1:x2]
            detections = [Detection("cup", b) for b in cups] + ([Detection("person", person)] if person else [])
            self.events += self.engine.update(detections, self.now, SIZE, np.dstack([frame] * 3))
            self.now += 1 / FPS
        return self

    @property
    def kinds(self):
        return [e.kind for e in self.events]


def placed():
    """빈 책상 5초 → 손이 와서 → 컵을 왼쪽에 놓음"""
    return World().run(5).run(1, hand=LEFT).run(3, cups=[LEFT])


# ---------- 물건 이벤트 ----------
def test_placed_with_time_of_putting_down():
    world = placed()
    assert world.kinds == ["placed"]
    assert abs(world.events[0].time - 106.0) < 0.3      # 판정한 107.5초가 아니라 놓은 106초


def test_item_there_from_start_is_seen_not_placed():
    assert World().run(4, cups=[LEFT]).kinds == ["seen"]


def test_item_detected_late_is_seen_not_placed():
    """YOLO가 늦게 찾았을 뿐 처음부터 있던 물건은 놓은 시각을 지어내지 않는다."""
    assert World().run(8, unseen=[LEFT]).run(1, unseen=[LEFT], person=PERSON_AWAY).run(3, cups=[LEFT]).kinds == ["seen"]


def test_picked():
    world = placed().run(1, hand=LEFT).run(4)
    assert world.kinds == ["placed", "picked"] and world.engine.status()["cup"] is None


def test_hand_or_body_over_item_is_not_picked():
    for cover in ({"hand": (80, 180, 200, 300)}, {"person": PERSON_NEAR}):
        world = placed().run(8, **cover)
        assert world.kinds == ["placed"] and world.engine.status()["cup"] == "hidden", cover
        assert world.run(3, cups=[LEFT]).kinds == ["placed"]


def test_still_body_over_item_is_not_picked():
    world = placed().run(1, person=PERSON_NEAR).run(8, person=PERSON_NEAR, moving_hand=False)
    assert world.kinds == ["placed"]


def test_still_hand_over_item_is_not_picked():
    """사람으로 안 잡히는 손이 가만히 덮고 있어도 집어 갔다고 하지 않는다."""
    world = placed().run(1, hand=(80, 180, 200, 300)).run(7, hand=(80, 180, 200, 300), moving_hand=False)
    assert world.kinds == ["placed"]
    assert world.run(3, cups=[LEFT]).kinds == ["placed"]


def test_taken_while_covered_is_found_after_uncovering():
    assert placed().run(6, person=PERSON_NEAR).run(4).kinds == ["placed", "picked"]


def test_yolo_miss_is_not_picked():
    world = placed().run(10, unseen=[LEFT])
    assert world.kinds == ["placed"] and world.engine.status()["cup"] == "visible"


def test_moved():
    world = placed().run(1, hand=LEFT).run(3).run(1, hand=RIGHT).run(3, cups=[RIGHT])
    assert world.kinds == ["placed", "picked", "moved"]


def test_quick_slide_is_picked_then_moved_in_order():
    world = placed().run(1, hand=(100, 200, 460, 260)).run(5, cups=[RIGHT])
    assert world.kinds == ["placed", "picked", "moved"]
    assert world.events[1].time <= world.events[2].time


def test_put_down_again_much_later_is_placed():
    world = placed().run(1, hand=LEFT).run(70).run(1, hand=RIGHT).run(3, cups=[RIGHT])
    assert world.kinds == ["placed", "picked", "placed"]


def test_left_behind_once():
    world = World(Config(left_alert=True)).run(5, person=PERSON_AWAY).run(1, hand=LEFT, person=PERSON_AWAY)
    world.run(3, cups=[LEFT], person=PERSON_AWAY).run(4, cups=[LEFT])
    assert world.kinds == ["placed"]
    world.run(10, cups=[LEFT]).run(3, cups=[LEFT], person=PERSON_AWAY).run(10, cups=[LEFT])
    assert world.kinds == ["placed", "left"]


def test_left_behind_is_off_by_default():
    world = World().run(5, person=PERSON_AWAY).run(1, hand=LEFT, person=PERSON_AWAY)
    world.run(3, cups=[LEFT], person=PERSON_AWAY).run(20, cups=[LEFT])
    assert world.kinds == ["placed"]


def test_taken_along_is_not_left_behind():
    world = World(Config(left_alert=True)).run(5, person=PERSON_AWAY).run(1, hand=LEFT, person=PERSON_AWAY)
    world.run(3, cups=[LEFT], person=PERSON_AWAY).run(1, hand=LEFT, person=PERSON_AWAY).run(10)
    assert "left" not in world.kinds and world.kinds[-1] == "picked"


# ---------- 같은 종류가 두 개 ----------
def test_two_cups_keep_record_and_tell_once():
    world = placed().run(1, cups=[LEFT], hand=RIGHT).run(6, cups=[LEFT, RIGHT])
    assert world.kinds == ["placed", "ambiguous"] and world.engine.status()["cup"] == "ambiguous"
    assert alert_text(world.events[-1:]) == "컵이 두 개 보여서 구별하기 어렵습니다."
    world.run(5, cups=[LEFT])
    assert world.kinds == ["placed", "ambiguous"] and world.engine.status()["cup"] == "visible"


def test_other_cup_does_not_replace_record():
    """기록한 컵을 가져가고 다른 컵만 남아도 그 자리를 '옮김'으로 적지 않는다."""
    world = placed().run(1, cups=[LEFT], hand=RIGHT).run(4, cups=[LEFT, RIGHT])
    world.run(1, cups=[RIGHT], hand=LEFT).run(8, cups=[RIGHT])
    assert world.kinds == ["placed", "ambiguous", "picked"]


def test_other_cup_while_recorded_one_is_covered():
    """기록한 컵이 몸에 가려진 동안 다른 컵이 보여도 옮긴 것으로 적지 않는다."""
    world = placed().run(1, person=PERSON_NEAR, hand=RIGHT).run(8, cups=[RIGHT], person=PERSON_NEAR)
    assert world.kinds == ["placed"]
    assert world.run(3, cups=[LEFT, RIGHT]).kinds == ["placed", "ambiguous"]


def test_double_box_on_one_cup_is_one():
    world = placed().run(4, cups=[LEFT, (104, 204, 158, 258)])
    assert world.kinds == ["placed"]


# ---------- 기록과 답변 ----------
def at(hour, minute, day=30):
    return datetime(2026, 12, day, hour, minute).timestamp()


NOW = at(17, 0)
WATCHED = ("cell phone", "cup", "bottle", "book", "scissors", "remote", "mouse", "backpack")    # 설정과 상관없이 검사


@pytest.fixture
def memory():
    with tempfile.TemporaryDirectory() as folder:
        yield Memory(Path(folder) / "memory.db")


def test_answers_come_from_record(memory):
    row = memory.add("cell phone", "placed", at(15, 12), (0.1, 0.7, 0.2, 0.9), "왼쪽 앞쪽")
    memory.set_around(row, "노트북 옆")
    ask = lambda q, s="visible": answer(q, memory, {"cell phone": s}, WATCHED, NOW)
    assert ask("내 휴대폰 어디 뒀어?") == "휴대폰은 오후 3시 12분에 책상 왼쪽 앞쪽에 두셨어요. 노트북 옆이에요."
    assert ask("핸드폰 어디 있어?", "hidden").endswith("지금은 가려져서 보이지 않아요.")
    assert ask("핸드폰 어디 있어?", None).endswith("지금은 그 자리에서 확인되지 않아요.")
    memory.add("cell phone", "picked", at(15, 20), (0.1, 0.7, 0.2, 0.9), "왼쪽 앞쪽")
    assert ask("휴대폰 어디 있어?", None).startswith("휴대폰은 오후 3시 20분에 집어 가신 뒤로는 모릅니다.")
    memory.add("cell phone", "moved", at(15, 21), (0.4, 0.4, 0.6, 0.6), "한가운데")
    assert ask("휴대폰 어디 있어?") == "휴대폰은 오후 3시 21분에 책상 한가운데로 옮기셨어요."
    assert answer("휴대폰 언제 뒀어?", memory, {}, WATCHED, at(9, 0, 31)).startswith("휴대폰은 어제 오후 3시 21분")


@pytest.mark.parametrize("question,expected", [
    ("가위 어디 뒀어?", "가위는 기록이 없어 모르겠습니다."), ("내 배 낭 어디 뒀어?", "배낭은 기록이 없어 모르겠습니다."), ("컵은?", "컵은 기록이 없어 모르겠습니다."),
    ("내 지갑 어디 있어?", "그 물건은 기록에 없어 모르겠습니다."), ("이어폰 어디 뒀지?", "그 물건은 기록에 없어 모르겠습니다."),
    ("책상 위에 뭐가 보여?", None), ("컵은 무슨 색이야?", None),
])
def test_unknown_items(memory, question, expected):
    assert answer(question, memory, {}, WATCHED, NOW) == expected


def test_answer_when_two_are_visible(memory):
    two = {"cup": "ambiguous"}
    assert answer("컵 어디 있어?", memory, two, WATCHED, NOW) == "컵이 두 개 보여서 구별하기 어렵습니다."
    memory.add("cup", "seen", at(14, 0), (0, 0, 0.1, 0.1), "왼쪽 뒤쪽")
    assert answer("컵 어디 있어?", memory, two, WATCHED, NOW).endswith("마지막 기록은 오후 2시, 책상 왼쪽 뒤쪽입니다.")


def test_restart_keeps_record():
    box = (LEFT[0] / 640, LEFT[1] / 360, LEFT[2] / 640, LEFT[3] / 360)
    with tempfile.TemporaryDirectory() as folder:
        Memory(Path(folder) / "m.db").add("cup", "placed", at(15, 0), box, "왼쪽")
        again = Memory(Path(folder) / "m.db")
        restored = again.restore(WATCHED)
        assert "오후 3시에 책상 왼쪽에" in answer("컵 어디 뒀어?", again, {}, WATCHED, NOW)
    assert World(restored=restored).run(6, cups=[LEFT]).kinds == []             # 그대로 있으면 다시 적지 않는다
    assert World(restored=restored).run(15).kinds == []                         # 안 보여도 집어 갔다고 단정하지 않는다
    assert World(restored=restored).run(13, cups=[RIGHT]).kinds == ["seen"]     # 꺼진 사이 옮겨짐: 시각을 모른다
    assert World(restored=restored).run(3, cups=[LEFT]).run(1, hand=LEFT).run(12).kinds == ["picked"]


def test_picked_item_is_not_restored(memory):
    memory.add("cup", "placed", at(15, 0), (0, 0, 0.1, 0.1), "왼쪽")
    memory.add("cup", "picked", at(15, 5), (0, 0, 0.1, 0.1), "왼쪽")
    assert memory.restore(WATCHED) == {}


def test_place_names():
    spot = lambda x, y: place_name((x, y, x, y))
    assert [spot(.1, .9), spot(.5, .5), spot(.9, .5), spot(.5, .1)] == ["왼쪽 앞쪽", "한가운데", "오른쪽", "뒤쪽 가운데"]


def test_gemma_cannot_add_time_or_place():
    assert clean_neighbor("노트북", "cell phone") == "노트북 옆" and clean_neighbor("노트북 옆", "cup") == "노트북 옆"
    for bad in ("없음", "", "오후 3시", "왼쪽 컵", "휴대폰", "사진에 잘 보이지 않습니다"):
        assert clean_neighbor(bad, "cell phone") == ""
    assert has_time_or_place("컵은 3시 10분에 놓였습니다.") and has_time_or_place("왼쪽에 있습니다.")
    assert not has_time_or_place("하얀 컵이 보입니다.")


def test_josa_and_speech():
    assert with_josa("컵", "이", "가") == "컵이" and with_josa("가위", "이", "가") == "가위가"
    assert speakable("오후 3시 12분에") == "오후 세 시 십이 분에" and speakable("12월 30일 11시") == "십이월 삼십일 열한 시"


# ---------- 음성 ----------
@pytest.mark.parametrize("text,expected", [
    ("젬마야, 뭐가 보여?", "뭐가 보여?"), ("잼마야 몇 명 있어", "몇 명 있어"), (" 젬마야.", ""),
    ("오늘 젬마 얘기했어", None), ("제마진 사람", None), ("Gemma, 안녕", "안녕"),
])
def test_wake_word(text, expected):
    assert parse_wake(text, Config().wake_words) == expected


def test_segmenter_finds_one_utterance():
    rng = np.random.default_rng(0)
    segmenter, found = SpeechSegmenter(0.8, 12), []
    for i in range(200):
        level = 0.1 if 60 <= i < 110 else 0.002
        audio = segmenter.push(rng.normal(0, level, 480).astype(np.float32))
        if audio is not None:
            found.append(len(audio) / 16000)
    assert len(found) == 1 and 2.2 < found[0] < 2.8


def test_segmenter_ends_despite_background_talk():
    rng = np.random.default_rng(0)
    segmenter, found = SpeechSegmenter(0.8, 9.5), []
    for i in range(200):
        level = 0.1 if 60 <= i < 110 else 0.02          # 가까운 말 0.1, 옆 사람 대화 0.02
        audio = segmenter.push(rng.normal(0, level if i > 40 else 0.002, 480).astype(np.float32))
        if audio is not None:
            found.append(len(audio) / 16000)
    assert found and found[0] < 4


def test_key_repeat_counts_once():
    key = KeyPress()
    assert [key.pressed(t) for t in (0, 0.5, 0.53, 0.56, 2.0)] == [True, False, False, False, True]


class FakeSpeaker(Speaker):
    """Piper와 aplay 없이 무엇을 어떤 순서로 만들고 소리 냈는지만 적는다."""

    def __init__(self):
        super().__init__(Config(), audio=False)
        self.tts, self.done = object(), []

    def synthesize(self, text):
        self.done.append(f"만듦:{text}")
        return text.encode(), 22050


class FakePlayer:
    returncode = 0

    def __init__(self, *args, **kwargs):
        self.stdin = self

    def write(self, data):
        FakePlayer.log.append(f"소리:{data.decode()}")

    __enter__ = lambda self: self
    __exit__ = lambda self, *args: None
    flush = close = terminate = poll = lambda self: None


@pytest.fixture
def speaker():
    speaker, original = FakeSpeaker(), voice.subprocess
    FakePlayer.log = speaker.done
    voice.subprocess = type("Fake", (), {"Popen": FakePlayer, "PIPE": None})
    speaker.start()
    yield speaker
    voice.subprocess = original


def spoken(speaker):
    speaker.queue.join()
    return [line[3:] for line in speaker.done if line.startswith("소리:")]


def test_first_sentence_sounds_before_second_is_made(speaker):
    speaker.say("컵은 한가운데에 두셨어요. 노트북 옆이에요.")
    speaker.queue.join()
    assert speaker.done == ["만듦:컵은 한가운데에 두셨어요.", "소리:컵은 한가운데에 두셨어요.", "만듦:노트북 옆이에요.", "소리:노트북 옆이에요."]


def test_alarm_waits_for_answer(speaker):
    number = speaker.begin_question()
    speaker.say("알림.", ALARM)
    assert spoken(speaker) == []
    speaker.say("대답 하나.", ANSWER)
    speaker.say("대답 둘.", ANSWER)
    speaker.end_question(number)
    assert spoken(speaker) == ["대답 하나.", "대답 둘.", "알림."]
    speaker.say("다음 알림.", ALARM)
    assert spoken(speaker)[-1] == "다음 알림."


def test_new_question_keeps_alarm_waiting(speaker):
    first = speaker.begin_question()
    speaker.say("알림.", ALARM)
    second = speaker.begin_question()
    speaker.end_question(first)
    assert spoken(speaker) == []
    speaker.end_question(second)
    assert spoken(speaker) == ["알림."]


def test_failed_recording_releases_alarm(speaker):
    recorder = Recorder(Config(), speaker, None)
    recorder._record = lambda: np.zeros(16000, np.float32)      # 아무 소리도 없는 녹음
    recorder.toggle()
    speaker.say("알림.", ALARM)
    for _ in range(100):
        if recorder.state == "idle":
            break
        time.sleep(0.02)
    assert spoken(speaker) == ["소리가 들리지 않았습니다.", "다시 눌러서 말씀해 주세요.", "알림."]


def test_confidence_differs_for_people():
    from detector import sure_enough
    sure = lambda name, score: sure_enough(Detection(name, LEFT, score), Config(min_confidence=0.25, other_confidence=0.4))
    assert sure("cell phone", 0.3) and not sure("cell phone", 0.2)
    assert sure("person", 0.5) and not sure("person", 0.3)


# ---------- Gemma ----------
def test_split_sentences():
    chunks = ["컵이 ", "보입", "니다. 온도는 3.5", "도입니다.", " 끝"]
    assert list(split_sentences(chunks)) == ["컵이 보입니다.", "온도는 3.5도입니다.", "끝"]


def test_crop_stays_inside():
    assert crop_around(np.zeros((480, 640, 3), np.uint8), (600, 400, 640, 480)).size > 0


@pytest.fixture
def server():
    """Gemma 서버 흉내. 받은 요청을 requests에 모은다."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(body)
            self.send_response(200)
            self.end_headers()
            if body["stream"]:
                for text in ("사람이 ", "두 명 있습니다. ", "컵도 보입니다."):
                    chunk = {"choices": [{"delta": {"content": text}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                content = json.dumps({"neighbor": "노트북"})
                self.wfile.write(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield Config(gemma_url=f"http://127.0.0.1:{http.server_port}"), received
    http.shutdown()


def test_gemma_ask(server):
    cfg, received = server
    gemma, frame = Gemma(cfg), np.zeros((480, 640, 3), np.uint8)
    assert list(gemma.ask("뭐가 보여?", frame, "[탐지 결과] 사람 2명")) == ["사람이 두 명 있습니다.", "컵도 보입니다."]
    list(gemma.ask("또?", frame, ""))
    assert [m["role"] for m in received[1]["messages"]] == ["system", "user", "assistant", "user"]
    assert received[0]["stream"] is True and received[0]["messages"][-1]["content"][0]["type"] == "image_url"


def test_gemma_neighbor(server):
    frame = np.zeros((480, 640, 3), np.uint8)
    assert Gemma(server[0]).neighbor("휴대폰", frame, (10, 10, 50, 50), "노트북 1개") == "노트북"


def test_gemma_server_down():
    gemma = Gemma(Config(gemma_url="http://127.0.0.1:9"))
    assert not gemma.alive()
    with pytest.raises(GemmaError):
        list(gemma.ask("안녕?", np.zeros((48, 64, 3), np.uint8), ""))


def run_all():
    """pytest 없이 모든 검사를 돌린다."""
    import inspect
    import traceback
    good, bad = 0, 0
    for name, function in list(globals().items()):
        if not name.startswith("test_"):
            continue
        for case in getattr(function, "cases", [{}]):
            opened, values = [], dict(case)
            try:
                for need in inspect.signature(function).parameters:
                    if need not in values:
                        opened.append(globals()[need]())
                        values[need] = next(opened[-1])
                function(**values)
                good += 1
            except Exception:
                bad += 1
                print(f"실패: {name} {case}")
                traceback.print_exc()
            finally:
                for fixture in opened:
                    next(fixture, None)
    print(f"통과 {good}개, 실패 {bad}개")
    return bad


if __name__ == "__main__":
    raise SystemExit(1 if run_all() else 0)
