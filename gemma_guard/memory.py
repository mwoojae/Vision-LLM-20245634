"""물건 기록(SQLite)과 답변. 시각과 위치는 반드시 이 기록에서만 나온다."""
from __future__ import annotations

import re
import sqlite3
import threading
from datetime import datetime, timedelta

from config import KOREAN_NAMES
from events import with_josa

LOCATED = ("placed", "moved", "seen")           # 새 위치가 생기는 이벤트

# 질문에서 물건을 찾는 말. 음성 인식이 '배 낭'처럼 띄어 써도 찾는다.
# '책상'의 '책', '이어폰'의 '폰'은 걸리지 않게 한다
ALIASES = {
    "cell phone": r"휴\s*대\s*폰|핸드폰|휴대전화|스마트폰|전화기|(?<![가-힣])폰",
    "cup": r"컵|머그", "bottle": r"물병|페트병|(?<![가-힣])병(?!원)", "book": r"책(?!상|장|임)",
    "scissors": r"가\s?위", "remote": r"[리이]\s*모\s*[컨콘]", "mouse": r"마\s*우\s*스", "backpack": r"배\s*낭|백팩|가방",
}
RECORD_WORDS = r"어디|어딨|위치|언제|몇\s*시|찾아|찾고|뒀|두고|두었|놨|놓|못\s*봤|봤어|있었|가져[간갔]|집어"
LOOK_WORDS = r"무슨|어떤|어떻|색|모양|몇\s*개|크기|설명"


class Memory:
    def __init__(self, path):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, at REAL, item TEXT, kind TEXT,"
                        " x1 REAL, y1 REAL, x2 REAL, y2 REAL, place TEXT, around TEXT DEFAULT '')")
        self.db.commit()

    def add(self, item, kind, at, box, place) -> int:
        with self.lock, self.db:
            return self.db.execute("INSERT INTO events (at, item, kind, x1, y1, x2, y2, place) VALUES (?,?,?,?,?,?,?,?)",
                                   (at, item, kind, *box, place)).lastrowid

    def set_around(self, row_id, text):
        with self.lock, self.db:
            self.db.execute("UPDATE events SET around = ? WHERE id = ?", (text, row_id))

    def last(self, item, kinds=None) -> dict | None:
        """그 물건의 가장 최근 기록. kinds를 주면 그 종류 중에서만 찾는다."""
        where = f" AND kind IN ({','.join('?' * len(kinds))})" if kinds else ""
        with self.lock:
            cursor = self.db.execute(f"SELECT * FROM events WHERE item = ?{where} ORDER BY id DESC LIMIT 1",
                                     (item, *(kinds or ())))
            row = cursor.fetchone()
            return dict(zip((c[0] for c in cursor.description), row)) if row else None

    def restore(self, items) -> dict:
        """다시 켰을 때 엔진에 넘길, 아직 그 자리에 있어야 할 물건들."""
        result = {}
        for item in items:
            last, spot = self.last(item), self.last(item, LOCATED)
            if last and spot and last["kind"] != "picked":
                result[item] = (spot["x1"], spot["y1"], spot["x2"], spot["y2"]), last["kind"] == "left"
        return result


# ------------------------------------------------------------------ 말 만들기
def place_name(box) -> str:
    """0~1 비율 상자의 중심을 아홉 칸으로 나눠 부른다. 카메라에서 본 방향이다."""
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = "왼쪽" if x < 1 / 3 else "오른쪽" if x > 2 / 3 else ""
    depth = "뒤쪽" if y < 1 / 3 else "앞쪽" if y > 2 / 3 else ""
    if side and depth:
        return f"{side} {depth}"
    return side or (f"{depth} 가운데" if depth else "한가운데")


def time_name(at, now) -> str:
    when, today = datetime.fromtimestamp(at), datetime.fromtimestamp(now).date()
    clock = f"{'오전' if when.hour < 12 else '오후'} {when.hour % 12 or 12}시" + (f" {when.minute}분" if when.minute else "")
    if when.date() == today:
        return clock
    if when.date() == today - timedelta(days=1):
        return f"어제 {clock}"
    return f"{when.month}월 {when.day}일 {clock}"


def find_item(question) -> str | None:
    return next((name for name, pattern in ALIASES.items() if re.search(pattern, question)), None)


def answer(question, memory: Memory, status: dict, watched, now) -> str | None:
    """기록으로 답할 질문이면 문장을, 사진을 봐야 하는 질문이면 None을 돌려준다."""
    item = find_item(question)
    asks_record = re.search(RECORD_WORDS, question)
    if item is None or item not in watched:
        return "그 물건은 기록에 없어 모르겠습니다." if asks_record else None
    if not asks_record and re.search(LOOK_WORDS, question):
        return None

    name = KOREAN_NAMES[item]
    topic = with_josa(name, "은", "는")
    last, spot = memory.last(item), memory.last(item, LOCATED)
    confusing = (f"{with_josa(name, '이', '가')} 두 개 보여서 구별하기 어렵습니다."
                 if status.get(item) == "ambiguous" else "")
    if last is None or spot is None:
        return confusing or f"{topic} 기록이 없어 모르겠습니다."

    time, place = time_name(spot["at"], now), f"책상 {spot['place']}"
    if last["kind"] == "picked":
        text = f"{topic} {time_name(last['at'], now)}에 집어 가신 뒤로는 모릅니다. 그 전에는 {place}에 있었어요."
        return f"{confusing} {text}".strip()
    if confusing:
        return f"{confusing} 마지막 기록은 {time}, {place}입니다."
    text = {"placed": f"{topic} {time}에 {place}에 두셨어요.",
            "moved": f"{topic} {time}에 {with_josa(place, '으로', '로')} 옮기셨어요.",
            "seen": f"{topic} 언제 두셨는지는 모르지만, {time}에 {place}에 있는 것을 봤어요."}[spot["kind"]]
    if spot["around"]:
        text += f" {spot['around']}이에요."
    if status.get(item) == "hidden":
        text += " 지금은 가려져서 보이지 않아요."
    elif status.get(item) != "visible":
        text += " 지금은 그 자리에서 확인되지 않아요."
    return text


# ------------------------------------------------------------------ Gemma의 말 거르기
TIME_OR_PLACE = (r"\d+\s*(시|분|초)|오전|오후|어제|오늘|방금|아까|(시간|분|초)\s*전|"
                 r"왼쪽|오른쪽|좌측|우측|앞쪽|뒤쪽|위쪽|아래쪽|가운데|중앙")


def clean_neighbor(text, item) -> str:
    """Gemma가 쓴 이웃 물건 이름. 시각·위치가 섞였거나 자기 자신이면 버린다."""
    text = re.sub(r"\s*(바로)?\s*옆.*$", "", " ".join(str(text).split())).strip(" .,'\"")
    bad = (not text or len(text) > 12 or not re.fullmatch(r"[가-힣A-Za-z ]+", text)
           or re.search(TIME_OR_PLACE + r"|없|모르|모름|알 수|보이|사진|배경|책상|탁자|테이블", text) or re.search(ALIASES[item], text))
    return "" if bad else f"{text} 옆"


def has_time_or_place(sentence) -> bool:
    return bool(re.search(TIME_OR_PLACE, sentence))


# ------------------------------------------------------------------ 소리 내어 읽기
DIGITS = "영일이삼사오육칠팔구"
HOURS = "영 한 두 세 네 다섯 여섯 일곱 여덟 아홉 열 열한 열두".split()


def sino(number) -> str:
    """12 → 십이"""
    text = ""
    for unit, word in ((1000, "천"), (100, "백"), (10, "십")):
        count, number = divmod(number, unit)
        text += ("" if count == 1 else DIGITS[count]) + word if count else ""
    return text + (DIGITS[number] if number or not text else "")


def speakable(text) -> str:
    """'3시 12분'을 '세 시 십이 분'으로 바꿔 Piper가 바르게 읽게 한다."""
    text = re.sub(r"\b(1[0-2]|[1-9])시", lambda m: f"{HOURS[int(m[1])]} 시", text)
    text = re.sub(r"\b(1[0-2]|[1-9])(개|명)", lambda m: f"{HOURS[int(m[1])]} {m[2]}", text)
    text = text.replace("6월", "유월").replace("10월", "시월")
    return re.sub(r"(\d{1,4})\s*(분|월|일)?", lambda m: sino(int(m[1])) + (f" {m[2]}" if m[2] == "분" else m[2] or ""), text)
