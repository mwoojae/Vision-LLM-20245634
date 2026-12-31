"""물건 이벤트 판정: YOLO의 탐지 결과를 '내려놓음, 집어 감, 자리 옮김, 두고 나감'으로 바꾼다.

종류마다 물건 하나만 기억한다. 안 보인다고 바로 사라졌다고 하지 않고, 그 자리가
가려졌는지 / 움직이는 중인지 / 그대로인지 / 비었는지를 먼저 나눈다.
카메라나 모델 없이도 동작하므로 test_pipeline.py에서 따로 검사할 수 있다.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import KOREAN_NAMES, Config

SMALL = (320, 180)                  # 화면 변화를 볼 때 쓰는 작은 흑백 화면


@dataclass
class Detection:
    name: str                       # COCO 클래스 이름
    box: tuple                      # (x1, y1, x2, y2) 픽셀
    confidence: float = 1.0
    track_id: int | None = None

    @property
    def center(self):
        return center(self.box)


@dataclass
class Event:
    kind: str                       # placed / moved / seen / picked / left / ambiguous
    name: str
    time: float                     # 판정한 때가 아니라 실제로 일어난 때
    box: tuple | None = None


# ------------------------------------------------------------------ 상자 계산
def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def diagonal(box):
    return math.hypot(box[2] - box[0], box[3] - box[1])


def near(a, b, ratio):
    """두 상자의 중심이 a 대각선 길이의 ratio배 안에 있는지."""
    (ax, ay), (bx, by) = center(a), center(b)
    return math.hypot(ax - bx, ay - by) <= ratio * diagonal(a)


def distance_to_box(point, box) -> float:
    x, y = point
    x1, y1, x2, y2 = box
    return math.hypot(max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2))


def overlap(a, b) -> float:
    """겹친 넓이 / 작은 상자의 넓이"""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    area = lambda r: max((r[2] - r[0]) * (r[3] - r[1]), 1e-6)
    return max(w, 0) * max(h, 0) / min(area(a), area(b))


def merge(detections):
    """물건 하나에 상자가 두 개 겹쳐 잡힌 것을 하나로 본다."""
    kept = []
    for det in sorted(detections, key=lambda d: -d.confidence):
        if all(overlap(det.box, k.box) < 0.6 for k in kept):
            kept.append(det)
    return kept


# ------------------------------------------------------------------ 화면 변화
class View:
    """작은 흑백 화면으로 '어디가 움직였는지'와 '그 자리가 전과 같은지'를 본다."""

    def __init__(self):
        self.small = self.reference = None
        self.reference_time = -math.inf
        self.moved_at = np.full(SMALL[::-1], -math.inf)
        self.history = deque(maxlen=20)         # 1초 간격의 지난 화면 (시각, 화면)
        self.scale = (1.0, 1.0)

    def update(self, frame, now):
        if frame is None:
            return
        height, width = frame.shape[:2]
        self.scale = SMALL[0] / width, SMALL[1] / height
        gray = cv2.cvtColor(cv2.resize(frame, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        self.small = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
        if self.reference is None:
            self.reference, self.reference_time = self.small, now
        changed = np.abs(self.small - self.reference) > 15
        if changed.mean() < 0.6:                # 거의 전체가 바뀌면 조명이나 카메라가 바뀐 것
            self.moved_at[changed] = now
        if now - self.reference_time >= 0.15:   # 천천히 움직여도 보이게 0.15초 전과 견준다
            self.reference, self.reference_time = self.small, now
        if not self.history or now - self.history[-1][0] >= 1.0:
            self.history.append((now, self.small))

    def _area(self, box):
        x1, y1, x2, y2 = box
        mx, my = (x2 - x1) * 0.15, (y2 - y1) * 0.15
        sx, sy = self.scale
        left, top = int(max((x1 - mx) * sx, 0)), int(max((y1 - my) * sy, 0))
        right, bottom = math.ceil(min((x2 + mx) * sx, SMALL[0])), math.ceil(min((y2 + my) * sy, SMALL[1]))
        return slice(top, max(bottom, top + 1)), slice(left, max(right, left + 1))

    def moved_since(self, box, since) -> bool:
        return bool(np.mean(self.moved_at[self._area(box)] >= since) > 0.05)

    def patch(self, box, image=None):
        image = self.small if image is None else image
        if image is None:
            return None
        return cv2.resize(image[self._area(box)], (24, 24), interpolation=cv2.INTER_AREA)

    def past_patches(self, box, before):
        """before보다 앞선 때의 같은 자리. 물건을 놓기 전의 빈 자리를 아는 데 쓴다."""
        images = [image for when, image in self.history if when <= before]
        return [self.patch(box, image) for image in (images[-1], images[len(images) // 2], images[0])] if images else []


def same(a, b) -> bool:
    """두 화면 조각이 같은 모습인지. 전체 밝기 차이는 무시한다."""
    if a is None or b is None:
        return False
    a, b = a - a.mean(), b - b.mean()
    size = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if np.abs(a - b).mean() >= 14:
        return False
    if size < 24 * 24 * 9:                      # 둘 다 무늬가 거의 없으면 평평한 정도만 견준다
        return abs(float(a.std()) - float(b.std())) < 2
    return float((a * b).sum()) / size > 0.75


# ------------------------------------------------------------------ 기억
@dataclass
class Item:
    """기록된 자리에 놓여 있는 물건."""
    box: tuple
    seen_at: float                              # 마지막으로 그 자리에 있는 것을 본 시각
    verified: bool = True                       # 껐다 켠 뒤 그 자리에 있는 것을 확인했는지
    patch: np.ndarray | None = None             # 물건이 있을 때의 모습
    empties: list = field(default_factory=list)     # 물건을 놓기 전의 모습
    patched_at: float = -math.inf
    missing: float | None = None                # 빈자리로 보이기 시작한 시각
    accompanied: bool = False                   # 놓은 뒤 화면에 사람이 있었는지
    left: bool = False                          # '두고 나감'을 이미 알렸는지
    state: str = "missing"                      # visible / hidden / missing


@dataclass
class Candidate:
    """아직 기록하지 않은, 새 자리에 보이는 물건."""
    box: tuple
    first: float
    last: float
    rest: float                                 # 마지막으로 움직인 시각
    past: list = field(default_factory=list)


class Slot:
    """물건 종류 하나의 상태."""

    def __init__(self):
        self.item: Item | None = None
        self.candidate: Candidate | None = None
        self.gone: tuple | None = None          # 집어 간 (시각, 상자)
        self.dup_since = self.dup_last = None
        self.ambiguous = False
        self.told_at = -math.inf
        self.strangers = []                     # 두 개로 보일 때 기록과 다른 쪽 [상자, 마지막으로 본 시각]
        self.unclear = False                    # 언제 놓였는지 알 수 없는 상태


class EventEngine:
    def __init__(self, cfg: Config, restored=None):
        """restored: {이름: (0~1 비율 상자, 두고 나감을 알렸는지)}. 지난번에 저장된 자리"""
        self.cfg, self.view = cfg, View()
        self.slots = {name: Slot() for name in cfg.watched}
        self.restored = restored or {}
        self.start = None
        self.people_seen = -math.inf
        self.people = deque()                   # 최근 10초의 (시각, 사람 상자 목록)

    def update(self, detections, now, frame_size, frame=None) -> list[Event]:
        width, height = frame_size
        if self.start is None:
            self.start = now
            for name, (box, left) in self.restored.items():
                if name in self.slots:
                    pixels = (box[0] * width, box[1] * height, box[2] * width, box[3] * height)
                    self.slots[name].item = Item(pixels, now, verified=False, left=left)
        self.width = width
        self.view.update(frame, now)
        people = [d.box for d in detections if d.name == "person"]
        if people:
            self.people_seen = now
        self.people.append((now, people))
        while now - self.people[0][0] > 10:
            self.people.popleft()

        events = []
        for name, slot in self.slots.items():
            found = merge([d for d in detections if d.name == name])
            events += self._slot(name, slot, found, people, now)
        return events + self._left_behind(now)

    def status(self) -> dict:
        """지금 화면에서의 상태. 시각과 위치는 여기서 얻지 않고 기록(memory.py)에서만 가져온다."""
        return {name: "ambiguous" if slot.ambiguous else slot.item.state if slot.item else None
                for name, slot in self.slots.items()}

    # -------------------------------------------------------------- 한 종류 처리
    def _slot(self, name, slot, found, people, now):
        cfg, item = self.cfg, slot.item
        here = None
        if item:
            close = [d for d in found if near(item.box, d.box, 0.4)]
            here = min(close, key=lambda d: math.dist(d.center, center(item.box)), default=None)
        spot = self._spot(item, here, people, now) if item else None

        # 1) 두 개로 보이면 아무 기록도 바꾸지 않는다. 가려진 하나도 그 자리에 보이면 센다
        count = len(found) + (1 if spot == "visible" and here is None else 0)
        if count >= 2:
            slot.dup_since = now if slot.dup_since is None else slot.dup_since
            slot.dup_last, slot.candidate = now, None
            if now - slot.dup_since < cfg.dup_hold:
                return []
            others = [d.box for d in found if d is not here]
            slot.strangers = [[box, now] for box in others] if item or slot.gone else []
            slot.unclear, slot.ambiguous, first = True, True, not slot.ambiguous
            if first and now - slot.told_at > 60:       # 깜빡거려도 1분에 한 번만 말한다
                slot.told_at = now
                return [Event("ambiguous", name, now)]
            return []
        if slot.dup_last is not None:
            if now - slot.dup_last < (cfg.dup_clear if slot.ambiguous else cfg.gap):
                return []
            slot.dup_since = slot.dup_last = None
            slot.ambiguous = False

        # 2) 새 자리에 보이는 물건. 아까 두 개였을 때의 '다른 쪽'은 기록하지 않는다
        others = [d for d in found if d is not here and not self._stranger(slot, d.box, now)]
        self._forget_strangers(slot, found, people, now)
        self._candidate(slot, others[0] if others else None, people, now)
        ready = slot.candidate and self._settled(slot.candidate, people, now)

        # 3) 기록된 자리가 비었는지
        events = []
        if item:
            hold = cfg.removed_hold if spot == "empty" else cfg.unsure_hold
            if item.missing is None or now - item.missing < hold:
                return []
            touched = spot == "empty" or self._touched(item.box, item.seen_at - 1, now)
            if item.verified and touched:
                when = min(item.missing, slot.candidate.first) if slot.candidate else item.missing
                when = max(when, item.seen_at)
                events.append(Event("picked", name, when, item.box))
                slot.gone, slot.item, slot.unclear = (when, item.box), None, False
            elif not ready:
                return []                       # 손댄 흔적이 없으면 집어 갔다고 단정하지 않는다
            else:
                slot.item, slot.unclear = None, True    # 꺼진 사이에 옮겨진 것

        # 4) 새 자리에 멈춰 있으면 기록한다
        if ready:
            events.append(self._place(name, slot, now))
        return events

    def _spot(self, item, here, people, now):
        """기록된 자리의 상태: visible / hidden(가려짐·움직임) / empty(놓기 전 모습) / open(안 보임)"""
        view = self.view
        moving = view.moved_since(item.box, now - 0.5)
        covered = any(self._covers(p, item.box) for p in people)
        patch = view.patch(item.box)
        if here:
            if not moving and not covered and now - item.patched_at > 2:
                item.patch, item.patched_at = patch, now
                item.empties = [e for e in item.empties if not same(e, patch)]
            result = "visible"
        elif moving:
            result = "hidden"
        elif same(patch, item.patch):
            result = "visible"                  # YOLO가 놓쳤을 뿐 그대로 있다
        elif any(same(patch, e) for e in item.empties):
            result = "empty"                    # 사람 상자 안이어도 빈 자리가 보인다
        else:
            result = "hidden" if covered else "open"

        if result == "visible":
            item.seen_at, item.missing, item.state, item.verified = now, None, "visible", True
        elif result == "hidden":
            item.missing, item.state = None, "hidden"
        else:
            item.missing = now if item.missing is None else item.missing
            sure = result == "empty" or now - item.missing >= self.cfg.unsure_hold
            item.state = "missing" if sure or not item.verified else "hidden"
        return result

    @staticmethod
    def _covers(person, box):
        return distance_to_box(center(box), person) == 0

    def _touched(self, box, since, now):
        """그 자리에 since 이후 사람이 가까이 왔거나 무언가 움직였는지."""
        reach = self.cfg.near_ratio * self.width
        return self.view.moved_since(box, since) or any(
            when >= since and distance_to_box(center(box), p) < reach for when, people in self.people for p in people)

    def _stranger(self, slot, box, now):
        for stranger in slot.strangers:
            if near(stranger[0], box, 0.4):
                stranger[1] = now
                return True
        return False

    def _forget_strangers(self, slot, found, people, now):
        for stranger in slot.strangers:
            if any(self._covers(p, stranger[0]) for p in people) or self.view.moved_since(stranger[0], now - 0.5):
                stranger[1] = now
        slot.strangers = [s for s in slot.strangers if now - s[1] < self.cfg.removed_hold]

    def _candidate(self, slot, det, people, now):
        cand = slot.candidate
        if det is None:
            if cand and now - cand.last > self.cfg.gap:
                slot.candidate = None
            return
        if cand is None or not near(cand.box, det.box, 0.2):
            cand = slot.candidate = Candidate(det.box, now, now, now, self.view.past_patches(det.box, now - 2))
        cand.last = now
        if self.view.moved_since(cand.box, now - 0.1):
            cand.rest = now                     # 아직 손이 닿아 있다

    def _settled(self, cand, people, now):
        # 사람 몸 앞에 있으면 손에 들고 있는 것일 수 있어 더 오래 지켜본다
        held = any(self._covers(p, cand.box) for p in people)
        return now - cand.rest >= (self.cfg.held_hold if held else self.cfg.place_hold)

    def _place(self, name, slot, now):
        cand, patch = slot.candidate, self.view.patch(slot.candidate.box)
        if slot.gone and not slot.unclear:
            when, box = slot.gone
            moved = cand.first - when <= self.cfg.move_window and not near(box, cand.box, 0.4)
            kind = "moved" if moved else "placed"
        else:
            # 켜기 전이나 YOLO가 놓친 동안부터 있던 물건은 '언제 놓았는지'를 지어내지 않는다
            already = cand.first - self.start < 3 or any(same(p, patch) for p in cand.past)
            touched = self._touched(cand.box, cand.first - 10, now)
            kind = "seen" if already or slot.unclear or not touched else "placed"
        slot.item = Item(cand.box, now, patch=patch, patched_at=now, state="visible",
                         empties=[p for p in cand.past if not same(p, patch)],
                         accompanied=now - self.people_seen < 10)
        slot.candidate = slot.gone = None
        slot.unclear = False
        return Event(kind, name, cand.first, cand.box)

    def _left_behind(self, now):
        """사람이 화면에서 나간 뒤에도 제자리에 있는 물건. 한 번 놓을 때마다 한 번만 알린다."""
        if not self.cfg.left_alert:             # 책상만 비추면 자리에 있어도 나간 것으로 본다
            return []
        events, away = [], now - self.people_seen
        for name, slot in self.slots.items():
            item = slot.item
            if item is None or slot.ambiguous or slot.dup_since is not None:
                continue
            if away == 0:
                item.accompanied = True
            elif (item.accompanied and not item.left and item.state == "visible" and item.seen_at == now
                    and away >= self.cfg.left_hold):
                item.left = True
                events.append(Event("left", name, self.people_seen, item.box))
        return events


def with_josa(word, with_final, without_final) -> str:
    """받침이 있으면 with_final, 없으면 without_final을 붙인다. 컵+이, 가위+가"""
    code = ord(word[-1]) - 0xAC00
    return word + (with_final if 0 <= code < 11172 and code % 28 else without_final)


def alert_text(events) -> str | None:
    """소리 내어 알릴 이벤트의 문장. 나머지 이벤트는 기록만 한다."""
    left = [KOREAN_NAMES[e.name] for e in events if e.kind == "left"]
    if left:
        return f"{with_josa(', '.join(left), '을', '를')} 두고 가셨어요."
    for event in events:
        if event.kind == "ambiguous":
            return f"{with_josa(KOREAN_NAMES[event.name], '이', '가')} 두 개 보여서 구별하기 어렵습니다."
    return None
