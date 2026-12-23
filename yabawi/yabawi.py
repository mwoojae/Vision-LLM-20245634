"""사람 vs AI 야바위: 하얀 컵 3개, 초록 공 1개. 자세한 설명은 README.md 참고"""
import time
from collections import deque
from itertools import permutations

import cv2
import numpy as np

# ===== 설정: 환경에 따라 여기만 바꾸면 됩니다 =====
CAMERA = "csi"             # Jetson 리본 케이블 카메라: "csi", USB 카메라: 0
WHITE_MIN = 170            # 이 밝기(0~255) 이상만 하얀 컵으로 인식 (실행 중 w/s 키로 조절)
HOLD = 1.0                 # 컵을 고르려면 가리키고 있어야 하는 시간(초)

# 초록 공의 LAB 범위
ball_lower = np.array([30, 60, 90], dtype=np.uint8)
ball_upper = np.array([230, 115, 180], dtype=np.uint8)
# =================================================

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
font = cv2.FONT_HERSHEY_SIMPLEX

# 손 인식을 못 불러와도 숫자 키로 진행할 수 있게 함
try:
    import mediapipe as mp
    hands = mp.solutions.hands.Hands(max_num_hands=1,
                                     min_detection_confidence=0.6,
                                     min_tracking_confidence=0.5)
except (ImportError, AttributeError) as e:
    print("손 인식을 사용할 수 없어 숫자 키(1, 2, 3)로 진행합니다:", e)
    hands = None

white_min = WHITE_MIN
show_mask = False
trail = deque(maxlen=40)   # AI가 추적한 컵이 지나간 자리

state = "READY"            # READY -> SHUFFLE -> GUESS -> LIFT -> RESULT
cups = []                  # 컵 3개의 [x, y, 반지름]
filters = []               # 컵마다 하나씩 쓰는 칼만 필터
last_ball = None           # 공이 마지막으로 보인 위치
gone_time = 0              # 공이 마지막으로 보인 시각
seen = 0                   # 공이 연속으로 보인 프레임 수
ai = None                  # AI가 추적한 컵 번호
human = None               # 사람이 고른 컵 번호
answer = None              # 실제로 공이 나온 컵 번호
hover = None               # 지금 가리키는 컵 번호
hover_start = 0
ai_score = human_score = rounds = 0


def open_camera():
    if CAMERA != "csi":
        return cv2.VideoCapture(CAMERA)
    pipeline = (
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
        "nvvidconv ! video/x-raw, width=640, height=480, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink drop=true max-buffers=1"
    )
    return cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)


def find_blobs(mask, n, min_area, max_area):
    """마스크에서 물체를 큰 순서로 최대 n개 찾아 (x, y, 반지름)으로 돌려주기"""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours
                if min_area < cv2.contourArea(c) < max_area]
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:n]
    found = []
    for c in contours:
        (x, y), r = cv2.minEnclosingCircle(c)
        found.append((x, y, r))
    return found


def cup_mask(lab):
    """하얀색: 밝기(L)가 높고, 색(A, B)은 가운데 값 128 근처"""
    return cv2.inRange(lab, (white_min, 115, 110), (255, 138, 142))


def ball_mask(lab):
    """초록색: A 값이 작음. 밝기 대비를 높인 뒤 찾기"""
    lab = lab.copy()
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.inRange(lab, ball_lower, ball_upper)


def nearest_cup(px, py):
    """(px, py)에서 가장 가까운 컵 번호와 거리"""
    d = [np.hypot(c[0] - px, c[1] - py) for c in cups]
    i = int(np.argmin(d))
    return i, d[i]


def make_filter(x, y):
    """컵 하나를 추적할 칼만 필터. 상태는 [x, y, x속도, y속도], 측정값은 [x, y]"""
    kf = cv2.KalmanFilter(4, 2)
    # 다음 위치 = 지금 위치 + 속도. 속도는 조금씩 줄어든다고 가정(0.95)
    kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                    [0, 1, 0, 1],
                                    [0, 0, 0.95, 0],
                                    [0, 0, 0, 0.95]], dtype=np.float32)
    # 카메라로는 위치만 잴 수 있음
    kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
    # 예측이 틀릴 수 있는 정도: 손으로 섞으면 속도가 자주 바뀌므로 속도 쪽을 크게
    kf.processNoiseCov = np.diag([1, 1, 25, 25]).astype(np.float32)
    # 카메라로 잰 위치가 틀릴 수 있는 정도
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4
    kf.errorCovPost = np.eye(4, dtype=np.float32) * 10
    kf.statePost = np.array([[x], [y], [0], [0]], dtype=np.float32)
    return kf


def track(cups, filters, found):
    """칼만 필터로 컵 3개의 위치를 추적하고 번호를 유지하기"""
    # 예측: 컵마다 다음 위치 계산
    guess = [kf.predict()[:2, 0] for kf in filters]

    if len(found) < 3:     # 컵이 겹치거나 가려지면 예측 위치로 버티기
        for c, g in zip(cups, guess):
            c[0], c[1] = float(g[0]), float(g[1])
        return

    # 짝짓기: 예측 위치와의 거리 합이 가장 작은 조합 고르기
    best = min(permutations(found), key=lambda f: sum(
        np.hypot(f[i][0] - guess[i][0], f[i][1] - guess[i][1])
        for i in range(3)))

    # 보정: 예측 위치와 카메라로 잰 위치를 섞어 최종 위치 계산
    for c, kf, (x, y, r) in zip(cups, filters, best):
        fixed = kf.correct(np.array([[x], [y]], dtype=np.float32))
        c[:] = [float(fixed[0, 0]), float(fixed[1, 0]), r]


cap = open_camera()
if not cap.isOpened():
    raise SystemExit("카메라를 열 수 없습니다. README의 문제 해결을 확인하세요.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("카메라 영상이 끊겼습니다. README의 문제 해결을 확인하세요.")
        break
    frame = cv2.flip(cv2.resize(frame, (640, 480)), 1)

    # 1. 컵 찾기와 추적
    blur = cv2.GaussianBlur(frame, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    white = cup_mask(lab)
    found = find_blobs(white, 3, 1500, 60000)
    if state == "READY":
        if len(found) == 3:
            cups = [[x, y, r] for x, y, r in sorted(found)]
    elif state == "SHUFFLE":
        track(cups, filters, found)
        trail.append((int(cups[ai][0]), int(cups[ai][1])))

    # 2. 공 찾기
    balls = []
    if state in ("READY", "LIFT"):
        balls = find_blobs(ball_mask(lab), 1, 150, 20000)
    seen = seen + 1 if balls else 0
    if balls:
        bx, by, br = balls[0]
        cv2.circle(frame, (int(bx), int(by)), int(br), (0, 255, 255), 3)

    # 3. 공이 보이다가 컵에 덮여 1초간 안 보이면 그 컵을 정답으로 등록
    if state == "READY":
        if seen >= 5:
            last_ball, gone_time = (bx, by), time.time()
        elif last_ball and len(found) == 3 and time.time() - gone_time > HOLD:
            i, d = nearest_cup(*last_ball)
            if d < cups[i][2]:
                ai, state = i, "SHUFFLE"
                filters = [make_filter(c[0], c[1]) for c in cups]

    # 4. 사람의 선택: 검지 끝(8번 점)으로 컵을 1초 가리키기
    if state == "GUESS":
        now = None
        result = None
        if hands:
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if result and result.multi_hand_landmarks:
            p = result.multi_hand_landmarks[0].landmark[8]
            tip = (int(p.x * 640), int(p.y * 480))
            cv2.circle(frame, tip, 8, (255, 0, 255), -1)
            i, d = nearest_cup(*tip)
            if d < cups[i][2]:
                now = i
        if now != hover:
            hover, hover_start = now, time.time()
        if hover is not None and time.time() - hover_start > HOLD:
            human, state, hover, seen = hover, "LIFT", None, 0

    # 5. 컵을 들어 공이 나오면 채점
    if state == "LIFT" and seen >= 10:
        answer, _ = nearest_cup(bx, by)
        state = "RESULT"
        rounds += 1
        ai_score += int(ai == answer)
        human_score += int(human == answer)

    # 6. 화면 표시
    for i in range(1, len(trail)):
        cv2.line(frame, trail[i - 1], trail[i], (0, 255, 255), 2)
    order = sorted(range(len(cups)), key=lambda i: cups[i][0])  # 왼쪽부터 1, 2, 3
    for i, (x, y, r) in enumerate(cups):
        x, y, r = int(x), int(y), int(r)
        cv2.circle(frame, (x, y), r, (255, 100, 0), 2)
        if state == "GUESS":
            cv2.putText(frame, str(order.index(i) + 1), (x - 10, y + 10), font, 1.0, (255, 0, 0), 3)
        if i == ai:                        # AI가 추적 중인 컵: 노랑
            cv2.circle(frame, (x, y), r + 6, (0, 255, 255), 4)
            cv2.putText(frame, "AI", (x - 15, y - r - 12), font, 0.8, (0, 255, 255), 2)
        if i == human or i == hover:       # 사람이 고른 컵: 분홍
            cv2.circle(frame, (x, y), r - 6, (255, 0, 255), 4)
            cv2.putText(frame, "HUMAN", (x - 45, y + r + 28), font, 0.8, (255, 0, 255), 2)
        if state == "RESULT" and i == answer:
            cv2.putText(frame, "BALL", (x - 30, y + 8), font, 0.8, (0, 0, 255), 2)

    if state == "READY":
        if last_ball:
            text = "COVER THE BALL WITH A CUP"
        else:
            text = f"SHOW 3 CUPS ({len(found)}/3) AND BALL"
    elif state == "SHUFFLE":
        text = "SHUFFLE! THEN PRESS SPACE"
    elif state == "GUESS":
        text = "HUMAN: POINT AT A CUP (OR 1/2/3)"
    elif state == "LIFT":
        text = "LIFT THE CUPS!"
    elif ai == answer and human == answer:
        text = "BOTH CORRECT!"
    elif ai == answer:
        text = "AI WINS!"
    elif human == answer:
        text = "HUMAN WINS!"
    else:
        text = "BOTH WRONG!"
    cv2.putText(frame, text, (15, 40), font, 0.9, (0, 255, 255), 2)
    cv2.putText(frame, f"AI {ai_score}/{rounds}  HUMAN {human_score}/{rounds}",
                (15, 465), font, 0.8, (255, 100, 0), 2)
    if state == "SHUFFLE" and len(found) < 3:
        cv2.putText(frame, "CUPS HIDDEN!", (15, 75), font, 0.8, (0, 0, 255), 2)
    if show_mask:
        cv2.putText(white, f"WHITE_MIN = {white_min}  (w/s)", (15, 40), font, 0.9, 200, 2)
        cv2.imshow("mask", white)
    cv2.imshow("yabawi", frame)

    # 7. 키 입력
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" ") and state == "SHUFFLE" and len(found) == 3:
        state = "GUESS"
        trail.clear()
    if key in (ord("1"), ord("2"), ord("3")) and state == "GUESS":
        human, state, hover, seen = order[key - ord("1")], "LIFT", None, 0
    if key == ord("m"):                    # 컵 인식 화면 켜기/끄기
        show_mask = not show_mask
        if not show_mask:
            cv2.destroyWindow("mask")
    if key == ord("w"):
        white_min = min(white_min + 5, 250)
    if key == ord("s"):
        white_min = max(white_min - 5, 80)
    if key == ord("r"):                    # 다음 판 (점수는 유지)
        state, cups, last_ball, seen = "READY", [], None, 0
        ai = human = answer = hover = None
        trail.clear()

cap.release()
cv2.destroyAllWindows()
