"""모든 설정값을 모아 둔 파일. 현장에 맞출 때는 여기만 고치면 된다."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).parent
COURSE = ROOT.parent                    # 수업 폴더. 모델은 여기 있는 것을 읽기만 한다
YOLO_DIR = COURSE / "src/models/YOLO"
GEMMA_MODEL = COURSE / "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
GEMMA_MMPROJ = COURSE / "src/models/Gemma4/mmproj-google_gemma-4-E2B-it-f16.gguf"
WHISPER_CLI = COURSE / "whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = COURSE / "whisper.cpp/models/ggml-base.bin"
PIPER_PYTHON = COURSE / ".piper_venv/bin/python"
PIPER_VOICE = COURSE / "src/models/Piper/ko_KR-kss-medium.onnx"

# 실습 2-J의 CSI 카메라 파이프라인. 끝의 appsink 설정은 늘 최신 프레임만 남긴다
CSI_PIPELINE = (
    "nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv flip-method={flip} ! video/x-raw, width={width}, height={height}, format=BGRx ! "
    "videoconvert ! video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! appsink drop=true max-buffers=1 sync=false"
)

# YOLO가 찾을 물체(COCO 클래스 이름)와 말할 때 쓸 한국어 이름
KOREAN_NAMES = {
    "person": "사람", "cell phone": "휴대폰", "cup": "컵", "bottle": "병", "book": "책",
    "scissors": "가위", "remote": "리모컨", "mouse": "마우스", "backpack": "배낭",
    "laptop": "노트북", "keyboard": "키보드", "tv": "모니터",      # 기억하지 않고 주변 설명에만 쓴다
}


@dataclass
class Config:
    # ---------- 카메라·화면 ----------
    source: str = "csi"             # csi, USB 카메라 번호, 영상 파일 경로, GStreamer 문자열
    width: int = 1280               # 작은 물건이 뭉개지지 않게 실습과 같은 1280x720
    height: int = 720
    flip: int = 0                   # 카메라가 거꾸로 달렸으면 2
    show_window: bool = True

    # ---------- YOLO ----------
    detect_model: str = "yolo11n_int8.engine"    # FP16 엔진에는 클래스 이름이 없어 INT8을 쓴다
    image_size: int = 640
    min_confidence: float = 0.25    # 기억할 물건. 0.5m에서 잰 값 (docs/measurements.md)
    other_confidence: float = 0.4   # 사람과 주변 물건. 헛것을 사람으로 보면 '두고 나감'을 놓친다

    # ---------- 물건 기억 ----------
    # 기억할 물건. 늘리려면 위 KOREAN_NAMES에 있는 영어 이름을 더한다
    # 바로 더할 수 있는 것: "book", "scissors", "remote", "mouse", "backpack"
    watched: tuple = ("cell phone", "cup", "bottle")
    place_hold: float = 1.5         # 새 자리에 이만큼(초) 멈춰 있으면 내려놓은 것
    held_hold: float = 4.0          # 사람 몸 앞이면 들고 있는 것일 수 있어 더 오래 본다
    removed_hold: float = 2.0       # 놓기 전의 빈 자리가 이만큼(초) 보이면 집어 간 것
    unsure_hold: float = 10.0       # 놓기 전 빈 자리의 모습과 다르면(가만히 있는 손 등) 이만큼(초) 기다린다
    move_window: float = 60.0       # 집어 간 뒤 이 시간(초) 안에 다른 자리에 놓으면 자리 옮김
    left_alert: bool = False        # '두고 나감'을 판정할지. 카메라에 사람 몸이 보일 때만 켠다 (True)
    left_hold: float = 5.0          # 사람이 이만큼(초) 화면에 없으면 나간 것
    near_ratio: float = 0.15        # 화면 너비의 15% 안에 있으면 '가까이'
    dup_hold: float = 1.0           # 같은 종류가 이만큼(초) 두 개로 보이면 알린다
    dup_clear: float = 2.0          # 다시 하나로 이만큼(초) 보여야 기록을 이어 간다
    gap: float = 0.7                # 탐지가 이 시간(초)까지 끊겨도 이어진 것으로 본다

    # ---------- Gemma (gemma_server.py) ----------
    gemma_url: str = "http://127.0.0.1:8080"
    gemma_timeout: float = 60.0
    gemma_image_width: int = 512
    history_turns: int = 2          # 기억할 이전 대화 수 (문맥 길이 2048 토큰에 맞춤)

    # ---------- 음성 ----------
    voice_mode: str = "key"         # key: 키를 눌러 녹음 시작·끝 / wake: "젬마야"라고 불러서 질문
    wake_words: tuple = ("젬마", "잼마", "제마", "재마", "겜마", "젤마", "gemma")
    awake_seconds: float = 8.0      # 답한 뒤 이 시간(초) 안에는 호출어 없이 이어서 질문 가능
    stt_threads: int = 4            # YOLO와 함께 돌 때는 6개보다 4개가 빠르고 고르다
    stt_audio_ctx: int = 512        # 앞 10초만 계산해 빨라진다 (1500이면 30초 전체)
    # 자주 나올 말을 미리 알려 주면 짧은 물건 이름을 덜 틀린다
    stt_prompt: str = ("휴대폰 어디 있어? 컵 어디 있어? 병 어디 있어? 책 어디 뒀어? "
                       "가위 어디 뒀어? 리모컨, 마우스, 배낭 어디 있어?")
    mic_device: str = "default"     # 번호 확인: arecord -l   예: "plughw:2,0"
    speaker_device: str = "default"
    min_level: float = 0.008        # 이보다 작은 소리는 말로 보지 않는다
    silence_end: float = 0.8        # 이만큼(초) 조용하면 말이 끝난 것으로 본다
    max_utterance: float = 9.5      # stt_audio_ctx가 볼 수 있는 10초보다 짧게

    # ---------- 기록 ----------
    log_dir: Path = ROOT / "logs"
