# Gemma Guard: 물건 기억 비서

책상 위 물건을 언제 어디에 두었는지 기억했다가, "내 휴대폰 어디 뒀어?"라고 물으면 음성으로 답합니다. Jetson Orin Nano 8GB 한 대에서 인터넷 없이 동작합니다.

## 왜 필요한가

물건을 어디 뒀는지 잊는 일은 누구나 겪지만, 기억력이 떨어진 분에게는 매일 생기는 불편입니다. 2026년 65세 이상은 전체 인구의 21.6%입니다[^1]. 65세 이상 치매 환자는 2026년 101만 명으로 전망되고, 경도인지장애는 2025년 298만 명으로 추산됩니다[^2]. 스스로 물건을 찾게 도우면 가족의 부담도 덜 수 있습니다.

의료 기기가 아니며, 실제 사용자에게 효과를 확인하지는 않았습니다.

**활용할 수 있는 곳:** 어르신 가정, 시각장애인 가정, 공구를 함께 쓰는 실험실과 작업장(공구는 추가 학습 필요)

[^1]: 국가데이터처 2026 고령자 통계, [KDI 경제정보센터](https://eiec.kdi.re.kr/policy/materialView.do?num=287674&pp=20)
[^2]: 보건복지부 2023년 치매역학조사 및 실태조사, [세계일보 2026-06-04](https://www.segye.com/newsView/20260604508236)

## 구조

- **YOLO11n(INT8) + ByteTrack**: 물건과 사람을 찾고 추적합니다. 추가 학습은 하지 않았습니다.
- **이벤트 판정(`events.py`)**: 내려놓음, 집어 감, 자리 옮김을 구분합니다. 두고 나감은 설정으로 켭니다.
- **SQLite 기록(`memory.py`)**: 시각과 위치를 저장합니다. 다시 켜도 남습니다.
- **Gemma 4 E2B(Q4_K_M)**: 사진을 보고 "노트북 옆" 같은 주변 설명을 만들고, 그 밖의 질문에 답합니다.
- **whisper.cpp(base, CPU) / Piper**: 음성 인식과 음성 합성입니다.

```
카메라 → YOLO 탐지·추적 → 이벤트 판정 → 기록(시각·위치)
                              └→ Gemma: 옆에 있는 물건 이름 → 기록에 덧붙임
키 → 녹음 → Whisper → 물건 질문이면 기록으로 바로 답변 → Piper → 스피커
                       그 밖의 질문이면 Gemma가 사진을 보고 답변
```

### 병목을 피하려고 나눈 것

- Gemma는 첫 문장에 약 1.5초가 걸려 별도 프로세스로 분리했습니다. 주변 설명은 물건을 놓았을 때 미리 만듭니다.
- 카메라와 YOLO는 음성이나 Gemma를 기다리지 않습니다.
- 질문에 답하는 동안 생긴 알림은 답이 끝난 뒤에 말합니다.
- **남은 대기:** Gemma는 한 번에 하나만 처리하고, 답은 음성 인식이 끝나야 나옵니다.

### 파일 구성

| 파일 | 하는 일 |
|---|---|
| `main.py` | 실행 파일. 카메라, 화면, 질문 처리 |
| `config.py` | 모든 설정 |
| `detector.py` | YOLO 탐지와 추적 |
| `events.py` | 이벤트 판정 |
| `memory.py` | 기록 저장과 답변 문장 |
| `gemma.py`, `gemma_server.py`, `start_gemma.sh` | Gemma에게 묻는 쪽, 모델을 띄우는 서버, 서버 실행 |
| `voice.py`, `tts_worker.py` | 녹음, 음성 인식, 말하기 / Piper를 계속 띄워 두는 프로그램 |
| `measure_objects.py`, `measure_quick.py`, `measure_latency.py` | 탐지율과 속도 측정 |
| `test_pipeline.py` | 자동 검사 |
| `docs/` | 측정 기록, 다음 할 일 |
| `export_models.py` | 초안에서 YOLO26을 변환하던 파일. 지금은 쓰지 않으며 실행되지 않음 |

## 설치

Jetson Orin Nano 8GB, JetPack 6(L4T R36.5.2), Python 3.10, CUDA 12.6에서 확인했습니다. 카메라는 IMX219(CSI)이고, 마이크와 스피커가 필요합니다. 아래는 수업에서 설치한 순서를 정리한 것이며, 빈 기기에서 처음부터 다시 해 보지는 않았습니다.

`gemma_guard`의 **상위 폴더**에 가상환경과 모델이 있어야 합니다. 경로는 `config.py` 맨 위에서 바꿀 수 있습니다.

```
vision-llm/                  ← 아래 명령은 모두 여기서 실행
├── gemma_guard/             ← 이 프로젝트
├── .venv/   .piper_venv/
├── whisper.cpp/
└── src/models/{YOLO,Gemma4,Piper}/
```

**1. 파이썬 환경** (OpenCV와 TensorRT는 JetPack에 있는 것을 씁니다)

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 --no-deps
pip install "sympy>=1.13.3" Pillow==10.4.0 "typing_extensions>=4.10.0,<5" "filelock>=3.16.1,<4" --no-deps
pip install "numpy==1.23.0" requests huggingface_hub
pip install --no-deps ultralytics==8.4.265
pip install --no-deps onnx==1.16.0 onnxruntime==1.23.2 onnxslim==0.1.95 ml_dtypes==0.5.4 coloredlogs==15.0.1 humanfriendly==10.0 protobuf==3.20.3

export PATH=/usr/local/cuda/bin:$PATH
CUDACXX=/usr/local/cuda/bin/nvcc CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc" \
pip install --no-cache-dir llama-cpp-python==0.3.38
```

**2. 모델**

| 모델 | 받는 곳 | 둘 곳 |
|---|---|---|
| YOLO11n | [Ultralytics](https://github.com/ultralytics/assets/releases). 받은 뒤 INT8로 변환 | `src/models/YOLO/yolo11n_int8.engine` |
| Gemma 4 E2B Q4_K_M, mmproj F16 (약 4.4GB) | [bartowski/google_gemma-4-E2B-it-GGUF](https://huggingface.co/bartowski/google_gemma-4-E2B-it-GGUF) | `src/models/Gemma4/` |
| Whisper base | whisper.cpp의 다운로드 스크립트 | `whisper.cpp/models/ggml-base.bin` |
| Piper `ko_KR-kss-medium` | `piper.download_voices` | `src/models/Piper/` |

```bash
# Gemma
python -c "from huggingface_hub import hf_hub_download as get
for name in ('google_gemma-4-E2B-it-Q4_K_M.gguf', 'mmproj-google_gemma-4-E2B-it-f16.gguf'):
    get('bartowski/google_gemma-4-E2B-it-GGUF', name, local_dir='src/models/Gemma4')"

# Whisper (CPU용)
sudo apt install -y cmake
git clone https://github.com/ggml-org/whisper.cpp.git
(cd whisper.cpp && cmake -B build-cpu && cmake --build build-cpu --target whisper-cli -j4 --config Release && sh ./models/download-ggml-model.sh base)

# Piper
python3 -m venv .piper_venv
.piper_venv/bin/pip install piper-tts==1.9.3
mkdir -p src/models/Piper
.piper_venv/bin/python -m piper.download_voices ko_KR-kss-medium --data-dir src/models/Piper
```

YOLO는 카메라로 찍은 보정용 사진(수업에서는 500장)과 그 목록 파일 `calibration.yaml`을 준비한 뒤 변환합니다. 결과로 나온 `yolo11n.engine`의 이름을 `yolo11n_int8.engine`으로 바꿉니다.

```python
from ultralytics import YOLO
YOLO("src/models/YOLO/yolo11n.pt").export(format="engine", imgsz=640, quantize=8, batch=1, device=0,
                                          data="src/datasets/calibration/calibration.yaml", nms=False)
```

## 실행

메모리가 빠듯하므로 VS Code와 브라우저는 닫아 둡니다.

```bash
cd ~/vision-llm/gemma_guard

# 터미널 1: "준비 완료"가 나올 때까지 약 1분
./start_gemma.sh

# 터미널 2
../.venv/bin/python main.py
```

| 화면 창에서 누르는 키 | 기능 |
|---|---|
| 스페이스 또는 `v` | 녹음 시작. 다시 누르면 끝 (최대 9.5초) |
| `q` | 종료 |

녹음 중에는 화면에 빨간 테두리와 "● 녹음 중"이 보입니다. 그동안 비서는 말을 멈춥니다.

```bash
../.venv/bin/python main.py --wake            # 키 대신 "젬마야"라고 불러서 질문
../.venv/bin/python main.py --no-audio        # 음성 대신 키보드로 질문
../.venv/bin/python main.py --no-window       # 창 없이 실행. 터미널의 Enter로 녹음
../.venv/bin/python main.py --source a.mp4    # 녹화 영상으로 시험
```

`config.py`의 `voice_mode`를 `"wake"`로 바꾸면 호출어 방식이 기본이 됩니다.

## 이벤트

| 이벤트 | 판정 (기본값) | 음성 |
|---|---|---|
| 내려놓음 | 새 자리에 1.5초 멈춰 있음. 사람 몸 앞이면 4초 | 없음 |
| 집어 감 | 놓기 전의 빈 자리 모습이 2초 보임 | 없음 |
| 자리 옮김 | 집어 간 뒤 60초 안에 다른 자리에 놓임 | 없음 |
| 두고 나감 (**기본 꺼짐**) | 물건은 있고 사람이 5초 동안 화면에 없음 | "휴대폰을 두고 가셨어요." |
| 처음 봄 | 언제 놓았는지 모르는 물건 (켜기 전부터 있던 것 등) | 없음 |

**가려진 것과 사라진 것:** 물건이 안 보이면 그 자리를 먼저 봅니다.

1. 그 자리가 움직이는 중이면 가려진 것으로 보고 기다립니다.
2. 물건이 있던 때와 모습이 같으면 YOLO가 놓친 것으로 보고 그대로 둡니다.
3. 놓기 전의 빈 자리와 모습이 같으면 2초 뒤 집어 간 것으로 기록합니다.
4. 사람 상자에 덮여 있으면 가려진 것으로 보고 기다립니다.
5. 어느 쪽도 아니면(가만히 있는 손 등) 10초를 기다리고, 손댄 흔적이 있을 때만 집어 간 것으로 기록합니다.

**두고 나감:** 기본으로 꺼져 있으며, 꺼져 있으면 알리지도 기록하지도 않습니다. 사람이 나갔는지는 YOLO가 사람을 찾는지로만 판단하므로, 카메라가 책상만 비추면 자리에 있어도 나간 것으로 봅니다. 실제 기록 11번 중 3번은 사람이 마지막으로 보인 때가 물건을 놓은 때보다 앞섰습니다. 사람 몸이 보이게 카메라를 둘 때만 `config.py`에서 `left_alert = True`로 켭니다. 기다리는 시간은 `left_hold`입니다.

**같은 종류가 두 개일 때:** 기록을 바꾸지 않고 "컵이 두 개 보여서 구별하기 어렵습니다."라고 알립니다.

## 답변 규칙

- 시각과 위치는 기록에서만 가져와 정해진 문장으로 말합니다. Gemma를 거치지 않습니다.
- Gemma의 말에 시각이나 위치가 섞이면 그 문장은 버립니다.
- 기록에 없는 물건은 모른다고 답합니다.
- 왼쪽, 앞쪽 같은 위치는 **카메라에서 본 방향**입니다. 화면 아래가 앞쪽입니다.

기록은 `logs/memory.db`에 있습니다. 사진과 영상은 파일로 남기지 않습니다. 녹음은 글자로 바꾸는 동안만 임시 파일로 두었다가 자동으로 지웁니다.

## 물건 고르기

```bash
../.venv/bin/python measure_objects.py              # 후보 8개 전부
../.venv/bin/python measure_objects.py cup mouse    # 일부만
../.venv/bin/python measure_quick.py                # 휴대폰·컵·물병만 화면을 보며 짧게
```

결과는 `logs/objects.csv`와 `logs/quick.csv`에 쌓입니다. 잘 잡히는 것만 `config.py`의 `watched`에 남깁니다.

지금은 휴대폰, 컵, 물병 세 개이고, **카메라에서 약 0.5m**에 놓는 것을 기준으로 맞췄습니다. 물건을 늘리려면 `watched`에 이름을 더합니다. 예: `("cell phone", "cup", "bottle", "book")`

## 검사

```bash
../.venv/bin/python test_pipeline.py
```

카메라와 모델 없이 도는 자동 검사입니다. 가상 화면으로 가려짐, 탐지 실패, 두 개 보임, 재시작을 확인합니다.

## 측정값 (2026-12-30, MAXN_SUPER, VS Code를 닫은 상태)

| 항목 | 값 |
|---|---|
| YOLO + 추적 | 프레임당 19ms |
| Gemma가 답하는 동안의 탐지 | 초당 약 27장 |
| 모두 켰을 때 남은 메모리 | 최소 약 1.6GB |
| Whisper | 다른 작업이 없을 때 약 1.4초, 카메라와 YOLO가 함께 돌면 약 1.9초 (2026-12-31) |
| 질문 끝 → 첫 음성, 합성 음성 파일 | 중앙값 2.38초 (10회, 물건 질문, 2026-12-31) |
| 질문 끝 → 첫 음성, 실제 사용 | 중앙값 약 5.5초 (18회, 4.5~24.2초, 2026-12-31) |
| 합성 음성 질문 16개의 물건 이름 인식 | 15개 (소음 없는 파일 입력) |

첫 음성까지의 시간은 `./start_gemma.sh`를 켠 뒤 `../.venv/bin/python measure_latency.py 이름표`로 다시 잴 수 있습니다.

속도와 탐지율은 [docs/measurements.md](docs/measurements.md), 진행 상황은 [docs/next_steps.md](docs/next_steps.md)에 있습니다.

실제 사용 수치는 `main.py`가 남긴 기록에서 뽑았고, Gemma가 답한 질문이 섞여 있을 수 있습니다. 합성 음성 파일보다 느린 원인은 아직 모릅니다.

**실제 카메라에서 확인한 것 (2026-12-31):** 내려놓음 11번, 집어 감 13번, 처음 봄 3번, 두고 나감 11번(끄기 전)이 기록됐습니다. 판정이 맞았는지는 하나씩 대조하지 않았습니다.

**아직 확인하지 못한 것:** 이벤트 판정의 정확도, 자리 옮김(실제 기록 없음), 사람이 마이크에 직접 말했을 때의 인식률.

## 한계

- 카메라를 고정해야 합니다. 움직이면 물건을 옮긴 것으로 볼 수 있습니다.
- 휴대폰을 컵, 물병과 함께 놓으면 잘 안 잡힙니다(0.5m에서 24%).
- 물건을 손에 든 채 가만히 있으면 내려놓은 것으로 볼 수 있습니다.
- 종류마다 하나만 기억하고, 같은 종류의 다른 물건과 구별하지 못합니다.
- 화면에서 작게 보이는 물건은 잘 놓칩니다.

## 이 방식의 장단점

| | 장점 | 한계 |
|---|---|---|
| **임베디드** | 보드 하나에 카메라, 마이크, 스피커를 직접 연결<br>필요한 모델만 골라 최적화<br>PC 없이 동작 | 부품 하나의 문제로 전체가 멈출 수 있음<br>메모리 8GB라 큰 모델이 어려움<br>전원과 발열 관리 필요 |
| **엣지 디바이스** | 영상과 목소리를 외부로 보내지 않음<br>통신 상태에 영향받지 않음<br>서버 사용료 없음 | 기기가 고장 나면 기록을 잃을 수 있음<br>직접 말하면 답까지 약 5.5초<br>기기마다 모델을 설치해야 함 |

## 만든 사람과 라이선스

김홍민. 코드는 Claude Code의 도움을 받아 작성했습니다.

이 폴더의 코드는 [AGPL-3.0](LICENSE)을 따릅니다. AGPL-3.0인 Ultralytics YOLO를 사용합니다. 내려받는 모델은 각자의 라이선스를 따르며, 이 저장소에 들어 있지 않습니다.
