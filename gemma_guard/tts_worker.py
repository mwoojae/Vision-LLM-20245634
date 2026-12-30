"""Piper를 계속 띄워 두는 작은 프로그램. .piper_venv의 파이썬으로 실행된다.

한 줄에 문장 하나를 받아서 '표본화율 바이트수' 한 줄과 16비트 음성을 돌려준다.
매번 새로 실행하면 모델을 읽는 데만 약 3초가 걸려서, 한 번만 읽고 계속 쓴다.
"""
import os
import sys

out = os.fdopen(os.dup(1), "wb")    # 라이브러리가 화면에 찍는 글이 음성에 섞이지 않게 분리
os.dup2(2, 1)

from piper import PiperVoice  # noqa: E402

voice = PiperVoice.load(sys.argv[1])
out.write(b"ready\n")
out.flush()
for line in sys.stdin:
    text = line.strip()
    try:
        audio = b"".join(chunk.audio_int16_bytes for chunk in voice.synthesize(text)) if text else b""
    except Exception as error:
        print(f"[Piper] {error}", file=sys.stderr)
        audio = b""
    out.write(f"{voice.config.sample_rate} {len(audio)}\n".encode() + audio)
    out.flush()
