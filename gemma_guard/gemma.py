"""Gemma 4 E2B와의 통신. 모델은 gemma_server.py가 따로 띄우고, 여기서는 HTTP로 묻고 답을 받는다."""
from __future__ import annotations

import base64
import json
import re

import cv2
import requests

from config import Config

SYSTEM = (
    "너는 책상을 보고 있는 음성 비서다. 한국어 존댓말로 한두 문장만 답한다. "
    "답은 그대로 소리 내어 읽히므로 기호, 목록, 이모지를 쓰지 않는다. "
    "사진에 보이는 것만 설명한다. 시각과 위치, 물건을 언제 어디에 두었는지는 절대 말하지 않는다. "
    "사진으로 알 수 없는 것은 모른다고 말한다."
)

NEIGHBOR_SCHEMA = {"type": "object", "properties": {"neighbor": {"type": "string"}}, "required": ["neighbor"]}


class GemmaError(RuntimeError):
    pass


def crop_around(frame, box, margin=0.6):
    """이벤트 위치 주변만 잘라 낸다. 사진이 작아도 대상이 크게 보이게 하기 위해서다."""
    if box is None:
        return frame
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = max((x2 - x1) * margin, 60), max((y2 - y1) * margin, 60)
    left, top = int(max(x1 - mx, 0)), int(max(y1 - my, 0))
    right, bottom = int(min(x2 + mx, width)), int(min(y2 + my, height))
    return frame[top:bottom, left:right]


def split_sentences(chunks):
    """조금씩 도착하는 글자를 모아 문장이 끝날 때마다 내보낸다. 첫 문장부터 바로 말할 수 있다."""
    buffer = ""
    for chunk in chunks:
        buffer += chunk
        while match := re.search(r"[.!?。](?=\s)|\n", buffer):
            sentence, buffer = buffer[:match.end()].strip(), buffer[match.end():]
            if sentence:
                yield sentence
    if buffer.strip():
        yield buffer.strip()


class Gemma:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.history = []           # [(질문, 답)]

    def alive(self) -> bool:
        try:
            return requests.get(f"{self.cfg.gemma_url}/health", timeout=2).status_code == 200
        except requests.RequestException:
            return False

    def _image(self, frame):
        height, width = frame.shape[:2]
        scale = min(self.cfg.gemma_image_width / max(width, height), 1.0)
        if scale < 1.0:
            frame = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise GemmaError("사진을 JPEG로 바꾸지 못했습니다")
        data = base64.b64encode(jpeg.tobytes()).decode()
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}

    def _post(self, messages, stream, **options):
        body = {"messages": messages, "stream": stream, "temperature": 0.3, **options}
        try:
            response = requests.post(f"{self.cfg.gemma_url}/v1/chat/completions", json=body,
                                     timeout=self.cfg.gemma_timeout, stream=stream)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            raise GemmaError(str(error)) from error

    def ask(self, question, frame, facts):
        """사용자 질문에 답한다. 문장이 완성될 때마다 하나씩 돌려준다."""
        messages = [{"role": "system", "content": SYSTEM}]
        for old_question, old_answer in self.history:
            messages += [{"role": "user", "content": old_question}, {"role": "assistant", "content": old_answer}]
        messages.append({"role": "user", "content": [
            self._image(frame), {"type": "text", "text": f"{facts}\n[질문] {question}"}]})

        answer = []
        for sentence in split_sentences(self._stream(self._post(messages, True, max_tokens=160))):
            answer.append(sentence)
            yield sentence
        if answer:
            self.history.append((question, " ".join(answer)))
            self.history = self.history[-self.cfg.history_turns:] if self.cfg.history_turns else []

    def _stream(self, response):
        try:
            for line in response.iter_lines():
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                choices = json.loads(line[6:]).get("choices")
                if choices and (text := choices[0]["delta"].get("content")):
                    yield text
        except (requests.RequestException, ValueError) as error:
            raise GemmaError(str(error)) from error

    def neighbor(self, name, frame, box, detected) -> str:
        """물건 바로 옆에 무엇이 있는지 이름만 묻는다. 시각과 위치는 묻지 않는다."""
        hint = f" 근처에서 찾은 물건: {detected}." if detected else ""
        messages = [{"role": "user", "content": [
            self._image(crop_around(frame, box, 1.5)),
            {"type": "text", "text": f"사진 가운데에 {name}이(가) 있다.{hint} {name} 말고, 바로 옆에 놓인 물건 하나의 이름을 "
                                     "neighbor에 한두 단어 한국어로 쓴다. 확실하지 않거나 없으면 '없음'이라고 쓴다."}]}]
        response = self._post(messages, False, max_tokens=40, response_format={
            "type": "json_object", "schema": NEIGHBOR_SCHEMA})
        try:
            return str(json.loads(response.json()["choices"][0]["message"]["content"])["neighbor"])
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise GemmaError(f"답의 형식이 잘못됨: {error}") from error
