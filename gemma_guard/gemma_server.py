"""Gemma 4 E2B를 별도 프로세스로 띄우는 작은 HTTP 서버.

실습 6-B와 같은 방식(llama-cpp-python + Gemma4ChatHandler)으로 모델을 올린다.
따로 띄우는 이유: Gemma가 답을 만드는 동안에도 카메라와 탐지가 멈추지 않는다.
"""
import argparse
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import llama_cpp.mtmd_cpp as mtmd
import numpy as np
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Gemma4ChatHandler

from config import GEMMA_MMPROJ, GEMMA_MODEL

ALLOWED = ("messages", "temperature", "max_tokens", "response_format", "stream")


def limit_image_tokens(count):
    """사진 한 장에 쓸 토큰 수를 정한다. 적을수록 빠르고, 많을수록 자세히 본다."""
    default = mtmd.mtmd_context_params_default

    def params():
        p = default()
        p.image_min_tokens = p.image_max_tokens = count
        return p
    mtmd.mtmd_context_params_default = params


def make_handler(llm):
    lock = threading.Lock()         # 모델은 한 번에 한 요청만 처리한다

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code, body):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._json(200 if self.path == "/health" else 404, {})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._json(404, {})
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                options = {k: body[k] for k in ALLOWED if k in body}
                with lock:
                    result = llm.create_chat_completion(**options)
                    if not options.get("stream"):
                        return self._json(200, result)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for chunk in result:
                        self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass                # 묻는 쪽이 먼저 끊었다
            except Exception as error:
                print(f"[서버] 처리 실패: {error}", flush=True)
                try:
                    self._json(500, {"error": str(error)})
                except OSError:
                    pass

        def log_message(self, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=32, help="실습과 같은 32. 키우면 빠르지만 메모리를 더 쓴다")
    parser.add_argument("--image-tokens", type=int, default=0, help="0이면 모델 기본값")
    parser.add_argument("--mmproj-cpu", action="store_true", help="사진 처리를 CPU에서 해 GPU 메모리를 아낀다")
    args = parser.parse_args()
    if args.image_tokens:
        limit_image_tokens(args.image_tokens)

    begin = time.perf_counter()
    llm = Llama(
        model_path=str(GEMMA_MODEL),
        chat_handler=Gemma4ChatHandler(clip_model_path=str(GEMMA_MMPROJ), verbose=False,
                                       use_gpu=not args.mmproj_cpu),
        n_gpu_layers=-1, n_ctx=args.ctx, n_batch=args.batch, n_ubatch=args.batch, verbose=False)
    # 첫 사진은 20초 넘게 걸리므로 빈 사진으로 미리 한 번 돌려 둔다
    ok, jpeg = cv2.imencode(".jpg", np.zeros((288, 512, 3), np.uint8))
    llm.create_chat_completion(max_tokens=1, messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
        {"type": "text", "text": "준비"}]}])
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(llm))   # 같은 기기에서만 접속
    print(f"[서버] 준비 완료 ({time.perf_counter() - begin:.1f}초), 포트 {args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
