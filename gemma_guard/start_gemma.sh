#!/usr/bin/env bash
# 수업에서 받은 Gemma 4 E2B를 .venv의 llama-cpp-python으로 띄운다.
# 뒤에 붙인 옵션은 gemma_server.py로 전달된다. 예: ./start_gemma.sh --image-tokens 70
set -euo pipefail
cd "$(dirname "$0")"
exec ../.venv/bin/python gemma_server.py "$@"
