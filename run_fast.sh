#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8000}"
export ENABLE_SERVER_WHISPER="${ENABLE_SERVER_WHISPER:-0}"
export OLLAMA_NUM_THREAD="${OLLAMA_NUM_THREAD:-$(nproc)}"
export OLLAMA_NUM_CTX="${OLLAMA_NUM_CTX:-1024}"
export LLM_MAX_TOKENS="${LLM_MAX_TOKENS:-70}"
export MAX_HISTORY_MESSAGES="${MAX_HISTORY_MESSAGES:-3}"
export MAX_HISTORY_CHARS="${MAX_HISTORY_CHARS:-500}"
export OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:0.5b}"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-2h}"
export OLLAMA_TEMPERATURE="${OLLAMA_TEMPERATURE:-0.25}"
export OLLAMA_TOP_P="${OLLAMA_TOP_P:-0.80}"
export OLLAMA_REPEAT_PENALTY="${OLLAMA_REPEAT_PENALTY:-1.05}"

printf "[AILA][run] PORT=%s\n" "$PORT"
printf "[AILA][run] ENABLE_SERVER_WHISPER=%s\n" "$ENABLE_SERVER_WHISPER"
printf "[AILA][run] OLLAMA_MODEL=%s\n" "$OLLAMA_MODEL"
printf "[AILA][run] OLLAMA_NUM_CTX=%s\n" "$OLLAMA_NUM_CTX"
printf "[AILA][run] LLM_MAX_TOKENS=%s\n" "$LLM_MAX_TOKENS"

RELOAD="${RELOAD:-0}"
printf "[AILA][run] RELOAD=%s\n" "$RELOAD"
if [[ "$RELOAD" == "1" ]]; then
  python -m uvicorn app:app --reload --host 0.0.0.0 --port "$PORT"
else
  python -m uvicorn app:app --host 0.0.0.0 --port "$PORT"
fi
