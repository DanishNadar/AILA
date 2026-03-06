from __future__ import annotations

import json
import os
import time
from typing import Dict, Iterable, List, Optional, Tuple

import requests

from timing import Perf


class OllamaError(RuntimeError):
    pass


FAST_MODEL_CANDIDATES = [
    "qwen2.5:0.5b",
    "llama3.2:1b",
    "qwen2.5:1.5b",
    "phi3:mini",
    "gemma2:2b",
    "qwen2.5:3b",
    "llama3.2:3b",
]


def _candidate_models(preferred: str) -> List[str]:
    env_candidates = [m.strip() for m in os.getenv("OLLAMA_FAST_CANDIDATES", "").split(",") if m.strip()]
    ordered: List[str] = []
    for name in [preferred, *env_candidates, *FAST_MODEL_CANDIDATES]:
        if name and name not in ordered:
            ordered.append(name)
    return ordered


def get_tags(base_url: str, timeout_s: int = 2, perf: Optional[Perf] = None) -> List[dict]:
    url = base_url.rstrip("/") + "/api/tags"
    if perf:
        perf.mark("ollama_get_tags_request", url=url, timeout_s=timeout_s)
    r = requests.get(url, timeout=timeout_s)
    r.raise_for_status()
    data = r.json()
    models = data.get("models", []) if isinstance(data, dict) else []
    if perf:
        perf.mark("ollama_get_tags_done", count=len(models))
    return models


def pick_model(base_url: str, preferred: str, perf: Optional[Perf] = None) -> str:
    models = get_tags(base_url, perf=perf)
    installed_names = [m.get("name") for m in models if isinstance(m, dict) and isinstance(m.get("name"), str)]
    installed = set(installed_names)
    candidates = _candidate_models(preferred)
    if perf:
        perf.mark("ollama_pick_model_candidates", candidates="|".join(candidates), installed="|".join(installed_names))
    for c in candidates:
        if c in installed:
            if perf:
                perf.mark("ollama_pick_model_selected", model=c)
            return c
    if perf:
        perf.mark("ollama_pick_model_fallback", model=preferred)
    return preferred


def preload_model(
    base_url: str,
    model: str,
    keep_alive: str,
    num_ctx: int,
    num_thread: int,
    timeout_s: int = 60,
    perf: Optional[Perf] = None,
) -> None:
    url = base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": "Warm up."}, {"role": "user", "content": "ready"}],
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "num_predict": 8,
            "num_ctx": num_ctx,
            "num_thread": num_thread,
            "temperature": 0.2,
        },
    }
    if perf:
        perf.mark("ollama_preload_request", model=model, num_ctx=num_ctx, num_thread=num_thread)
    r = requests.post(url, json=payload, timeout=timeout_s)
    r.raise_for_status()
    if perf:
        perf.mark("ollama_preload_done", status=r.status_code)


def iter_ollama_chat_stream(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    history: List[Dict[str, str]],
    user_message: str,
    keep_alive: str,
    max_tokens: int,
    num_ctx: int,
    num_thread: int,
    temperature: float,
    top_p: float,
    repeat_penalty: float,
    read_timeout_s: int,
    perf: Optional[Perf] = None,
) -> Tuple[Iterable[str], Dict[str, Optional[int] | str | bool | int]]:
    url = base_url.rstrip("/") + "/api/chat"
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(history or [])
    messages.append({"role": "user", "content": user_message})

    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": keep_alive,
        "options": {
            "num_predict": max_tokens,
            "num_ctx": num_ctx,
            "num_thread": num_thread,
            "temperature": temperature,
            "top_p": top_p,
            "repeat_penalty": repeat_penalty,
        },
    }

    state: Dict[str, Optional[int] | str | bool | int] = {
        "partial": False,
        "reason": "unknown",
        "first_token_ms": None,
        "chunk_count": 0,
        "char_count": 0,
    }

    def _generator() -> Iterable[str]:
        start = time.time()
        if perf:
            perf.start("ollama_request_total")
            perf.mark(
                "ollama_request_payload",
                model=model,
                history_messages=len(history or []),
                system_chars=len(system_prompt),
                user_chars=len(user_message),
                max_tokens=max_tokens,
                num_ctx=num_ctx,
                num_thread=num_thread,
            )
        try:
            with requests.post(url, json=payload, stream=True, timeout=(3, read_timeout_s)) as resp:
                resp.raise_for_status()
                if perf:
                    perf.mark("ollama_http_connected", status=resp.status_code)
                for line in resp.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        if perf:
                            perf.mark("ollama_non_json_line", sample=str(line)[:120])
                        continue

                    msg = obj.get("message")
                    if isinstance(msg, dict):
                        chunk = msg.get("content") or ""
                        if chunk:
                            now = time.time()
                            state["chunk_count"] = int(state["chunk_count"] or 0) + 1
                            state["char_count"] = int(state["char_count"] or 0) + len(chunk)
                            if state["first_token_ms"] is None:
                                state["first_token_ms"] = int((now - start) * 1000)
                                if perf:
                                    perf.mark("ollama_first_token", ms=state["first_token_ms"])
                            if perf and int(state["chunk_count"] or 0) <= 8:
                                perf.mark("ollama_chunk", idx=state["chunk_count"], chars=len(chunk))
                            yield chunk

                    if obj.get("done") is True:
                        state["reason"] = obj.get("done_reason") or "done"
                        if perf:
                            perf.mark(
                                "ollama_done",
                                reason=state["reason"],
                                chunks=state["chunk_count"],
                                chars=state["char_count"],
                            )
                        break
        except requests.RequestException as e:
            state["reason"] = "request_exception"
            if perf:
                perf.mark("ollama_request_exception", error=str(e))
            raise OllamaError(str(e)) from e
        finally:
            if perf:
                perf.stop("ollama_request_total")
        if state["reason"] == "unknown":
            state["reason"] = "ended"

    return _generator(), state


def ollama_chat_full(**kwargs):
    stream, state = iter_ollama_chat_stream(**kwargs)
    parts: List[str] = []
    for chunk in stream:
        parts.append(chunk)
    text = "".join(parts).strip()
    if not text:
        raise OllamaError("Empty response from Ollama")
    return text, bool(state.get("partial")), str(state.get("reason")), state.get("first_token_ms")
