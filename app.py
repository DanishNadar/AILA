from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ollama_client import OllamaError, iter_ollama_chat_stream, pick_model, preload_model
from scenarios import get_scenario, list_scenarios, load_scenarios
from stt import STTError, WhisperTranscriber
from timing import Perf


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "2h")

LLM_READ_TIMEOUT_S = int(os.getenv("LLM_READ_TIMEOUT_S", "180"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "70"))

OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "1024"))
OLLAMA_NUM_THREAD = int(os.getenv("OLLAMA_NUM_THREAD", "0")) or (os.cpu_count() or 4)

OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.25"))
OLLAMA_TOP_P = float(os.getenv("OLLAMA_TOP_P", "0.80"))
OLLAMA_REPEAT_PENALTY = float(os.getenv("OLLAMA_REPEAT_PENALTY", "1.08"))

ENABLE_SERVER_WHISPER = os.getenv("ENABLE_SERVER_WHISPER", "0") == "1"
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "tiny.en")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "3"))
MAX_HISTORY_CHARS = int(os.getenv("MAX_HISTORY_CHARS", "500"))

BASE_SYSTEM_PROMPT = (
    "You are Jamie in a leadership practice conversation.\n"
    "Reply like a real coworker.\n"
    "Use 1-2 natural sentences, usually under 40 words total.\n"
    "No labels, bullets, notes, role tags, or stage directions.\n"
)

PHASES = [
    ("validate", "Acknowledge impact and ask one simple follow-up."),
    ("explore", "Give one concrete example and how it felt."),
    ("redesign", "Talk about inclusive process changes."),
    ("commit", "Discuss next steps and accountability."),
    ("close", "Wrap up and check for follow-through."),
]

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"

app = FastAPI(title="AILA Fluid Conversation")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def phase_for_turn(turn_index: int) -> str:
    if turn_index <= 1:
        return PHASES[0][0]
    if turn_index == 2:
        return PHASES[1][0]
    if turn_index == 3:
        return PHASES[2][0]
    if turn_index == 4:
        return PHASES[3][0]
    return PHASES[4][0]


def _json_line(event: str, **payload) -> bytes:
    return (json.dumps({"event": event, **payload}, ensure_ascii=False) + "\n").encode("utf-8")


def _extract_spoken_reply(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if not text:
        return ""
    text = re.sub(r"\b(TEAM MEMBER|COACH NOTES|NEXT PROMPT)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    if text and text[-1] not in ".!?\"”'":
        matches = re.findall(r".*?[.!?](?:[\"”']+)?(?=\s|$)", text)
        if matches:
            candidate = " ".join(m.strip() for m in matches).strip()
            if len(candidate.split()) >= 5:
                text = candidate
    return text.strip()


def _clean_history(history: List[Any], perf: Perf) -> List[Dict[str, str]]:
    cleaned: List[Dict[str, str]] = []
    for idx, m in enumerate(history or []):
        perf.mark("history_item_seen", idx=idx, type=type(m).__name__)
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            content = content.strip()
            if content:
                cleaned.append({"role": role, "content": content})
    cleaned = cleaned[-MAX_HISTORY_MESSAGES:]
    total_chars = sum(len(m["content"]) for m in cleaned)
    while cleaned and total_chars > MAX_HISTORY_CHARS:
        removed = cleaned.pop(0)
        total_chars -= len(removed["content"])
        perf.mark("history_trimmed", removed_role=removed["role"], removed_chars=len(removed["content"]))
    perf.mark("history_final", messages=len(cleaned), chars=total_chars)
    return cleaned


def build_system_prompt(scenario: dict, turn_index: int) -> str:
    phase = phase_for_turn(turn_index)
    phase_desc = dict(PHASES).get(phase, "")
    focus = scenario.get("focus", []) or []
    focus_text = ", ".join(str(x).strip() for x in focus[:3] if str(x).strip())
    compact = " | ".join(
        x for x in [
            scenario.get("premise", "").strip(),
            scenario.get("complication", "").strip(),
            f"Phase: {phase} - {phase_desc}".strip(),
            f"Focus: {focus_text}".strip() if focus_text else "",
        ] if x
    )
    return BASE_SYSTEM_PROMPT + compact


def get_transcriber() -> WhisperTranscriber:
    transcriber = getattr(app.state, "transcriber", None)
    if transcriber is not None:
        print("[AILA][stt] reusing existing Whisper transcriber", flush=True)
        return transcriber
    if not ENABLE_SERVER_WHISPER:
        print("[AILA][stt] server Whisper disabled", flush=True)
        raise STTError("Server Whisper is disabled. Use browser speech recognition for the fastest proof of concept, or run with ENABLE_SERVER_WHISPER=1.")
    print("[AILA][stt] lazy-creating Whisper transcriber", flush=True)
    transcriber = WhisperTranscriber(
        model_size=WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
    )
    app.state.transcriber = transcriber
    return transcriber


@app.on_event("startup")
def startup() -> None:
    print("[AILA][startup] loading scenarios", flush=True)
    load_scenarios()
    app.state.transcriber = None
    print(f"[AILA][startup] server_whisper_enabled={ENABLE_SERVER_WHISPER}", flush=True)
    perf = Perf(req_id="startup")
    model = pick_model(base_url=OLLAMA_BASE_URL, preferred=OLLAMA_MODEL, perf=perf)
    app.state.ollama_model = model
    print(f"[AILA][startup] selected_model={model} num_ctx={OLLAMA_NUM_CTX} num_thread={OLLAMA_NUM_THREAD} max_tokens={LLM_MAX_TOKENS}", flush=True)
    try:
        preload_model(
            base_url=OLLAMA_BASE_URL,
            model=model,
            keep_alive=OLLAMA_KEEP_ALIVE,
            num_ctx=OLLAMA_NUM_CTX,
            num_thread=OLLAMA_NUM_THREAD,
            timeout_s=60,
            perf=perf,
        )
        print("[AILA][startup] preload ok", flush=True)
    except Exception as e:
        print(f"[AILA][startup] preload failed: {e}", flush=True)


@app.get("/")
def index(request: Request):
    host = (request.headers.get("host") or "").lower()
    if host.startswith("0.0.0.0"):
        port = "8000"
        if ":" in host:
            port = host.split(":", 1)[1]
        return RedirectResponse(url=f"http://localhost:{port}/", status_code=307)
    p = STATIC_DIR / "index.html"
    if not p.exists():
        raise HTTPException(status_code=500, detail="static/index.html missing")
    return FileResponse(str(p))


@app.get("/api/scenarios")
def api_scenarios() -> Dict[str, Any]:
    return {
        "scenarios": list_scenarios(include_opening=True),
        "model": app.state.ollama_model,
        "defaults": {
            "MAX_AUDIO_SECONDS": int(os.getenv("MAX_AUDIO_SECONDS", "0")),
            "CHUNK_SECONDS": int(os.getenv("CHUNK_SECONDS", "0")),
            "OLLAMA_NUM_CTX": OLLAMA_NUM_CTX,
            "OLLAMA_NUM_THREAD": OLLAMA_NUM_THREAD,
            "LLM_MAX_TOKENS": LLM_MAX_TOKENS,
            "MAX_HISTORY_MESSAGES": MAX_HISTORY_MESSAGES,
            "MAX_HISTORY_CHARS": MAX_HISTORY_CHARS,
            "BROWSER_STT": True,
            "ENABLE_SERVER_WHISPER": ENABLE_SERVER_WHISPER,
        },
    }


def _prepare_request_context(scenario_id: str, history: List[Any], turn_index: int, perf: Perf) -> Tuple[dict, List[Dict[str, str]], str]:
    perf.mark("scenario_lookup_start", scenario_id=scenario_id, turn_index=turn_index)
    scenario = get_scenario(scenario_id)
    perf.mark("scenario_lookup_done", found=bool(scenario))
    cleaned_history = _clean_history(history, perf)
    system_prompt = build_system_prompt(scenario, turn_index)
    perf.mark("system_prompt_built", chars=len(system_prompt))
    return scenario, cleaned_history, system_prompt


def _llm_stream_events(
    *,
    req_id: str,
    perf: Perf,
    scenario: dict,
    cleaned_history: List[Dict[str, str]],
    system_prompt: str,
    transcript: str,
    mode: str,
):
    model = app.state.ollama_model
    perf.start("llm_total")
    perf.mark("llm_start", model=model, transcript_chars=len(transcript), mode=mode)
    accumulated_parts: List[str] = []
    stream, state = iter_ollama_chat_stream(
        base_url=OLLAMA_BASE_URL,
        model=model,
        system_prompt=system_prompt,
        history=cleaned_history,
        user_message=transcript,
        keep_alive=OLLAMA_KEEP_ALIVE,
        max_tokens=LLM_MAX_TOKENS,
        num_ctx=OLLAMA_NUM_CTX,
        num_thread=OLLAMA_NUM_THREAD,
        temperature=OLLAMA_TEMPERATURE,
        top_p=OLLAMA_TOP_P,
        repeat_penalty=OLLAMA_REPEAT_PENALTY,
        read_timeout_s=LLM_READ_TIMEOUT_S,
        perf=perf,
    )

    yield _json_line(
        "meta",
        scenario_id=scenario.get("scenario_id"),
        user_transcript=transcript,
        req_id=req_id,
        mode=mode,
        ollama_model=model,
    )

    try:
        for chunk in stream:
            accumulated_parts.append(chunk)
            yield _json_line("delta", text=chunk)
    except OllamaError as e:
        perf.mark("llm_error", error=str(e))
        yield _json_line("error", detail={"req_id": req_id, "error": "OllamaError", "message": str(e), "spans": perf.as_dict()})
        return
    finally:
        perf.stop("llm_total")

    ai_text = "".join(accumulated_parts).strip()
    spoken_ai_text = _extract_spoken_reply(ai_text) or ai_text
    total_ms = perf.stop("total_request")
    debug = {
        "req_id": req_id,
        "transcript_chars": len(transcript),
        "ollama_model": model,
        "llm_reason": state.get("reason"),
        "llm_partial": state.get("partial"),
        "llm_first_token_ms": state.get("first_token_ms"),
        "llm_chunk_count": state.get("chunk_count"),
        "stt_error": None,
        "total_ms": total_ms,
        "spans": perf.as_dict(),
    }
    perf.mark("request_complete", total_ms=total_ms, llm_reason=state.get("reason"))
    yield _json_line(
        "done",
        scenario_id=scenario.get("scenario_id"),
        user_transcript=transcript,
        ai_response=spoken_ai_text,
        raw_ai_response=ai_text,
        debug_info=debug,
    )


@app.post("/api/text-turn-stream")
async def api_text_turn_stream(request: Request):
    req_id = uuid.uuid4().hex[:8]
    perf = Perf(req_id=req_id)
    perf.start("total_request")
    perf.mark("http_request_received", path="/api/text-turn-stream")
    body = await request.json()
    perf.mark("json_body_received", keys="|".join(sorted(body.keys())))

    scenario_id = str(body.get("scenario_id") or "")
    turn_index = max(1, int(body.get("turn_index") or 1))
    user_text = str(body.get("user_text") or "").strip()
    history = body.get("history") or []
    if not user_text:
        total_ms = perf.stop("total_request")
        raise HTTPException(status_code=400, detail={"req_id": req_id, "error": "Empty transcript", "total_ms": total_ms, "spans": perf.as_dict()})

    scenario, cleaned_history, system_prompt = _prepare_request_context(scenario_id, history, turn_index, perf)
    return StreamingResponse(
        _llm_stream_events(req_id=req_id, perf=perf, scenario=scenario, cleaned_history=cleaned_history, system_prompt=system_prompt, transcript=user_text, mode="browser_stt"),
        media_type="application/x-ndjson",
    )


@app.post("/api/voice-turn-stream")
async def api_voice_turn_stream(
    audio: UploadFile = File(...),
    scenario_id: str = Form(...),
    history_json: str = Form("[]"),
    turn_index: int = Form(1),
):
    req_id = uuid.uuid4().hex[:8]
    perf = Perf(req_id=req_id)
    perf.start("total_request")
    perf.mark("http_request_received", path="/api/voice-turn-stream")

    try:
        history = json.loads(history_json) if history_json else []
    except json.JSONDecodeError:
        history = []
    scenario, cleaned_history, system_prompt = _prepare_request_context(scenario_id, history, max(1, int(turn_index)), perf)

    suffix = Path(audio.filename or "recording.webm").suffix or ".webm"
    tmp_path: str | None = None
    data = b""
    stt_err = None
    transcript = ""
    lang = None

    try:
        perf.start("read_upload")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            data = await audio.read()
            tmp.write(data)
        perf.stop("read_upload")
        perf.mark("upload_saved", bytes=len(data), filename=audio.filename, suffix=suffix, temp_path=tmp_path)

        transcriber: WhisperTranscriber = get_transcriber()
        perf.start("stt_total")
        try:
            transcript, lang = transcriber.transcribe(tmp_path, perf=perf)
        except STTError as e:
            stt_err = str(e)
        except Exception as e:
            stt_err = f"STT error: {type(e).__name__}: {e}"
        perf.stop("stt_total")
        perf.mark("stt_result", chars=len(transcript), lang=lang, stt_error=stt_err)

        transcript = (transcript or "").strip()
        if not transcript:
            total_ms = perf.stop("total_request")
            raise HTTPException(
                status_code=400,
                detail={"req_id": req_id, "error": "Empty transcript", "stt_error": stt_err, "total_ms": total_ms, "spans": perf.as_dict()},
            )

        response = StreamingResponse(
            _llm_stream_events(req_id=req_id, perf=perf, scenario=scenario, cleaned_history=cleaned_history, system_prompt=system_prompt, transcript=transcript, mode="server_whisper"),
            media_type="application/x-ndjson",
        )
        response.headers["X-AILA-Whisper-Language"] = lang or ""
        return response
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)
            perf.mark("temp_file_deleted", path=tmp_path)


@app.post("/api/voice-turn")
async def api_voice_turn(
    audio: UploadFile = File(...),
    scenario_id: str = Form(...),
    history_json: str = Form("[]"),
    turn_index: int = Form(1),
) -> JSONResponse:
    req_id = uuid.uuid4().hex[:8]
    perf = Perf(req_id=req_id)
    perf.start("total_request")
    perf.mark("http_request_received", path="/api/voice-turn")

    try:
        history = json.loads(history_json) if history_json else []
    except json.JSONDecodeError:
        history = []
    scenario, cleaned_history, system_prompt = _prepare_request_context(scenario_id, history, max(1, int(turn_index)), perf)

    suffix = Path(audio.filename or "recording.webm").suffix or ".webm"
    tmp_path: str | None = None
    data = b""
    stt_err = None
    transcript = ""
    lang = None

    try:
        perf.start("read_upload")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            data = await audio.read()
            tmp.write(data)
        perf.stop("read_upload")
        perf.mark("upload_saved", bytes=len(data), filename=audio.filename, suffix=suffix, temp_path=tmp_path)

        transcriber: WhisperTranscriber = get_transcriber()
        perf.start("stt_total")
        try:
            transcript, lang = transcriber.transcribe(tmp_path, perf=perf)
        except STTError as e:
            stt_err = str(e)
        except Exception as e:
            stt_err = f"STT error: {type(e).__name__}: {e}"
        perf.stop("stt_total")
        perf.mark("stt_result", chars=len(transcript), lang=lang, stt_error=stt_err)

        transcript = (transcript or "").strip()
        if not transcript:
            total_ms = perf.stop("total_request")
            raise HTTPException(
                status_code=400,
                detail={"req_id": req_id, "error": "Empty transcript", "stt_error": stt_err, "total_ms": total_ms, "spans": perf.as_dict()},
            )

        perf.start("llm_total")
        ai_parts: List[str] = []
        stream, state = iter_ollama_chat_stream(
            base_url=OLLAMA_BASE_URL,
            model=app.state.ollama_model,
            system_prompt=system_prompt,
            history=cleaned_history,
            user_message=transcript,
            keep_alive=OLLAMA_KEEP_ALIVE,
            max_tokens=LLM_MAX_TOKENS,
            num_ctx=OLLAMA_NUM_CTX,
            num_thread=OLLAMA_NUM_THREAD,
            temperature=OLLAMA_TEMPERATURE,
            top_p=OLLAMA_TOP_P,
            repeat_penalty=OLLAMA_REPEAT_PENALTY,
            read_timeout_s=LLM_READ_TIMEOUT_S,
            perf=perf,
        )
        try:
            for chunk in stream:
                ai_parts.append(chunk)
        finally:
            perf.stop("llm_total")
        ai_text = "".join(ai_parts).strip()
        spoken_ai_text = _extract_spoken_reply(ai_text) or ai_text
        total_ms = perf.stop("total_request")
        debug = {
            "req_id": req_id,
            "file_bytes": len(data),
            "whisper_language": lang,
            "transcript_chars": len(transcript),
            "ollama_model": app.state.ollama_model,
            "llm_reason": state.get("reason"),
            "llm_partial": state.get("partial"),
            "llm_first_token_ms": state.get("first_token_ms"),
            "llm_chunk_count": state.get("chunk_count"),
            "stt_error": stt_err,
            "total_ms": total_ms,
            "spans": perf.as_dict(),
        }
        perf.mark("request_complete", total_ms=total_ms)
        return JSONResponse(
            status_code=200,
            content={
                "scenario_id": scenario.get("scenario_id", scenario_id),
                "user_transcript": transcript,
                "ai_response": spoken_ai_text,
                "raw_ai_response": ai_text,
                "debug_info": debug,
            },
        )
    except OllamaError as e:
        raise HTTPException(status_code=502, detail={"req_id": req_id, "error": "OllamaError", "message": str(e), "spans": perf.as_dict()})
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)
            perf.mark("temp_file_deleted", path=tmp_path)
