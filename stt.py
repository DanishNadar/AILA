from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

from faster_whisper import WhisperModel

from timing import Perf


class STTError(RuntimeError):
    pass


def _run(cmd: List[str], timeout_s: int = 120, perf: Optional[Perf] = None, label: str = "subprocess") -> subprocess.CompletedProcess:
    if perf:
        perf.mark(f"{label}_exec", cmd=" ".join(cmd), timeout_s=timeout_s)
    return subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout_s)


def _ffmpeg_to_wav_16k_mono(input_path: str, out_wav_path: str, perf: Optional[Perf] = None) -> None:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", input_path,
        "-ac", "1",
        "-ar", "16000",
        out_wav_path,
    ]
    try:
        _run(cmd, timeout_s=120, perf=perf, label="ffmpeg_convert_cmd")
    except FileNotFoundError as e:
        raise STTError("ffmpeg not found. Install it: sudo pacman -S ffmpeg") from e
    except subprocess.CalledProcessError as e:
        raise STTError(f"ffmpeg failed: {e.stderr.decode(errors='ignore')[:240]}") from e


def _ffmpeg_trim_wav(input_wav: str, out_wav: str, seconds: int, perf: Optional[Perf] = None) -> None:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", input_wav, "-t", str(seconds), out_wav]
    _run(cmd, timeout_s=120, perf=perf, label="ffmpeg_trim_cmd")


def _ffmpeg_split_wav(input_wav: str, out_dir: str, chunk_s: int, perf: Optional[Perf] = None) -> List[str]:
    pattern = str(Path(out_dir) / "seg%03d.wav")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", input_wav,
        "-f", "segment",
        "-segment_time", str(chunk_s),
        "-c", "copy",
        pattern,
    ]
    _run(cmd, timeout_s=120, perf=perf, label="ffmpeg_split_cmd")
    return sorted(str(p) for p in Path(out_dir).glob("seg*.wav"))


class WhisperTranscriber:
    def __init__(self, model_size: str = "tiny.en", device: str = "cpu", compute_type: str = "int8"):
        cpu_threads = int(os.getenv("WHISPER_CPU_THREADS", "0")) or (os.cpu_count() or 4)
        num_workers = int(os.getenv("WHISPER_NUM_WORKERS", "2"))
        print(
            f"[AILA][startup] Whisper init model={model_size} device={device} compute_type={compute_type} cpu_threads={cpu_threads} num_workers={num_workers}",
            flush=True,
        )
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            num_workers=num_workers,
        )
        self.max_audio_seconds = int(os.getenv("MAX_AUDIO_SECONDS", "0"))
        self.chunk_seconds = int(os.getenv("CHUNK_SECONDS", "0"))

    def transcribe(self, audio_path: str, perf: Optional[Perf] = None) -> Tuple[str, Optional[str]]:
        p = Path(audio_path)
        if perf:
            perf.mark("stt_input_file", path=str(p), bytes=p.stat().st_size if p.exists() else -1)
        if not p.exists() or p.stat().st_size < 4096:
            return "", None

        wav_path = str(p.with_suffix(".wav"))
        if perf:
            perf.start("ffmpeg_convert")
        _ffmpeg_to_wav_16k_mono(str(p), wav_path, perf=perf)
        if perf:
            perf.stop("ffmpeg_convert")

        tmpdir = None
        try:
            if self.max_audio_seconds > 0:
                if perf:
                    perf.start("ffmpeg_trim")
                trimmed = str(Path(wav_path).with_name(Path(wav_path).stem + "_trim.wav"))
                _ffmpeg_trim_wav(wav_path, trimmed, self.max_audio_seconds, perf=perf)
                if perf:
                    perf.stop("ffmpeg_trim")
                Path(wav_path).unlink(missing_ok=True)
                wav_path = trimmed

            if self.chunk_seconds > 0:
                tmpdir = tempfile.mkdtemp(prefix="aila_stt_segments_")
                if perf:
                    perf.start("ffmpeg_split")
                segments_paths = _ffmpeg_split_wav(wav_path, tmpdir, self.chunk_seconds, perf=perf)
                if perf:
                    perf.stop("ffmpeg_split")
                if not segments_paths:
                    segments_paths = [wav_path]
            else:
                segments_paths = [wav_path]

            all_text: List[str] = []
            language: Optional[str] = None

            if perf:
                perf.start("whisper_total")
                perf.mark("whisper_segments", count=len(segments_paths))
            for idx, seg_path in enumerate(segments_paths):
                name = f"whisper_chunk_{idx}"
                if perf:
                    perf.start(name)
                    perf.mark("whisper_chunk_input", idx=idx, path=seg_path)
                segs, info = self.model.transcribe(
                    seg_path,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 250},
                    language="en",
                    beam_size=1,
                    best_of=1,
                )
                parts = []
                for s in segs:
                    t = (s.text or "").strip()
                    if t:
                        parts.append(t)
                chunk_text = " ".join(parts).strip()
                if chunk_text:
                    all_text.append(chunk_text)
                if language is None:
                    language = getattr(info, "language", None)
                if perf:
                    perf.mark("whisper_chunk_output", idx=idx, chars=len(chunk_text), language=language)
                    perf.stop(name)
            if perf:
                perf.stop("whisper_total")

            final_text = " ".join(all_text).strip()
            if perf:
                perf.mark("whisper_final_text", chars=len(final_text))
            return final_text, language
        finally:
            try:
                Path(wav_path).unlink(missing_ok=True)
            except Exception:
                pass
            if tmpdir:
                shutil.rmtree(tmpdir, ignore_errors=True)
