#!/usr/bin/env python3
"""
Fast local transcription + diarization for Mac (Apple Silicon).

Pipeline:
  1. ffmpeg: input -> 16kHz mono WAV
  2. Parallel: mlx-whisper (transcription) + pyannote (diarization)
  3. Merge segments by time overlap -> speaker-labeled output

Usage:
  transcribe.py path/to/zoom.mp4 [options]

Env:
  HF_TOKEN — HuggingFace token with access to pyannote/speaker-diarization-community-1
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


# Цвет только когда stdout — реальный терминал. В pipe/файл уходит чистый текст.
if sys.stdout.isatty():
    _C_OK   = "\033[32m"
    _C_RUN  = "\033[33m"
    _C_WARN = "\033[33m"
    _C_ERR  = "\033[31m"
    _C_DIM  = "\033[2m"
    _C_END  = "\033[0m"
else:
    _C_OK = _C_RUN = _C_WARN = _C_ERR = _C_DIM = _C_END = ""


def _ts() -> str:
    return time.strftime('%H:%M:%S')


def log(msg: str) -> None:
    print(f"{_C_DIM}[{_ts()}]{_C_END} {msg}", flush=True)


def run(msg: str) -> None:
    print(f"{_C_RUN}[..]{_C_END} {_C_DIM}{_ts()}{_C_END} {msg}", flush=True)


def ok(msg: str) -> None:
    print(f"{_C_OK}[ok]{_C_END} {_C_DIM}{_ts()}{_C_END} {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"{_C_WARN}[warn]{_C_END} {_C_DIM}{_ts()}{_C_END} {msg}", flush=True)


def err(msg: str) -> None:
    print(f"{_C_ERR}[err]{_C_END} {msg}", file=sys.stderr, flush=True)


def _fmt_elapsed(seconds: float) -> str:
    secs = int(seconds)
    h, rest = divmod(secs, 3600)
    m, s = divmod(rest, 60)
    return f"{h}h {m}m {s}s" if h else f"{m}m {s}s"


class _Heartbeat:
    """Печатает 'ещё работает, прошло Nm Ns' каждые interval секунд.

    Нужен чтобы пользователь не думал что процесс завис на 15-минутной диаризации.
    Daemon-поток: умрёт вместе с интерпретатором, join с timeout на выходе.
    """
    def __init__(self, label: str, interval: float = 60.0):
        self.label = label
        self.interval = interval
        self._stop = threading.Event()
        self._thread: "threading.Thread | None" = None
        self._start = 0.0

    def __enter__(self) -> "_Heartbeat":
        self._start = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            log(f"{_C_DIM}{self.label}: прошло {_fmt_elapsed(time.time() - self._start)}{_C_END}")


class _AuthError(Exception):
    """Готовое пользовательское сообщение об ошибке HF-авторизации."""


def extract_audio(input_path: Path, output_path: Path) -> None:
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-ac", "1", "-ar", "16000", "-vn",
        "-loglevel", "error",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def transcribe(audio_path: Path, model: str, language: str) -> dict:
    import mlx_whisper
    return mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=model,
        language=language,
        word_timestamps=False,
        verbose=False,
    )


def diarize(audio_path: Path, hf_token: str, min_speakers, max_speakers) -> list:
    from pyannote.audio import Pipeline
    import torch

    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1",
            token=hf_token,
        )
    except Exception as e:
        # Перевод scary HF-tracebacks на человеческий. Не-dev пользователю
        # нужно знать что починить, а не смотреть стену из 30 строк traceback.
        msg = str(e).lower()
        if "401" in msg or "unauthorized" in msg or ("invalid" in msg and "token" in msg):
            raise _AuthError(
                "HuggingFace отклонил токен (401).\n"
                "  - Проверь что токен на месте: cat ~/.transcribe/.env\n"
                "  - Если запускаешь руками: echo $HF_TOKEN\n"
                "  - Создать новый (тип Read): https://huggingface.co/settings/tokens"
            ) from e
        if "403" in msg or "gated" in msg or "forbidden" in msg or "agree" in msg:
            raise _AuthError(
                "HuggingFace вернул 403 — скорее всего не принята лицензия pyannote.\n"
                "  Прими: https://huggingface.co/pyannote/speaker-diarization-community-1\n"
                "  (кнопка 'Agree and access repository' вверху страницы)"
            ) from e
        if "404" in msg or "not found" in msg or "repository" in msg:
            raise _AuthError(
                "Модель pyannote/speaker-diarization-community-1 недоступна.\n"
                "  Чаще всего это значит что токен валиден, но лицензия не принята:\n"
                "  https://huggingface.co/pyannote/speaker-diarization-community-1"
            ) from e
        raise
    if torch.backends.mps.is_available():
        pipeline.to(torch.device("mps"))

    kwargs = {}
    if min_speakers is not None:
        kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        kwargs["max_speakers"] = max_speakers

    diarization = pipeline(str(audio_path), **kwargs)
    annotation = getattr(diarization, "speaker_diarization", diarization)
    return [(turn.start, turn.end, spk)
            for turn, _, spk in annotation.itertracks(yield_label=True)]


def assign_speakers(whisper_segments: list, diar_segments: list) -> list:
    out = []
    for seg in whisper_segments:
        s, e = seg["start"], seg["end"]
        best, best_overlap = "UNKNOWN", 0.0
        for ds, de, spk in diar_segments:
            overlap = max(0.0, min(e, de) - max(s, ds))
            if overlap > best_overlap:
                best, best_overlap = spk, overlap
        out.append({
            "start": s, "end": e,
            "text": seg["text"].strip(),
            "speaker": best,
        })
    return out


def fmt_srt_time(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def write_srt(segments: list, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(f"{fmt_srt_time(seg['start'])} --> {fmt_srt_time(seg['end'])}\n")
            f.write(f"[{seg['speaker']}] {seg['text']}\n\n")


def write_txt(segments: list, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        prev = None
        for seg in segments:
            if seg["speaker"] != prev:
                if prev is not None:
                    f.write("\n\n")
                mm = int(seg["start"] // 60)
                ss = int(seg["start"] % 60)
                f.write(f"[{mm:02d}:{ss:02d}] {seg['speaker']}:\n")
                prev = seg["speaker"]
            f.write(f"{seg['text']} ")
        f.write("\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="Audio or video file (.mp4, .m4a, .wav, ...)")
    p.add_argument("-o", "--output-dir", type=Path, default=None,
                   help="Where to save outputs (default: <input_dir>/transcripts)")
    p.add_argument("-l", "--language", default="ru")
    p.add_argument("-m", "--model", default="mlx-community/whisper-large-v3-turbo",
                   help="mlx-whisper model (default: large-v3-turbo)")
    p.add_argument("--precise", action="store_true",
                   help="Use large-v3 instead of turbo (slower, marginally better)")
    p.add_argument("--min-speakers", type=int)
    p.add_argument("--max-speakers", type=int)
    p.add_argument("--keep-wav", action="store_true", help="Don't delete intermediate WAV")
    p.add_argument("--sequential", action="store_true",
                   help="Run transcription and diarization one after another (safer if RAM is tight)")
    args = p.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        err("HF_TOKEN не установлен. Создай токен: https://huggingface.co/settings/tokens")
        return 1

    if shutil.which("ffmpeg") is None:
        err("ffmpeg не найден. Поставь: brew install ffmpeg")
        return 1

    input_path = args.input.resolve()
    if not input_path.exists():
        err(f"файл не найден: {input_path}")
        return 1

    if args.precise:
        args.model = "mlx-community/whisper-large-v3-mlx"

    output_dir = (args.output_dir or input_path.parent / "transcripts").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base = input_path.stem

    wav_path = output_dir / f"{base}.wav"
    if not wav_path.exists() or wav_path.stat().st_size == 0:
        run(f"извлекаю аудио → {wav_path.name}")
        extract_audio(input_path, wav_path)
    else:
        ok(f"переиспользую существующий WAV: {wav_path.name}")

    t0 = time.time()
    try:
        if args.sequential:
            run(f"транскрибирую ({args.model}) ~ 5-7 мин для часового звонка")
            with _Heartbeat("транскрипция"):
                whisper_result = transcribe(wav_path, args.model, args.language)
            ok(f"транскрипция готова за {_fmt_elapsed(time.time()-t0)}")
            t1 = time.time()
            run("диаризую (определяю спикеров) ~ 12-18 мин для часового звонка")
            with _Heartbeat("диаризация"):
                diar_segments = diarize(wav_path, hf_token, args.min_speakers, args.max_speakers)
            ok(f"диаризация готова за {_fmt_elapsed(time.time()-t1)}")
        else:
            run(f"транскрибирую ({args.model}) + диаризую параллельно ~ 15-20 мин для часового звонка")
            with _Heartbeat("работа"):
                with ThreadPoolExecutor(max_workers=2) as ex:
                    tf = ex.submit(transcribe, wav_path, args.model, args.language)
                    df = ex.submit(diarize, wav_path, hf_token, args.min_speakers, args.max_speakers)
                    whisper_result = tf.result()
                    diar_segments = df.result()
            ok(f"обе фазы готовы за {_fmt_elapsed(time.time()-t0)}")
    except _AuthError as e:
        # ThreadPoolExecutor оборачивает исключения, но из-за `from e`
        # сообщение остаётся читаемым. Печатаем human-readable текст и выходим.
        err(str(e))
        return 1

    run(f"склейка: {len(whisper_result['segments'])} текстовых сегментов × {len(diar_segments)} speaker-turns")
    merged = assign_speakers(whisper_result["segments"], diar_segments)

    srt_path = output_dir / f"{base}.srt"
    txt_path = output_dir / f"{base}.txt"
    json_path = output_dir / f"{base}.json"
    write_srt(merged, srt_path)
    write_txt(merged, txt_path)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"segments": merged, "language": args.language, "model": args.model},
                  f, ensure_ascii=False, indent=2)

    if not args.keep_wav:
        wav_path.unlink(missing_ok=True)

    speakers = sorted({s["speaker"] for s in merged})
    ok(f"готово. спикеры: {', '.join(speakers)}")
    log(f"вывод:\n  {txt_path}\n  {srt_path}\n  {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
