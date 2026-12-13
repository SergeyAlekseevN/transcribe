#!/usr/bin/env python3
"""
Локальная расшифровка аудио и видео с временными метками и спикерами.

  ./transcribe --doctor
  ./transcribe --profiles --help
  ./transcribe --review
  ./transcribe --identify transcripts --dry-run
  ./transcribe meeting.mp4
  ./transcribe --name-speakers transcripts/meeting.json
  ./transcribe --name-speakers transcripts/meeting.json --speaker Анна --speaker Иван
  ./transcribe --batch zoom ~/Recordings/Zoom --dry-run
  ./transcribe --batch memos ~/Recordings/Memos --no-diarization

По умолчанию GigaAM распознаёт речь, Nemotron 3 определяет до 8 голосов.
Границы числа спикеров включают pyannote. Для его первой загрузки нужен HF_TOKEN.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import models
from batch import Recording, run_batch
from version import VERSION


# Цвет только когда stdout — реальный терминал. В pipe/файл уходит чистый текст.
if sys.stdout.isatty():
    _C_OK  = "\033[32m"
    _C_RUN = "\033[33m"
    _C_ERR = "\033[31m"
    _C_DIM = "\033[2m"
    _C_END = "\033[0m"
else:
    _C_OK = _C_RUN = _C_ERR = _C_DIM = _C_END = ""


def _ts() -> str:
    return time.strftime('%H:%M:%S')


def log(msg: str) -> None:
    print(f"{_C_DIM}[{_ts()}]{_C_END} {msg}", flush=True)


def run(msg: str) -> None:
    print(f"{_C_RUN}[..]{_C_END} {_C_DIM}{_ts()}{_C_END} {msg}", flush=True)


def ok(msg: str) -> None:
    print(f"{_C_OK}[ok]{_C_END} {_C_DIM}{_ts()}{_C_END} {msg}", flush=True)


def err(msg: str) -> None:
    print(f"{_C_ERR}[err]{_C_END} {msg}", file=sys.stderr, flush=True)


def _fmt_elapsed(seconds: float) -> str:
    secs = max(0, int(seconds))
    h, rest = divmod(secs, 3600)
    m, s = divmod(rest, 60)
    return f"{h}h {m}m {s}s" if h else f"{m}m {s}s"


class _Heartbeat:
    """Печатает 'прошло Nm Ns' каждые interval секунд, чтоб не казалось что процесс завис."""
    def __init__(self, label: str, interval: float = 60.0):
        self.label = label
        self.interval = interval
        self._stop = threading.Event()
        self._thread: "threading.Thread | None" = None
        self._start = 0.0

    def __enter__(self) -> "_Heartbeat":
        # monotonic — чтобы NTP-коррекция или сон ноута не давали отрицательный elapsed.
        self._start = time.monotonic()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            log(f"{self.label}: прошло {_fmt_elapsed(time.monotonic() - self._start)}")


class _AuthError(Exception):
    """Готовое пользовательское сообщение об ошибке HF-авторизации."""


def extract_audio(input_path: Path, output_path: Path) -> None:
    cmd = [
        "ffmpeg", "-nostdin", "-n", "-i", str(input_path),
        "-ac", "1", "-ar", "16000", "-vn",
        "-loglevel", "error",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def transcribe(audio_path: Path, model: str, language: str) -> dict:
    if model == models.GIGAAM:
        return models.gigaam_segments(audio_path, language)
    import mlx_whisper
    return mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=model,
        language=None if language == "auto" else language,
        word_timestamps=False,
        verbose=False,
    )


def diarize(audio_path: Path, diarizer, min_speakers, max_speakers) -> list:
    if diarizer == "nemotron":
        return models.nemotron_turns(audio_path)
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, HfHubHTTPError
    try:
        return models.speaker_turns(audio_path, min_speakers, max_speakers)
    except GatedRepoError as e:
        raise _AuthError(
            "HuggingFace вернул 403 — не принята лицензия pyannote.\n"
            "  Прими: https://huggingface.co/pyannote/speaker-diarization-community-1\n"
            "  (кнопка 'Agree and access repository' вверху страницы)"
        ) from e
    except RepositoryNotFoundError as e:
        if getattr(getattr(e, "response", None), "status_code", None) == 401:
            raise _AuthError("HuggingFace отклонил токен (401). Проверь HF_TOKEN.") from e
        raise _AuthError(
            "Модель pyannote/speaker-diarization-community-1 недоступна.\n"
            "  Чаще всего это значит что токен валиден, но лицензия не принята:\n"
            "  https://huggingface.co/pyannote/speaker-diarization-community-1"
        ) from e
    except HfHubHTTPError as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status == 401:
            raise _AuthError(
                "HuggingFace отклонил токен (401).\n"
                "  - Проверь наличие HF_TOKEN по инструкции в README, не выводя его значение.\n"
                "  - Создать новый (тип Read): https://huggingface.co/settings/tokens"
            ) from e
        raise


def speaker_at(s, e, turns):
    best, best_overlap = "UNKNOWN", 0.0
    for ds, de, spk in turns:
        overlap = min(e, de) - max(s, ds)
        if overlap > best_overlap:
            best, best_overlap = spk, overlap
    return best


def assign_speakers(segments: list, turns: list | None) -> list:
    out = []
    for seg in segments:
        s, e = seg["start"], seg["end"]
        speaker = speaker_at(s, e, turns) if turns is not None else None
        words = seg.get("words") or []
        # Split a long GigaAM phrase if the voice changes within it.
        chunks = []
        if turns and words:
            for word in words:
                label = speaker_at(word["start"], word["end"], turns)
                if label == "UNKNOWN":
                    label = chunks[-1]["speaker"] if chunks else speaker
                if chunks and chunks[-1]["speaker"] == label:
                    chunks[-1]["end"] = word["end"]
                    chunks[-1]["text"] += " " + word["text"].strip()
                else:
                    chunks.append(dict(word, speaker=label))
        if len(chunks) > 1:
            out.extend(chunks)
        else:
            out.append({"start": s, "end": e, "text": seg["text"].strip(),
                        "speaker": chunks[0]["speaker"] if chunks else speaker})
    return out


def fmt_srt_time(t: float) -> str:
    minutes, ms = divmod(round(t * 1000), 60_000)
    h, m = divmod(minutes, 60)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments: list, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(f"{fmt_srt_time(seg['start'])} --> {fmt_srt_time(seg['end'])}\n")
            label = f"[{seg['speaker']}] " if seg["speaker"] else ""
            f.write(f"{label}{seg['text']}\n\n")


def write_txt(segments: list, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        prev = None
        for seg in segments:
            if seg["speaker"] is None:
                f.write(seg["text"] + "\n")
                continue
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
    # Separate parsers prevent audio options from being silently ignored.
    try:
        if sys.argv[1:2] == ["--identify"]:
            from profiles import archive
            models.configure_cache()
            return archive.identify(sys.argv[2:], extract_audio, publish)
        if sys.argv[1:2] == ["--review"]:
            argparse.ArgumentParser(prog="transcribe --review", description="Подтвердить имена из очереди").parse_args(sys.argv[2:])
            from profiles import review
            return review.pending(publish)
        if sys.argv[1:2] == ["--profiles"]:
            from profiles import cli
            return cli.main(sys.argv[2:], extract_audio)
        if sys.argv[1:2] == ["--doctor"]:
            import doctor
            return doctor.main(sys.argv[2:])
        if sys.argv[1:2] == ["--name-speakers"]:
            import speaker_names
            return speaker_names.main(sys.argv[2:], publish)
        return audio_main()
    except (OSError, ValueError, sqlite3.Error, ImportError, subprocess.CalledProcessError, _AuthError, RuntimeError) as exc:
        err(str(exc))
        return 1
    except (EOFError, KeyboardInterrupt):
        err("Выполнение прервано.")
        return 130


def audio_main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"transcribe {VERSION}")
    p.add_argument("input", type=Path, help="Файл аудио или видео, для --batch укажи каталог")
    p.add_argument("-o", "--output-dir", type=Path, default=None,
                   help="Папка для одной записи. По умолчанию transcripts рядом с файлом")
    p.add_argument("-l", "--language", default="ru", help="Язык речи, по умолчанию ru. Для автоопределения укажи auto")
    model_choice = p.add_mutually_exclusive_group()
    model_choice.add_argument("--whisper", action="store_true", help="Использовать MLX Whisper large-v3-turbo")
    model_choice.add_argument("-m", "--model", help="Свой путь или идентификатор модели MLX Whisper")
    model_choice.add_argument("--precise", action="store_true", help="Использовать MLX Whisper large-v3")
    speakers = p.add_mutually_exclusive_group()
    speakers.add_argument("--diarizer", choices=("nemotron", "pyannote"),
                          help="Модель диаризации. По умолчанию nemotron, при указании числа спикеров pyannote")
    speakers.add_argument("--no-diarization", action="store_true", help="Только текст и время, без разделения спикеров")
    p.add_argument("--auto-name", action="store_true",
                   help="Запросить автоподпись. До независимой проверки точности потребуется подтверждение")
    p.add_argument("--no-profiles", action="store_true", help="Не искать совпадения с голосовыми профилями")
    p.add_argument("--min-speakers", type=int, help="Нижняя граница числа спикеров")
    p.add_argument("--max-speakers", type=int, help="Верхняя граница числа спикеров")
    p.add_argument("--keep-wav", action="store_true", help="Также сохранить подготовленный WAV")
    p.add_argument("--sequential", action="store_true",
                   help="Выполнять распознавание и диаризацию по очереди")
    p.add_argument("--batch", choices=("zoom", "memos"),
                   help="Один проход по папкам Zoom или Диктофона")
    p.add_argument("--dry-run", action="store_true", help="Показать очередь без записи и загрузки моделей")
    p.add_argument("--stable-age", type=int, help="Возраст готовой записи в секундах (по умолчанию 300)")
    args = p.parse_args()
    if args.auto_name and (args.no_profiles or args.no_diarization):
        p.error("--auto-name требует диаризации и профилей")
    if args.auto_name and not args.dry_run:
        from profiles import quality
        args.auto_name = quality.enabled(True)
    if args.batch and args.output_dir:
        p.error("-o доступен для отдельного файла")
    if not args.batch and (args.dry_run or args.stable_age is not None):
        p.error("--dry-run и --stable-age требуют --batch")
    if args.stable_age is None:
        args.stable_age = 300
    if args.stable_age < 0:
        p.error("--stable-age должен быть неотрицательным")
    has_bounds = args.min_speakers is not None or args.max_speakers is not None
    if args.no_diarization and has_bounds:
        p.error("Число спикеров неприменимо с --no-diarization")
    if args.diarizer == "nemotron" and has_bounds:
        p.error("Nemotron определяет число спикеров автоматически. Для границ укажи --diarizer pyannote.")
    if not args.no_diarization and not args.diarizer:
        args.diarizer = "pyannote" if has_bounds else "nemotron"
    if args.batch == "zoom" and args.diarizer == "pyannote" and not has_bounds:
        args.min_speakers, args.max_speakers = 2, 3
    if args.batch == "memos":
        args.sequential = True
    if any(n is not None and n < 1 for n in (args.min_speakers, args.max_speakers)):
        p.error("Количество спикеров должно быть положительным")
    if args.min_speakers and args.max_speakers and args.min_speakers > args.max_speakers:
        p.error("--min-speakers больше --max-speakers")
    if args.precise:
        args.model = models.PRECISE
    elif args.whisper:
        args.model = models.WHISPER
    elif not args.model:
        args.model = models.GIGAAM
    models.configure_cache()

    source = args.input.expanduser().resolve()
    if args.batch:
        return run_batch(source, args, process)
    if not source.is_file():
        raise FileNotFoundError(f"Файл не найден: {source}")
    # Keep the final path component intact for Recording.check_available.
    output = (args.output_dir or source.parent / "transcripts").expanduser().absolute()
    process(Recording(source, output, output), args)
    return 0


def process(item: Recording, args) -> None:
    item.check_available(args.keep_wav)
    hf_token = os.environ.get("HF_TOKEN")
    if args.diarizer == "pyannote" and not hf_token and not models.local_snapshot(models.PYANNOTE):
        raise _AuthError("HF_TOKEN не установлен. Создай токен: https://huggingface.co/settings/tokens")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg не найден. Поставь: brew install ffmpeg")

    before = item.fingerprint()
    item.output.mkdir(parents=True, exist_ok=True)
    # Use a private directory on the destination volume. Never reuse a user's WAV.
    with tempfile.TemporaryDirectory(dir=item.output, prefix=".transcribe-") as tmp:
        stage = Path(tmp)
        wav_path = stage / "audio.wav"
        run(f"извлекаю аудио → {item.source.name}")
        t_extract = time.monotonic()
        extract_audio(item.source, wav_path)
        ok(f"аудио готово за {_fmt_elapsed(time.monotonic()-t_extract)}")
        merged, turns = recognize(wav_path, args)
        data = {"segments": merged, "language": args.language, "model": args.model,
                "diarization": not args.no_diarization, "diarizer": args.diarizer,
                "source": before, "speakers": [args.min_speakers, args.max_speakers]}
        if args.keep_wav:
            data["wav_sha256"] = Recording(wav_path, stage, stage).fingerprint()["sha256"]
        publish(item, stage, data, before, args.keep_wav)
        if turns and not args.no_profiles and merged:
            try:
                from profiles import review, storage
                if storage.database().exists() and storage.preferences():
                    with storage.store() as db:
                        gallery = storage.gallery(db)
                    if gallery:
                        path = item.target(".json")
                        fingerprint = review.named_item(path).fingerprint()
                        review.suggest(path, data, fingerprint, wav_path, turns, gallery, publish, args.batch, args.auto_name)
            except (OSError, ValueError, RuntimeError, sqlite3.Error, ImportError, EOFError) as exc:
                err(f"Расшифровка сохранена. Имена пропущены: {exc}")

    speakers = sorted({s["speaker"] for s in merged if s["speaker"]})
    ok("готово" + (f". спикеры: {', '.join(speakers)}" if speakers else ""))


def publish(item, stage, data, before, keep_wav=False):
    write_srt(data["segments"], stage / "audio.srt")
    write_txt(data["segments"], stage / "audio.txt")
    with (stage / "audio.json").open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    if item.fingerprint() != before:
        raise RuntimeError("Исходный файл изменился во время обработки. Повтори запуск позже.")
    # link fails on collisions, including a simultaneous run. Roll back only our links.
    published = []
    try:
        for ext in item.extensions(keep_wav):
            src, dest = stage / ("audio" + ext), item.target(ext)
            os.link(src, dest)
            published.append((src, dest))
    except BaseException:
        for src, dest in published:
            if dest.exists() and dest.samefile(src):
                dest.unlink()
        raise
    log("вывод:\n  " + "\n  ".join(str(dest) for _, dest in published))


def recognize(wav_path, args):
    t0 = time.monotonic()
    if args.no_diarization:
        run(f"транскрибирую ({args.model})")
        with _Heartbeat("транскрипция"):
            return assign_speakers(transcribe(wav_path, args.model, args.language)["segments"], None), []
    if args.sequential:
        run(f"транскрибирую ({args.model})")
        with _Heartbeat("транскрипция"):
            whisper_result = transcribe(wav_path, args.model, args.language)
        ok(f"транскрипция готова за {_fmt_elapsed(time.monotonic()-t0)}")
        t1 = time.monotonic()
        run(f"определяю спикеров ({args.diarizer})")
        with _Heartbeat("диаризация"):
            diar_segments = diarize(wav_path, args.diarizer, args.min_speakers, args.max_speakers)
        ok(f"диаризация готова за {_fmt_elapsed(time.monotonic()-t1)}")
    else:
        run(f"распознаю речь ({args.model}) и параллельно определяю спикеров ({args.diarizer})")
        with _Heartbeat("работа"):
            with ThreadPoolExecutor(max_workers=2) as ex:
                tf = ex.submit(transcribe, wav_path, args.model, args.language)
                df = ex.submit(diarize, wav_path, args.diarizer, args.min_speakers, args.max_speakers)
                whisper_result = tf.result()
                diar_segments = df.result()
        ok(f"обе фазы готовы за {_fmt_elapsed(time.monotonic()-t0)}")

    run(f"склейка: {len(whisper_result['segments'])} текстовых сегментов × {len(diar_segments)} speaker-turns")
    return assign_speakers(whisper_result["segments"], diar_segments), diar_segments


if __name__ == "__main__":
    sys.exit(main())
