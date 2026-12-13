"""Offline checks. Never call model loaders or download missing snapshots."""

import argparse
import os
import subprocess
from pathlib import Path

import models
from version import VERSION


def installation():
    root = Path(__file__).resolve().parent
    if (root / ".homebrew").is_file():
        kind = "Homebrew"
    elif (root / ".git/transcribe-managed").is_file():
        kind = "install.sh"
    else:
        kind = "рабочая копия"
    print(f"transcribe {VERSION} · {kind} · {root}")
    commands = {}
    for folder in os.get_exec_path():
        path = Path(folder) / "transcribe"
        if path.is_file() and os.access(path, os.X_OK):
            commands.setdefault(path.resolve(), str(path))
    if len(commands) > 1:
        print("Несколько команд в PATH, первой запускается " + next(iter(commands.values())))
        print("Проверь type -a transcribe")


PYTHON = Path(__file__).resolve().parent / ".venv/bin/python"
GIGAAM_IMPORTS = """
import torch, torchaudio, soundfile, omegaconf, hydra, sentencepiece
from transformers import AutoModel, PreTrainedModel
from transformers.utils import cached_file
"""
NEMOTRON_IMPORTS = """
from importlib.metadata import version
from mlx_audio.vad import load
if version('mlx-audio') != '0.6.10':
    raise RuntimeError('mlx-audio')
"""


def probe(label, command, hint):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", PYANNOTE_METRICS_ENABLED="0")
    env.pop("HF_TOKEN", None)
    try:
        subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=60, check=True)
    except subprocess.TimeoutExpired:
        print(f"[err] {label} – нет ответа за 60 с. {hint}")
        return False
    except (OSError, subprocess.CalledProcessError):
        print(f"[err] {label} – проверка не прошла. {hint}")
        return False
    print(f"[ok] {label}")
    return True


def environment(label, python, minimum, imports):
    check = f"import sys\nif sys.prefix == sys.base_prefix or sys.version_info < (3, {minimum}): sys.exit(1)\n"
    return probe(label, [python, "-I", "-B", "-c", check + imports],
                 f"Проверь Python 3.{minimum}+ и зависимости в {python.parent.parent}. Выполни ./setup.sh.")


def weights(repo):
    try:
        path = models.local_snapshot(repo)
        if path is None:
            hint = " Для первой загрузки нужен HF_TOKEN и доступ к pyannote." if repo == models.PYANNOTE else ""
            print(f"[err] {repo} – нет полного набора файлов. Запусти расшифровку с этой моделью при наличии сети.{hint}")
            return False
        if repo == models.NEMOTRON:
            models.verify_nemotron(path)
    except (OSError, RuntimeError) as exc:
        print(f"[err] {repo} – {exc}")
        return False
    print(f"[ok] {repo} – файлы на месте")
    return True


def main(argv):
    p = argparse.ArgumentParser(prog="transcribe --doctor", allow_abbrev=False,
                                description="Проверить готовность GigaAM к работе без сети. Без загрузки моделей.")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--diarizer", choices=("nemotron", "pyannote"), default="nemotron",
                       help="Разделение голосов (по умолчанию nemotron)")
    group.add_argument("--no-diarization", action="store_true", help="Проверить только распознавание речи")
    args = p.parse_args(argv)
    installation()
    models.configure_cache()
    print(f"Каталог моделей: {models.HUB}", flush=True)
    imports = GIGAAM_IMPORTS
    if not args.no_diarization and args.diarizer == "pyannote":
        imports += "from pyannote.audio import Pipeline\n"
    checks = [
        probe("FFmpeg", ["ffmpeg", "-version"], "Проверь PATH или выполни brew install ffmpeg."),
        environment("Основное окружение", PYTHON, 11, imports),
        weights(models.GIGAAM),
    ]
    if not args.no_diarization:
        if args.diarizer == "nemotron":
            checks.append(environment("Окружение Nemotron", models.NEMOTRON_PYTHON, 11, NEMOTRON_IMPORTS))
            checks.append(weights(models.NEMOTRON))
        else:
            checks.append(weights(models.PYANNOTE))
    if not args.no_diarization:
        from profiles import storage, embeddings
        import sqlite3
        try:
            if storage.database().exists():
                with storage.store() as db:
                    if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                        raise ValueError("Повреждена база голосов.")
                    entries = storage.gallery(db)
                    print(f"[ok] Профили – {len(entries)}, образцов – {sum(len(v) for _, v in entries.values())}")
                    if entries:
                        embeddings.weights()
                        print("[ok] Локальные веса WeSpeaker")
            else:
                print("Голосовые профили не настроены.")
        except (ValueError, OSError, sqlite3.Error) as exc:
            print(f"[!] Имена недоступны – {exc}. Можно использовать --no-profiles.")
    if not all(checks):
        print("Для работы без сети устрани ошибки выше.")
        return 1
    print("Окружение и локальные файлы для выбранного режима проверены. Распознавание не запускалось.")
    return 0
