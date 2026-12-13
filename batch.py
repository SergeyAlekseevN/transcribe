"""One-pass discovery and completion checks. No model or scheduler imports."""

import hashlib
import json
import os
import stat
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Recording:
    source: Path
    output: Path
    log_dir: Path
    result_suffix: str = ""

    def target(self, suffix):
        return self.output / (self.source.stem + self.result_suffix + suffix)

    def fingerprint(self):
        digest = hashlib.sha256()
        with self.source.open("rb") as audio:
            info = os.fstat(audio.fileno())
            for block in iter(lambda: audio.read(1024 * 1024), b""):
                digest.update(block)
        return {"name": self.source.name, "size": info.st_size, "mtime_ns": info.st_mtime_ns,
                "sha256": digest.hexdigest()}

    def extensions(self, keep_wav):
        # Publish the JSON completion record last.
        return ([".wav"] if keep_wav else []) + [".txt", ".srt", ".json"]

    def check_available(self, keep_wav):
        if self.output.is_symlink():
            raise ValueError(f"Папка результата является ссылкой: {self.output}")
        for ext in self.extensions(keep_wav):
            path = self.target(ext)
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Уже существует {path}. Выбери другой каталог через -o для одной записи.")

    def completed(self, args):
        if self.output.is_symlink() or self.log_dir.is_symlink():
            raise ValueError("Папка результатов или логов является ссылкой")
        paths = [self.target(ext) for ext in self.extensions(args.keep_wav)]
        if not all(p.is_file() and not p.is_symlink() for p in paths):
            return False
        data = json.loads(self.target(".json").read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
            return False
        if data["segments"] and any(not p.stat().st_size for p in paths):
            return False
        if data.get("diarization") != (not args.no_diarization):
            return False
        # All speaker labels from releases before --diarizer came from pyannote.
        legacy = "pyannote" if data["diarization"] else None
        if data.get("diarizer", legacy) != args.diarizer:
            return False
        if data.get("language") != args.language or data.get("model") != args.model:
            return False
        # Older outputs without a digest or speaker settings cannot prove a match.
        return (data.get("speakers") == [args.min_speakers, args.max_speakers]
                and data.get("source") == self.fingerprint())

    def check_log(self):
        log = self.log_dir / "transcribe.log"
        if self.log_dir.is_symlink():
            raise ValueError(f"Папка журнала является ссылкой: {self.log_dir}")
        try:
            info = log.lstat()
        except FileNotFoundError:
            return log
        self._validate_log(log, info)
        return log

    @staticmethod
    def _validate_log(log, info):
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Нужен обычный файл журнала без ссылок: {log}")

    def record(self, status):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = self.check_log()
        # Recheck the opened inode before writing, even if the path changed.
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
        directory = os.open(self.log_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open(log.name, flags, 0o600, dir_fd=directory)
        finally:
            os.close(directory)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            self._validate_log(log, os.fstat(f.fileno()))
            print(time.strftime("%Y-%m-%d %H:%M:%S"), repr(self.source.name), status, file=f)


def discover(root, mode, on_error):
    """Zoom: meeting/file. Memos: [date/]recording/audio/file."""
    def children(folder, matches):
        try:
            entries = sorted(folder.iterdir())
        except OSError as exc:
            on_error(folder, exc)
            return
        for entry in entries:
            try:
                # lstat keeps symlinks out and reports inaccessible entries.
                if matches(entry.lstat().st_mode):
                    yield entry
            except OSError as exc:
                on_error(entry, exc)

    def audio_files(folder):
        for entry in children(folder, stat.S_ISREG):
            if entry.suffix.lower() == ".m4a":
                yield entry

    for child in children(root, stat.S_ISDIR):
        if mode == "zoom":
            for src in audio_files(child):
                yield Recording(src, child / "transcripts", child / "transcripts")
            continue

        # Accept either a day directory or its parent.
        subdirs = list(children(child, stat.S_ISDIR))
        if child / "audio" in subdirs:
            folders = [child]
        else:
            folders = (p for p in subdirs if p / "audio" in children(p, stat.S_ISDIR))
        for folder in folders:
            for src in audio_files(folder / "audio"):
                yield Recording(src, folder / "transcript", folder / "logs")


def run_batch(root, args, process):
    if not root.is_dir():
        raise NotADirectoryError(f"Нет каталога: {root}")
    counts = dict(done=0, ready=0, skipped=0, deferred=0, errors=0)

    def scan_error(path, exc):
        counts["errors"] += 1
        print(f"Ошибка чтения: {path}: {exc.strerror or exc}", file=sys.stderr)

    for item in discover(root, args.batch, scan_error):
        started = False
        try:
            info = item.source.stat()
            if not info.st_size or time.time() - info.st_mtime < args.stable_age:
                counts["deferred"] += 1
                print(f"Отложено: {item.source}")
                continue
            if item.completed(args):
                counts["skipped"] += 1
                print(f"Уже готово: {item.source}")
                continue
            item.check_available(args.keep_wav)
            if args.dry_run:
                item.check_log()
                counts["ready"] += 1
                print(f"К обработке: {item.source} → {item.output}")
                continue
            item.record("Старт")
            started = True
            process(item, args)
            if not item.completed(args):
                raise RuntimeError("Не удалось подтвердить полный результат")
            item.record("Готово")
            counts["done"] += 1
        except Exception as exc:
            # Isolate one failed recording. Interrupts must still stop the scan.
            counts["errors"] += 1
            print(f"Ошибка: {item.source}: {exc}", file=sys.stderr)
            if started:
                try:
                    item.record("Ошибка: " + type(exc).__name__)
                except (OSError, ValueError) as log_error:
                    print(f"Ошибка журнала: {log_error}", file=sys.stderr)
    print("Обработано: {done}, к обработке: {ready}, пропущено: {skipped}, "
          "отложено: {deferred}, ошибок: {errors}".format(**counts))
    return int(bool(counts["errors"]))
