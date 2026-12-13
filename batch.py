"""One-pass discovery and completion checks. No model or scheduler imports."""

import json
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

    def target(self, suffix):
        return self.output / (self.source.stem + suffix)

    def fingerprint(self):
        stat = self.source.stat()
        return {"name": self.source.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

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
        if data.get("diarization", True) != (not args.no_diarization):
            return False
        if data.get("language") != args.language or data.get("model") != args.model:
            return False
        if "source" in data:
            return (data["source"] == self.fingerprint()
                    and data.get("speakers") == [args.min_speakers, args.max_speakers])
        # Older releases have no source fingerprint.
        return all(p.stat().st_mtime_ns >= self.source.stat().st_mtime_ns for p in paths)

    def record(self, status):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = self.log_dir / "transcribe.log"
        if self.log_dir.is_symlink() or log.is_symlink() or (log.exists() and not log.is_file()):
            raise ValueError(f"Неподходящий путь журнала: {log}")
        with log.open("a", encoding="utf-8") as f:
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
