#!/usr/bin/env bash
# One-time setup for transcribe.py
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "-> installing ffmpeg via brew..."
  brew install ffmpeg
fi

# Find Python >=3.10 (pyannote.audio 4.x requires it).
# Default macOS Command Line Tools ships 3.9 which won't work.
PYTHON=""
for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    ver="$("$candidate" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || echo "0.0")"
    major="${ver%.*}"; minor="${ver#*.}"
    if [ "$major" -ge 3 ] && [ "$minor" -ge 10 ]; then
      PYTHON="$candidate"
      break
    fi
  fi
done

if [ -z "$PYTHON" ]; then
  echo "error: need Python >=3.10 (pyannote.audio 4.x requirement)" >&2
  echo "       install with: brew install python@3.12" >&2
  exit 1
fi
echo "-> using $PYTHON ($("$PYTHON" --version))"

if [ -L .venv ] || { [ -d .venv ] && [ ! -f .venv/pyvenv.cfg ]; }; then
  echo "Нужен отдельный каталог .venv в этом проекте. Существующий путь оставлен без изменений." >&2
  exit 1
fi
if [ -d .venv ]; then
  venv_ver="$(./.venv/bin/python -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || echo "0.0")"
  venv_major="${venv_ver%.*}"; venv_minor="${venv_ver#*.}"
  if [ "$venv_major" -lt 3 ] || [ "$venv_minor" -lt 10 ]; then
    echo "Python $venv_ver в .venv не подходит. Проверь окружение и перенеси его перед повторным запуском." >&2
    exit 1
  fi
fi

if [ ! -d .venv ]; then
  echo "-> creating venv..."
  "$PYTHON" -m venv .venv
fi

echo "-> installing Python deps (this can take a while)..."
./.venv/bin/pip install -U pip wheel
./.venv/bin/pip install -r requirements.txt

# Блок "Next steps" — только для ручной установки (cloned repo).
# При вызове из install.sh передаётся TRANSCRIBE_CALLED_BY_INSTALLER=1 и
# дальнейшие шаги (HF-токен, symlink, PATH) выполняет install.sh сам.
if [ -z "${TRANSCRIBE_CALLED_BY_INSTALLER:-}" ]; then
  cat <<'EOF'

----------------------------------------------------------------
Окружение готово. Для справки выполни ./transcribe --help
Для одной записи подойдёт ./transcribe ~/Downloads/note.m4a --no-diarization
Для первой загрузки моделей потребуется место в ~/Models/audio/transcribe.
Чтобы разделять спикеров, прими условия pyannote и задай HF_TOKEN по README.
https://huggingface.co/pyannote/speaker-diarization-community-1
----------------------------------------------------------------
EOF
fi
