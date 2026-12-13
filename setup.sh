#!/usr/bin/env bash
# One-time setup for transcribe.py
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "-> installing ffmpeg via brew..."
  brew install ffmpeg
fi

# mlx-audio needs Python 3.11 or newer.
PYTHON=""
for candidate in python3.13 python3.12 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    ver="$("$candidate" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || echo "0.0")"
    major="${ver%.*}"; minor="${ver#*.}"
    if [ "$major" -ge 3 ] && [ "$minor" -ge 11 ]; then
      PYTHON="$candidate"
      break
    fi
  fi
done

if [ -z "$PYTHON" ]; then
  echo "error: need Python >=3.11 (mlx-audio)" >&2
  echo "       install with: brew install python@3.12" >&2
  exit 1
fi
echo "-> using $PYTHON ($("$PYTHON" --version))"

check_environment() {
  local dir="$1" minimum="$2" venv_ver venv_major venv_minor
  if [ -L "$dir" ] || { [ -e "$dir" ] && [ ! -f "$dir/pyvenv.cfg" ]; }; then
    echo "Нужно отдельное окружение $dir. Существующий путь оставлен без изменений." >&2
    exit 1
  fi
  if [ ! -d "$dir" ]; then return 0; fi
  venv_ver="$("$dir/bin/python" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || echo "0.0")"
  venv_major="${venv_ver%.*}"; venv_minor="${venv_ver#*.}"
  if [ "$venv_major" -lt 3 ] || [ "$venv_minor" -lt "$minimum" ]; then
    echo "Python $venv_ver в $dir не подходит. Проверь окружение перед повторным запуском." >&2
    exit 1
  fi
}

check_environment .venv 10
check_environment .venv/nemotron 11

if [ ! -d .venv ]; then
  echo "-> creating venv..."
  "$PYTHON" -m venv .venv
fi

echo "-> installing Python deps (this can take a while)..."
./.venv/bin/pip install -U pip wheel
./.venv/bin/pip install -r requirements.txt

# Keep Transformers 5 and huggingface-hub >=1 out of GigaAM's environment.
if [ ! -d .venv/nemotron ]; then
  "$PYTHON" -m venv .venv/nemotron
fi
./.venv/nemotron/bin/pip install -r requirements-nemotron.txt

# Блок "Next steps" — только для ручной установки (cloned repo).
# При вызове из install.sh передаётся TRANSCRIBE_CALLED_BY_INSTALLER=1 и
# дальнейшие шаги (HF-токен, symlink, PATH) выполняет install.sh сам.
if [ -z "${TRANSCRIBE_CALLED_BY_INSTALLER:-}" ]; then
  cat <<'EOF'

----------------------------------------------------------------
Окружение готово. Для справки выполни ./transcribe --help
Для одной записи подойдёт ./transcribe ~/Downloads/note.m4a --no-diarization
Для первой загрузки моделей потребуется место в ~/Models/audio/transcribe.
По умолчанию GigaAM и Nemotron работают без токена.
Для --diarizer pyannote или указания числа голосов см. README.
----------------------------------------------------------------
EOF
fi
