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

# If an existing venv points at old Python (<3.10), recreate it.
if [ -d .venv ]; then
  venv_ver="$(./.venv/bin/python -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || echo "0.0")"
  venv_major="${venv_ver%.*}"; venv_minor="${venv_ver#*.}"
  if [ "$venv_major" -lt 3 ] || [ "$venv_minor" -lt 10 ]; then
    echo "-> existing venv has Python $venv_ver, recreating with $PYTHON..."
    rm -rf .venv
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
Setup done.

Next steps:
  1. Get HuggingFace token: https://huggingface.co/settings/tokens
  2. Accept licenses:
     - https://huggingface.co/pyannote/speaker-diarization-3.1
     - https://huggingface.co/pyannote/segmentation-3.0
  3. Add to ~/.zshrc:
     export HF_TOKEN="hf_..."
  4. Reload shell, then:
     ./transcribe ~/Downloads/zoom_call.mp4
----------------------------------------------------------------
EOF
fi
