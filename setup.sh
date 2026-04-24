#!/usr/bin/env bash
# One-time setup for transcribe.py
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "-> installing ffmpeg via brew..."
  brew install ffmpeg
fi

if [ ! -d .venv ]; then
  echo "-> creating venv..."
  python3 -m venv .venv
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
