#!/usr/bin/env bash
# transcribe — установка в одну команду.
# Использование:
#   curl -fsSL https://raw.githubusercontent.com/SergeyAlekseevN/transcribe/main/install.sh | bash
set -euo pipefail

REPO_URL="${TRANSCRIBE_REPO_URL:-https://github.com/SergeyAlekseevN/transcribe.git}"
INSTALL_DIR="${TRANSCRIBE_INSTALL_DIR:-$HOME/.transcribe}"
BIN_DIR="${TRANSCRIBE_BIN_DIR:-$HOME/.local/bin}"
ENV_FILE="$INSTALL_DIR/.env"

# Цвет только если stdout — терминал
if [ -t 1 ]; then
  C_OK="\033[32m"; C_RUN="\033[33m"; C_ERR="\033[31m"; C_WARN="\033[33m"; C_END="\033[0m"
else
  C_OK=""; C_RUN=""; C_ERR=""; C_WARN=""; C_END=""
fi
ok()   { printf "${C_OK}[ok]${C_END}   %s\n" "$*"; }
run()  { printf "${C_RUN}[..]${C_END}   %s\n" "$*"; }
err()  { printf "${C_ERR}[err]${C_END}  %s\n" "$*" >&2; }
warn() { printf "${C_WARN}[warn]${C_END} %s\n" "$*"; }

echo "transcribe: установка"
echo "---------------------"

# 1. Platform check
OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
  err "transcribe рассчитан на macOS с Apple Silicon (M1/M2/M3/M4)."
  err "Сейчас: $OS $ARCH"
  err "На Intel Mac или Linux mlx-whisper не даст ускорения — сборка работать не будет."
  exit 1
fi
ok "macOS Apple Silicon"

# 2. Brew check
if ! command -v brew >/dev/null 2>&1; then
  err "Homebrew не установлен. Поставь сначала:"
  err "  https://brew.sh"
  exit 1
fi
ok "Homebrew"

# 3. ffmpeg
if ! command -v ffmpeg >/dev/null 2>&1; then
  run "ставлю ffmpeg через brew (минут 1-2)..."
  brew install ffmpeg
fi
ok "ffmpeg"

# 4. Clone or update
if [ -d "$INSTALL_DIR/.git" ]; then
  run "обновляю существующую установку в $INSTALL_DIR..."
  git -C "$INSTALL_DIR" fetch --depth 1 origin main
  git -C "$INSTALL_DIR" reset --hard origin/main
else
  if [ -e "$INSTALL_DIR" ]; then
    err "$INSTALL_DIR существует, но это не git-репозиторий."
    err "Убери или переименуй, потом запусти снова."
    exit 1
  fi
  run "клонирую в $INSTALL_DIR..."
  git clone --depth 1 "$REPO_URL" "$INSTALL_DIR"
fi
ok "код на месте: $INSTALL_DIR"

# 5. Python deps
run "устанавливаю Python-зависимости (может занять 3-5 минут — torch и pyannote большие)..."
bash "$INSTALL_DIR/setup.sh"
ok "Python deps"

# 6. Symlink в ~/.local/bin (без sudo)
mkdir -p "$BIN_DIR"
ln -sf "$INSTALL_DIR/transcribe" "$BIN_DIR/transcribe"
ok "symlink: $BIN_DIR/transcribe -> $INSTALL_DIR/transcribe"

# 7. HF-token wizard (пропускается в CI)
if [ "${TRANSCRIBE_CI:-}" = "1" ]; then
  umask 077
  printf 'export HF_TOKEN=%q\n' "ci-placeholder-not-valid" > "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  warn "TRANSCRIBE_CI=1 — HF wizard пропущен, .env с заглушкой"
fi

hf_validate() {
  local token="$1"
  curl -sf -H "Authorization: Bearer $token" \
    https://huggingface.co/api/whoami-v2 >/dev/null 2>&1
}

if [ -f "$ENV_FILE" ] && grep -q "^export HF_TOKEN=" "$ENV_FILE" 2>/dev/null; then
  ok "HF-токен уже настроен ($ENV_FILE)"
elif [ -n "${HF_TOKEN:-}" ]; then
  run "нашёл HF_TOKEN в окружении, проверяю..."
  if hf_validate "$HF_TOKEN"; then
    umask 077
    printf 'export HF_TOKEN=%q\n' "$HF_TOKEN" > "$ENV_FILE"
    chmod 600 "$ENV_FILE"
    ok "HF_TOKEN валиден, сохранён в $ENV_FILE"
  else
    warn "HF_TOKEN из окружения не валиден, запускаю wizard..."
    HF_TOKEN=""
  fi
fi

if [ ! -f "$ENV_FILE" ] || ! grep -q "^export HF_TOKEN=" "$ENV_FILE" 2>/dev/null; then
  echo ""
  echo "Нужен токен HuggingFace. Открою три страницы в браузере:"
  echo "  1) https://huggingface.co/settings/tokens — создай токен типа 'Read'"
  echo "  2) https://huggingface.co/pyannote/speaker-diarization-3.1 — нажми 'Agree' к лицензии"
  echo "  3) https://huggingface.co/pyannote/segmentation-3.0 — нажми 'Agree' к лицензии"
  echo ""
  open "https://huggingface.co/settings/tokens" 2>/dev/null || true
  sleep 1
  open "https://huggingface.co/pyannote/speaker-diarization-3.1" 2>/dev/null || true
  sleep 1
  open "https://huggingface.co/pyannote/segmentation-3.0" 2>/dev/null || true
  echo ""

  # Читаем с /dev/tty — stdin может быть занят curl|bash
  if [ ! -t 0 ] && [ -r /dev/tty ]; then
    INPUT_TTY=/dev/tty
  else
    INPUT_TTY=/dev/stdin
  fi

  ATTEMPTS=0
  while :; do
    ATTEMPTS=$((ATTEMPTS + 1))
    if [ "$ATTEMPTS" -gt 3 ]; then
      err "Три попытки исчерпаны. Запусти install.sh ещё раз когда будет готов токен."
      exit 1
    fi
    printf "Вставь HF-токен (ввод скрыт, Enter — подтвердить): "
    IFS= read -rs TOKEN <"$INPUT_TTY" || { err "чтение прервано"; exit 1; }
    echo ""
    if [ -z "$TOKEN" ]; then
      warn "пустой токен, попробуй ещё раз"
      continue
    fi
    run "проверяю токен через HF API..."
    if hf_validate "$TOKEN"; then
      umask 077
      printf 'export HF_TOKEN=%q\n' "$TOKEN" > "$ENV_FILE"
      chmod 600 "$ENV_FILE"
      ok "токен валиден, сохранён в $ENV_FILE (chmod 600)"
      break
    else
      err "HF API вернул ошибку. Варианты: токен невалидный, не принял лицензии pyannote, или нет интернета."
      printf "Повторить? [y/N]: "
      read -r RETRY <"$INPUT_TTY" || RETRY="n"
      [ "${RETRY:-n}" != "y" ] && [ "${RETRY:-n}" != "Y" ] && { err "установка прервана"; exit 1; }
    fi
  done
fi

# 8. PATH check
if ! echo ":$PATH:" | grep -q ":$BIN_DIR:"; then
  echo ""
  warn "$BIN_DIR не в твоём PATH."
  warn "Добавь в ~/.zshrc (или ~/.bashrc):"
  echo "    export PATH=\"\$HOME/.local/bin:\$PATH\""
  warn "Потом открой новый терминал — команда transcribe станет доступна."
fi

# 9. Done
echo ""
echo "---"
ok "готово."
echo ""
echo "Попробуй:"
echo "  transcribe --help"
echo "  transcribe ~/Downloads/zoom.mp4"
echo ""
echo "Обновиться позже: transcribe --update"
echo "Снести: rm -rf $INSTALL_DIR $BIN_DIR/transcribe"
