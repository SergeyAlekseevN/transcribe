#!/usr/bin/env bash
# transcribe — установка в одну команду.
# Использование:
#   curl -fsSL https://raw.githubusercontent.com/SergeyAlekseevN/transcribe/main/install.sh | bash
set -euo pipefail

REPO_URL="${TRANSCRIBE_REPO_URL:-https://github.com/SergeyAlekseevN/transcribe.git}"
INSTALL_DIR="${TRANSCRIBE_INSTALL_DIR:-$HOME/.transcribe}"
BIN_DIR="${TRANSCRIBE_BIN_DIR:-$HOME/.local/bin}"
ENV_FILE="$INSTALL_DIR/.env"
# Only pyannote needs a gated model. Its token wizard is opt-in.
TRANSCRIBE_SKIP_HF="${TRANSCRIBE_SKIP_HF:-1}"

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

# Check ownership before touching the installation or any command on PATH.
case "$INSTALL_DIR" in /*) ;; *) err "Нужен абсолютный путь установки"; exit 1 ;; esac
case "$BIN_DIR" in /*) ;; *) err "Нужен абсолютный путь для команды"; exit 1 ;; esac
if [ -L "$INSTALL_DIR" ] || [ -L "$ENV_FILE" ]; then
  err "Каталог установки и .env не должны быть ссылками."
  exit 1
fi
if [ -L "$BIN_DIR/transcribe" ]; then
  if [ "$(readlink "$BIN_DIR/transcribe")" != "$INSTALL_DIR/transcribe" ]; then
    err "Ссылка $BIN_DIR/transcribe ведёт в другой каталог."
    exit 1
  fi
elif [ -e "$BIN_DIR/transcribe" ]; then
  err "Уже существует $BIN_DIR/transcribe. Оставляю без изменений."
  exit 1
fi
if [ -e "$INSTALL_DIR" ]; then
  if [ ! -d "$INSTALL_DIR/.git" ] || [ ! -f "$INSTALL_DIR/transcribe.py" ] ||
     [ "$(git -C "$INSTALL_DIR" remote get-url origin)" != "$REPO_URL" ] ||
     [ "$(git -C "$INSTALL_DIR" branch --show-current)" != main ] ||
     ! git -C "$INSTALL_DIR" diff --cached --quiet HEAD -- ||
     ! git -C "$INSTALL_DIR" diff --quiet --; then
    err "Ожидается чистая установка transcribe на main с тем же origin."
    exit 1
  fi
  if [ ! -f "$INSTALL_DIR/.git/transcribe-managed" ]; then
    # Only adopt a legacy installation with the original symlink at the default path.
    if [ "$INSTALL_DIR" != "$HOME/.transcribe" ] || [ ! -L "$BIN_DIR/transcribe" ]; then
      err "У каталога нет отметки установщика. Выбери новый путь."
      exit 1
    fi
  elif [ "$(cat "$INSTALL_DIR/.git/transcribe-managed")" != "$(cd "$INSTALL_DIR" && pwd -P)" ]; then
    err "Каталог установки перемещён. Проверь его вручную."
    exit 1
  fi
fi

# 3. ffmpeg
if ! command -v ffmpeg >/dev/null 2>&1; then
  run "ставлю ffmpeg через brew (минут 1-2)..."
  brew install ffmpeg
fi
ok "ffmpeg"

# 3.5 Python 3.11+ for mlx-audio.
have_modern_python=0
for candidate in python3.13 python3.12 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    ver="$("$candidate" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || echo "0.0")"
    major="${ver%.*}"; minor="${ver#*.}"
    if [ "$major" -ge 3 ] && [ "$minor" -ge 11 ]; then
      have_modern_python=1
      break
    fi
  fi
done
if [ "$have_modern_python" = "0" ]; then
  run "Python 3.11+ не найден, ставлю python@3.12 через brew..."
  brew install python@3.12
fi
ok "Python 3.11+"

# 4. Clone or update
if [ -d "$INSTALL_DIR/.git" ]; then
  run "обновляю существующую установку в $INSTALL_DIR..."
  git -C "$INSTALL_DIR" fetch --no-tags origin main
  git -C "$INSTALL_DIR" merge-base --is-ancestor HEAD FETCH_HEAD || {
    err "История разошлась с main. Локальные коммиты сохранены."
    exit 1
  }
  git -C "$INSTALL_DIR" merge --ff-only --no-overwrite-ignore FETCH_HEAD
else
  if [ -e "$INSTALL_DIR" ]; then
    err "$INSTALL_DIR существует, но это не git-репозиторий."
    err "Убери или переименуй, потом запусти снова."
    exit 1
  fi
  run "клонирую в $INSTALL_DIR..."
  git clone --no-tags --branch main --depth 1 "$REPO_URL" "$INSTALL_DIR"
fi
(cd "$INSTALL_DIR" && pwd -P) > "$INSTALL_DIR/.git/transcribe-managed"
ok "код на месте: $INSTALL_DIR"

# 5. Python deps
run "устанавливаю Python-зависимости (может занять 3-5 минут — torch и pyannote большие)..."
TRANSCRIBE_CALLED_BY_INSTALLER=1 bash "$INSTALL_DIR/setup.sh"
ok "Python deps"

# 6. Symlink в ~/.local/bin (без sudo)
mkdir -p "$BIN_DIR"
if [ ! -L "$BIN_DIR/transcribe" ]; then
  ln -s "$INSTALL_DIR/transcribe" "$BIN_DIR/transcribe"
fi
ok "symlink: $BIN_DIR/transcribe -> $INSTALL_DIR/transcribe"

# 7. HF-token wizard (пропускается в CI)
if [ -e "$ENV_FILE" ] && ! grep -Eq '^export HF_TOKEN=[a-zA-Z0-9_-]+$' "$ENV_FILE"; then
  err "В $ENV_FILE есть пользовательские данные. Содержимое сохранено, проверь файл вручную."
  exit 1
fi
if [ "${TRANSCRIBE_CI:-}" = "1" ] && [ ! -e "$ENV_FILE" ]; then
  umask 077
  printf 'export HF_TOKEN=%q\n' "ci-placeholder-not-valid" > "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  warn "TRANSCRIBE_CI=1 — HF wizard пропущен, .env с заглушкой"
fi

hf_validate() {
  local token="$1"
  printf 'Authorization: Bearer %s\n' "$token" | curl -sf -H @- \
    https://huggingface.co/api/whoami-v2 >/dev/null 2>&1
}

if [ -f "$ENV_FILE" ] && grep -q "^export HF_TOKEN=" "$ENV_FILE" 2>/dev/null; then
  ok "HF-токен уже настроен ($ENV_FILE)"
elif [ "${TRANSCRIBE_SKIP_HF:-}" != 1 ] && [ -n "${HF_TOKEN:-}" ]; then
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

if [ "${TRANSCRIBE_SKIP_HF:-}" = 1 ]; then
  ok "По умолчанию Nemotron определяет спикеров без токена. Для pyannote см. README."
elif [ ! -f "$ENV_FILE" ] || ! grep -q "^export HF_TOKEN=" "$ENV_FILE" 2>/dev/null; then
  # Читаем с /dev/tty — stdin может быть занят curl|bash
  if [ ! -t 0 ] && [ -r /dev/tty ]; then
    INPUT_TTY=/dev/tty
  else
    INPUT_TTY=/dev/stdin
  fi

  HF_TOKENS_URL="https://huggingface.co/settings/tokens"
  HF_PYAN_URL="https://huggingface.co/pyannote/speaker-diarization-community-1"

  echo ""
  echo "=============================================================="
  echo "  HuggingFace token wizard"
  echo "=============================================================="
  echo "Нужен токен HuggingFace для скачивания модели pyannote."
  echo "Понадобится две вещи (обе бесплатные):"
  echo "  1) создать токен (тип 'Read', НЕ fine-grained)"
  echo "  2) принять лицензию pyannote/speaker-diarization-community-1"
  echo ""
  echo "Как тебе удобнее?"
  echo "  [Enter/y] — открыть обе страницы разом в браузере"
  echo "  [o]      — открывать по одной, пошагово"
  echo "  [n]      — не открывать, просто покажу URL'ы"
  echo ""
  printf "Твой выбор [Y/o/n]: "
  read -r BROWSER_CHOICE <"$INPUT_TTY" || BROWSER_CHOICE=""
  BROWSER_CHOICE="${BROWSER_CHOICE:-y}"

  case "$BROWSER_CHOICE" in
    y|Y|"")
      run "открываю 2 страницы в браузере по умолчанию..."
      open "$HF_TOKENS_URL" 2>/dev/null || true
      sleep 1
      open "$HF_PYAN_URL" 2>/dev/null || true
      echo ""
      echo "Когда создашь токен (Read) и примешь лицензию — вернись сюда."
      ;;
    o|O)
      echo ""
      echo "Шаг 1/2. Сейчас открою страницу токенов. Создай токен типа Read,"
      echo "скопируй его (начинается на hf_...) и вернись сюда."
      printf "Нажми Enter чтобы открыть: "
      read -r _ <"$INPUT_TTY" || true
      open "$HF_TOKENS_URL" 2>/dev/null || true

      echo ""
      echo "Шаг 2/2. Страница лицензии pyannote/speaker-diarization-community-1."
      echo "Нажми 'Agree and access repository'."
      printf "Нажми Enter чтобы открыть: "
      read -r _ <"$INPUT_TTY" || true
      open "$HF_PYAN_URL" 2>/dev/null || true
      ;;
    *)
      echo ""
      echo "Ок, браузер не трогаю. Открой сам:"
      echo "  1) $HF_TOKENS_URL  — создай токен типа Read"
      echo "  2) $HF_PYAN_URL  — Agree"
      ;;
  esac
  echo ""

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
      err "HF API вернул ошибку. Варианты: токен невалидный, не принял лицензию pyannote, или нет интернета."
      printf "Повторить? [y/N]: "
      read -r RETRY <"$INPUT_TTY" || RETRY="n"
      [ "${RETRY:-n}" != "y" ] && [ "${RETRY:-n}" != "Y" ] && { err "установка прервана"; exit 1; }
    fi
  done
fi

# 8. PATH wizard
# Если ~/.local/bin уже в PATH — отлично, просто говорим что команда готова.
# Если нет — спрашиваем разрешения добавить строку в shell rc-файл.
PATH_HAS_BIN=0
if echo ":$PATH:" | grep -q ":$BIN_DIR:"; then
  PATH_HAS_BIN=1
fi

# INPUT_TTY мог не быть инициализирован (если HF wizard был пропущен)
if [ -z "${INPUT_TTY:-}" ]; then
  if [ ! -t 0 ] && [ -r /dev/tty ]; then
    INPUT_TTY=/dev/tty
  else
    INPUT_TTY=/dev/stdin
  fi
fi

if [ "$PATH_HAS_BIN" = "0" ] && [ "${TRANSCRIBE_CI:-}" != "1" ] && [ "$BIN_DIR" = "$HOME/.local/bin" ]; then
  # Определяем какой shell и какой rc-файл правильно трогать
  USER_SHELL_NAME="$(basename "${SHELL:-/bin/zsh}")"
  case "$USER_SHELL_NAME" in
    zsh)  RC_FILE="$HOME/.zshrc" ;;
    bash) RC_FILE="$HOME/.bash_profile"; [ -f "$HOME/.bashrc" ] && RC_FILE="$HOME/.bashrc" ;;
    fish) RC_FILE="$HOME/.config/fish/config.fish" ;;
    *)    RC_FILE="$HOME/.profile" ;;
  esac

  EXPORT_LINE='export PATH="$HOME/.local/bin:$PATH"'
  [ "$USER_SHELL_NAME" = "fish" ] && EXPORT_LINE='set -gx PATH $HOME/.local/bin $PATH'

  echo ""
  echo "=============================================================="
  echo "  PATH setup"
  echo "=============================================================="
  echo "$BIN_DIR не в твоём PATH — команда 'transcribe' пока не найдётся."
  echo ""
  echo "Могу добавить эту строку в $RC_FILE:"
  echo "    $EXPORT_LINE"
  echo ""
  printf "Добавить автоматически? [Y/n]: "
  read -r PATH_CHOICE <"$INPUT_TTY" || PATH_CHOICE="n"
  PATH_CHOICE="${PATH_CHOICE:-y}"

  if [ "$PATH_CHOICE" = "y" ] || [ "$PATH_CHOICE" = "Y" ]; then
    # Идемпотентность: если такая строка (или ~/.local/bin в PATH) уже есть — не дублируем
    if [ -f "$RC_FILE" ] && grep -Eq '(\.local/bin.*PATH|PATH.*\.local/bin)' "$RC_FILE" 2>/dev/null; then
      warn "в $RC_FILE уже есть упоминание ~/.local/bin, не дублирую"
    else
      {
        echo ""
        echo "# Added by transcribe installer ($(date +%Y-%m-%d))"
        echo "$EXPORT_LINE"
      } >> "$RC_FILE"
      ok "добавлено в $RC_FILE"
    fi
    echo ""
    echo "Для ТЕКУЩЕГО терминала выполни одно из:"
    echo "    source $RC_FILE"
    echo "    # или просто открой новый терминал"
  else
    warn "Ок, не трогаю $RC_FILE. Добавь сам когда захочешь:"
    echo "    $EXPORT_LINE"
    echo "Или запускай по полному пути: $BIN_DIR/transcribe"
  fi
fi

# 9. Done
echo ""
echo "---"
ok "готово."
echo ""
if [ "$PATH_HAS_BIN" = "1" ]; then
  echo "Попробуй прямо сейчас:"
  echo "  transcribe --help"
  echo "  transcribe ~/Downloads/zoom.mp4"
else
  echo "Запуск по полному пути:"
  echo "  \"$BIN_DIR/transcribe\" --help"
fi
echo ""
echo "Обновиться позже: transcribe --update"
echo "Удалить: $BIN_DIR/transcribe --uninstall"
