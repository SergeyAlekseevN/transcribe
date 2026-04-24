#!/usr/bin/env bash
# transcribe — полное удаление.
#
# Три способа запустить:
#   transcribe --uninstall
#   bash ~/.transcribe/uninstall.sh
#   curl -fsSL https://raw.githubusercontent.com/SergeyAlekseevN/transcribe/main/uninstall.sh | bash
set -euo pipefail

INSTALL_DIR="${TRANSCRIBE_INSTALL_DIR:-$HOME/.transcribe}"
BIN_DIR="${TRANSCRIBE_BIN_DIR:-$HOME/.local/bin}"
HF_CACHE="$HOME/.cache/huggingface"

# Цвет только если stdout — терминал
if [ -t 1 ]; then
  C_OK="\033[32m"; C_RUN="\033[33m"; C_WARN="\033[33m"; C_END="\033[0m"
else
  C_OK=""; C_RUN=""; C_WARN=""; C_END=""
fi
ok()   { printf "${C_OK}[ok]${C_END}   %s\n" "$*"; }
run()  { printf "${C_RUN}[..]${C_END}   %s\n" "$*"; }
warn() { printf "${C_WARN}[warn]${C_END} %s\n" "$*"; }

# Читаем с /dev/tty — stdin может быть занят curl|bash
if [ ! -t 0 ] && [ -r /dev/tty ]; then
  INPUT_TTY=/dev/tty
else
  INPUT_TTY=/dev/stdin
fi

echo "transcribe: удаление"
echo "---------------------"

# 1. Symlink
if [ -L "$BIN_DIR/transcribe" ]; then
  run "удаляю symlink $BIN_DIR/transcribe..."
  rm -f "$BIN_DIR/transcribe"
  ok "symlink удалён"
elif [ -e "$BIN_DIR/transcribe" ]; then
  warn "$BIN_DIR/transcribe существует, но это не symlink — не трогаю"
else
  warn "symlink $BIN_DIR/transcribe не найден (возможно, уже удалён)"
fi

# 2. Install dir
if [ -d "$INSTALL_DIR" ]; then
  # Быстрая проверка что это реально наша установка (должен быть transcribe.py)
  if [ -f "$INSTALL_DIR/transcribe.py" ]; then
    run "удаляю $INSTALL_DIR..."
    rm -rf "$INSTALL_DIR"
    ok "$INSTALL_DIR удалён"
  else
    warn "$INSTALL_DIR есть, но не похож на transcribe-установку (нет transcribe.py) — не трогаю"
    warn "Если уверен — удали вручную: rm -rf $INSTALL_DIR"
  fi
else
  warn "$INSTALL_DIR не существует (возможно, уже удалён)"
fi

# 3. HF cache — спрашиваем
if [ -d "$HF_CACHE/hub" ]; then
  # Считаем только модели pyannote/whisper — для более точного "что именно уберём"
  HF_SIZE=$(du -sh "$HF_CACHE/hub" 2>/dev/null | awk '{print $1}')
  echo ""
  echo "=============================================================="
  echo "  HuggingFace-кеш"
  echo "=============================================================="
  echo "Путь:   $HF_CACHE/hub"
  echo "Размер: $HF_SIZE"
  echo ""
  echo "Там модели pyannote (speaker-diarization, segmentation) и whisper-large-v3-turbo."
  echo "ВНИМАНИЕ: этим же кешем могут пользоваться другие Python-скрипты на твоей машине"
  echo "(transformers, diffusers, любой HuggingFace-based tool). Удаление безопасно только"
  echo "если уверен что больше ничего с HuggingFace-моделями не используешь."
  echo ""
  printf "Удалить кеш? [y/N]: "
  read -r HF_CHOICE <"$INPUT_TTY" || HF_CHOICE=""
  HF_CHOICE="${HF_CHOICE:-n}"
  if [ "$HF_CHOICE" = "y" ] || [ "$HF_CHOICE" = "Y" ]; then
    run "удаляю $HF_CACHE/hub..."
    rm -rf "$HF_CACHE/hub"
    ok "кеш моделей удалён"
  else
    ok "кеш моделей сохранён"
  fi
fi

# 4. Что осталось — честно перечисляем
echo ""
echo "---"
ok "готово."
echo ""
echo "Что НЕ тронуто (удали вручную, если нужно):"
echo ""
echo "  ffmpeg (установлен через Homebrew, общий)"
echo "    Команда для удаления: brew uninstall ffmpeg"
echo "    НЕ удаляй если ffmpeg нужен другим приложениям."
echo ""
echo "  Строка в shell rc-файле (если installer её добавлял):"
echo "    export PATH=\"\$HOME/.local/bin:\$PATH\""
echo "    ~/.local/bin — стандартный путь, им пользуются pipx, cargo, uv и другие."
echo "    Безопасно оставить. Если хочешь убрать — открой ~/.zshrc (или ~/.bashrc)"
echo "    и удали строку помеченную '# Added by transcribe installer'."
echo ""
