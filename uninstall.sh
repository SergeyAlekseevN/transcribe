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
fail() { echo "[err] $*" >&2; exit 1; }

# Validate both targets before touching either. A checkout is not an installation.
link="$BIN_DIR/transcribe"
case "$INSTALL_DIR" in /*) ;; *) fail "Требуется абсолютный путь" ;; esac
if [ ! -e "$INSTALL_DIR" ] && [ ! -L "$link" ]; then
  echo "Установка отсутствует."
  exit 0
fi
[ ! -L "$INSTALL_DIR" ] && [ -d "$INSTALL_DIR/.git" ] &&
  [ -f "$INSTALL_DIR/transcribe.py" ] &&
  [ -f "$INSTALL_DIR/.git/transcribe-managed" ] &&
  [ "$(cat "$INSTALL_DIR/.git/transcribe-managed")" = "$(cd "$INSTALL_DIR" && pwd -P)" ] ||
  fail "Не удалось подтвердить каталог установки. Ничего не удалено."
if [ -L "$link" ]; then
  [ "$(readlink "$link")" = "$INSTALL_DIR/transcribe" ] || fail "Ссылка ведёт к другой установке."
elif [ -e "$link" ]; then
  fail "По пути $link находится другая команда."
fi
# A restored working file can hide a different version staged in the index.
git -C "$INSTALL_DIR" diff --cached --quiet HEAD -- || fail "Есть изменения в индексе Git."
git -C "$INSTALL_DIR" diff --quiet -- || fail "Есть локальные правки."
[ "$(git -C "$INSTALL_DIR" branch --show-current)" = main ] &&
  [ "$(git -C "$INSTALL_DIR" rev-parse HEAD)" = "$(git -C "$INSTALL_DIR" rev-parse refs/remotes/origin/main)" ] ||
  fail "Проверь локальные ветки и коммиты."
# A tag, notes ref or detached worktree may be the only owner of local work.
refs=$(git -C "$INSTALL_DIR" for-each-ref --format='%(refname)')
while IFS= read -r ref; do
  case "$ref" in
    refs/heads/main|refs/remotes/origin/main|refs/remotes/origin/HEAD) ;;
    *) fail "Дополнительная ссылка Git: $ref. Проверь её перед удалением." ;;
  esac
done <<< "$refs"
[ ! -e "$INSTALL_DIR/.git/worktrees" ] || fail "Проверь дополнительные рабочие деревья Git."
env_file="$INSTALL_DIR/.env"
if [ -L "$env_file" ]; then
  fail ".env является ссылкой. Проверь её перед удалением."
elif [ -e "$env_file" ]; then
  # Only the single export written by install.sh is disposable. Never source or print it.
  [ -f "$env_file" ] && LC_ALL=C awk '
    NR != 1 || $0 !~ /^export HF_TOKEN=(hf_[a-zA-Z0-9_-]+|ci-placeholder-not-valid)$/ { exit 1 }
    END { if (NR != 1) exit 1 }
  ' "$env_file" || fail "Нестандартный .env. Сохрани свои настройки перед удалением."
fi
extra=$(git -C "$INSTALL_DIR" ls-files --others -- . ':(exclude).venv' ':(exclude).env' ':(exclude)__pycache__')
[ -z "$extra" ] || fail "В каталоге есть дополнительные файлы. Сохрани их перед удалением."
if [ -L "$link" ]; then rm -f -- "$link"; fi
rm -rf -- "$INSTALL_DIR"
echo "Установка удалена. Модели, ffmpeg и настройки PATH сохранены."
