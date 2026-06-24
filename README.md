# transcribe

Локальная транскрибация Zoom-звонков на русском с диаризацией спикеров. Оптимизировано под Apple Silicon (M-series).

## Что делает

На входе — видео/аудио файл (.mp4, .m4a, .wav, ...).
На выходе — текстовая расшифровка с метками «кто когда говорил».

Пайплайн:

1. **ffmpeg** извлекает аудио в 16kHz mono WAV (оптимально для обеих моделей).
2. **Параллельно**:
   - `mlx-whisper` (whisper-large-v3-turbo на MLX) → сегменты с таймкодами.
   - `pyannote` (speaker-diarization-community-1) → интервалы спикеров.
3. **Склейка** по максимальному перекрытию во времени → итоговые сегменты с `speaker`.
4. Сохраняются `.txt` (для чтения), `.srt` (субтитры), `.json` (сырые данные).

## Зачем отдельный скрипт, если есть WhisperX

WhisperX делает то же самое одной командой, но прогоняет whisper через `faster-whisper` на CPU. На Mac это не использует Apple Silicon на полную. `mlx-whisper` работает через нативный MLX и быстрее в 2-3 раза на M-серии. Для регулярных длинных записей экономия времени существенная.

Узкое место — диаризация через pyannote (она всё равно на CPU с частичным MPS). Её не обойти, но хотя бы транскрипция больше не тормозит.

## Требования

- macOS, Apple Silicon (M1/M2/M3/M4). На Intel не работает — mlx-whisper привязан к Apple Silicon.
- Homebrew — должен быть установлен заранее ([brew.sh](https://brew.sh)). Скрипт проверит и подскажет, если его нет.
- HuggingFace аккаунт с токеном (бесплатно — wizard при установке)
- ~4 GB места на диске под модели (скачиваются при первом запуске)
- ~8 GB RAM минимум (для параллельного режима)

## Установка в одну команду

```bash
curl -fsSL https://raw.githubusercontent.com/SergeyAlekseevN/transcribe/main/install.sh | bash
```

Скрипт сделает всё сам:

1. Проверит что это Apple Silicon Mac с установленным Homebrew
2. Поставит `ffmpeg` через brew (если его нет)
3. Клонирует репо в `~/.transcribe/`
4. Создаст venv и поставит Python-зависимости (`torch`, `mlx-whisper`, `pyannote.audio`) — 3-5 минут
5. Сделает symlink `~/.local/bin/transcribe` (без sudo)
6. Откроет браузер на страницах HuggingFace и проведёт через HF-token wizard (включая клик "Agree" на лицензию pyannote)
7. Сохранит токен в `~/.transcribe/.env` (chmod 600) — твой `~/.zshrc` не тронет

После установки:

```bash
transcribe ~/Downloads/zoom_call.mp4
```

Обновиться: `transcribe --update` (делает `git pull` + пересобирает зависимости).

Снести: `transcribe --uninstall` (удаляет `~/.transcribe/` + symlink, интерактивно спрашивает про HuggingFace-кеш). Или тем же `curl | bash` с `uninstall.sh`:

```bash
curl -fsSL https://raw.githubusercontent.com/SergeyAlekseevN/transcribe/main/uninstall.sh | bash
```

Скрипт не трогает `ffmpeg` (он в brew, общий) и строку PATH в `~/.zshrc` — эти вещи могут использоваться другими инструментами, убирай сам если хочешь.

### Если `~/.local/bin` не в PATH

Install-скрипт предупредит. Добавь в `~/.zshrc`:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

И открой новый терминал.

## Как это выглядит при запуске

Запустил `transcribe` на часовом Zoom-звонке — увидишь примерно это (цвета в реальном терминале — `[ok]` зелёный, `[..]` жёлтый, `[err]` красный):

```
$ transcribe ~/Downloads/team-sync.mp4
[..] 14:02:11 извлекаю аудио → team-sync.wav
[ok] 14:02:22 аудио готово за 0m 11s
[..] 14:02:23 транскрибирую (mlx-community/whisper-large-v3-turbo) + диаризую параллельно ~ 15-20 мин для часового звонка
[14:03:23] работа: прошло 1m 0s
[14:04:23] работа: прошло 2m 0s
[14:05:23] работа: прошло 3m 0s
... (heartbeat каждые 60 сек, чтоб видеть что не зависло)
[14:18:51] работа: прошло 16m 28s
[ok] 14:19:04 обе фазы готовы за 16m 41s
[..] 14:19:04 склейка: 487 текстовых сегментов × 312 speaker-turns
[ok] 14:19:05 готово. спикеры: SPEAKER_00, SPEAKER_01, SPEAKER_02
[14:19:05] вывод:
  /Users/you/Downloads/transcripts/team-sync.txt
  /Users/you/Downloads/transcripts/team-sync.srt
  /Users/you/Downloads/transcripts/team-sync.json
```

Если что-то не так с HuggingFace (невалидный токен, не принята лицензия) — скрипт переведёт ошибку на человеческий и подскажет что починить, а не вывалит Python traceback.

## Ручная установка (для разработки)

Если хочешь клонировать в кастомное место или работать над самим скриптом:

```bash
git clone https://github.com/SergeyAlekseevN/transcribe.git
cd transcribe
./setup.sh
export HF_TOKEN="hf_..."  # или положи в ~/.transcribe/.env
./transcribe ~/Downloads/zoom_call.mp4
```

Нужен токен HuggingFace типа **Read** ([huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)) и принятая лицензия pyannote:

- [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)

## Использование

```bash
./transcribe ~/Downloads/zoom_call.mp4
```

Результаты — в `~/Downloads/transcripts/zoom_call.{txt,srt,json}`.

### Флаги

| Флаг                        | Что делает                                                       |
|-----------------------------|------------------------------------------------------------------|
| `-o <dir>`                  | Куда сохранять (по умолчанию — `transcripts/` рядом с исходником) |
| `-l <lang>`                 | Язык, по умолчанию `ru`                                          |
| `-m <model>`                | Другая mlx-whisper модель                                        |
| `--precise`                 | `large-v3` вместо `turbo` — медленнее, качество ~то же           |
| `--min-speakers N`          | Минимум спикеров (если знаешь точное число — точнее)              |
| `--max-speakers N`          | Максимум спикеров                                                 |
| `--sequential`              | Не параллелить — для слабой RAM или проблем с thread safety       |
| `--keep-wav`                | Не удалять промежуточный WAV                                      |

### Примеры

```bash
# Стандартный запуск
./transcribe ~/Downloads/zoom.mp4

# Знаешь, что было 3 человека
./transcribe ~/Downloads/zoom.mp4 --min-speakers 3 --max-speakers 3

# Максимум качества (large-v3 вместо turbo)
./transcribe ~/Downloads/zoom.mp4 --precise

# Кастомная папка вывода
./transcribe ~/Downloads/zoom.mp4 -o ~/Documents/calls/2026-04-24

# Если OOM — последовательный режим
./transcribe ~/Downloads/zoom.mp4 --sequential
```

## Форматы вывода

### `.txt` — для чтения

```
[00:15] SPEAKER_00:
Привет, начнём? У меня есть повестка из трёх пунктов.

[00:28] SPEAKER_01:
Да, поехали. Первый пункт какой?
```

Спикеры группируются блоками, таймкод — начало блока (mm:ss).

### `.srt` — субтитры

Стандартный SRT с меткой спикера в тексте. Открывается в VLC, IINA, можно монтировать к видео.

```
1
00:00:15,234 --> 00:00:18,120
[SPEAKER_00] Привет, начнём?
```

### `.json` — машиночитаемо

```json
{
  "segments": [
    {"start": 15.2, "end": 18.1, "text": "Привет, начнём?", "speaker": "SPEAKER_00"},
    ...
  ],
  "language": "ru",
  "model": "mlx-community/whisper-large-v3-turbo"
}
```

Для дальнейшей обработки (импорт в Obsidian, поиск, индексация и т.д.).

## Производительность

Замеры на M1/M2 Pro, запись ~1 час, 2-3 спикера:

| Этап                  | Время    |
|-----------------------|----------|
| Извлечение аудио      | ~10 сек  |
| Транскрипция (turbo)  | ~5-7 мин |
| Диаризация (pyannote) | ~12-18 мин |
| **Итого (параллельно)** | **~15-20 мин** |

Память в пике: ~6-8 GB. Если CPU/GPU слабые или тесная RAM — `--sequential` (дольше, но стабильнее).

## Troubleshooting

### `ffmpeg not found`
```bash
brew install ffmpeg
```

### 401 / 403 от HuggingFace
Токен не подхватился, либо не принял лицензию.

После установки через `install.sh` токен живёт в `~/.transcribe/.env` (chmod 600). Проверь:
```bash
cat ~/.transcribe/.env  # должна быть строка export HF_TOKEN=hf_...
```

Если запускаешь руками из клона репо — токен берётся из переменной окружения:
```bash
echo $HF_TOKEN  # должен быть не пустой
```
Если пусто — `source ~/.zshrc` или новый терминал.

Если токен есть, но всё равно 403 — проверь, принял ли лицензию на [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) (кнопка "Agree and access repository" вверху страницы).

### Зависает / OOM
```bash
./transcribe file.mp4 --sequential
```

### Путает спикеров
Если точно знаешь число говорящих:
```bash
./transcribe file.mp4 --min-speakers 2 --max-speakers 2
```
Если перекрывающаяся речь — pyannote с этим плохо справляется, лечится только ручной правкой.

### Русский плохой на длинных паузах
Бывает, что turbo-модель «галлюцинирует» на тишине. Пробуй `--precise` (large-v3) — лучше держит удар.

### Модели качаются заново каждый раз
Проверь кэш: `~/.cache/huggingface/hub/` для pyannote и `~/.cache/huggingface/hub/` или `~/.cache/mlx_whisper/` для whisper. Место не на zero-byte?

## Структура проекта

```
transcribe/
├── README.md                          # этот файл
├── install.sh                         # one-shot установщик (curl | bash)
├── uninstall.sh                       # удаление — transcribe --uninstall или curl | bash
├── setup.sh                           # подкоманда install.sh — создаёт venv, ставит deps
├── requirements.txt                   # Python зависимости
├── transcribe                         # bash-враппер (подхватывает .env, --update, --uninstall)
├── transcribe.py                      # основной скрипт
├── .github/workflows/test-install.yml # CI-проверка install.sh + uninstall.sh на свежем macos-latest
└── .venv/                             # Python venv (создаётся setup.sh, в git не коммитится)
```

## Ссылки

- [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) — порт whisper на Apple MLX
- [pyannote.audio](https://github.com/pyannote/pyannote-audio) — диаризация
- [whisper-large-v3-turbo (mlx)](https://huggingface.co/mlx-community/whisper-large-v3-turbo) — модель по умолчанию
- [WhisperX](https://github.com/m-bain/whisperX) — альтернатива, если нужен готовый инструмент без заморочек
