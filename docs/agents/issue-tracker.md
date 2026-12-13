# GitHub Issues

Задачи и спецификации храним в `SergeyAlekseevN/transcribe`. Работай через `gh` из корня проекта.
Перед первой записью проверь `gh repo view --json nameWithOwner`. Если репозиторий отличается, остановись и уточни цель.

## Работа с задачами

- Публикация задачи или спецификации – `gh issue create --title "..." --body-file -`. Передай текст через stdin.
- Чтение – `gh issue view <n> --json number,title,body,labels,comments,state,assignees`.
- Поиск – `gh issue list --state open`. Для отбора по метке добавь `--label <label>`.
- Метки – `gh issue edit <n> --add-label <label>` или `--remove-label <label>`. См. `triage-labels.md`.
- Ответ – `gh issue comment <n> --body "..."`. Перед `gh issue close <n>` опубликуй причину отдельным комментарием.

## Подзадачи и зависимости

- Свяжи подзадачу с родителем через `gh issue edit <parent> --add-sub-issue <child>`.
- Укажи зависимость через `gh issue edit <child> --add-blocked-by <blocker>`.
- Проверь число открытых блокирующих задач через `gh api repos/SergeyAlekseevN/transcribe/issues/<n> --jq .issue_dependencies_summary.blocked_by`.
- Если связи недоступны, укажи в начале описания `Part of #<parent>` и `Blocked by: #<n>`. Проверь состояние каждой указанной задачи.

**PRs as a request surface: no.**

## Wayfinding operations

Для `/wayfinder` создай карту с меткой `wayfinder:map`. Свяжи с ней подзадачи и укажи тип каждой меткой `wayfinder:<type>` (`research`, `prototype`, `grilling` или `task`).
Выбери первую по порядку карты открытую подзадачу без исполнителя и открытых блокирующих задач. Назначь её себе через `gh issue edit <n> --add-assignee @me`.
Опубликуй ответ, закрой подзадачу и добавь в карту краткий итог со ссылкой.
