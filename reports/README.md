# Отчёты ReqVal

Результат прогона агента по документу из задания [`docs/requirements.md`](../docs/requirements.md).
Три файла ниже записаны агентом и вручную не редактировались.

| Файл | Кому и зачем |
| :--- | :--- |
| [`requirements-report.md`](requirements-report.md) | **основной отчёт** для сдачи |
| [`requirements-report-questions.md`](requirements-report-questions.md) | уточняющие вопросы по адресатам — для отправки владельцам требований |
| [`requirements-report.json`](requirements-report.json) | те же результаты для программ |

## Как читать отчёт

| Если есть | Откройте |
| :--- | :--- |
| 1 минута | [Главное за минуту](requirements-report.md#brief): готовность и критичные дефекты |
| 5 минут | [Вопросы владельцу требований](requirements-report.md#questions) и [Итог](requirements-report.md#verdict) |
| Полный разбор | [Нарезка требований](requirements-report.md#segmentation), [проверка каждого требования](requirements-report.md#individual), [проверка набора](requirements-report.md#set) |

Обозначения: `ТР-…` — требование, `Д-…` — замечание, `В-…` — вопрос; `И1–И9` — критерии отдельного требования,
`Н1–Н8` — критерии набора. Разборы требований свёрнуты: нажмите на строку, чтобы раскрыть.

## Проверить отчёт без обращения к модели

Из корня репозитория:

```bash
python main.py --input docs/requirements.md --verify reports/requirements-report.json
```

Команда сверяет SHA-256 документа, цитаты, ссылки и счётчики сводки.
