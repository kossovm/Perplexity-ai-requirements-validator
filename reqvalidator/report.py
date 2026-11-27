"""Отчёт о проверке на русском языке: Markdown (основной формат) и JSON (машиночитаемая копия)."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from html import escape
from pathlib import Path

from reqvalidator.criteria import BY_CODE, DEFECT_TYPES, INDIVIDUAL, SET, SEVERITIES
from reqvalidator.models import AnalysisResult, Finding, Question

log = logging.getLogger("reqvalidator")

STATUS_ICON = {"pass": "✅", "warn": "⚠️", "fail": "❌", "na": "—"}
STATUS_TEXT = {"pass": "соответствует", "warn": "есть замечания", "fail": "нарушение", "na": "не применимо"}
SEV_ICON = {"critical": "🔴", "major": "🟠", "minor": "🟡"}
READY_TEXT = {
    "ready": ("✅", "можно начинать"),
    "conditional": ("⚠️", "можно начинать с оговорками"),
    "not_ready": ("❌", "нельзя начинать"),
}
KIND_RU = {
    "goal": "цель",
    "functional": "функциональное",
    "ui": "интерфейс",
    "process": "процесс",
    "architecture": "архитектура",
    "nonfunctional": "нефункциональное",
    "data": "данные",
    "integration": "интеграция",
    "api": "API",
    "acceptance": "критерий приёмки",
    "other": "прочее",
}
PROVIDER_RU = {
    "gemini": "Google Gemini API",
    "anthropic": "Anthropic Claude API",
    "openai": "OpenAI-совместимый API",
    "openrouter": "OpenRouter",
    "deepseek": "DeepSeek API",
    "ollama": "Ollama (локально)",
    "claude-cli": "Claude Code CLI",
}
CRITICAL_GROUPS = ("contradiction", "unverifiable", "incomplete")
PRIORITY_TEXT = {"blocker": "⛔ блокирующий", "high": "🔶 высокий", "normal": "▫️ обычный"}
PRIORITY_ORDER = {"blocker": 0, "high": 1, "normal": 2}
QUESTION_FORMS = ("вопрос", "вопроса", "вопросов")
NO_ADDRESSEE = "адресат не указан"


# ---------------------------------------------------------------------------- утилиты
def plural(n: int, forms: tuple[str, str, str]) -> str:
    n_abs = abs(n) % 100
    if 11 <= n_abs <= 14:
        form = forms[2]
    elif n_abs % 10 == 1:
        form = forms[0]
    elif 2 <= n_abs % 10 <= 4:
        form = forms[1]
    else:
        form = forms[2]
    return f"{n} {form}"


REQ_FORMS = ("требование", "требования", "требований")
FIND_FORMS = ("замечание", "замечания", "замечаний")


def cell(text: object) -> str:
    """Безопасное содержимое ячейки Markdown-таблицы."""
    s = "" if text is None else str(text)
    return s.replace("\\", "\\\\").replace("|", "\\|").replace("\r", "").replace("\n", "<br>").strip()


def short(text: str, limit: int = 220) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def fmt_dt(iso: str) -> str:
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    offset = dt.strftime("%z")
    tz = f"UTC{offset[:3]}:{offset[3:]}" if offset else ""
    return dt.strftime("%d.%m.%Y %H:%M:%S") + (f" ({tz})" if tz else "")


def fmt_duration(seconds: float) -> str:
    seconds = round(seconds)
    m, s = divmod(seconds, 60)
    return f"{m} мин {s:02d} с" if m else f"{s} с"


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def sev_label(sev: str) -> str:
    return f"{SEV_ICON[sev]} {SEVERITIES[sev][0].lower()}"


_TRANSLIT = str.maketrans(
    {"Т": "t", "Р": "r", "Д": "d", "О": "o", "В": "v", "т": "t", "р": "r", "д": "d", "о": "o", "в": "v"}
)


def anchor(identifier: str) -> str:
    """Якорь для ID требования, замечания или вопроса: «ТР-05» → «tr-05» (GitHub и любой HTML)."""
    return identifier.translate(_TRANSLIT).lower()


def link(identifier: str) -> str:
    return f"[{identifier}](#{anchor(identifier)})"


def links(ids: list[str]) -> str:
    return ", ".join(link(i) for i in ids)


SECTIONS = (
    ("brief", "Главное за минуту"),
    ("questions", "Вопросы владельцу требований"),
    ("passport", "1. Паспорт прогона"),
    ("method", "2. Методика"),
    ("segmentation", "3. Нарезка требований"),
    ("individual", "4. Проверка каждого требования"),
    ("set", "5. Проверка всего набора"),
    ("summary", "6. Сводка"),
    ("verdict", "7. Итог"),
    ("architecture", "Архитектура прогона"),
    ("appendix", "Приложения"),
)


def crit_label(code: str) -> str:
    c = BY_CODE.get(code)
    return f"{code} {c.name}" if c else code


@contextmanager
def details(out: list[str], summary_html: str, is_open: bool = False) -> Iterator[None]:
    """Сворачиваемый блок. ``summary_html`` — HTML: Markdown внутри <summary> не обрабатывается."""
    out.extend(["<details open>" if is_open else "<details>", f"<summary>{summary_html}</summary>", ""])
    yield
    if out[-1] != "":
        out.append("")
    out.extend(["</details>", ""])


def split_dropped(findings: list[Finding]) -> tuple[list[Finding], list[Finding], list[Finding]]:
    """Не вошедшие в отчёт: отклонённые, объединённые с другими (дубликаты) и без цитаты в документе."""
    rejected = [f for f in findings if f.status == "rejected" and not f.merged_into]
    merged = [f for f in findings if f.status == "rejected" and f.merged_into]
    unverified = [f for f in findings if f.status == "unverified"]
    return rejected, merged, unverified


def ordered_questions(res: AnalysisResult) -> list[Question]:
    """Вопросы по убыванию приоритета; вопросу без ID присваивается номер (копия, результат не меняется)."""
    numbered = [
        q if q.id else q.model_copy(update={"id": f"В-{i:02d}"}) for i, q in enumerate(res.questions, 1)
    ]
    return sorted(numbered, key=lambda q: PRIORITY_ORDER[q.priority])


def one_line(text: str) -> str:
    return " ".join((text or "").split())


# ---------------------------------------------------------------------------- архитектура прогона
# Роль агента → этапы обращений к модели (RunInfo.calls[].stage). Имена — как в журнале прогона.
AGENTS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "Агент-нарезчик",
        "делит документ на отдельные требования и пересматривает строки, не попавшие в нарезку",
        ("segment", "segment-coverage"),
    ),
    ("Инспектор требований", "проверяет требования пакетами по критериям И1–И9", ("check",)),
    (
        "Инспектор набора",
        "отдельные проходы по всему документу: согласованность, полнота, структура",
        ("set-consistency", "set-completeness", "set-structure"),
    ),
    ("Рецензент", "отклоняет ложные срабатывания, объединяет дубликаты, калибрует серьёзность", ("review",)),
    (
        "Агент заключения",
        "обосновывает готовность и расставляет приоритеты (саму готовность определяют правила кода)",
        ("verdict",),
    ),
    (
        "Агент-уточнитель",
        "предлагает вопросы владельцу требований и один раз дозадаёт их по критичным замечаниям без вопроса",
        ("clarify", "clarify-gaps"),
    ),
    (
        "Рецензент вопросов",
        "ищет в документе ответ на каждый вопрос и снимает те, где ответ уже есть",
        ("clarify-review",),
    ),
    ("Агент-редактор", "согласует предлагаемые формулировки между собой", ("rewrite-align",)),
)


def mermaid_flow(res: AnalysisResult) -> list[str]:
    """Схема прогона: только связи, реализованные в коде; необязательные агенты — если вызывались."""
    stages = {c.stage for c in res.run.calls}
    rows = [
        "flowchart TD",
        '    DOC["Документ"] --> LINT["Линтер (код)"]',
        '    LINT --> SEG["Агент-нарезчик"]',
        '    SEG --> COVER{"Код: все строки учтены?"}',
        '    COVER -- "пропущенные и спорные строки<br>возвращаются модели" --> SEG',
        '    COVER --> CHECK["Инспектор требований"]',
        '    CHECK -- "обрезанный, негодный или неполный ответ:<br>пакет дробится и запрашивается снова" --> CHECK',
        '    COVER --> SET["Инспектор набора"]',
        '    CHECK --> QUOTE{"Код: сверка цитат с документом"}',
        "    SET --> QUOTE",
    ]
    if res.run.settings.get("review", True):
        rows += [
            '    QUOTE --> REVIEW["Рецензент"]',
            '    REVIEW -- "отклонить, объединить,<br>изменить серьёзность" --> REG["Реестр замечаний"]',
        ]
    else:
        rows.append('    QUOTE --> REG["Реестр замечаний"]')
    rows += [
        '    REG --> RULES{"Код: сводка и правила готовности"}',
        '    RULES --> VERDICT["Агент заключения"]',
    ]
    last = "VERDICT"
    result_label = "Отчёт и вопросы" if "clarify" in stages else "Отчёт"
    if "clarify" in stages:
        rows += [
            '    VERDICT --> ASK["Агент-уточнитель"]',
            '    ASK --> GATE{"Код: цитата, замечание,<br>разные исходы вариантов"}',
        ]
        tail = "GATE"
        if "clarify-review" in stages:
            rows += [
                '    GATE --> QREV["Рецензент вопросов"]',
                '    QREV -- "снимает вопрос только с цитатой-ответом<br>из документа" --> OPEN',
            ]
        else:
            rows.append(f"    {tail} --> OPEN")
        rows += [
            '    OPEN{"Код: по всем критичным<br>замечаниям есть вопрос?"}',
            '    OPEN -- "нет: один повторный заход" --> GAPS["Агент-уточнитель: дозапрос"]',
            '    GAPS -- "новые вопросы проходят проверки кода" --> LIMIT',
            '    OPEN --> LIMIT{"Код: приоритет, лимит, номера"}',
        ]
        last = "LIMIT"
    if "rewrite-align" in stages:
        rows += [
            f'    {last} --> EDIT["Агент-редактор"]',
            '    EDIT --> SAFE{"Код: проверка каждой замены"}',
        ]
        last = "SAFE"
    rows.append(f'    {last} --> OUT["{result_label}"]')
    return rows


def render_architecture(res: AnalysisResult, w) -> None:
    w(
        "Оркестратор — обычный код с фиксированным порядком этапов: модель не планирует прогон и не выбирает "
        "следующий шаг. Агенты ниже — отдельные роли модели со своими промптами и схемами ответа."
    )
    w("")
    w("| Агент | Роль | Обращений к модели | Время обращений |")
    w("| :--- | :--- | ---: | ---: |")
    known: set[str] = set()
    rows = list(AGENTS)
    for _, _, stages in AGENTS:
        known.update(stages)
    other = tuple(dict.fromkeys(c.stage for c in res.run.calls if c.stage not in known))
    if other:
        rows.append(("Прочие этапы", ", ".join(other), other))
    for name, role, stages in rows:
        calls = [c for c in res.run.calls if c.stage in stages]
        if not calls:
            continue
        cached = sum(c.cached for c in calls)
        failed = sum(not c.ok for c in calls)
        notes = [f"из кэша {cached}"] if cached else []
        if failed:
            notes.append(f"с ошибкой {failed}")
        count = f"{len(calls)}" + (f" ({', '.join(notes)})" if notes else "")
        w(f"| {name} | {cell(role)} | {count} | {fmt_duration(sum(c.duration_s for c in calls))} |")
    w("| Линтер, сверка цитат, сводка и правила готовности | детерминированный код, без модели | 0 | — |")
    w("")
    w("```mermaid")
    for row in mermaid_flow(res):
        w(row)
    w("```")
    w("")
    w(
        "Ещё одна обратная связь действует на каждом обращении: если ответ модели не прошёл проверку схемой, "
        "ей возвращается текст ошибки и запрашивается исправленный ответ. Время обращений суммируется по "
        "вызовам, поэтому при параллельном выполнении может превышать длительность прогона."
    )
    w("")


# ---------------------------------------------------------------------------- вопросы отдельным файлом
def render_questions(res: AnalysisResult, report_name: str = "") -> str:
    """Самостоятельный список вопросов для отправки адресатам: по адресатам, с отметками вариантов."""
    out: list[str] = []
    w = out.append
    req_by_id = {r.id: r for r in res.requirements}
    questions = ordered_questions(res)
    w(f"# Вопросы по требованиям: «{res.run.document_title}»")
    w("")
    if not questions:
        w("Уточняющих вопросов по этому прогону нет.")
        w("")
        return "\n".join(out)
    w(
        f"{plural(len(questions), QUESTION_FORMS)} от агента reqvalidator, прогон {fmt_dt(res.run.started_at)}. "
        "Отметьте один вариант (`[x]`) или впишите свой ответ."
        + (f" Замечания (Д-xx) и требования (ТР-xx) описаны в отчёте `{report_name}`." if report_name else "")
    )
    w("")
    groups: dict[str, list[Question]] = {}
    for q in questions:
        groups.setdefault(one_line(q.addressee) or NO_ADDRESSEE, []).append(q)
    for addressee, group in groups.items():
        w(f"## Кому: {addressee} ({len(group)})")
        w("")
        for q in group:
            w(f"### {q.id} · {PRIORITY_TEXT[q.priority]}")
            w("")
            w(f"**{one_line(q.question)}**")
            w("")
            if q.context:
                w(f"{one_line(q.context)}")
                w("")
            if q.quote:
                w(f"> «{one_line(q.quote)}»" + (f" — {q.location}" if q.location else ""))
                w("")
            for o in q.options:
                w(f"- [ ] {one_line(o.text)}" + (f" → {one_line(o.outcome)}" if o.outcome else ""))
            w("- [ ] Другое: ______")
            w("")
            if q.risk:
                w(f"*Риск, если начать без ответа:* {one_line(q.risk)}")
                w("")
            related = list(q.finding_ids)
            for rid in q.req_ids:
                r = req_by_id.get(rid)
                related.append(f"{rid} ({r.doc_id})" if r and r.doc_id else rid)
            if related:
                w(f"Связано: {', '.join(related)}")
                w("")
    return "\n".join(out)


# ---------------------------------------------------------------------------- Markdown
def render_markdown(res: AnalysisResult) -> str:
    out: list[str] = []
    w = out.append
    run = res.run
    st = res.stats
    v = res.verdict
    req_by_id = {r.id: r for r in res.requirements}
    confirmed = [f for f in res.findings if f.status == "confirmed"]
    by_id = {f.id: f for f in res.findings}

    def ref(rid: str) -> str:
        r = req_by_id.get(rid)
        return f"{link(rid)} ({r.doc_id})" if r and r.doc_id else link(rid)

    def place(r) -> str:
        last = r.section.split(" › ")[-1].strip().lower()
        if r.locator and r.locator.strip().lower() not in (last, r.section.strip().lower()):
            return f"{r.section} · {r.locator}"
        return r.section

    def section(key: str, title: str) -> None:
        w(f'<a id="{key}"></a>')
        w("")
        w(title)
        w("")

    def evidence_lines(f: Finding) -> list[str]:
        rows = []
        for e in f.evidence:
            loc = e.location or "место не найдено"
            note = "" if e.verified else " — цитата не найдена в документе"
            rows.append(f"«{short(e.quote, 260)}» — {loc}{note}")
        return rows

    rendered: set[str] = set()

    def render_finding(f: Finding, with_anchor: bool = True) -> None:
        reqs = ", ".join(ref(x) for x in f.req_ids) if f.req_ids else "набор в целом"
        mark = f'<a id="{anchor(f.id)}"></a>' if with_anchor else ""
        rendered.add(f.id)
        head = f"{mark}**{f.id}** · {sev_label(f.severity)} · {crit_label(f.criterion)} — **{f.title}**"
        w(head + "  ")
        if f.scope == "set":
            w(f"*Затронутые требования:* {reqs}  ")
        if f.description:
            w(f.description + "  ")
        ev = evidence_lines(f)
        if len(ev) == 1:
            w(f"*Где:* {ev[0]}  ")
        elif ev:
            w("*Где:*")
            w("")
            for e in ev:
                w(f"- {e}")
            w("")
        if f.recommendation:
            w(f"*Рекомендация:* {f.recommendation}  ")
        if f.review_note:
            w(f"*Самопроверка:* {f.review_note}  ")
        w("")

    critical = [f for f in confirmed if f.severity == "critical"]
    rejected, merged, unverified = split_dropped(res.findings)
    questions = ordered_questions(res)

    def places_of(f: Finding, limit: int = 4) -> str:
        found = list(dict.fromkeys(e.location or "?" for e in f.evidence if e.verified))
        return "; ".join(found[:limit]) or "—"

    def finding_ref(fid: str) -> str:
        f = by_id.get(fid)
        return link(fid) if f else fid

    # ------------------------------------------------------------ заголовок
    w(f"# Отчёт о проверке требований: «{run.document_title}»")
    w("")
    w(
        "Отчёт сформирован автоматически агентом reqvalidator по результату прогона языковой модели. "
        "Каждое замечание привязано к месту документа: цитаты сверены с исходным текстом агентом, "
        "а номера строк и страниц вычислены по файлу, а не взяты из ответа модели."
    )
    w("")
    w("**Содержание:** " + " · ".join(f"[{title}](#{key})" for key, title in SECTIONS))
    w("")

    # ------------------------------------------------------------ главное за минуту
    section("brief", "## Главное за минуту")
    if v:
        dev_icon, dev_text = READY_TEXT[v.development]
        test_icon, test_text = READY_TEXT[v.testing]
        w("| Готовность | Вывод |")
        w("| :--- | :--- |")
        w(f"| Разработка | {dev_icon} **{dev_text}** |")
        w(f"| Тестирование | {test_icon} **{test_text}** |")
        w("")
        if v.incomplete:
            w("⚠️ **Проверка выполнена не полностью** (подробности — в разделе 7).")
            w("")
    blockers = sum(q.priority == "blocker" for q in questions)
    counts = f"{plural(st.requirements, REQ_FORMS)} · {plural(st.findings_total, FIND_FORMS)}: " + ", ".join(
        f"{SEV_ICON[k]} {st.by_severity.get(k, 0)} {name}"
        for k, name in (("critical", "критичных"), ("major", "существенных"), ("minor", "незначительных"))
    )
    if st.coverage_ratio is not None:
        counts += f" · покрытие критериями приёмки {st.coverage_ratio:.0%}"
    if questions:
        counts += f" · [вопросов владельцу: {len(questions)}](#questions), блокирующих — {blockers}"
    w(counts + ".")
    w("")
    if critical:
        w(f"**Критичные дефекты ({len(critical)}):**")
        w("")
        for f in critical:
            w(f"- {SEV_ICON['critical']} {link(f.id)} · {places_of(f, 2)} — {one_line(f.title)}")
    else:
        w("**Критичных дефектов не выявлено.**")
    w("")
    if v and v.priorities:
        w("**Исправить в первую очередь** (подробно — в [разделе 7](#verdict)):")
        w("")
        for i, p in enumerate(v.priorities[:3], 1):
            ids = p.finding_ids[:4]
            more = f" и ещё {len(p.finding_ids) - len(ids)}" if len(p.finding_ids) > len(ids) else ""
            tail = f" ({', '.join(finding_ref(x) for x in ids)}{more})" if ids else ""
            w(f"{i}. {one_line(p.title)}{tail}")
        w("")

    # ------------------------------------------------------------ вопросы
    section("questions", "## Вопросы владельцу требований")
    if not questions:
        w("Уточняющие вопросы в этом прогоне не сформированы.")
        w("")
    else:
        w(
            "Ответы на эти вопросы нужны, чтобы исправить документ: без решения владельца агент не вправе "
            "выбирать поведение системы за него."
        )
        w("")
        w("| ID | Приоритет | Кому | Вопрос |")
        w("| :--- | :--- | :--- | :--- |")
        for q in questions:
            w(
                f"| {link(q.id)} | {PRIORITY_TEXT[q.priority]} | {cell(q.addressee or NO_ADDRESSEE)} | "
                f"{cell(one_line(q.question))} |"
            )
        w("")
        for q in questions:
            section(
                anchor(q.id),
                f"### {q.id} · {PRIORITY_TEXT[q.priority]} · кому: {one_line(q.addressee) or NO_ADDRESSEE}",
            )
            w(f"**{one_line(q.question)}**")
            w("")
            if q.context:
                w(f"*Контекст:* {one_line(q.context)}")
                w("")
            if q.quote:
                w(f"> «{one_line(q.quote)}»  ")
                w(f"> *{q.location or 'место не указано'}*")
                w("")
            if q.options:
                w("| Вариант ответа | Что изменится |")
                w("| :--- | :--- |")
                for o in q.options:
                    w(f"| {cell(o.text)} | {cell(o.outcome or '—')} |")
                w("")
            if q.risk:
                w(f"*Риск, если начать без ответа:* {one_line(q.risk)}")
                w("")
            related = []
            if q.finding_ids:
                related.append("замечания: " + ", ".join(finding_ref(x) for x in q.finding_ids))
            if q.req_ids:
                related.append("требования: " + ", ".join(ref(x) if x in req_by_id else x for x in q.req_ids))
            if related:
                w("*Связано* — " + "; ".join(related) + ".")
                w("")
    if res.dropped_questions:
        with details(out, f"Отсеянные кандидаты в вопросы: {len(res.dropped_questions)}"):
            for d in res.dropped_questions:
                reason = f" — *{one_line(d.reason)}*" if d.reason else ""
                w(f"- {one_line(d.question)}{reason}")

    # ------------------------------------------------------------ 1. паспорт
    section("passport", "## 1. Паспорт прогона")
    w("| Параметр | Значение |")
    w("| :--- | :--- |")
    w(f"| Название документа | «{cell(run.document_title)}» |")
    size = f"{run.document_lines} строк" + (f", {run.document_pages} стр." if run.document_pages else "")
    w(f"| Файл | `{cell(run.document_path)}` ({cell(run.document_format)}, {size}) |")
    w(f"| SHA-256 файла | `{run.document_sha256}` |")
    w(f"| Дата и время прогона | {fmt_dt(run.started_at)} |")
    w(f"| Длительность прогона | {fmt_duration(run.duration_s)} |")
    provider = PROVIDER_RU.get(run.provider, run.provider)
    reported = ", ".join(f"`{m}`" for m in run.models_reported)
    endpoint = run.settings.get("endpoint")
    via = (
        f", адрес API: {endpoint}"
        if endpoint and run.provider in ("openai", "openrouter", "deepseek")
        else ""
    )
    model_line = f"`{cell(run.model)}` (провайдер: {provider}{via})"
    if reported and run.models_reported != [run.model]:
        model_line += f"; модель по ответу API: {reported}"
    w(f"| Модель | {model_line} |")
    params = []
    s = run.settings
    if s.get("effort"):
        params.append(f"effort: {s['effort']}")
    params.append(
        f"temperature: {s['temperature'] if s.get('temperature') is not None else 'по умолчанию провайдера'}"
    )
    params.append(f"требований в пакете: {s.get('batch_size')}")
    params.append("самопроверка: " + ("включена" if s.get("review") else "выключена"))
    w(f"| Параметры прогона | {cell('; '.join(params))} |")
    w(f"| Версия агента | reqvalidator {cell(run.agent_version)} |")
    w("| Критерии | ISO/IEC/IEEE 29148:2018 п. 5.2.5, 5.2.6, 5.2.7; IEEE Std 830-1998 п. 4.3 |")
    calls = f"{run.llm_calls}" + (f" (+{run.llm_cached_calls} из кэша)" if run.llm_cached_calls else "")
    tokens = f"вход {fmt_int(run.input_tokens)}, выход {fmt_int(run.output_tokens)}"
    w(f"| Обращений к модели | {calls}; токенов: {tokens} |")
    if run.warnings:
        w(f"| Предупреждения прогона | {cell('; '.join(run.warnings))} |")
    w("")

    # ------------------------------------------------------------ 2. методика
    section("method", "## 2. Методика проверки")
    w("Проверка статическая — ревью текста требований до разработки. Этапы прогона:")
    w("")
    w("1. **Чтение документа** и нумерация строк; для PDF — извлечение текста, таблиц и заголовков.")
    w(
        "2. **Статические проверки** без модели: размытые слова и открытые перечни (ISO/IEC/IEEE 29148, п. 5.2.7), "
        "заглушки, незаполненные поля, смешение единиц, HTTP-семантика (приложение А)."
    )
    w(
        "3. **Нарезка** документа моделью на отдельные требования; строки, не попавшие в нарезку, "
        "агент отправляет модели повторно, остаток фиксирует явно (раздел 3)."
    )
    w(
        "4. **Проверка каждого требования** по критериям И1–И9 с учётом всего документа как контекста (раздел 4)."
    )
    w(
        "5. **Проверка набора целиком** — три прохода: согласованность, полнота и покрытие критериями приёмки, "
        "структура и прослеживаемость (раздел 5)."
    )
    w(
        "6. **Сверка цитат**: каждая цитата модели ищется в тексте документа; место (строка, страница) вычисляет агент."
    )
    w(
        "7. **Самопроверка**: модель-рецензент отсеивает ложные срабатывания и дубликаты и калибрует серьёзность "
        "(приложение Б)."
    )
    w(
        "8. **Итог**: готовность к разработке и тестированию определяется правилами агента по числу и типу "
        "подтверждённых дефектов; модель формулирует обоснование и приоритеты исправлений (раздел 7)."
    )
    stages = {c.stage for c in run.calls}
    step = 9
    if "clarify" in stages:
        w(
            f"{step}. **Уточняющие вопросы**: агент-уточнитель предлагает вопросы по дефектам, код проверяет "
            "цитаты и варианты ответа, рецензент вопросов снимает те, на которые документ уже отвечает."
        )
        step += 1
    if "rewrite-align" in stages:
        w(
            f"{step}. **Согласование формулировок**: агент-редактор согласует предлагаемые формулировки между "
            "собой, код проверяет каждую замену."
        )
    w("")
    w("| Код | Критерий | Источник | Что проверяется |")
    w("| :--- | :--- | :--- | :--- |")
    for c in INDIVIDUAL + SET:
        w(f"| {c.code} | {cell(c.name)} | {cell(c.source)} | {cell(c.question)} |")
    w("")
    w("Шкала серьёзности:")
    w("")
    for k, (name, desc) in SEVERITIES.items():
        w(f"- {SEV_ICON[k]} **{name.lower()}** — {desc[0].lower() + desc[1:]}")
    w("")
    w(
        "Обозначения в матрицах: ✅ соответствует; ⚠️ незначительное замечание; ❌ нарушение "
        "(существенное или критичное); — критерий не применим."
    )
    w("")

    # ------------------------------------------------------------ 3. нарезка
    section("segmentation", "## 3. Как агент нарезал требования")
    no_id = st.requirements - st.with_doc_id
    w(
        f"Агент выделил {plural(st.requirements, REQ_FORMS)}. Собственный идентификатор в документе есть у "
        f"{st.with_doc_id}; остальным {no_id} агент присвоил идентификаторы ТР-xx и сохранил дословную цитату."
    )
    w("")
    w("| ID в отчёте | ID в документе | Раздел | Место | Тип | Краткая формулировка | Цитата из документа |")
    w("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in res.requirements:
        w(
            f"| {link(r.id)} | {cell(r.doc_id or '—')} | {cell(place(r))} | {cell(r.evidence.location)} | "
            f"{KIND_RU.get(r.kind, r.kind)} | {cell(r.summary)} | «{cell(r.evidence.quote)}» |"
        )
    w("")
    if res.excluded:
        w("Фрагменты документа, не отнесённые к требованиям (оцениваются на уровне набора):")
        w("")
        w("| Место | Раздел | Причина |")
        w("| :--- | :--- | :--- |")
        for e in res.excluded:
            w(f"| {cell(e.location)} | {cell(e.section)} | {cell(e.reason)} |")
        w("")

    # ------------------------------------------------------------ 4. каждое требование
    section("individual", "## 4. Проверка каждого требования")
    w("### 4.1. Матрица соответствия критериям")
    w("")
    w("| ID | ID в док. | " + " | ".join(c.code for c in INDIVIDUAL) + " | Замечания |")
    w("| :--- | :--- | " + " | ".join(":---:" for _ in INDIVIDUAL) + " | :--- |")
    checks = {c.req_id: c for c in res.checks}
    for r in res.requirements:
        chk = checks.get(r.id)
        marks = [STATUS_ICON[chk.statuses.get(c.code, "na")] if chk else "—" for c in INDIVIDUAL]
        own = [by_id[i] for i in (chk.finding_ids if chk else []) if i in by_id]
        sev = Counter(f.severity for f in own)
        summary = (
            " ".join(f"{SEV_ICON[k]}{sev[k]}" for k in ("critical", "major", "minor") if sev.get(k))
            if own
            else "нет"
        )
        w(f"| {link(r.id)} | {cell(r.doc_id or '—')} | " + " | ".join(marks) + f" | {summary} |")
    w("")
    w("Критерии: " + "; ".join(f"{c.code} — {c.name}" for c in INDIVIDUAL) + ".")
    w("")
    w("### 4.2. Результаты по требованиям")
    w("")
    w(
        "Каждое требование — в сворачиваемом блоке: в заголовке видны оценка и номера замечаний. "
        "Блоки с критичными дефектами развёрнуты."
    )
    w("")

    def requirement_body(r, chk, own: list[Finding], primary: list[Finding]) -> None:
        w(f"> «{r.evidence.quote}»  ")
        w(f"> *{r.evidence.location}; раздел: {place(r) or '—'}; тип: {KIND_RU.get(r.kind, r.kind)}*")
        w("")
        if chk is None or all(s == "na" for s in chk.statuses.values()):
            w("⚠️ Результат проверки не получен (см. предупреждения прогона).")
            w("")
            return
        na = [c.code for c in INDIVIDUAL if chk.statuses.get(c.code) == "na"]
        ok = [c.code for c in INDIVIDUAL if chk.statuses.get(c.code) == "pass"]
        if not own:
            line = "✅ Нарушений не выявлено"
            line += f" (соответствует: {', '.join(ok)}" + (f"; не применимо: {', '.join(na)})" if na else ")")
            w(line + ".")
            w("")
            return
        sev = Counter(f.severity for f in own)
        parts = [f"{SEV_ICON[k]} {sev[k]}" for k in ("critical", "major", "minor") if sev.get(k)]
        bad = [c.code for c in INDIVIDUAL if chk.statuses.get(c.code) in ("fail", "warn")]
        w(
            f"**Оценка:** {plural(len(own), FIND_FORMS)} ({', '.join(parts)}); нарушены критерии: "
            f"{', '.join(bad)}" + (f"; соответствует: {', '.join(ok)}" if ok else "") + "."
        )
        w("")
        for f in primary:
            render_finding(f, with_anchor=False)
        related = [f for f in own if f not in primary]
        if related:
            w("*Дефекты этого требования, описанные в объединённых замечаниях:*")
            w("")
            for f in related:
                where = (
                    "замечание к набору"
                    if f.scope == "set"
                    else "общее замечание с " + ", ".join(x for x in f.req_ids if x != r.id)
                )
                w(
                    f"- {link(f.id)} · {sev_label(f.severity)} · {crit_label(f.criterion)} — {f.title} ({where})"
                )
            w("")
        if chk.rewrite:
            w("**Предлагаемая формулировка:**")
            w("")
            for line in chk.rewrite.strip().splitlines():
                w(f"> {line}" if line.strip() else ">")
            w("")

    for r in res.requirements:
        chk = checks.get(r.id)
        own = [by_id[i] for i in (chk.finding_ids if chk else []) if i in by_id]
        primary = [f for f in own if f.scope == "requirement" and f.req_ids and f.req_ids[0] == r.id]
        sev = Counter(f.severity for f in own)
        if chk is None or all(s == "na" for s in chk.statuses.values()):
            state = "⚠️ не проверено"
            primary = []
        elif not own:
            state = "✅ без замечаний"
        else:
            state = " ".join(f"{SEV_ICON[k]} {sev[k]}" for k in ("critical", "major", "minor") if sev.get(k))
            state += f" · {', '.join(f.id for f in own[:8])}" + (" …" if len(own) > 8 else "")
        # Якоря — снаружи блока, чтобы ссылки работали и при свёрнутом содержимом.
        w("".join(f'<a id="{a}"></a>' for a in [anchor(r.id), *(anchor(f.id) for f in primary)]))
        w("")
        label = r.doc_id or r.locator
        summary = (
            f"<b>{r.id}</b>"
            + (f" · {escape(one_line(label), quote=False)}" if label else "")
            + f" — {escape(short(r.summary, 140), quote=False)} · {state}"
        )
        with details(out, summary, is_open=bool(sev.get("critical"))):
            requirement_body(r, chk, own, primary)

    # ------------------------------------------------------------ 5. набор
    section("set", "## 5. Проверка всего набора требований")
    if res.set_overview:
        w(res.set_overview)
        w("")
    w("### 5.1. Оценка по критериям набора")
    w("")
    w("| Код | Критерий | Источник | Оценка | Замечания | Комментарий |")
    w("| :--- | :--- | :--- | :---: | :--- | :--- |")
    for sc in res.set_checks:
        c = BY_CODE[sc.criterion]
        ids = links(sc.finding_ids) or "—"
        w(
            f"| {c.code} | {cell(c.name)} | {cell(c.source)} | {STATUS_ICON[sc.status]} {STATUS_TEXT[sc.status]} | "
            f"{ids} | {cell(sc.summary)} |"
        )
    w("")
    w("### 5.2. Индивидуальные критерии в масштабе набора")
    w("")
    w("| Критерий | ✅ | ⚠️ | ❌ | — | Доля соответствующих |")
    w("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for c in INDIVIDUAL:
        cnt = Counter(chk.statuses.get(c.code, "na") for chk in res.checks)
        applicable = cnt["pass"] + cnt["warn"] + cnt["fail"]
        share = f"{cnt['pass'] / applicable:.0%}" if applicable else "—"
        w(f"| {c.code} {c.name} | {cnt['pass']} | {cnt['warn']} | {cnt['fail']} | {cnt['na']} | {share} |")
    w("")
    set_findings = [f for f in confirmed if f.scope == "set"]
    w("### 5.3. Замечания к набору требований")
    w("")
    if not set_findings:
        w("Замечаний к набору в целом не выявлено.")
        w("")
    for c in SET:
        group = [f for f in set_findings if f.criterion == c.code]
        if not group:
            continue
        w(f"#### {c.code}. {c.name}")
        w("")
        for f in group:
            render_finding(f)
    # Страховка: ни одно подтверждённое замечание не должно остаться без описания и якоря.
    leftover = [f for f in confirmed if f.id not in rendered]
    if leftover:
        w("#### Прочие замечания")
        w("")
        for f in leftover:
            render_finding(f)
    w("### 5.4. Покрытие требований критериями приёмки")
    w("")
    if res.coverage:
        ratio = st.coverage_ratio
        if ratio is not None:
            w(
                f"Покрыто критериями приёмки: **{ratio:.0%}** проверяемых требований (функциональные, API, данные, "
                "интеграция, нефункциональные, UI, процесс)."
            )
            w("")
        uncovered = sum(not row.covered_by for row in res.coverage)
        with details(
            out, f"Матрица покрытия: строк {len(res.coverage)}, без критериев приёмки — {uncovered}"
        ):
            w("| Требование | Тип | Покрывающие критерии приёмки | Что не покрыто |")
            w("| :--- | :--- | :--- | :--- |")
            for row in res.coverage:
                r = req_by_id.get(row.req_id)
                covered = ", ".join(ref(x) for x in row.covered_by) or "❌ нет"
                w(
                    f"| {ref(row.req_id)} | {KIND_RU.get(r.kind, r.kind) if r else ''} | {cell(covered)} | "
                    f"{cell(row.note or '—')} |"
                )
    else:
        w("Матрица покрытия не получена.")
        w("")

    # ------------------------------------------------------------ 6. сводка
    section("summary", "## 6. Сводка")
    w(
        f"- Выделено требований: **{st.requirements}** (с идентификатором в документе — {st.with_doc_id}, "
        f"идентификатор присвоен агентом — {st.requirements - st.with_doc_id})."
    )
    w(f"- Требований без замечаний: **{st.without_findings}**; с замечаниями: **{st.with_findings}**.")
    w(
        f"- Нарушений (подтверждённых замечаний): **{st.findings_total}** — "
        f"{SEV_ICON['critical']} критичных: **{st.by_severity.get('critical', 0)}**, "
        f"{SEV_ICON['major']} существенных: **{st.by_severity.get('major', 0)}**, "
        f"{SEV_ICON['minor']} незначительных: **{st.by_severity.get('minor', 0)}**; "
        f"к отдельным требованиям — {st.individual_findings}, к набору в целом — {st.set_findings}."
    )
    if st.coverage_ratio is not None:
        w(f"- Покрытие критериями приёмки: **{st.coverage_ratio:.0%}**.")
    w(
        f"- Отклонено при самопроверке: {len(rejected)}; объединено с другими замечаниями (дубликаты): "
        f"{len(merged)}; не подтверждено цитатой: {len(unverified)} ([приложение Б](#appendix-b))."
    )
    w("")
    w("| Критерий | 🔴 | 🟠 | 🟡 | Всего |")
    w("| :--- | ---: | ---: | ---: | ---: |")
    for c in INDIVIDUAL + SET:
        group = [f for f in confirmed if f.criterion == c.code]
        if not group:
            continue
        cnt = Counter(f.severity for f in group)
        w(f"| {c.code} {c.name} | {cnt['critical']} | {cnt['major']} | {cnt['minor']} | {len(group)} |")
    w("")
    w("### Критичные дефекты")
    w("")
    w(
        f"Критичных дефектов: **{len(critical)}**. Первыми идут группы, названные в задании: противоречивые, "
        "непроверяемые и неполные формулировки."
    )
    w("")

    def defect_table(items: list[Finding]) -> None:
        w("| ID | Серьёзность | Требования | Суть | Место |")
        w("| :--- | :--- | :--- | :--- | :--- |")
        for f in items:
            shown = f.req_ids[:4]
            reqs = ", ".join(ref(x) for x in shown) or "набор"
            if len(f.req_ids) > len(shown):
                reqs += f" и ещё {len(f.req_ids) - len(shown)}"
            w(
                f"| {link(f.id)} | {SEV_ICON[f.severity]} | {cell(reqs)} | {cell(f.title)} | "
                f"{cell(places_of(f))} |"
            )
        w("")

    def group_title(g: str) -> str:
        return f"{DEFECT_TYPES[g]} формулировки" if g in CRITICAL_GROUPS else DEFECT_TYPES[g]

    groups = list(CRITICAL_GROUPS) + [k for k in DEFECT_TYPES if k not in CRITICAL_GROUPS]
    for g in groups:
        items = [f for f in critical if f.defect_type == g]
        if not items and g not in CRITICAL_GROUPS:
            continue
        w(f"**{group_title(g)}**")
        w("")
        if items:
            defect_table(items)
        else:
            major_here = sum(f.defect_type == g and f.severity == "major" for f in confirmed)
            w("Критичных не выявлено" + (f" (существенных — {major_here}, см. ниже)." if major_here else "."))
            w("")
    major = [f for f in confirmed if f.severity == "major" and f.defect_type in CRITICAL_GROUPS]
    if major:
        summary = (
            f"{SEV_ICON['major']} Существенные дефекты противоречивых, непроверяемых и неполных формулировок: "
            f"{len(major)}"
        )
        with details(out, summary):
            w("Они не блокируют работу сами по себе, но требуют исправления до утверждения документа.")
            w("")
            for g in CRITICAL_GROUPS:
                items = [f for f in major if f.defect_type == g]
                if items:
                    w(f"**{group_title(g)}**")
                    w("")
                    defect_table(items)

    # ------------------------------------------------------------ 7. итог
    section("verdict", "## 7. Итог")
    if v:
        dev_icon, dev_text = READY_TEXT[v.development]
        test_icon, test_text = READY_TEXT[v.testing]
        w(
            f"**Разработка:** {dev_icon} {dev_text}."
            + (f" {v.development_rationale}" if v.development_rationale else "")
        )
        w("")
        w(
            f"**Тестирование:** {test_icon} {test_text}."
            + (f" {v.testing_rationale}" if v.testing_rationale else "")
        )
        w("")
        if v.incomplete:
            w(
                "⚠️ **Проверка выполнена не полностью:** "
                + "; ".join(v.incomplete)
                + ". Поэтому вывод «можно начинать» не выдаётся; повторите прогон."
            )
            w("")
        if v.summary:
            w(v.summary)
            w("")
        w("### Что исправить в первую очередь")
        w("")
        for i, p in enumerate(v.priorities, 1):
            ids = f" ({links(p.finding_ids)})" if p.finding_ids else ""
            action = f" — {p.action}" if p.action else ""
            w(f"{i}. **{p.title}**{action}{ids}")
            if p.question:
                w(f"   - *Вопрос владельцу требования:* {p.question}")
            if p.acceptance:
                w(f"   - *Пример приёмки после исправления:* {p.acceptance}")
        w("")
        w(
            "*Правило готовности:* разработка — «нельзя», если есть хотя бы один критичный дефект; «с оговорками» — "
            "если есть существенные. Тестирование — «нельзя» при критичных противоречиях, неоднозначностях или "
            "непроверяемости либо покрытии критериями приёмки ниже 50 %; «с оговорками» — при прочих критичных или "
            "существенных дефектах этих типов либо неполном покрытии."
        )
        w("")

    # ------------------------------------------------------------ архитектура прогона
    section("architecture", "## Архитектура прогона")
    render_architecture(res, w)

    # ------------------------------------------------------------ приложения
    section("appendix", "## Приложения")
    w('<a id="appendix-a"></a>')
    w("")
    with details(out, f"<b>Приложение А. Сигналы статического анализатора</b> — {len(res.lint)}"):
        if res.lint:
            w(
                "Сигналы получены без модели и переданы ей как подсказки; подтверждённые дефекты отражены "
                "в разделах 4–5."
            )
            w("")
            w("| Место | Правило | Критерий | Фрагмент | Пояснение |")
            w("| :--- | :--- | :--- | :--- | :--- |")
            for h in res.lint:
                w(
                    f"| {cell(h.location)} | {cell(h.title)} | {h.criterion} | «{cell(short(h.fragment, 80))}» | "
                    f"{cell(h.message)} |"
                )
        else:
            w("Сигналов нет.")
    w('<a id="appendix-b"></a>')
    w("")
    summary = (
        "<b>Приложение Б. Замечания, не вошедшие в отчёт</b> — "
        f"отклонено {len(rejected)}, объединено {len(merged)}, без цитаты {len(unverified)}"
    )
    with details(out, summary):
        if not (rejected or merged or unverified):
            w("Все замечания модели прошли самопроверку.")
        for title, group in (
            ("Отклонены при самопроверке", rejected),
            ("Объединены с другими замечаниями (дубликаты)", merged),
            ("Не подтверждены цитатой из документа", unverified),
        ):
            if not group:
                continue
            w(f"**{title}: {len(group)}**")
            w("")
            w("| ID | Требования | Критерий | Суть | Причина |")
            w("| :--- | :--- | :--- | :--- | :--- |")
            for f in group:
                reqs = ", ".join(ref(x) for x in f.req_ids) or "набор"
                w(
                    f'| <a id="{anchor(f.id)}"></a>{f.id} | {cell(reqs)} | {f.criterion} | {cell(f.title)} | '
                    f"{cell(f.review_note or '')} |"
                )
            w("")
    w('<a id="appendix-c"></a>')
    w("")
    with details(out, f"<b>Приложение В. Журнал обращений к модели</b> — {len(run.calls)}"):
        w("| № | Этап | Пакет | Время, с | Попыток | Токены (вход / выход) | Кэш | Результат |")
        w("| ---: | :--- | :--- | ---: | ---: | :--- | :---: | :--- |")
        for i, c in enumerate(run.calls, 1):
            tok = f"{fmt_int(c.input_tokens or 0)} / {fmt_int(c.output_tokens or 0)}"
            result = "успешно" if c.ok else f"ошибка: {short(c.error or '', 80)}"
            w(
                f"| {i} | {cell(c.stage)} | {cell(c.label)} | {c.duration_s:.1f} | {c.attempts} | {tok} | "
                f"{'да' if c.cached else 'нет'} | {cell(result)} |"
            )
    w(
        f"*Отчёт сформирован: {fmt_dt(run.finished_at or run.started_at)}. "
        f"Машиночитаемая версия результатов — JSON-файл рядом с отчётом.*"
    )
    w("")
    return "\n".join(out)


def write_report(res: AnalysisResult, path: Path, json_path: Path | None = None) -> list[Path]:
    """Записать отчёт. Формат по расширению: .json — только JSON, иначе Markdown (+ JSON рядом)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    data = res.model_dump(mode="json")
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return [path]
    path.write_text(render_markdown(res), encoding="utf-8")
    written.append(path)
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(json_path)
    questions_path = path.with_name(f"{path.stem}-questions.md")
    # Без вопросов файл не создаётся, но оставшийся от прошлого прогона перезаписывается, чтобы не устарел.
    if res.questions or questions_path.exists():
        questions_path.write_text(render_questions(res, path.name), encoding="utf-8")
        log.info("Вопросы владельцу требований: %s", questions_path)
        # Вызывающий код считает вторым элементом списка JSON: без него вопросы в список не добавляются.
        if json_path is not None:
            written.append(questions_path)
    return written
