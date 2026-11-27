"""Агент-уточнитель: формулирует вопросы владельцу требований по подтверждённым дефектам.

Модель предлагает кандидатов, а что попадёт в отчёт, решает код:

1. ``clarify`` — кандидаты по критичным и существенным замечаниям и местам «<уточнить…>»;
2. проверки кода: цитата есть в документе, замечание существует, варианты ведут к разным исходам;
3. ``clarify-review`` — скептик ищет ответ в самом документе; вопрос снимается только с дословной
   цитатой, найденной в документе;
4. ``clarify-gaps`` — одна дополнительная попытка для критичных замечаний без вопроса;
5. приоритет, порядок, лимит, идентификаторы и место цитаты вычисляются кодом.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from pydantic import Field, field_validator, model_validator

from reqvalidator.agents.base import (
    Lenient,
    ListReply,
    as_list,
    as_text,
    confirmed_findings,
    finding_line,
    short,
)
from reqvalidator.document import Document, normalize
from reqvalidator.llm.base import LLMError, LLMTruncatedError
from reqvalidator.llm.session import LLMSession
from reqvalidator.models import AnalysisResult, DroppedQuestion, Finding, Question, QuestionOption

MAX_QUESTIONS = 12
_ASK_LIMIT = 14
_MIN_ANSWER_QUOTE = 12  # более короткий фрагмент найдётся где угодно и ничего не доказывает

ADDRESSEES = (
    "владелец продукта",
    "аналитик",
    "архитектор интеграции",
    "информационная безопасность",
    "тестирование",
)
_ADDRESSEE_MARKERS = (
    (r"безопасн|\bиб\b|security", "информационная безопасность"),
    (r"архитект|интеграц|разработ|architect", "архитектор интеграции"),
    (r"тестир|тестиров|\bqa\b|test", "тестирование"),
    (r"аналит|analyst", "аналитик"),
    (r"владел|продукт|бизнес|заказчик|owner|product", "владелец продукта"),
)
_PLACEHOLDER_RE = re.compile(r"<\s*уточнить[^<>]*>", re.I)
_FAVOURITE_RE = re.compile(
    r"\s*[(\[]\s*(?:рекоменд|предпочтит|по умолчанию лучше|recommended)[^)\]]*[)\]]", re.I
)
_LINE_REF_RE = re.compile(r"\bL0*(\d+)(?:\s*[–—-]\s*L?0*(\d+))?\b")
_RANK = {"blocker": 0, "high": 1, "normal": 2}


# ---------------------------------------------------------------------------- схемы ответов
class _Option(Lenient):
    text: str = ""
    outcome: str = ""

    _str = field_validator("text", "outcome", mode="before")(lambda v: as_text(v))

    @model_validator(mode="before")
    @classmethod
    def _from_str(cls, v: Any) -> Any:
        return {"text": v} if isinstance(v, str) else v


class _Candidate(Lenient):
    question: str = ""
    category: str = ""
    addressee: str = ""
    context: str = ""
    quote: str = ""
    line: int | None = None
    options: list[_Option] = Field(default_factory=list)
    risk: str = ""
    finding_ids: list[str] = Field(default_factory=list)

    _str = field_validator("question", "category", "addressee", "context", "quote", "risk", mode="before")(
        lambda v: as_text(v)
    )
    _opts = field_validator("options", mode="before")(lambda v: as_list(v))

    @field_validator("line", mode="before")
    @classmethod
    def _line(cls, v: Any) -> int | None:
        m = re.search(r"\d+", str(v or ""))
        return int(m.group()) if m else None

    @field_validator("finding_ids", mode="before")
    @classmethod
    def _ids(cls, v: Any) -> list[str]:
        return [p for x in as_list(v) for p in re.split(r"[,;\s]+", str(x)) if p]


class _Questions(ListReply):
    questions: list[_Candidate] = Field(default_factory=list)


class _Decision(Lenient):
    id: str = ""
    decision: str = "keep"
    quote: str = ""
    line: int | None = None
    reason: str = ""

    _str = field_validator("id", "decision", "quote", "reason", mode="before")(lambda v: as_text(v))

    @field_validator("line", mode="before")
    @classmethod
    def _line(cls, v: Any) -> int | None:
        m = re.search(r"\d+", str(v or ""))
        return int(m.group()) if m else None

    @property
    def drops(self) -> bool:
        return self.decision.lower().startswith(("drop", "answer", "снят", "удал", "откл"))


class _Decisions(ListReply):
    decisions: list[_Decision] = Field(default_factory=list)


@dataclass
class _Draft:
    question: Question
    paperwork: bool
    line: int


# ---------------------------------------------------------------------------- промпты
SYSTEM = """Ты — аналитик требований. Перед началом разработки ты выясняешь у владельцев требований то, чего команда не может узнать из документа и не вправе решить сама. Любая предметная область.

Правила:
1. Источник истины — только текст документа. Строки пронумерованы в формате «L012| текст».
2. Цитата (quote) — ДОСЛОВНЫЙ непрерывный фрагмент документа: слова подряд, без изменений, пересказа и многоточий, без префикса «L012|».
3. Не выдумывай факты о системе и не выбирай решение за владельца требования.
4. Пиши по-русски, коротко и конкретно. Отвечай одним JSON-объектом без Markdown."""

_EXAMPLE = {
    "questions": [
        {
            "question": "Один вопрос об одном решении, заканчивается знаком «?»",
            "category": "behavior",
            "addressee": ADDRESSEES[0],
            "context": "Что сказано в документе (где именно) и чего не хватает или что чему противоречит",
            "quote": "дословный фрагмент документа",
            "line": 10,
            "options": [
                {
                    "text": "Первый вариант ответа",
                    "outcome": "Что наблюдаемо сделает система или чего ждёт тест",
                },
                {
                    "text": "Второй вариант ответа",
                    "outcome": "Другое наблюдаемое поведение или другой результат теста",
                },
            ],
            "risk": "Что случится, если начать работу без ответа",
            "finding_ids": ["Д-01"],
        }
    ]
}

_RULES = """КОГДА ЗАДАВАТЬ ВОПРОС
- Только если документ не даёт ответа или даёт два несовместимых ответа. Сначала проверь ВЕСЬ документ: требования, таблицы, примеры, критерии приёмки, приложения. Ответ есть в одном месте и не оспорен в другом — вопроса нет.
- Только если от ответа зависит, что построит разработчик или что проверит тестировщик. Опечатки, оформление и то, что исполнитель исправит сам без решения владельца, не спрашивай.

КАКИМ ДОЛЖЕН БЫТЬ ВОПРОС
- Одно решение на вопрос. Если два выбора можно сделать независимо друг от друга — это два вопроса (или оставь более важный). Не перечисляй в одном вопросе несколько тем.
- Понятен без отчёта: называет объект, ситуацию и условие.
- options: от 2 до 4 взаимоисключающих вариантов. У каждого свой outcome — наблюдаемое поведение системы или ожидаемый результат конкретного теста (что на входе, что на выходе). Исходы вариантов обязаны различаться. Не помечай предпочтительный вариант и не добавляй вариант «другое» или «уточнить позже».
- Если в документе есть два несовместимых утверждения, оба должны быть среди вариантов, а в context названы оба места.
- context: 1–3 предложения. risk: 1 предложение.
- Служебные номера строк «L…» не пиши в текстах: называй требование, раздел, таблицу или пример. Номер строки — только в поле line.
- addressee — строго одно из: {roles}.
- category: "behavior" (что делает система), "money" (суммы, расчёты, платежи), "data" (состав, типы, хранение данных) или "document" (оформление и ведение документа: согласования, версии, метаданные, шаблоны).
- quote — фрагмент, к которому относится вопрос (3–25 слов), line — номер его строки.
- finding_ids — только ID из списка замечаний, которые закроет ответ."""


def _document(doc: Document) -> str:
    return f"ДОКУМЕНТ:\n<<<\n{doc.numbered_text()}\n>>>"


def _placeholders(result: AnalysisResult) -> str:
    rows: list[str] = []
    for check in result.checks:
        found = list(dict.fromkeys(_PLACEHOLDER_RE.findall(check.rewrite or "")))
        if found:
            rows.append(
                f"{check.req_id} ({', '.join(check.finding_ids) or '—'}): {short(' '.join(found), 500)}"
            )
    return "\n".join(rows)


def _ask_prompt(doc: Document, important: list[Finding], placeholders: str, limit: int) -> str:
    block = "\n".join(finding_line(f) for f in important)
    return f"""ЗАДАЧА: составить уточняющие вопросы к владельцам требований — не более {limit}, в порядке важности.
Сначала решения, без которых нельзя разрабатывать и тестировать (что делает система, деньги, данные), оформление — в конце и только если осталось место. Каждое замечание уровня critical, требующее решения владельца, должно быть закрыто хотя бы одним вопросом. Лучше меньше точных вопросов, чем много слабых; если спрашивать нечего, верни пустой список.

{_RULES.format(roles=", ".join(ADDRESSEES))}

ПОДТВЕРЖДЁННЫЕ ЗАМЕЧАНИЯ (ID | серьёзность | требования | суть | цитаты):
{block or "нет"}

МЕСТА «<уточнить…>» В ПРЕДЛОЖЕННЫХ ФОРМУЛИРОВКАХ (требование (замечания): что неизвестно). Это подсказки: часть из них может иметь ответ в документе или не стоить вопроса.
{placeholders or "нет"}

Формат ответа (значения — только пример структуры):
{json.dumps(_EXAMPLE, ensure_ascii=False)}

{_document(doc)}"""


def _review_prompt(doc: Document, drafts: list[_Draft], known: dict[str, Finding]) -> str:
    lines = []
    for i, d in enumerate(drafts, 1):
        q = d.question
        options = " / ".join(o.text for o in q.options)
        defects = "; ".join(short(known[x].title, 120) for x in q.finding_ids)
        lines.append(
            f"Q{i} | {q.question} | варианты: {options} | контекст автора: {q.context} | "
            f"найденные дефекты: {defects}"
        )
    example = {
        "decisions": [
            {"id": "Q1", "decision": "keep", "quote": "", "line": None, "reason": ""},
            {
                "id": "Q2",
                "decision": "drop",
                "quote": "дословный фрагмент документа, который прямо отвечает на вопрос",
                "line": 20,
                "reason": "Какой вариант задан этим фрагментом",
            },
        ]
    }
    listing = "\n".join(lines)
    return f"""ЗАДАЧА: ты — скептичный рецензент. Не доверяй автору вопросов: для каждого сам найди в документе ответ.
- drop — только если документ УЖЕ прямо и однозначно отвечает именно на этот вопрос. Приведи в quote дословный фрагмент с ответом и назови в reason выбранный им вариант.
- keep — если ответа нет, он лишь подразумевается или угадывается по аналогии, отвечает на соседний вопрос, либо в документе есть противоречащее ему место (противоречие означает, что ответа нет).
- keep — если вопрос оспаривает само записанное решение: документ его называет, но по найденным дефектам оно противоречит другому месту, невыполнимо, небезопасно или нарушает общепринятые правила, и владелец должен подтвердить или изменить его. Фрагмент с оспариваемым решением ответом не является.

ВОПРОСЫ:
{listing}

Формат ответа (по одному решению на каждый вопрос):
{json.dumps(example, ensure_ascii=False)}

{_document(doc)}"""


def _gaps_prompt(doc: Document, missing: list[Finding], asked: list[_Draft]) -> str:
    block = "\n".join(finding_line(f, 600) for f in missing)
    already = "\n".join(f"- {d.question.question}" for d in asked) or "нет"
    return f"""ЗАДАЧА: критичные замечания ниже остались без вопроса. Для каждого, исправление которого требует решения владельца требования, задай один вопрос. Если решение не нужно или ответ уже есть в документе, вопроса по нему не задавай (пустой список допустим). Не повторяй уже заданные вопросы.

{_RULES.format(roles=", ".join(ADDRESSEES))}

КРИТИЧНЫЕ ЗАМЕЧАНИЯ БЕЗ ВОПРОСА:
{block}

УЖЕ ЗАДАНЫ:
{already}

Формат ответа (значения — только пример структуры):
{json.dumps(_EXAMPLE, ensure_ascii=False)}

{_document(doc)}"""


# ---------------------------------------------------------------------------- проверки кода
def _addressee(raw: str) -> str:
    low = raw.strip().lower().replace("ё", "е")
    if low in ADDRESSEES:
        return low
    for pattern, role in _ADDRESSEE_MARKERS:
        if re.search(pattern, low):
            return role
    return "аналитик"


def _key(text: str) -> str:
    return " ".join(re.findall(r"\w+", normalize(text)))


def _finding_ids(raw: list[str], known: dict[str, Finding]) -> list[str]:
    ids = (x.strip().strip("[]().«»\"'") for x in raw)
    return list(dict.fromkeys(i for i in ids if i in known))


def _options(raw: list[_Option]) -> list[QuestionOption]:
    out: list[QuestionOption] = []
    texts: set[str] = set()
    outcomes: set[str] = set()
    for o in raw:
        text = _FAVOURITE_RE.sub("", o.text).strip()
        outcome = _FAVOURITE_RE.sub("", o.outcome).strip()
        # Сравнение точное: «код 403» и «код 404» похожи как строки, но это разные исходы.
        t, c = _key(text), _key(outcome)
        if not t or not c or t in texts or c in outcomes:
            continue
        texts.add(t)
        outcomes.add(c)
        out.append(QuestionOption(text=text, outcome=outcome))
    return out[:4]


def _shown_quote(doc: Document, quote: str, start: int, end: int, exact: bool) -> str:
    """Цитата для отчёта: при неточном совпадении берётся сам текст документа."""
    text = quote if exact else doc.text_of(start, end)
    text = re.sub(r"\*\*|__|`", "", text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}|[*-])\s+", "", text)
    return " ".join(text.split()).strip("| ")


def _priority(ids: list[str], known: dict[str, Finding], paperwork: bool) -> str:
    severities = {known[i].severity for i in ids}
    if "critical" in severities:
        return "blocker"
    return "high" if "major" in severities and not paperwork else "normal"


def _readable(doc: Document, text: str) -> str:
    """Служебные номера строк «L12» заменить местом, понятным читателю отчёта."""

    def place(m: re.Match) -> str:
        # Обозначение из самого документа (например, «L2») оставляем как есть.
        if re.search(rf"(?<!\w){re.escape(m.group(0))}(?!\w)", doc.text):
            return m.group(0)
        # «в строке L12» не должно превращаться в «в строке строка 12».
        before = m.string[: m.start()].rstrip().lower()
        if doc.format not in ("pdf", "docx") and re.search(r"строк[а-я]*$", before):
            return "–".join(str(int(n)) for n in m.groups() if n)
        return doc.location_label(int(m.group(1)), int(m.group(2) or m.group(1)))

    return _LINE_REF_RE.sub(place, text)


def _gate(
    doc: Document, result: AnalysisResult, known: dict[str, Finding], c: _Candidate
) -> tuple[_Draft | None, str]:
    text = _readable(doc, " ".join(c.question.split()))
    if not text:
        return None, "пустой текст вопроса"
    quote = re.sub(r"^\s*L\d+\|\s*", "", c.quote).strip().strip("«»\"' ")
    match = doc.locate(quote, near=c.line) if quote else None
    if match is None:
        return None, "цитата не найдена в документе"
    ids = _finding_ids(c.finding_ids, known)
    if not ids:
        return None, "нет ссылки на подтверждённое замечание"
    options = [
        QuestionOption(text=_readable(doc, o.text), outcome=_readable(doc, o.outcome))
        for o in _options(c.options)
    ]
    if len(options) < 2:
        return None, "меньше двух вариантов ответа с разными наблюдаемыми исходами"
    paperwork = c.category.strip().lower().startswith(("doc", "paper", "process", "оформ", "док"))
    existing = {r.id for r in result.requirements}
    req_ids = list(dict.fromkeys(r for i in ids for r in known[i].req_ids if r in existing))
    question = Question(
        priority=_priority(ids, known, paperwork),
        addressee=_addressee(c.addressee),
        question=text,
        context=_readable(doc, c.context),
        quote=_shown_quote(doc, quote, match.line_start, match.line_end, match.exact),
        location=doc.location_label(match.line_start, match.line_end),
        options=options,
        risk=_readable(doc, c.risk),
        finding_ids=ids,
        req_ids=req_ids,
    )
    return _Draft(question, paperwork, match.line_start), ""


def _same_question(a: _Draft, b: _Draft) -> bool:
    x, y = _key(a.question.question), _key(b.question.question)
    ratio = SequenceMatcher(None, x, y, autojunk=False).ratio()
    shared = bool(set(a.question.finding_ids) & set(b.question.finding_ids))
    same_line = a.line == b.line
    return x == y or (ratio >= 0.93 and (shared or same_line)) or (ratio >= 0.85 and shared and same_line)


def _admit(
    doc: Document,
    result: AnalysisResult,
    known: dict[str, Finding],
    candidates: list[_Candidate],
    drafts: list[_Draft],
) -> None:
    """Провести кандидатов через проверки и добавить прошедших в ``drafts``, объединяя дубликаты."""
    for c in candidates:
        draft, reason = _gate(doc, result, known, c)
        if draft is None:
            result.dropped_questions.append(DroppedQuestion(question=c.question or "—", reason=reason))
            continue
        twin = next((d for d in drafts if _same_question(d, draft)), None)
        if twin is None:
            drafts.append(draft)
            continue
        kept = twin.question
        kept.finding_ids = list(dict.fromkeys(kept.finding_ids + draft.question.finding_ids))
        kept.req_ids = list(dict.fromkeys(kept.req_ids + draft.question.req_ids))
        twin.paperwork = twin.paperwork and draft.paperwork
        kept.priority = _priority(kept.finding_ids, known, twin.paperwork)
        result.dropped_questions.append(
            DroppedQuestion(
                question=draft.question.question, reason=f"объединён с вопросом «{kept.question}»"
            )
        )


def _review(
    doc: Document,
    result: AnalysisResult,
    session: LLMSession,
    drafts: list[_Draft],
    known: dict[str, Finding],
) -> tuple[list[_Draft], set[str]]:
    """Снять вопросы, на которые документ уже отвечает. Возвращает остаток и ID замечаний снятых."""
    reply = session.ask_json(
        "clarify-review", SYSTEM, _review_prompt(doc, drafts, known), _Decisions, label="вопросы"
    )
    answered: dict[int, str] = {}
    for d in reply.decisions:
        m = re.fullmatch(r"[Qq]?\s*(\d+)", d.id.strip())
        if not m or not d.drops or not 1 <= int(m.group(1)) <= len(drafts):
            continue
        quote = re.sub(r"^\s*L\d+\|\s*", "", d.quote).strip().strip("«»\"' ")
        if len(normalize(quote)) < _MIN_ANSWER_QUOTE:
            continue
        match = doc.locate(quote, near=d.line, min_score=0.92)
        if match is None:
            continue
        where = doc.location_label(match.line_start, match.line_end)
        answered[int(m.group(1)) - 1] = (
            f"в документе уже есть ответ ({where}): «{short(quote, 200)}». {_readable(doc, d.reason)}".strip()
        )
    settled: set[str] = set()
    for i, reason in sorted(answered.items()):
        question = drafts[i].question
        settled.update(question.finding_ids)
        result.dropped_questions.append(DroppedQuestion(question=question.question, reason=reason))
    return [d for i, d in enumerate(drafts) if i not in answered], settled


def _finalize(result: AnalysisResult, drafts: list[_Draft]) -> None:
    drafts = sorted(drafts, key=lambda d: (_RANK[d.question.priority], d.paperwork))
    blockers = sum(d.question.priority == "blocker" for d in drafts)
    keep = max(MAX_QUESTIONS, blockers)
    for d in drafts[keep:]:
        result.dropped_questions.append(
            DroppedQuestion(
                question=d.question.question,
                reason=f"сверх лимита в {MAX_QUESTIONS} вопросов: приоритет ниже, чем у вошедших",
            )
        )
    for i, d in enumerate(drafts[:keep], 1):
        d.question.id = f"В-{i:02d}"
    result.questions = [d.question for d in drafts[:keep]]


# ---------------------------------------------------------------------------- агент
def clarify(doc: Document, result: AnalysisResult, session: LLMSession) -> list[str]:
    """Заполняет ``result.questions`` и ``result.dropped_questions``; возвращает предупреждения."""
    result.questions, result.dropped_questions = [], []
    warnings: list[str] = []
    drafts: list[_Draft] = []
    try:
        known = confirmed_findings(result)
        important = [f for f in known.values() if f.severity in ("critical", "major")]
        important.sort(key=lambda f: f.severity != "critical")
        placeholders = _placeholders(result)
        if not known or not (important or placeholders):
            return warnings

        def ask(limit: int) -> _Questions:
            prompt = _ask_prompt(doc, important, placeholders, limit)
            return session.ask_json("clarify", SYSTEM, prompt, _Questions, label="вопросы")

        try:
            reply = ask(_ASK_LIMIT)
        except LLMTruncatedError:
            reply = ask(_ASK_LIMIT // 2)
        _admit(doc, result, known, reply.questions, drafts)

        settled: set[str] = set()
        if drafts:
            try:
                drafts, settled = _review(doc, result, session, drafts, known)
            except Exception as exc:  # без критика вопросы остаются, но это надо сказать
                warnings.append(f"Вопросы не перепроверены рецензентом: {exc}")

        covered = {i for d in drafts for i in d.question.finding_ids} | settled
        missing = [f for f in important if f.severity == "critical" and f.id not in covered]
        if missing:
            try:
                extra = session.ask_json(
                    "clarify-gaps",
                    SYSTEM,
                    _gaps_prompt(doc, missing, drafts),
                    _Questions,
                    label="критичные без вопроса",
                )
                _admit(doc, result, known, extra.questions, drafts)
            except Exception as exc:
                warnings.append(
                    f"Не удалось дозадать вопросы по критичным замечаниям "
                    f"({', '.join(f.id for f in missing)}): {exc}"
                )
    except LLMError as exc:
        warnings.append(f"Уточняющие вопросы не сформированы: {exc}")
    except Exception as exc:  # проверка уже выполнена: сбой уточнителя не должен лишать отчёта
        warnings.append(f"Уточняющие вопросы не сформированы: {type(exc).__name__}: {exc}")
    _finalize(result, drafts)
    return warnings
