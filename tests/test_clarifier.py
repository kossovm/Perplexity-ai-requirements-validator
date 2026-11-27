"""Агент-уточнитель: проверки кода поверх ответов модели."""

from __future__ import annotations

import json

import pytest
from fakes import fake_settings

from reqvalidator.agents.clarifier import MAX_QUESTIONS, clarify
from reqvalidator.llm.base import LLMAbortError, LLMClient, LLMFatalError, LLMResponse
from reqvalidator.llm.session import LLMSession
from reqvalidator.loaders import load_document
from reqvalidator.models import AnalysisResult, Evidence, Finding, Requirement, RunInfo

DOC = """# Библиотека

## Требования

* R-1. Читатель берёт не более пяти книг одновременно.
* R-2. Книга выдаётся на 14 дней.
* R-3. При просрочке система уведомляет читателя.
* R-4. Просроченная книга блокирует новые выдачи.

## Приёмка

Срок выдачи книги составляет 21 день.
"""


class Scripted(LLMClient):
    """Отвечает заранее заданными JSON по этапам; исключение в сценарии — выбрасывается."""

    provider = "fake"

    def __init__(self, replies: dict):
        super().__init__(fake_settings())
        self.replies = replies
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, prompt: str, *, json_mode: bool = True, stage: str = "") -> LLMResponse:
        self.calls.append((stage, prompt))
        reply = self.replies.get(stage, {})
        if isinstance(reply, BaseException):
            raise reply
        return LLMResponse(text=json.dumps(reply, ensure_ascii=False), model="fake-model")


def make_result(severities=("critical", "major", "minor")) -> AnalysisResult:
    run = RunInfo(
        document_title="t",
        document_path="d.md",
        document_format="Markdown",
        document_sha256="0",
        document_lines=12,
        started_at="",
        provider="fake",
        model="fake-model",
        agent_version="0",
    )
    findings = [
        Finding(
            id=f"Д-{i:02d}",
            scope="requirement",
            req_ids=["ТР-01"],
            criterion="И1",
            severity=s,
            title=f"Дефект {i}",
            description="описание",
        )
        for i, s in enumerate(severities, 1)
    ]
    req = Requirement(id="ТР-01", evidence=Evidence(quote="Книга выдаётся на 14 дней."))
    return AnalysisResult(run=run, requirements=[req], findings=findings)


@pytest.fixture
def doc(tmp_path):
    path = tmp_path / "doc.md"
    path.write_text(DOC, encoding="utf-8")
    return load_document(path)


def cand(question="На какой срок выдаётся книга?", **kw) -> dict:
    data = {
        "question": question,
        "category": "behavior",
        "addressee": "Product Owner",
        "context": "Два разных срока.",
        "quote": "Книга выдаётся на 14 дней",
        "line": 6,
        "options": [
            {"text": "14 дней", "outcome": "На 15-й день выдача просрочена"},
            {"text": "21 день", "outcome": "На 15-й день выдача не просрочена"},
        ],
        "risk": "Разные ожидания тестов.",
        "finding_ids": ["Д-01"],
    }
    data.update(kw)
    return data


def ask(doc, result, **replies):
    client = Scripted({k.replace("_", "-"): v for k, v in replies.items()})
    warnings = clarify(doc, result, LLMSession(client, max_retries=0))
    return warnings, [stage for stage, _ in client.calls]


def test_question_is_filled_by_code(doc):
    result = make_result()
    warnings, stages = ask(doc, result, clarify={"questions": [cand()]})
    assert warnings == [] and stages == ["clarify", "clarify-review"]
    (q,) = result.questions
    assert (q.id, q.priority, q.addressee) == ("В-01", "blocker", "владелец продукта")
    assert q.location == doc.location_label(6) and q.req_ids == ["ТР-01"]


@pytest.mark.parametrize(
    "broken, reason",
    [
        ({"quote": "Такого текста в документе нет вовсе"}, "цитата"),
        ({"finding_ids": ["Д-99"]}, "замечание"),
        ({"options": [{"text": "а", "outcome": "то же"}, {"text": "б", "outcome": "То же."}]}, "вариант"),
        ({"options": ["только текст", "без исходов"]}, "вариант"),
    ],
)
def test_gates_reject_with_reason(doc, broken, reason):
    result = make_result(("major",))
    ask(doc, result, clarify={"questions": [cand(**broken)]})
    assert result.questions == []
    assert reason in result.dropped_questions[0].reason


def test_line_markers_are_replaced_for_the_reader(doc):
    result = make_result(("major",))
    ask(doc, result, clarify={"questions": [cand(context="L06 и L11–L12 расходятся.")]})
    assert result.questions[0].context == "строка 6 и строки 11–12 расходятся."


def test_outcomes_differing_by_one_digit_are_distinct(doc):
    options = [{"text": "а", "outcome": "код 403"}, {"text": "б", "outcome": "код 404"}]
    result = make_result(("major",))
    ask(doc, result, clarify={"questions": [cand(options=options)]})
    assert len(result.questions[0].options) == 2


def test_duplicates_are_merged(doc):
    result = make_result()
    twin = cand("На какой срок выдается книга ?", finding_ids=["Д-02"])
    ask(doc, result, clarify={"questions": [cand(), twin]})
    assert [q.finding_ids for q in result.questions] == [["Д-01", "Д-02"]]
    assert "объединён" in result.dropped_questions[0].reason


def test_order_priority_and_limit_keep_all_blockers(doc):
    result = make_result(("critical", "major"))
    topics = [letter * 14 for letter in "абвгдежзиклмнпр"]
    paper = cand("Кто согласует документ?", category="document", finding_ids=["Д-02"])
    majors = [cand(f"Что делать со случаем {t}?", finding_ids=["Д-02"]) for t in topics[:13]]
    blocker = cand("Какой предел выдач действует?")
    ask(doc, result, clarify={"questions": [paper, *majors, blocker]})
    assert len(result.questions) == MAX_QUESTIONS
    assert result.questions[0].priority == "blocker"
    assert all(q.priority == "high" for q in result.questions[1:])
    assert [q.id for q in result.questions][:2] == ["В-01", "В-02"]
    assert sum("лимит" in d.reason for d in result.dropped_questions) == 3

    result = make_result(("critical",))
    many = [cand(f"Что делать со случаем {t}?") for t in topics]
    ask(doc, result, clarify={"questions": many})
    assert len(result.questions) == len(topics)


def test_critic_drops_only_with_found_quote(doc):
    result = make_result(("major",))
    questions = [cand("Сколько книг можно взять?"), cand("Что происходит при просрочке?")]
    decisions = [
        {"id": "Q1", "decision": "drop", "quote": "Читатель берёт не более пяти книг", "line": 5},
        {"id": "Q2", "decision": "drop", "quote": "Выдуманная фраза с ответом на вопрос"},
    ]
    ask(doc, result, clarify={"questions": questions}, clarify_review={"decisions": decisions})
    assert [q.question for q in result.questions] == ["Что происходит при просрочке?"]
    assert "уже есть ответ" in result.dropped_questions[0].reason


def test_gap_call_covers_critical_findings_once(doc):
    result = make_result(("critical", "critical"))
    gap = cand("Блокирует ли просрочка продление?", finding_ids=["Д-02"])
    _, stages = ask(doc, result, clarify={"questions": [cand()]}, clarify_gaps={"questions": [gap]})
    assert stages == ["clarify", "clarify-review", "clarify-gaps"]
    assert [q.id for q in result.questions] == ["В-01", "В-02"]


def test_empty_reply_is_valid(doc):
    result = make_result(("major",))
    warnings, stages = ask(doc, result, clarify={"questions": []})
    assert (warnings, stages, result.questions) == ([], ["clarify"], [])


@pytest.mark.parametrize("error", [LLMFatalError("нет ответа"), LLMAbortError("лимит")])
def test_failures_become_warnings(doc, error):
    result = make_result()
    warnings, _ = ask(doc, result, clarify=error)
    assert warnings and result.questions == []


def test_failed_critic_keeps_questions(doc):
    result = make_result(("major",))
    warnings, _ = ask(doc, result, clarify={"questions": [cand()]}, clarify_review=LLMFatalError("x"))
    assert len(result.questions) == 1 and "не перепроверены" in warnings[0]


def test_wrong_reply_shape_is_not_silently_empty(doc):
    warnings, _ = ask(doc, make_result(), clarify={"items": []})
    assert warnings
