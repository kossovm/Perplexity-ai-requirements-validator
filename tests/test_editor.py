"""Агент-редактор: проверки замен и деление длинной работы."""

from __future__ import annotations

import json

from test_clarifier import DOC, Scripted, make_result

from reqvalidator.agents import editor
from reqvalidator.llm.base import LLMFatalError, LLMResponse, LLMTruncatedError
from reqvalidator.llm.session import LLMSession
from reqvalidator.loaders import load_document
from reqvalidator.models import Question, RequirementCheck

OLD = "Книга выдаётся читателю на четырнадцать календарных дней."
NEW = "Книга выдаётся читателю на <уточнить В-01: 14 дней или 21 день>."


def prepare(tmp_path):
    path = tmp_path / "doc.md"
    path.write_text(DOC, encoding="utf-8")
    result = make_result()
    result.checks = [
        RequirementCheck(req_id="ТР-01", statuses={}, rewrite=OLD),
        RequirementCheck(req_id="ТР-02", statuses={}, rewrite=OLD),
        RequirementCheck(req_id="ТР-03", statuses={}, rewrite=None),
    ]
    result.questions = [Question(id="В-01", question="Какой срок?")]
    return load_document(path), result


def align(tmp_path, reply):
    doc, result = prepare(tmp_path)
    client = Scripted({"rewrite-align": reply})
    warnings = editor.align_rewrites(doc, result, LLMSession(client, max_retries=0))
    return warnings, [c.rewrite for c in result.checks], client


def item(req_id, rewrite):
    return {"req_id": req_id, "rewrite": rewrite, "reason": "согласовано"}


def test_valid_change_is_applied(tmp_path):
    warnings, texts, client = align(tmp_path, {"rewrites": [item("ТР-01", NEW)]})
    assert warnings == [] and texts == [NEW, OLD, None]
    assert len(client.calls) == 1 and "В-01" in client.calls[0][1]


def test_empty_list_changes_nothing(tmp_path):
    warnings, texts, _ = align(tmp_path, {"rewrites": []})
    assert warnings == [] and texts == [OLD, OLD, None]


def test_gates_keep_originals(tmp_path):
    reply = {
        "rewrites": [
            item("ТР-01", "Коротко."),
            item("ТР-02", NEW.replace("В-01", "В-07")),
            item("ТР-03", NEW),
            item("ТР-99", NEW),
        ]
    }
    warnings, texts, _ = align(tmp_path, reply)
    assert texts == [OLD, OLD, None]
    assert "отклонено замен — 4" in warnings[0] and "В-07" in warnings[0]


def test_failure_warns_and_keeps_originals(tmp_path):
    warnings, texts, client = align(tmp_path, LLMFatalError("нет ответа"))
    assert texts == [OLD, OLD, None] and "не согласованы" in warnings[0]
    assert len(client.calls) == 3  # целиком, затем двумя частями


def test_truncated_reply_is_split_in_two(tmp_path):
    class Truncating(Scripted):
        def complete(self, system, prompt, *, json_mode=True, stage=""):
            self.calls.append((stage, prompt))
            if len(self.calls) == 1:
                raise LLMTruncatedError("обрезано")
            rid = "ТР-01" if len(self.calls) == 2 else "ТР-02"
            text = json.dumps({"rewrites": [item(rid, NEW)]}, ensure_ascii=False)
            return LLMResponse(text=text, model="fake-model")

    doc, result = prepare(tmp_path)
    client = Truncating({})
    assert editor.align_rewrites(doc, result, LLMSession(client, max_retries=0)) == []
    assert [c.rewrite for c in result.checks] == [NEW, NEW, None]
    assert NEW in client.calls[2][1]  # вторая часть видит результат первой
