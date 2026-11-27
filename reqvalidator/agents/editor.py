"""Агент-редактор: согласует предлагаемые формулировки требований между собой.

Формулировки пишутся пакетами и могут расходиться друг с другом. Редактор видит их все сразу
вместе с открытыми вопросами и возвращает только изменённые; каждую замену проверяет код.
Если ответ слишком велик, работа делится на две последовательные части.
"""

from __future__ import annotations

import json
import re

from pydantic import Field, field_validator

from reqvalidator.agents.base import Lenient, ListReply, as_text, confirmed_findings, short
from reqvalidator.document import Document
from reqvalidator.llm.base import LLMError, LLMTruncatedError
from reqvalidator.llm.session import LLMSession
from reqvalidator.models import AnalysisResult, RequirementCheck

_SPLIT_OVER = 24_000  # суммарная длина формулировок, начиная с которой одним ответом не обойтись
_MAX_DEPTH = 3
_QUESTION_REF_RE = re.compile(r"(?<![\w-])[ВB]-(\d{1,3})(?!\d)")  # кириллическая или латинская буква


class _Rewrite(Lenient):
    req_id: str = ""
    rewrite: str = ""
    reason: str = ""

    _str = field_validator("req_id", "rewrite", "reason", mode="before")(lambda v: as_text(v))


class _Rewrites(ListReply):
    rewrites: list[_Rewrite] = Field(default_factory=list)


SYSTEM = """Ты — редактор спецификаций требований любой предметной области. Предлагаемые новые формулировки требований написаны независимо друг от друга; ты делаешь их согласованным набором. Источник истины — исходный текст документа. Отвечай одним JSON-объектом без Markdown."""


def _prompt(
    result: AnalysisResult, checks: list[RequirementCheck], current: dict[str, str], editable: list[str]
) -> str:
    known = confirmed_findings(result)
    blocks = []
    for c in checks:
        req = result.requirement(c.req_id)
        source = short(req.evidence.quote, 700) if req else "—"
        findings = "; ".join(f"{i}: {short(known[i].title, 120)}" for i in c.finding_ids if i in known)
        blocks.append(
            f"### {c.req_id}\nИсходный текст: {source}\nЗамечания: {findings or 'нет'}\n"
            f"Формулировка: {current[c.req_id]}"
        )
    questions = "\n".join(
        f"{q.id} (требования: {', '.join(q.req_ids) or '—'}): {q.question} Варианты: "
        + " / ".join(o.text for o in q.options)
        for q in result.questions
    )
    scope = (
        "Изменять можно любые формулировки."
        if len(editable) == len(checks)
        else "Верни изменения ТОЛЬКО для этих требований (остальные даны для согласования с ними): "
        + ", ".join(editable)
    )
    example = {"rewrites": [{"req_id": "ID", "rewrite": "полный новый текст", "reason": "что согласовано"}]}
    parts = "\n\n".join(blocks)
    return f"""ЗАДАЧА: согласовать предлагаемые формулировки между собой.

ПРАВИЛА СОГЛАСОВАННОСТИ
1. Формулировки не противоречат друг другу: одна и та же операция, поле, ситуация описаны везде одинаково (метод вызова, типы и форматы, коды статусов, названия сущностей, значения) — либо выбор явно помечен как открытый во всех местах.
2. Каждая формулировка сохраняет все обязательства своего исходного текста: ничего не удаляй и не добавляй новых решений и значений, которых нет в документе.
3. Нерешённый выбор записывай как «<уточнить В-xx: вариант или вариант>», где В-xx — ID открытого вопроса ниже, а варианты — его варианты. Не выбирай за владельца требования. Если подходящего вопроса нет, пиши «<уточнить: что именно>» и не выдумывай ID.
4. Если формулировка уже согласована, не возвращай её. Номера строк документа в текстах не пиши. Ничего не нужно менять — верни пустой список.
5. rewrite — полный новый текст требования, а не описание правки. reason — одно короткое предложение.

{scope}

ОТКРЫТЫЕ ВОПРОСЫ:
{questions or "нет"}

Формат ответа:
{json.dumps(example, ensure_ascii=False)}

ФОРМУЛИРОВКИ:
{parts}"""


def _refs(text: str) -> set[int]:
    return {int(n) for n in _QUESTION_REF_RE.findall(text or "")}


def _reject_reason(result: AnalysisResult, req_id: str, old: str, new: str) -> str:
    if not new:
        return "пустая замена"
    if len(new) * 3 < len(old):
        return "замена короче трети исходной формулировки"
    req = result.requirement(req_id)
    inherited = _refs(old) | _refs(req.evidence.quote if req else "")
    unknown = _refs(new) - inherited - {n for q in result.questions for n in _refs(q.id)}
    if unknown:
        return "ссылка на несуществующий вопрос " + ", ".join(f"В-{n:02d}" for n in sorted(unknown))
    return ""


def align_rewrites(doc: Document, result: AnalysisResult, session: LLMSession) -> list[str]:
    """Исправляет ``result.checks[*].rewrite`` на месте; возвращает предупреждения."""
    checks = [c for c in result.checks if (c.rewrite or "").strip()]
    if not checks or (len(checks) < 2 and not result.questions):
        return []
    warnings: list[str] = []
    current = {c.req_id: c.rewrite.strip() for c in checks}
    rejected: list[str] = []

    def run(editable: list[str], label: str) -> None:
        reply = session.ask_json(
            "rewrite-align", SYSTEM, _prompt(result, checks, current, editable), _Rewrites, label=label
        )
        for item in reply.rewrites:
            rid, new = item.req_id.strip(), item.rewrite.strip()
            if rid not in editable:
                rejected.append(f"{rid or '—'}: нет такой формулировки в этом запросе")
                continue
            if new == current[rid]:
                continue
            reason = _reject_reason(result, rid, current[rid], new)
            if reason:
                rejected.append(f"{rid}: {reason}")
                continue
            current[rid] = new

    ids = [c.req_id for c in checks]
    failed: list[str] = []
    error = ""

    def work(editable: list[str], depth: int) -> None:
        """Выполнить часть работы; не поместившийся или неудачный запрос делится пополам."""
        nonlocal error
        label = "все формулировки" if len(editable) == len(ids) else f"{editable[0]}–{editable[-1]}"
        oversized = depth == 0 and sum(len(current[i]) for i in editable) > _SPLIT_OVER
        if not (oversized and len(editable) > 1):
            try:
                run(editable, label)
                return
            except LLMError as exc:
                # Обрезанный ответ делим и дальше, прочие сбои — только один раз.
                again = depth == 0 or (isinstance(exc, LLMTruncatedError) and depth < _MAX_DEPTH)
                if len(editable) < 2 or not again:
                    failed.extend(editable)
                    error = str(exc)
                    return
        half = (len(editable) + 1) // 2
        # Последовательно: вторая часть видит уже согласованную первую.
        work(editable[:half], depth + 1)
        work(editable[half:], depth + 1)

    try:
        work(ids, 0)
    except Exception as exc:  # проверка уже выполнена: сбой редактора не должен лишать отчёта
        failed, error = ids, f"{type(exc).__name__}: {exc}"

    for check in checks:
        if current[check.req_id] != check.rewrite.strip():
            check.rewrite = current[check.req_id]
    if failed:
        scope = "" if len(failed) == len(ids) else f" для {', '.join(failed)}"
        warnings.append(
            f"Предлагаемые формулировки не согласованы между собой{scope}, оставлены исходные: {error}"
        )
    if rejected:
        warnings.append(
            f"Редактор формулировок: отклонено замен — {len(rejected)}, оставлены исходные тексты "
            f"({short('; '.join(rejected), 300)})"
        )
    return warnings
