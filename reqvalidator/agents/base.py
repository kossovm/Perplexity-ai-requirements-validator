"""Общее для специализированных агентов: терпимые схемы ответов и представление замечаний."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

from reqvalidator.models import AnalysisResult, Finding


class Lenient(BaseModel):
    """Схема ответа модели: лишние поля игнорируются, ``null`` равносилен отсутствию поля."""

    model_config = ConfigDict(extra="ignore")

    @model_validator(mode="before")
    @classmethod
    def _drop_nulls(cls, v: Any) -> Any:
        if isinstance(v, dict):
            return {k: val for k, val in v.items() if val is not None}
        return v


class ListReply(Lenient):
    """Ответ вида ``{"<ключ>": [...]}``. Пустой список и пустой объект допустимы, чужой ключ — нет."""

    @model_validator(mode="before")
    @classmethod
    def _expected_key(cls, v: Any) -> Any:
        if isinstance(v, dict) and v and not set(v) & set(cls.model_fields):
            raise ValueError("в ответе нет ключа " + ", ".join(cls.model_fields))
        return v


def as_text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, list):
        return "; ".join(as_text(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False)
    return str(v).strip()


def as_list(v: Any) -> list:
    if v is None or v == "":
        return []
    return v if isinstance(v, list) else [v]


def short(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def confirmed_findings(result: AnalysisResult) -> dict[str, Finding]:
    return {f.id: f for f in result.findings if f.status == "confirmed" and f.id}


def finding_line(f: Finding, description: int = 350) -> str:
    quotes = "; ".join(f"«{short(e.quote, 160)}» (L{e.line_start})" for e in f.evidence[:3] if e.line_start)
    return (
        f"{f.id} | {f.severity} | {', '.join(f.req_ids[:4]) or 'набор'} | {short(f.title, 160)} — "
        f"{short(f.description, description)}" + (f" | цитаты: {quotes}" if quotes else "")
    )
