"""Проверка готового отчёта без обращения к модели.

``python -m reqvalidator <документ> --verify <отчёт.json>`` заново читает исходный документ и
сверяет с ним сохранённый результат: тот ли это файл, находятся ли цитаты, существуют ли
требования и замечания, на которые ссылаются отчёт и уточняющие вопросы, и сходятся ли счётчики сводки. Так проверяющий
убеждается, что отчёт относится к этому документу и не был изменён вручную после прогона.
"""

from __future__ import annotations

from collections import Counter

from reqvalidator.document import Document, normalize
from reqvalidator.models import AnalysisResult, Evidence
from reqvalidator.pipeline import clean_text


def _is_line_span(doc: Document, ev: Evidence) -> bool:
    span = doc.text_of(ev.line_start, ev.line_end or ev.line_start)
    return normalize(clean_text(span)) == normalize(ev.quote)


def verify(doc: Document, res: AnalysisResult) -> list[str]:
    """Список расхождений между отчётом и документом; пустой список — отчёт согласован."""
    problems: list[str] = []
    if res.run.document_sha256 != doc.sha256:
        problems.append(
            f"SHA-256 документа {doc.sha256[:12]}… не совпадает с отчётом "
            f"({res.run.document_sha256[:12]}…): отчёт сделан по другому файлу или файл изменён"
        )

    def check_quote(owner: str, ev: Evidence) -> None:
        if not ev.verified:
            return
        hit = doc.locate(ev.quote, near=ev.line_start)
        if hit is None and ev.line_start and _is_line_span(doc, ev):
            return  # цитата — текст диапазона строк, взятый агентом вместо склеенной цитаты модели
        if hit is None:
            problems.append(f"{owner}: цитата не найдена в документе: «{ev.quote[:80]}»")
        elif hit.line_start != ev.line_start:
            problems.append(
                f"{owner}: цитата «{ev.quote[:60]}» находится в строке {hit.line_start}, "
                f"в отчёте указана {ev.line_start}"
            )

    req_ids = {r.id for r in res.requirements}
    for r in res.requirements:
        check_quote(r.id, r.evidence)

    confirmed = [f for f in res.findings if f.status == "confirmed"]
    confirmed_ids = {f.id for f in confirmed}
    for f in confirmed:
        if not f.evidence:
            problems.append(f"{f.id}: замечание без цитаты из документа")
        for ev in f.evidence:
            check_quote(f.id, ev)
        for rid in f.req_ids:
            if rid not in req_ids:
                problems.append(f"{f.id}: ссылка на несуществующее требование {rid}")

    st = res.stats
    by_severity = Counter(f.severity for f in confirmed)
    counters = [
        ("требований", st.requirements, len(res.requirements)),
        ("замечаний", st.findings_total, len(confirmed)),
        ("замечаний к требованиям", st.individual_findings, sum(f.scope == "requirement" for f in confirmed)),
        ("замечаний к набору", st.set_findings, sum(f.scope == "set" for f in confirmed)),
        *(
            (f"замечаний уровня {s}", st.by_severity.get(s, 0), by_severity[s])
            for s in ("critical", "major", "minor")
        ),
    ]
    for name, reported, actual in counters:
        if reported != actual:
            problems.append(f"Сводка: {name} указано {reported}, в реестре {actual}")

    if res.verdict:
        for p in res.verdict.priorities:
            for fid in p.finding_ids:
                if fid not in confirmed_ids:
                    problems.append(f"Итог, «{p.title[:50]}»: ссылка на отсутствующее замечание {fid}")

    for qid, n in Counter(q.id for q in res.questions if q.id).items():
        if n > 1:
            problems.append(f"{qid}: идентификатор вопроса повторяется ({n} раза)")
    for i, q in enumerate(res.questions, 1):
        owner = q.id or f"Вопрос {i}"
        if q.quote:
            problem = _question_quote_problem(doc, q.quote, q.location)
            if problem:
                problems.append(f"{owner}: {problem}")
        for fid in q.finding_ids:
            if fid not in confirmed_ids:
                problems.append(f"{owner}: ссылка на отсутствующее замечание {fid}")
        for rid in q.req_ids:
            if rid not in req_ids:
                problems.append(f"{owner}: ссылка на несуществующее требование {rid}")
    return problems


def _span_of(doc: Document, location: str) -> tuple[int, int] | None:
    """Диапазон строк по подписи места («строка 12», «с. 2, строки 3–5»), как её строит агент."""
    for start in range(1, doc.line_count + 1):
        for end in range(start, min(start + 60, doc.line_count + 1)):
            if doc.location_label(start, end) == location:
                return start, end
    return None


def _question_quote_problem(doc: Document, quote: str, location: str) -> str | None:
    """Цитата вопроса должна быть в документе, причём в указанном месте."""
    span = _span_of(doc, location) if location else None
    hit = doc.locate(quote, near=span[0] if span else None)
    if hit and (not location or doc.location_label(hit.line_start, hit.line_end) == location):
        return None
    # Неточную цитату модели агент заменяет текстом самих строк документа.
    if span and _bare(clean_text(doc.text_of(*span))) == _bare(quote):
        return None
    if hit is None:
        return f"цитата не найдена в документе: «{quote[:80]}»"
    found = doc.location_label(hit.line_start, hit.line_end)
    return f"цитата «{quote[:60]}» находится в другом месте ({found}), в отчёте указано «{location}»"


def _bare(text: str) -> str:
    """Нормализованный текст без разделителей таблиц и разметки по краям."""
    return " ".join(normalize(text).replace("|", " ").split())
