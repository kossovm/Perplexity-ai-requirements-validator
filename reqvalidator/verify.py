"""Проверка готового отчёта без обращения к модели.

``python -m reqvalidator <документ> --verify <отчёт.json>`` заново читает исходный документ и
сверяет с ним сохранённый результат: тот ли это файл, находятся ли цитаты, существуют ли
требования и замечания, на которые ссылается отчёт, и сходятся ли счётчики сводки. Так проверяющий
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
    return problems
