"""Оценка отчёта агента по эталонному списку дефектов (LLM-судья).

    python eval/judge.py reports/requirements-report.json
    python eval/judge.py run.json --doc eval/docs/transfers.md --gold eval/gold-transfers.md
    python eval/judge.py a.json b.json --provider anthropic --model claude-opus-5-5

Судья видит документ, эталон и только подтверждённые замечания отчёта (из JSON). Для каждого
эталонного дефекта он решает, найден ли тот, и отмечает неверные замечания, придирки и дубли.
Строка результата дописывается в eval/results.tsv.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from reqvalidator.config import load_settings  # noqa: E402
from reqvalidator.llm import LLMSession, create_client  # noqa: E402
from reqvalidator.models import AnalysisResult  # noqa: E402


class GoldHit(BaseModel):
    id: str
    found: bool
    evidence: str = Field(
        default="", description="ID замечания отчёта, например «Д-07»; пусто, если не найдено"
    )


class Bad(BaseModel):
    ref: str
    kind: Literal["wrong", "nitpick", "duplicate"]
    reason: str = ""


class Judgement(BaseModel):
    gold: list[GoldHit]
    bad: list[Bad] = Field(default_factory=list)


SYSTEM = "Ты строгий эксперт по ревью требований. Ты оцениваешь качество отчётов о проверке требований."

PROMPT = """Оцени отчёт ИИ-агента, проверявшего документ.

<document>
{doc}
</document>

<gold>
{gold}
</gold>

<findings>
{findings}
</findings>

1. Для КАЖДОГО пункта gold (G01, G02, …) реши, есть ли среди findings замечание, которое по существу описывает этот дефект (общие слова без конкретики не считаются). В evidence укажи ID замечания.
2. Перечисли плохие замечания из findings:
   - wrong — фактически неверное: искажает текст документа или утверждает дефект, которого нет;
   - nitpick — придирка без влияния на реализацию и тестирование;
   - duplicate — повторяет по существу другое замечание (то же место и та же проблема).
   Не помечай хорошие замечания, которых нет в gold, — они допустимы.

Верни JSON: {{"gold": [{{"id": "G01", "found": true, "evidence": "Д-07"}}], "bad": [{{"ref": "Д-12", "kind": "duplicate", "reason": "…"}}]}}."""


def findings_block(res: AnalysisResult) -> str:
    lines = []
    for f in res.findings:
        if f.status != "confirmed":
            continue
        quotes = " / ".join(f"«{e.quote}»" for e in f.evidence[:3])
        where = ", ".join(f.req_ids) or "набор"
        lines.append(
            f"{f.id} | {where} | {f.criterion} | {f.severity} | {f.title}. {f.description} | {quotes}"
        )
    return "\n".join(lines)


def judge(report: Path, doc: Path, gold_path: Path, session: LLMSession) -> str:
    res = AnalysisResult.model_validate_json(report.read_text(encoding="utf-8"))
    gold = gold_path.read_text(encoding="utf-8")
    prompt = PROMPT.format(doc=doc.read_text(encoding="utf-8"), gold=gold, findings=findings_block(res))
    j = session.ask_json("judge", SYSTEM, prompt, Judgement, label=report.stem)

    gold_ids = re.findall(r"^- (G\d+)", gold, flags=re.M)
    critical = set(re.findall(r"^- (G\d+) \[C\]", gold, flags=re.M))
    found = {g.id for g in j.gold if g.found} & set(gold_ids)
    kinds = {k: sum(b.kind == k for b in j.bad) for k in ("wrong", "nitpick", "duplicate")}
    return "\t".join(
        [
            report.stem,
            f"{res.run.provider}/{res.run.model}",
            f"{len(found)}/{len(gold_ids)}",
            f"{len(found & critical)}/{len(critical)}",
            str(res.stats.findings_total),
            str(kinds["wrong"]),
            str(kinds["nitpick"]),
            str(kinds["duplicate"]),
            " ".join(g for g in gold_ids if g not in found),
        ]
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("reports", nargs="+", type=Path, help="JSON-отчёты агента")
    p.add_argument("--doc", type=Path, default=ROOT.parent / "docs" / "requirements.md")
    p.add_argument("--gold", type=Path, default=ROOT / "gold.md")
    p.add_argument("--provider", help="провайдер судьи (по умолчанию как у агента, из .env)")
    p.add_argument("--model", help="модель судьи; лучше другого семейства, чем у проверяемого прогона")
    args = p.parse_args()

    settings = load_settings(provider=args.provider, model=args.model)
    session = LLMSession(
        create_client(settings), max_retries=settings.max_retries, min_interval=settings.min_interval
    )
    out = ROOT / "results.tsv"
    if not out.exists():
        out.write_text(
            "run\tmodel\trecall\tcritical\tfindings\twrong\tnitpick\tduplicate\tmissed\n", encoding="utf-8"
        )
    for report in args.reports:
        row = judge(report, args.doc, args.gold, session)
        print(row)
        with out.open("a", encoding="utf-8") as f:
            f.write(row + "\n")


if __name__ == "__main__":
    main()
