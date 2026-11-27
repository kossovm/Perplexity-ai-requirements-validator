"""Контрольные документы: находит ли агент заложенное противоречие и не выдумывает ли его в чистом тексте.

    python eval/controls.py --run --provider anthropic --model claude-haiku-5-5
    python eval/controls.py                      # пересчитать по уже сохранённым отчётам

В eval/controls лежат шесть коротких финтех-спецификаций из проекта «Просвет»: два документа
согласованы, в четырёх заложено по одному дефекту (labels.json). Подсчёт без модели: дефект
засчитан, если одно подтверждённое замечание содержит якорные подстроки каждой его стороны.
Для чистых документов считаются критичные замечания и замечания о противоречиях — их быть не должно.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from reqvalidator import cli  # noqa: E402
from reqvalidator.document import normalize  # noqa: E402
from reqvalidator.models import AnalysisResult, Finding  # noqa: E402

CONTRADICTION = {"И8", "Н2"}  # корректность требования и согласованность набора


def _text(f: Finding) -> str:
    return normalize(" ".join([f.title, f.description, *(e.quote for e in f.evidence)]))


def found(label: dict, findings: list[Finding]) -> bool:
    for f in findings:
        text = _text(f)
        anchors = all(any(normalize(a) in text for a in anchor["any"]) for anchor in label["anchors"])
        mentions = all(normalize(m) in text for m in label.get("mentions", []))
        if anchors and mentions:
            return True
    return False


def score(out_dir: Path) -> int:
    labels = json.loads((ROOT / "controls" / "labels.json").read_text(encoding="utf-8"))["cases"]
    planted = hit = clean = clean_ok = 0
    print("документ\tзаложено\tнайдено\tзамечаний\tкритичных\tо противоречиях")
    for name, expected in labels.items():
        path = out_dir / f"{name}.json"
        if not path.is_file():
            print(f"{name}\tнет отчёта {path}")
            continue
        res = AnalysisResult.model_validate_json(path.read_text(encoding="utf-8"))
        confirmed = [f for f in res.findings if f.status == "confirmed"]
        critical = sum(f.severity == "critical" for f in confirmed)
        contradictions = sum(f.criterion in CONTRADICTION for f in confirmed)
        hits = sum(found(label, confirmed) for label in expected)
        planted += len(expected)
        hit += hits
        if not expected:
            clean += 1
            clean_ok += critical == 0 and contradictions == 0
        print(f"{name}\t{len(expected)}\t{hits}\t{len(confirmed)}\t{critical}\t{contradictions}")
    print(
        f"\nЗаложенных дефектов найдено: {hit}/{planted}. Чистых документов без ложных противоречий: {clean_ok}/{clean}."
    )
    return 0 if hit == planted and clean_ok == clean else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", action="store_true", help="сначала прогнать агента по контрольным документам")
    p.add_argument("--provider")
    p.add_argument("--model")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "controls")
    args = p.parse_args()
    if args.run:
        extra = [
            x for pair in (("--provider", args.provider), ("--model", args.model)) if pair[1] for x in pair
        ]
        for doc in sorted((ROOT / "controls").glob("*.md")):
            code = cli.main([str(doc), str(args.out / f"{doc.stem}.md"), "-q", *extra])
            if code != cli.EXIT_OK:
                return code
    return score(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
