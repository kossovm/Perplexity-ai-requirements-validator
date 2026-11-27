import json
import re

import pytest

from reqvalidator import cli
from reqvalidator.llm import LLMSession
from reqvalidator.loaders import load_document
from reqvalidator.models import CallInfo, DroppedQuestion, Question, QuestionOption
from reqvalidator.pipeline import Pipeline, PipelineOptions
from reqvalidator.report import cell, plural, render_markdown, write_report
from reqvalidator.version import AgentVersion
from tests.fakes import FakeClient

REQUIRED_SECTIONS = (
    "## 1. Паспорт прогона",
    "## 3. Как агент нарезал требования",
    "## 4. Проверка каждого требования",
    "## 5. Проверка всего набора требований",
    "## 6. Сводка",
    "### Критичные дефекты",
    "## 7. Итог",
    "### Что исправить в первую очередь",
)


@pytest.fixture
def result(fixtures):
    client = FakeClient()
    doc = load_document(fixtures / "sample_requirements.md")
    pipe = Pipeline(LLMSession(client, sleep=lambda s: None), client.settings, PipelineOptions(batch_size=3))
    return pipe.run(doc, AgentVersion("1.0.0", commit="abc123def456"))


def test_report_contains_all_required_sections(result):
    md = render_markdown(result)
    pos = [md.index(s) for s in REQUIRED_SECTIONS]
    assert pos == sorted(pos), "разделы идут в порядке, заданном в ТЗ"
    assert "«Сервис бронирования переговорных»" in md
    assert "`fake-model`" in md and "коммит abc123def456" in md
    assert "| [ТР-01](#tr-01) | REQ-1 |" in md
    assert '<a id="tr-01"></a>' in md and "(#d-01)" in md
    assert "*Вопрос владельцу требования:* Какой срок" in md
    assert "*Пример приёмки после исправления:* Дано: 100 запросов" in md
    assert "«Сервис должен быть удобным и надёжным и т.д.»" in md
    assert "Непроверяемые формулировки" in md and "Противоречивые формулировки" in md
    for f in result.findings:
        if f.status == "confirmed":
            assert f"**{f.id}**" in md


def test_report_tables_are_well_formed(result):
    md = render_markdown(result)
    for line in md.splitlines():
        if line.startswith("| ") and not line.startswith("| :") and not line.startswith("| ---"):
            # Экранированные «\|» не должны ломать число колонок.
            unescaped = line.replace("\\|", "")
            assert unescaped.count("|") >= 3


def test_write_report_md_and_json(result, tmp_path):
    md_path, json_path = tmp_path / "out" / "r.md", tmp_path / "out" / "r.json"
    written = write_report(result, md_path, json_path)
    assert written[:2] == [md_path, json_path]
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["run"]["document_title"] == "Сервис бронирования переговорных"
    assert len(data["requirements"]) == 6
    only_json = write_report(result, tmp_path / "only.json")
    assert only_json == [tmp_path / "only.json"]


def test_helpers():
    assert plural(1, ("требование", "требования", "требований")) == "1 требование"
    assert plural(3, ("требование", "требования", "требований")) == "3 требования"
    assert plural(11, ("требование", "требования", "требований")) == "11 требований"
    assert plural(25, ("требование", "требования", "требований")) == "25 требований"
    assert cell("a|b\nc") == "a\\|b<br>c"


# ---------------------------------------------------------------------------- CLI
@pytest.fixture
def fake_cli(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("REQVALIDATOR_CACHE_DIR", "")
    monkeypatch.setenv("LLM_MIN_INTERVAL", "0")  # без пауз бесплатного тарифа Gemini: модель подставная
    monkeypatch.setattr(cli, "create_client", lambda settings: FakeClient(settings))


def test_cli_one_command_run(fake_cli, fixtures, tmp_path, capsys):
    out = tmp_path / "report.md"
    code = cli.main([str(fixtures / "sample_requirements.md"), str(out), "-q"])
    assert code == cli.EXIT_OK
    assert out.is_file() and out.with_suffix(".json").is_file()
    printed = capsys.readouterr().out
    assert "Отчёт записан" in printed and "Итог:" in printed


def test_cli_pdf_input(fake_cli, fixtures, tmp_path):
    out = tmp_path / "pdf-report.md"
    assert cli.main([str(fixtures / "sample_requirements.pdf"), str(out), "-q", "--no-json"]) == cli.EXIT_OK
    assert "(PDF," in out.read_text(encoding="utf-8")
    assert not out.with_suffix(".json").exists()


def test_cli_errors(monkeypatch, fixtures, tmp_path):
    # Нет ключа — ошибка конфигурации с подсказкой.
    assert cli.main([str(fixtures / "sample_requirements.md"), str(tmp_path / "r.md")]) == cli.EXIT_CONFIG
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(cli, "create_client", lambda settings: FakeClient(settings))
    assert cli.main([str(tmp_path / "missing.pdf"), str(tmp_path / "r.md")]) == cli.EXIT_DOCUMENT
    assert cli.main([]) == cli.EXIT_CONFIG


def test_locator_is_not_repeated_when_it_equals_section(result):
    r = result.requirements[0]
    result.requirements[0] = r.model_copy(update={"section": "Часть A › Цели", "locator": "Цели"})
    result.requirements[1] = result.requirements[1].model_copy(update={"locator": "Таблица: поле limit"})
    md = render_markdown(result)
    assert "Часть A › Цели · Цели" not in md and "| Часть A › Цели |" in md
    assert "· Таблица: поле limit" in md


def test_cli_abort_writes_no_report(monkeypatch, fixtures, tmp_path):
    from reqvalidator.llm import LLMAbortError

    class Broke(FakeClient):
        def complete(self, system, prompt, *, json_mode=True, stage=""):
            raise LLMAbortError("ключ отклонён (HTTP 401)")

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("REQVALIDATOR_CACHE_DIR", "")
    monkeypatch.setattr(cli, "create_client", lambda settings: Broke(settings))
    out = tmp_path / "r.md"
    assert cli.main([str(fixtures / "sample_requirements.md"), str(out), "-q"]) == cli.EXIT_LLM
    assert not out.exists()


def test_verify_accepts_own_report_and_catches_tampering(result, fixtures, tmp_path, capsys):
    from reqvalidator.verify import verify

    doc = load_document(fixtures / "sample_requirements.md")
    assert verify(doc, result) == []

    md, js = tmp_path / "r.md", tmp_path / "r.json"
    write_report(result, md, js)
    assert cli.main([str(fixtures / "sample_requirements.md"), "--verify", str(js)]) == cli.EXIT_OK
    assert "согласован" in capsys.readouterr().out

    data = json.loads(js.read_text(encoding="utf-8"))
    data["stats"]["findings_total"] += 1
    data["requirements"][0]["evidence"]["quote"] = "такой цитаты в документе нет вообще"
    js.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert cli.main([str(fixtures / "sample_requirements.md"), "--verify", str(js)]) == cli.EXIT_ERROR
    out = capsys.readouterr().out
    assert "цитата не найдена" in out and "Сводка: замечаний" in out

    other = tmp_path / "other.md"
    other.write_text("# Другой документ\n\nСовсем другой текст.\n", encoding="utf-8")
    assert any("SHA-256" in p for p in verify(load_document(other), result))


# ---------------------------------------------------------------------------- новые разделы отчёта
def _question(result, **kw) -> Question:
    finding = next(f for f in result.findings if f.status == "confirmed" and f.evidence[0].verified)
    ev = finding.evidence[0]
    data = {
        "id": "В-01",
        "priority": "blocker",
        "addressee": "аналитик",
        "question": "Какой срок | считать верным?",
        "quote": ev.quote,
        "location": ev.location,
        "options": [
            QuestionOption(text="Секунда", outcome="тест ждёт ответ за секунду"),
            QuestionOption(text="Минута"),
        ],
        "finding_ids": [finding.id],
        "req_ids": [result.requirements[0].id],
    }
    return Question(**(data | kw))


def _assert_links_resolve(md: str) -> None:
    anchors = re.findall(r'<a id="([^"]+)"></a>', md)
    assert len(anchors) == len(set(anchors)), "якоря не повторяются"
    assert set(re.findall(r"\]\(#([^)]+)\)", md)) <= set(anchors)
    assert md.count("<details") == md.count("</details>")


def test_brief_and_questions_go_first_and_links_resolve(result):
    result.questions = [_question(result)]
    result.dropped_questions = [DroppedQuestion(question="Лишний вопрос?", reason="ответ есть в документе")]
    md = render_markdown(result)
    order = ("## Главное за минуту", "## Вопросы владельцу требований", "## 1. Паспорт прогона")
    assert [md.index(s) for s in order] == sorted(md.index(s) for s in order)
    brief = md[md.index(order[0]) : md.index(order[1])]
    for f in result.findings:
        if f.status == "confirmed" and f.severity == "critical":
            assert f"[{f.id}](#" in brief
    assert f"| [В-01](#v-01) | ⛔ блокирующий | аналитик | {cell('Какой срок | считать верным?')} |" in md
    assert '<a id="v-01"></a>' in md and "Лишний вопрос? — *ответ есть в документе*" in md
    assert "## Архитектура прогона" in md and "```mermaid" in md
    _assert_links_resolve(md)


def test_report_without_questions_and_optional_agents(result):
    result.questions, result.dropped_questions = [], []
    result.run.calls = [c for c in result.run.calls if c.stage not in ("clarify", "clarify-review")]
    result.run.calls = [c for c in result.run.calls if c.stage not in ("clarify-gaps", "rewrite-align")]
    md = render_markdown(result)
    assert "Уточняющие вопросы в этом прогоне не сформированы." in md
    assert "Агент-уточнитель" not in md[md.index("```mermaid") :]
    _assert_links_resolve(md)
    result.run.calls.append(CallInfo(stage="clarify", duration_s=2.0))
    md = render_markdown(result)
    assert "| Агент-уточнитель |" in md and 'ASK["Агент-уточнитель"]' in md


def test_rejected_and_merged_are_counted_separately(result):
    base = next(f for f in result.findings if f.status == "confirmed")
    result.findings = [f for f in result.findings if f.status == "confirmed"] + [
        base.model_copy(update={"id": "О-01", "status": "rejected"}),
        base.model_copy(update={"id": "О-02", "status": "rejected", "merged_into": base.id}),
        base.model_copy(update={"id": "О-03", "status": "rejected", "merged_into": base.id}),
    ]
    md = render_markdown(result)
    assert "Отклонено при самопроверке: 1; объединено с другими замечаниями (дубликаты): 2;" in md


def test_questions_file_is_written_next_to_report(result, tmp_path):
    result.questions = [_question(result), _question(result, id="В-02", addressee="тестирование")]
    md, js = tmp_path / "r.md", tmp_path / "r.json"
    questions = tmp_path / "r-questions.md"
    assert write_report(result, md, js) == [md, js, questions]
    text = questions.read_text(encoding="utf-8")
    assert "## Кому: аналитик (1)" in text and "## Кому: тестирование (1)" in text
    assert "- [ ] Секунда → тест ждёт ответ за секунду" in text
    # Без JSON второй элемент списка не должен выдаваться за JSON.
    assert write_report(result, md) == [md]
    result.questions = []
    write_report(result, md, js)
    assert "вопросов по этому прогону нет" in questions.read_text(encoding="utf-8")


def test_verify_checks_question_quotes_and_links(result, fixtures):
    from reqvalidator.verify import verify

    doc = load_document(fixtures / "sample_requirements.md")
    result.questions = [_question(result)]
    assert verify(doc, result) == []
    result.questions = [
        _question(result, quote="такой цитаты в документе нет вообще"),
        _question(result, id="В-02", location="строка 999", finding_ids=["Д-99"], req_ids=["ТР-99"]),
    ]
    problems = "; ".join(verify(doc, result))
    assert "В-01: цитата не найдена" in problems
    assert "В-02: цитата" in problems and "в другом месте" in problems
    assert "Д-99" in problems and "ТР-99" in problems
