"""Точка входа ``main.py``, формы аргументов, проверка путей отчёта и настройки по умолчанию."""

import subprocess
import sys
from pathlib import Path

import pytest

from reqvalidator import cli
from reqvalidator.config import ConfigError, load_settings
from reqvalidator.models import Question
from tests.fakes import FakeClient

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def fake_cli(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("LLM_MIN_INTERVAL", "0")
    monkeypatch.setenv("REQVALIDATOR_CACHE_DIR", "")
    monkeypatch.setattr(cli, "create_client", lambda settings: FakeClient(settings))


@pytest.fixture
def no_model(fake_cli, monkeypatch):
    """Любое обращение к конвейеру — ошибка теста: пути проверяются до модели."""

    def boom(*_args, **_kwargs):
        raise AssertionError("конвейер не должен запускаться")

    monkeypatch.setattr(cli.Pipeline, "run", boom)


def test_main_py_help_runs_from_another_directory(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 0
    assert "--input" in proc.stdout and "--output" in proc.stdout


@pytest.mark.parametrize(
    "form",
    [
        ["--input", "{doc}", "--output", "{out}"],
        ["-i", "{doc}", "-o", "{out}"],
        ["{doc}", "--output", "{out}"],
        ["{doc}", "{out}"],
    ],
)
def test_argument_forms(fake_cli, fixtures, tmp_path, form):
    out = tmp_path / "report.md"
    values = {"doc": str(fixtures / "sample_requirements.md"), "out": str(out)}
    assert cli.main([a.format(**values) for a in form] + ["-q"]) == cli.EXIT_OK
    assert out.is_file() and out.with_suffix(".json").is_file()


@pytest.mark.parametrize(
    "argv",
    [
        ["a.md", "--input", "b.md"],
        ["--input", "a.md", "b.md"],
        ["a.md", "r.md", "--output", "s.md"],
    ],
)
def test_conflicting_forms(no_model, argv):
    assert cli.main(argv) == cli.EXIT_CONFIG


def test_default_output_does_not_touch_reports(fake_cli, fixtures, tmp_path):
    assert cli.main(["--input", str(fixtures / "sample_requirements.md"), "-q"]) == cli.EXIT_OK
    assert (tmp_path / "output" / "sample_requirements-report.md").is_file()
    assert not (tmp_path / "reports").exists()


def test_bad_output_is_rejected_before_model(no_model, fixtures, tmp_path):
    doc = str(fixtures / "sample_requirements.md")
    (tmp_path / "folder").mkdir()
    (tmp_path / "file").write_text("x", encoding="utf-8")
    (tmp_path / "q-questions.md").mkdir()
    bad = [
        ["-o", str(tmp_path / "folder")],
        ["-o", "."],
        ["-o", str(tmp_path / "q.md")],
        ["-o", str(tmp_path / "file" / "r.md")],
        ["-o", str(tmp_path / "r.md"), "--json", str(tmp_path / "folder")],
        ["-o", str(tmp_path / "r.md"), "--json", str(tmp_path / "r.md")],
    ]
    for extra in bad:
        assert cli.main(["-i", doc, *extra]) == cli.EXIT_CONFIG, extra


def test_output_cannot_overwrite_document(no_model, tmp_path):
    doc = tmp_path / "spec.md"
    doc.write_text("# Требования\n\nСистема должна сохранять запись.\n", encoding="utf-8")
    before = doc.read_bytes()
    assert cli.main(["-i", str(doc), "-o", str(doc)]) == cli.EXIT_CONFIG
    assert doc.read_bytes() == before


def test_path_check_leaves_nothing_behind(tmp_path):
    existing = tmp_path / "old.md"
    existing.write_text("старый отчёт", encoding="utf-8")
    assert cli._write_problem(existing) is None
    assert cli._write_problem(tmp_path / "new.md") is None
    assert cli._write_problem(tmp_path / "a" / "b" / "new.md") is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["old.md"]
    assert existing.read_text(encoding="utf-8") == "старый отчёт"


def test_summary_shows_first_three_questions(fake_cli, fixtures, tmp_path, monkeypatch, capsys):
    run = cli.Pipeline.run

    def with_questions(self, doc, version):
        result = run(self, doc, version)
        result.questions = [Question(id=f"В-0{i}", question=f"Вопрос номер {i}?") for i in range(1, 5)]
        return result

    monkeypatch.setattr(cli.Pipeline, "run", with_questions)
    out = tmp_path / "report.md"
    (tmp_path / "report-questions.md").write_text("вопросы", encoding="utf-8")
    assert cli.main(["-i", str(fixtures / "sample_requirements.md"), "-o", str(out), "-q"]) == cli.EXIT_OK
    printed = capsys.readouterr().out
    assert "Вопрос номер 3?" in printed and "Вопрос номер 4?" not in printed
    assert "report-questions.md" in printed


def test_batch_size_defaults(monkeypatch):
    monkeypatch.delenv("REQVALIDATOR_BATCH_SIZE", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert load_settings(provider="gemini").batch_size == 10
    assert load_settings(provider="claude-cli").batch_size == 6
    assert load_settings(provider="gemini").with_overrides(batch_size=3).batch_size == 3
    monkeypatch.setenv("REQVALIDATOR_BATCH_SIZE", "4")
    assert load_settings(provider="gemini").batch_size == 4


@pytest.mark.parametrize(
    "content",
    [
        "# настройки\nGEMINI_API_KEY=k\n".encode("cp1251"),
        "GEMINI_API_KEY=k\n".encode("utf-16"),
        b"GEMINI_API_KEY=k\n" + "LLM_PROVIDER=gemini\r\n".encode("utf-16-le"),
    ],
)
def test_env_file_in_wrong_encoding(fixtures, tmp_path, content):
    env = tmp_path / "settings.env"
    env.write_bytes(content)
    with pytest.raises(ConfigError, match="UTF-8"):
        load_settings(env_file=env)
    argv = ["-i", str(fixtures / "sample_requirements.md"), "--env-file", str(env)]
    assert cli.main(argv) == cli.EXIT_CONFIG


def test_env_file_with_bom(tmp_path, monkeypatch):
    # load_dotenv пишет в os.environ напрямую: регистрируем переменную, чтобы monkeypatch её убрал.
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.delenv("GEMINI_API_KEY")
    env = tmp_path / "settings.env"
    env.write_bytes("GEMINI_API_KEY=abc\n".encode("utf-8-sig"))
    assert load_settings(env_file=env).api_key == "abc"
