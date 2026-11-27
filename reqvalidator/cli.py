"""Командная строка: ``python main.py --input <документ> --output <отчёт.md>``.

Равнозначные формы: ``python -m reqvalidator <документ> <отчёт.md>`` и команда ``reqvalidator``.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
import time
from pathlib import Path

from reqvalidator import __version__
from reqvalidator.config import PROVIDERS, ConfigError, load_settings
from reqvalidator.llm import LLMAbortError, LLMError, LLMSession, ResponseCache, create_client
from reqvalidator.loaders import SUPPORTED_SUFFIXES, DocumentError, load_document
from reqvalidator.models import AnalysisResult
from reqvalidator.pipeline import Pipeline, PipelineOptions
from reqvalidator.report import READY_TEXT, write_report
from reqvalidator.verify import verify
from reqvalidator.version import agent_version

log = logging.getLogger("reqvalidator")

EXIT_OK, EXIT_ERROR, EXIT_CONFIG, EXIT_DOCUMENT, EXIT_LLM = 0, 1, 2, 3, 4

PRIORITY_TEXT = {"blocker": "блокирующий", "high": "важный", "normal": "обычный"}
QUESTIONS_IN_SUMMARY = 3


def build_parser() -> argparse.ArgumentParser:
    formats = ", ".join(sorted({s.lstrip(".") for s in SUPPORTED_SUFFIXES}))
    p = argparse.ArgumentParser(
        prog="reqvalidator",
        description=(
            "ИИ-агент статической проверки документа требований по ISO/IEC/IEEE 29148:2018 "
            "и IEEE Std 830-1998. Читает документ, проверяет каждое требование и набор целиком, "
            "записывает отчёт на русском языке."
        ),
        epilog=(
            "Пример: python main.py --input docs/requirements.md --output report.md "
            "(равнозначно: python main.py docs/requirements.md report.md)"
        ),
    )
    p.add_argument("input", nargs="?", type=Path, help=f"файл требований ({formats})")
    p.add_argument(
        "output",
        nargs="?",
        type=Path,
        help="файл отчёта (.md; при расширении .json — только JSON). По умолчанию output/<имя>-report.md",
    )
    p.add_argument(
        "-i",
        "--input",
        dest="input_option",
        type=Path,
        metavar="ФАЙЛ",
        help="файл требований (вместо первого позиционного аргумента)",
    )
    p.add_argument(
        "-o",
        "--output",
        dest="output_option",
        type=Path,
        metavar="ОТЧЁТ",
        help="файл отчёта (вместо второго позиционного аргумента)",
    )
    p.add_argument("--provider", choices=PROVIDERS, help="провайдер LLM (по умолчанию LLM_PROVIDER из .env)")
    p.add_argument("--model", help="модель (по умолчанию из .env, например GEMINI_MODEL)")
    p.add_argument("--effort", help="уровень рассуждений для anthropic / claude-cli (low … max)")
    p.add_argument("--env-file", type=Path, help="путь к файлу настроек (по умолчанию ./.env)")
    p.add_argument(
        "--batch-size", type=int, help="требований в одном запросе проверки (по умолчанию 6, для gemini — 10)"
    )
    p.add_argument("--concurrency", type=int, help="параллельных запросов к модели")
    p.add_argument("--no-review", action="store_true", help="не выполнять этап самопроверки замечаний")
    p.add_argument("--no-cache", action="store_true", help="не использовать кэш ответов модели")
    p.add_argument(
        "--json", dest="json_path", type=Path, help="куда записать JSON (по умолчанию рядом с отчётом)"
    )
    p.add_argument("--no-json", action="store_true", help="не записывать JSON-копию результатов")
    p.add_argument(
        "--verify",
        dest="verify_json",
        type=Path,
        metavar="REPORT.json",
        help="без обращения к модели сверить готовый отчёт (JSON) с документом и выйти",
    )
    p.add_argument("--list-models", action="store_true", help="показать модели, доступные ключу, и выйти")
    p.add_argument("-v", "--verbose", action="store_true", help="подробный журнал")
    p.add_argument("-q", "--quiet", action="store_true", help="только ошибки и итог")
    p.add_argument("--version", action="version", version=f"reqvalidator {__version__}")
    return p


def _setup_logging(verbose: bool, quiet: bool) -> None:
    level = logging.DEBUG if verbose else (logging.WARNING if quiet else logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(message)s" if not verbose else "%(asctime)s %(levelname)s %(message)s")
    )
    root = logging.getLogger("reqvalidator")
    root.handlers[:] = [handler]
    root.setLevel(level)
    root.propagate = False
    for noisy in ("urllib3", "pdfminer", "httpx", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]


def _merge_forms(args: argparse.Namespace) -> str | None:
    """Свести ``--input``/``--output`` к позиционным аргументам; вернуть текст ошибки при конфликте."""
    for name in ("input", "output"):
        option = getattr(args, f"{name}_option")
        if option is None:
            continue
        positional = getattr(args, name)
        if positional is not None:
            return (
                f"Параметр --{name} задан вместе с позиционным аргументом «{positional}». "
                "Используйте одну форму: python main.py --input <документ> --output <отчёт.md>"
            )
        setattr(args, name, option)
    return None


def _write_problem(path: Path) -> str | None:
    """Почему в ``path`` нельзя записать файл (``None`` — можно). Ничего после себя не оставляет."""
    try:
        if path.is_dir():
            return f"{path} — это каталог, а нужен путь к файлу"
        if path.exists():
            with path.open("ab"):  # открытие на дозапись не меняет содержимое
                return None
        parent = path.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if not parent.is_dir():
            return f"{parent} — не каталог, создать в нём {path} нельзя"
        # Если каталог уже есть, проверяем и само имя файла; иначе — ближайший существующий каталог.
        probe = path if parent == path.parent else parent / f".reqvalidator-probe-{os.getpid()}"
        with probe.open("xb"):
            pass
        probe.unlink()
    except (OSError, ValueError) as exc:
        return f"нет возможности записать {path}: {exc}"
    return None


def _questions_path(output: Path) -> Path:
    return output.with_name(f"{output.stem}-questions.md")


def _check_outputs(input_path: Path, output: Path, json_path: Path | None) -> str | None:
    """Проверить пути результатов до обращения к модели, чтобы прогон не пропал на записи."""
    targets = [p for p in (output, json_path) if p is not None]
    side = [_questions_path(output)] if output.name and output.suffix.lower() != ".json" else []
    source = input_path.resolve()
    if any(p.resolve() == source for p in targets + side):
        return f"отчёт перезаписал бы проверяемый документ {input_path}"
    if json_path is not None and json_path.resolve() == output.resolve():
        return f"отчёт и JSON-копия указывают на один файл: {output}"
    for path in targets + side:
        problem = _write_problem(path)
        if problem:
            return problem
    return None


def _print_questions(result: AnalysisResult, output: Path, written: list[Path]) -> None:
    if result.questions:
        shown = result.questions[:QUESTIONS_IN_SUMMARY]
        print(f"Уточняющие вопросы (всего {len(result.questions)}, ниже первые {len(shown)}):")
        for q in shown:
            number = f"{q.id} " if q.id else ""
            to = f" (кому: {q.addressee})" if q.addressee else ""
            print(f"  {number}[{PRIORITY_TEXT[q.priority]}] {q.question}{to}")
    path = _questions_path(output)
    # Без вопросов в этом прогоне оставшийся от прошлого файл не показываем.
    if path.is_file() and (result.questions or path in written):
        print(f"Файл вопросов: {path}")


def _verify(input_path: Path | None, json_path: Path) -> int:
    """Сверка готового отчёта с документом; ключ модели не нужен."""
    if input_path is None:
        log.error(
            "Укажите документ: python main.py --input docs/requirements.md --verify reports/report.json"
        )
        return EXIT_CONFIG
    try:
        doc = load_document(input_path)
    except DocumentError as exc:
        log.error("Ошибка чтения документа: %s", exc)
        return EXIT_DOCUMENT
    try:
        res = AnalysisResult.model_validate_json(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.error("Не удалось прочитать отчёт %s: %s", json_path, exc)
        return EXIT_CONFIG
    problems = verify(doc, res)
    for problem in problems:
        print(f"✗ {problem}")
    confirmed = sum(f.status == "confirmed" for f in res.findings)
    if problems:
        print(f"Отчёт не согласован с документом: расхождений — {len(problems)}")
        return EXIT_ERROR
    print(
        f"Отчёт согласован с документом: SHA-256 совпадает, требований {len(res.requirements)}, "
        f"замечаний {confirmed}, все цитаты найдены, счётчики сводки сходятся"
    )
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose, args.quiet)

    conflict = _merge_forms(args)
    if conflict:
        log.error("%s", conflict)
        return EXIT_CONFIG

    if args.verify_json:
        return _verify(args.input, args.verify_json)

    try:
        settings = load_settings(env_file=args.env_file, provider=args.provider, model=args.model)
        settings = settings.with_overrides(
            effort=args.effort,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
        )
        if args.no_review:
            settings = settings.with_overrides(review=False)
        client = create_client(settings)
    except (ConfigError, LLMError) as exc:
        log.error("Ошибка настройки: %s", exc)
        return EXIT_CONFIG

    if args.list_models:
        try:
            for name in client.list_models():
                print(name)
        except (LLMError, LLMAbortError) as exc:
            log.error("Не удалось получить список моделей: %s", exc)
            return EXIT_LLM
        return EXIT_OK

    if args.input is None:
        build_parser().print_usage(sys.stderr)
        log.error(
            "Укажите путь к файлу требований, например: python main.py --input docs/requirements.md "
            "--output report.md"
        )
        return EXIT_CONFIG

    # Без --output пишем в output/ (в .gitignore), чтобы не перезаписать отчёт, лежащий в репозитории.
    output: Path = args.output or Path("output") / f"{args.input.stem}-report.md"
    if not output.name:  # «.», «/» — у такого пути нет имени файла
        log.error("Ошибка настройки: %s — это каталог, а нужен путь к файлу отчёта", output)
        return EXIT_CONFIG
    json_path = (
        None
        if args.no_json or output.suffix.lower() == ".json"
        else (args.json_path or output.with_suffix(".json"))
    )
    problem = _check_outputs(args.input, output, json_path)
    if problem:
        log.error("Ошибка настройки: %s", problem)
        return EXIT_CONFIG

    try:
        doc = load_document(args.input)
    except DocumentError as exc:
        log.error("Ошибка чтения документа: %s", exc)
        return EXIT_DOCUMENT
    log.info(
        "Документ: «%s» (%s, %d строк%s)",
        doc.title,
        doc.format_name,
        doc.line_count,
        f", {doc.pages} стр." if doc.pages else "",
    )
    log.info("Модель: %s / %s", settings.provider, settings.model_label)

    cache = None if args.no_cache or settings.cache_dir is None else ResponseCache(settings.cache_dir)
    session = LLMSession(
        client,
        max_retries=settings.max_retries,
        min_interval=settings.min_interval,
        cache=cache,
    )
    version = agent_version(ignore_paths=[p for p in (output, json_path) if p])
    pipeline = Pipeline(
        session,
        settings,
        PipelineOptions(
            batch_size=settings.batch_size, concurrency=settings.concurrency, review=settings.review
        ),
    )
    t0 = time.monotonic()
    try:
        result = pipeline.run(doc, version)
    except LLMAbortError as exc:
        log.error("Прогон остановлен, отчёт не записан: %s", exc)
        return EXIT_LLM
    except LLMError as exc:
        log.error("Ошибка обращения к модели, отчёт не записан: %s", exc)
        return EXIT_LLM
    except KeyboardInterrupt:
        log.error("Прервано пользователем")
        return EXIT_ERROR

    try:
        written = write_report(result, output, json_path)
    except OSError as exc:
        log.error("Не удалось записать отчёт: %s", exc)
        return EXIT_ERROR
    st = result.stats
    v = result.verdict
    print(f"Отчёт записан: {output}" + (f" (JSON: {json_path})" if json_path else ""))
    print(
        f"Требований: {st.requirements}; замечаний: {st.findings_total} "
        f"(критичных {st.by_severity.get('critical', 0)}, существенных {st.by_severity.get('major', 0)}, "
        f"незначительных {st.by_severity.get('minor', 0)}); время: {time.monotonic() - t0:.0f} с"
    )
    if v:
        print(f"Итог: разработка — {READY_TEXT[v.development][1]}; тестирование — {READY_TEXT[v.testing][1]}")
    _print_questions(result, output, written)
    for w in result.run.warnings:
        log.warning("Предупреждение: %s", w)
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
