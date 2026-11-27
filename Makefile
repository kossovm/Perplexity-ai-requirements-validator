# Короткие команды для разработки. Основной запуск: python main.py --input <документ> --output <отчёт>
PY ?= python

.PHONY: install dev lint test run

install:
	$(PY) -m pip install -r requirements.txt

dev:
	$(PY) -m pip install -e ".[dev]"

lint:
	ruff check main.py reqvalidator tests
	ruff format --check main.py reqvalidator tests

test:
	$(PY) -m pytest -q

run:
	$(PY) main.py --input docs/requirements.md --output output/requirements-report.md
