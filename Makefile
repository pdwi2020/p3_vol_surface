VENV := /Volumes/Crucial X9/alpha_engine/.venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest

CONFIG ?= /Volumes/Crucial X9/projects/p3_vol_surface/configs/p3_config.yaml

.PHONY: install download run backtest test notebook clean

install:
	"$(PIP)" install -e .[dev]

download:
	"$(PYTHON)" -m p3.data_loader --config "$(CONFIG)"

run:
	"$(PYTHON)" -m p3.pipeline --config "$(CONFIG)"

backtest: run

test:
	"$(PYTEST)" tests/ -v --cov=src/p3 --cov-report=term-missing

notebook:
	"$(PYTHON)" -m jupyter notebook

clean:
	rm -rf __pycache__ .pytest_cache .coverage

.PHONY: snapshot-today

snapshot-today:
	"$(PYTHON)" scripts/daily_spy_snapshot.py --config "$(CONFIG)"
