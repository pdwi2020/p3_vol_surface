PYTHON ?= python3
CONFIG ?= configs/p3_config.yaml
ROUGH_OUTPUT ?= results/rough_vol
ROUGH_RESEARCH_ARGS ?=
HORSERACE_ARGS ?=
DATA_ARGS ?=
SURFACE_RESEARCH_ARGS ?=
IMPLIED_RESEARCH_ARGS ?=
VRP_RESEARCH_ARGS ?=
FORECAST_RESEARCH_ARGS ?=

export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export VECLIB_MAXIMUM_THREADS = 1
export NUMEXPR_NUM_THREADS = 1
export MPLBACKEND = Agg
export MPLCONFIGDIR ?= .cache/matplotlib
export XDG_CACHE_HOME ?= .cache

.PHONY: install test lint data surfaces pca research-surfaces research-implied research-forecasts vrp horserace rough research figures clean run backtest download snapshot-today

install:
	"$(PYTHON)" -m pip install -e '.[dev]'

test:
	"$(PYTHON)" -m pytest -q -rs

lint:
	"$(PYTHON)" -m ruff check src scripts tests

data:
	"$(PYTHON)" -m p3.data.build --config "$(CONFIG)" $(DATA_ARGS)

surfaces:
	"$(PYTHON)" -m p3.pipeline --config "$(CONFIG)" --stage surfaces

pca:
	"$(PYTHON)" -m p3.pipeline --config "$(CONFIG)" --stage pca

research-surfaces:
	"$(PYTHON)" -m p3.research.run_surfaces --config "$(CONFIG)" $(SURFACE_RESEARCH_ARGS)

research-implied:
	"$(PYTHON)" -m p3.research.run_implied_variance --config "$(CONFIG)" $(IMPLIED_RESEARCH_ARGS)

research-forecasts:
	"$(PYTHON)" -m p3.research.run_forecasts --config "$(CONFIG)" $(FORECAST_RESEARCH_ARGS)

run:
	"$(PYTHON)" -m p3.pipeline --config "$(CONFIG)"

backtest: run

horserace:
	"$(PYTHON)" scripts/run_forecast_horserace.py $(HORSERACE_ARGS)

rough:
	"$(PYTHON)" -m p3.research.run_roughness --config "$(CONFIG)" $(ROUGH_RESEARCH_ARGS)

vrp:
	"$(PYTHON)" -m p3.research.run_vrp --config "$(CONFIG)" $(VRP_RESEARCH_ARGS)

research:
	@printf '%s\n' '{"status":"unavailable","target":"$@","requires":"historical-data research workflow"}'
	@exit 2

figures:
	"$(PYTHON)" scripts/render_readme_figures.py

download:
	"$(PYTHON)" -m p3.data_loader --config "$(CONFIG)"

snapshot-today:
	"$(PYTHON)" scripts/daily_spy_snapshot.py --config "$(CONFIG)"

clean:
	rm -rf .pytest_cache .ruff_cache build dist
	rm -f .coverage
