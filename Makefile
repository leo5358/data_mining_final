PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
EXPERIMENT_ENV ?= .venv
EXPERIMENT_PYTHON = $(EXPERIMENT_ENV)/bin/python
EXPERIMENT_ARGS ?=

.PHONY: demo demo-real test experiment

demo:
	$(PYTHON) scripts/01_prepare_data.py --demo
	$(PYTHON) scripts/02_run_reduction.py --demo
	$(PYTHON) scripts/03_run_downstream.py --demo
	$(PYTHON) scripts/04_plot_figures.py --demo

demo-real:
	$(PYTHON) scripts/16_demo_real.py

test:
	$(PYTHON) -m unittest discover -s tests -v

experiment: export OPENBLAS_NUM_THREADS := 1
experiment: export OMP_NUM_THREADS := 1
experiment: export MKL_NUM_THREADS := 1
experiment: export NUMBA_NUM_THREADS := 1
experiment: export VECLIB_MAXIMUM_THREADS := 1
experiment:
	@python="$(EXPERIMENT_PYTHON)"; \
	if [ ! -x "$$python" ]; then python=$$(command -v python3.12 || echo "$(PYTHON)"); fi; \
	"$$python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "請使用 Python 3.12，或用 EXPERIMENT_ENV 指定其他虛擬環境。")' || exit 1; \
	if [ ! -x "$(EXPERIMENT_PYTHON)" ]; then \
		"$$python" -m venv "$(EXPERIMENT_ENV)"; \
	fi
	@"$(EXPERIMENT_PYTHON)" -c 'import pip' 2>/dev/null || "$(EXPERIMENT_PYTHON)" -m ensurepip
	"$(EXPERIMENT_PYTHON)" -m pip install -q --disable-pip-version-check -r requirements-minilm.txt -r requirements-umap.txt
	"$(EXPERIMENT_PYTHON)" scripts/01_prepare_data.py $(if $(filter --demo,$(EXPERIMENT_ARGS)),,--download) $(EXPERIMENT_ARGS)
	"$(EXPERIMENT_PYTHON)" scripts/17_experiment.py $(EXPERIMENT_ARGS)
