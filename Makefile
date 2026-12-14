PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: demo test

demo:
	$(PYTHON) scripts/01_prepare_data.py --demo
	$(PYTHON) scripts/02_run_reduction.py --demo
	$(PYTHON) scripts/03_run_downstream.py --demo
	$(PYTHON) scripts/04_plot_figures.py --demo

test:
	$(PYTHON) -m unittest discover -s tests -v
