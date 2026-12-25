PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: demo demo-real test

demo:
	$(PYTHON) scripts/01_prepare_data.py --demo
	$(PYTHON) scripts/02_run_reduction.py --demo
	$(PYTHON) scripts/03_run_downstream.py --demo
	$(PYTHON) scripts/04_plot_figures.py --demo

demo-real:
	$(PYTHON) scripts/16_demo_real.py

test:
	$(PYTHON) -m unittest discover -s tests -v
