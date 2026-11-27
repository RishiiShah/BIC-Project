PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: help setup verify test download-data proposal ablations present clean

help:
	@echo "Available targets:"
	@echo "  make setup          Create Python 3.12 .venv and install dependencies"
	@echo "  make verify         Check dependencies, accelerators (CUDA/MPS/CPU), and dataset"
	@echo "  make test           Run pytest suite"
	@echo "  make download-data  Download and convert Ninapro DB2 subjects 1-10"
	@echo "  make proposal       Run controlled Feed-Forward vs Recurrent SNN experiment"
	@echo "  make ablations      Run hidden_size and beta ablation sweep"
	@echo "  make present        Launch interactive presentation and live inference dashboard"
	@echo "  make clean          Remove temporary outputs and caches"

setup:
	python3.12 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt pytest
	.venv/bin/pip install --no-deps -e .

verify:
	$(PYTHON) scripts/verify_setup.py

test:
	$(PYTEST) -v

download-data:
	$(PYTHON) scripts/download_ninapro_db2.py --subjects 1 2 3 4 5 6 7 8 9 10

proposal:
	$(PYTHON) scripts/run_proposal_comparison.py --config configs/proposal_ff_vs_rlif.json

ablations:
	$(PYTHON) scripts/run_proposal_ablations.py --config configs/proposal_ff_vs_rlif.json

present:
	$(PYTHON) scripts/present_dashboard.py

clean:
	rm -rf outputs .pytest_cache build dist *.egg-info
