PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: help setup verify test download-data proposal ablations benchmark envelope envelope-jitter calibrate ci-smoke present clean

help:
	@echo "Available targets (override the interpreter with PYTHON=...):"
	@echo "  make setup           Create Python 3.12 .venv and install dependencies"
	@echo "  make verify          Check dependencies, accelerators, dataset, and frozen run records"
	@echo "  make test            Run pytest suite"
	@echo "  make ci-smoke        1-epoch synthetic FF vs RLIF run on CPU (no dataset needed)"
	@echo "  make download-data   Download and convert Ninapro DB2 subjects 1-10"
	@echo "  make proposal        Run controlled Feed-Forward vs Recurrent SNN experiment"
	@echo "  make ablations       Run hidden_size and beta ablation sweep"
	@echo "  make benchmark       Run 8-epoch cross-subject SNN vs ANN benchmark"
	@echo "  make envelope        Train log-envelope ANN and SNN (30 epochs)"
	@echo "  make envelope-jitter Train log-envelope models with channel-gain jitter 0.35"
	@echo "  make calibrate       One-repetition personalization of the envelope checkpoints"
	@echo "  make present         Launch interactive presentation and live inference dashboard"
	@echo "  make clean           Remove temporary outputs and caches"

setup:
	python3.12 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt pytest
	.venv/bin/pip install --no-deps -e .

verify:
	$(PYTHON) scripts/verify_setup.py

test:
	$(PYTEST) -v

ci-smoke:
	$(PYTHON) scripts/run_proposal_comparison.py --synthetic --epochs 1 --device cpu --output-dir outputs/ci_smoke
	test -s outputs/ci_smoke/comparison_metrics.json

download-data:
	$(PYTHON) scripts/download_ninapro_db2.py --subjects 1 2 3 4 5 6 7 8 9 10

proposal:
	$(PYTHON) scripts/run_proposal_comparison.py --config configs/proposal_ff_vs_rlif.json

ablations:
	$(PYTHON) scripts/run_proposal_ablations.py --config configs/proposal_ff_vs_rlif.json

benchmark:
	$(PYTHON) scripts/run_snn_vs_ann_benchmark.py --device cpu --epochs 8

envelope:
	$(PYTHON) scripts/train_envelope_models.py --device cpu

envelope-jitter:
	$(PYTHON) scripts/train_envelope_models.py --device cpu --gain-jitter 0.35 --output-dir outputs/envelope_gain_jitter

calibrate:
	$(PYTHON) scripts/calibrate_envelope_models.py

present:
	$(PYTHON) scripts/present_dashboard.py

clean:
	rm -rf outputs .pytest_cache build dist *.egg-info
