# EMG Gesture Classification using Spiking Neural Networks (Team 6)

PyTorch and `snnTorch` implementation for hand and wrist gesture classification from surface Electromyography (sEMG) signals on the Ninapro DB2 dataset, prepared for the Brain-Inspired Computing final project ([Project Proposal](EMG_SNN_Project_Plan_Final.docx)).

## Project Overview

This repository investigates whether adding recurrent connections to Leaky Integrate-and-Fire (LIF) neurons improves temporal sEMG gesture classification over a standard feed-forward LIF baseline (inspired by Donati et al., 2019), and benchmarks spiking architectures against conventional Artificial Neural Networks (ANNs) and ANN-to-SNN conversion.

Key components:
- **Feed-Forward vs. Recurrent LIF (`scripts/run_proposal_comparison.py`):** Controlled comparison using 12-channel Ninapro DB2 Exercise B recordings (17 movement classes, Subjects 1–10), a strict 7/1/2 subject-wise split (`S1–S7` train, `S8` validation, `S9–S10` test), train-only channel normalization, and UP/DOWN delta-modulation spike encoding (`24` spike channels).
- **SNN vs. ANN Benchmark (`scripts/run_snn_vs_ann_benchmark.py`):** Direct comparison on the same 7/1/2 subject split across matched-dimension ReLU MLP (`ANN_Delta_MLP`), 1D CNN (`MediumCNN`), converted `MediumCNN->SNN`, `MultiClassConvSNN`, `FeedForwardSNN`, and `RecurrentSNN`.
- **Additional Encoding & Conversion Experiments:** 5-gesture direct current injection (`DirectPureSNN`, ~71.6% accuracy) vs. Poisson rate coding (`RatePureSNN`, 60.46% accuracy), 18-class `CNN_TCN` / `CNN_TCN_Improved` (up to 83.47% ANN accuracy), and a pure-NumPy convolutional SNN (`DeepConvSNN` and `HierarchicalSNNEnsemble`).
- **Dynamic Hardware Acceleration:** Automatically selects NVIDIA CUDA (e.g., Tesla T4 / A100), Apple Silicon Metal (`mps`), or CPU via `--device auto`, with synchronized kernel timing for latency measurements.

## Controlled Feed-Forward vs. Recurrent LIF Results

Evaluated on held-out test subjects (`S9–S10`, 22,500 windows, 17-class random baseline = 5.88%):

| Architecture | Val Acc (`S8`) | Test Acc (`S9–S10`) | Macro F1 | Avg Spikes / Window | Latency (ms / window) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Feed-Forward LIF (`H=128, beta=0.9`) | 16.51% | 17.39% | 16.62% | 1,233.4 | 0.0493 |
| Recurrent LIF (`H=128, beta=0.9`) | 14.37% | 17.22% | 14.71% | 1,546.0 | 0.0659 |
| Feed-Forward LIF (`H=64, beta=0.7`, best ablation) | 16.53% | 18.06% | 17.23% | 871.2 | 0.0439 |

Across a 12-run ablation over `hidden_size in {64, 128, 256}` and `beta in {0.7, 0.9}`, the simpler feed-forward LIF model consistently matched or exceeded recurrent LIF accuracy and Macro F1 while emitting fewer spikes and running with lower inference latency.

![Feed-Forward vs. Recurrent SNN Comparison](docs/assets/proposal_ff_vs_rlif_comparison.png)

## Cross-Subject SNN vs. ANN Benchmark (Subjects 9–10)

Evaluated on the same 7/1/2 subject-wise split (`S1–S7` train, `S8` val, `S9–S10` test, 8 epochs):

| Model | Input Type | Params | Test Acc (`S9–S10`) | Macro F1 | Latency (ms / win) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `DirectPureSNN` (3-layer LIF) | 12-ch analog EMG | 20,369 | **18.27%** | **17.71%** | 0.0852 |
| `ANN_Delta_MLP` (ReLU MLP) | 24-ch delta spikes | 5,393 | 17.46% | 17.05% | 0.0040 |
| `FeedForwardSNN` (LIF) | 24-ch delta spikes | 5,393 | 17.39% | 16.62% | 0.0496 |
| `RecurrentSNN` (RLIF) | 24-ch delta spikes | 21,905 | 17.22% | 14.71% | 0.0666 |
| `MediumCNN` (1D CNN ANN) | 12-ch analog EMG | 130,897 | 16.65% | 16.26% | 0.6505 |
| `MediumCNN->SNN` (Converted) | 12-ch analog EMG | 130,897 | 14.63% | 13.22% | 0.6343 |

![Cross-Subject SNN vs. ANN Comparison](docs/assets/snn_vs_ann_comparison.png)

## Repository Layout

```text
.
├── configs/                         # JSON experiment configurations
├── data/                            # Local Ninapro DB2 CSVs (excluded from Git)
├── docs/                            # Final PDF/DOCX reports and result figures
│   ├── EMG_SNN_Final_Report.pdf
│   ├── EMG_SNN_Final_Report.docx
│   ├── Dataset_and_External_Assets.pdf
│   ├── Dataset_and_External_Assets.docx
│   ├── Architecture_and_API_Guide.pdf
│   ├── Architecture_and_API_Guide.docx
│   └── assets/
├── notebooks/
│   └── bic_emg_snn_experiments.ipynb
├── scripts/                         # Training, evaluation, and data download CLIs
├── src/emg_snn/                     # Modular Python package
├── tests/                           # Unit and pipeline tests
├── Makefile
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Documentation and Excluded Files

Large datasets, trained weights, and local runtime artifacts are excluded via `.gitignore` and are not pushed to GitHub:
- **Ninapro DB2 Dataset (`data/first_10_subs/*.csv`):** Download from the official [Ninapro DB2 Instructions Page](https://ninapro.hevs.ch/instructions/DB2.html) or run `python scripts/download_ninapro_db2.py`.
- **Checkpoints (`*.pth`) and Outputs (`outputs/`):** Regenerated locally by running the scripts below.

Full project documentation is available in PDF and Word formats, along with a presentation deck and interactive demo:
- [Presentation Slides (PDF)](docs/EMG_SNN_Presentation.pdf) | [PowerPoint (.pptx)](docs/EMG_SNN_Presentation.pptx)
- [Final Project Report (PDF)](docs/EMG_SNN_Final_Report.pdf) | [Word (.docx)](docs/EMG_SNN_Final_Report.docx)
- [Dataset and External Assets Guide (PDF)](docs/Dataset_and_External_Assets.pdf) | [Word (.docx)](docs/Dataset_and_External_Assets.docx)
- [Architecture and API Guide (PDF)](docs/Architecture_and_API_Guide.pdf) | [Word (.docx)](docs/Architecture_and_API_Guide.docx)
- [Original Project Proposal (.docx)](EMG_SNN_Project_Plan_Final.docx)

To launch the interactive local presentation dashboard (charts + live test window spike raster & inference):

```bash
python scripts/present_dashboard.py
```

## Setup and Usage

### 1. Environment Setup (Python 3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. Download Dataset and Verify Environment

```bash
python scripts/download_ninapro_db2.py --subjects 1 2 3 4 5 6 7 8 9 10
python scripts/verify_setup.py
```

### 3. Run Experiments

```bash
# Controlled Feed-Forward vs. Recurrent LIF comparison (7/1/2 subject split)
python scripts/run_proposal_comparison.py --config configs/proposal_ff_vs_rlif.json

# Controlled ablation over hidden_size and membrane decay beta
python scripts/run_proposal_ablations.py --config configs/proposal_ff_vs_rlif.json

# Cross-subject SNN vs. ANN benchmark
python scripts/run_snn_vs_ann_benchmark.py --config configs/proposal_ff_vs_rlif.json

# 5-class direct-encoded Pure SNN + threshold/decay sweeps
python scripts/train_direct_snn.py --config configs/direct_snn_5class.json --run-sweeps

# 5-class / 18-class Poisson rate-encoded SNNs
python scripts/train_rate_snn.py --config configs/rate_snn_5class.json --model pure

# 18-class ANN-to-SNN conversion vs. direct Conv+TCN SNN
python scripts/train_ann_to_snn.py --config configs/conv_snn_18class.json --mode both
```

All training scripts accept `--device auto|cuda|mps|cpu` (default `auto`).

### 4. Run Tests

```bash
pytest -v
```

## License

MIT License ([LICENSE](LICENSE)). Ninapro DB2 data usage follows the terms on [ninapro.hevs.ch](https://ninapro.hevs.ch/).
