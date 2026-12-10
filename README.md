# Cross-subject EMG gesture classification with spiking neural networks

Brain-Inspired Computing final project · Team 6 · [Contributors](CONTRIBUTORS.md)

We tested whether recurrent synaptic connections improve hand and wrist gesture recognition from surface electromyography (sEMG) on people absent from training. On the recorded Ninapro DB2 split, the recurrent LIF model scored 0.17 percentage points below the feed-forward model in accuracy and 1.91 points below it in macro F1, while emitting 25.3% more hidden and output spikes per window.

## Experimental design

- **Data.** Ninapro DB2 Exercise B, 12 EMG channels, 17 movement labels. Subjects 1–7 train the model, subject 8 is used for validation, and subjects 9–10 are held out for testing. [Ninapro DB2 documentation](https://ninapro.hevs.ch/instructions/DB2.html)
- **Preprocessing.** Rectify the signal, smooth with a 50-sample moving average, and decimate from 2 kHz to 500 Hz. Fit channel means and standard deviations on training data. Use 100 ms windows with a 50 ms stride and assign the majority sample label. Retain target movement windows and undersample classes in training.
- **Encoding.** Threshold first differences within each window into separate UP and DOWN channels. Select the threshold closest to 10% event density on up to 2,000 validation windows. The recorded run selected 0.10. The encoding is inspired by published work on neuromorphic EMG classification. [Donati et al. (2019)](https://doi.org/10.1109/TBCAS.2019.2925454)
- **Comparison.** Both networks use 128 hidden units, a membrane decay of 0.9, and the same training protocol. All-to-all recurrence raises the parameter count from 5,393 to 21,905. The best checkpoint within each run is selected by validation accuracy.

## Results

Recorded 15-epoch CPU comparison on 22,500 test windows. Macro F1 weights each class equally. Latency is average elapsed time per window during batched evaluation, including prediction and spike-count collection.

| Hidden layer | Validation accuracy | Test accuracy | Test macro F1 | Spikes per window | ms per window |
| --- | ---: | ---: | ---: | ---: | ---: |
| Feed-forward LIF | 16.51% | 17.39% | 16.62% | 1,233.4 | 0.0493 |
| Recurrent LIF | 14.37% | 17.22% | 14.71% | 1,546.0 | 0.0659 |

The exploratory width and decay sweep favored feed-forward LIF in macro F1 for all six pairs and in accuracy for five. The highest observed test accuracy was 18.06% at width 64 and decay 0.7. The highest validation accuracy was 18.18% at width 128 and decay 0.7, whose test accuracy was 17.76%. The sweep evaluated every configuration on the same test subjects.

In a separate eight-epoch benchmark, a parameter-matched ReLU MLP on the same delta inputs scored 17.46% accuracy and 17.05% macro F1. The analog-input DirectPureSNN recorded the highest test scores among the six benchmark models at 18.27% accuracy and 17.71% macro F1.

| Recorded figures | |
| --- | --- |
| [LIF comparison](docs/assets/proposal_ff_vs_rlif_comparison.png) | [Per-gesture F1](docs/assets/proposal_per_class_f1.png) |
| [Width and decay sweep](docs/assets/proposal_ablation_summary.png) | [SNN and ANN benchmark](docs/assets/snn_vs_ann_comparison.png) |

### Limits of the evidence

Two test participants and one seed limit inference about new subjects. Overlapping windows from one recording are correlated. The results describe performance on this split, and the parameter imbalance prevents isolating the effect of recurrence from added capacity. The comparison records spike counts and software timing. Energy and end-to-end response time require separate measurements.

Open follow-up work is listed at the end of the [experiment log](EXPERIMENT_LOG.md#run-records): more subject folds and seeds to test the zero-shot results, and a second recording session to test whether calibration carries across days.

The [experiment notebook](notebooks/bic_emg_snn_experiments.ipynb) also includes pooled-subject exploratory experiments. Their class sets and split protocols differ from the cross-subject benchmark, and overlapping windows may span both partitions.

### Log-envelope follow-up

We pooled each 100 ms window into five 20 ms intervals. For each interval we retained the log amplitude on each channel and its difference from the mean log amplitude across channels. Both models trained for 30 epochs, with checkpoints selected by subject 8 macro F1.

| Model | Selected epoch | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: |
| Log-envelope ANN | 1 | 19.35% | 17.90% |
| Log-envelope SNN | 24 | 16.96% | 15.41% |
| Log-envelope ANN with channel-gain jitter | 13 | 19.47% | 18.43% |
| Log-envelope SNN with channel-gain jitter | 7 | 17.32% | 16.27% |

Channel-gain jitter adds a random gain to each channel during training to simulate amplitude differences between recordings. The ANN improved on the earlier 18.27% accuracy and 17.71% macro F1 benchmark on the same test subjects and windows. The new SNNs remained below the earlier direct-input benchmark. The follow-up changed the input representation and training setup together.

### One-repetition personalization

Starting from log-envelope checkpoints trained without gain jitter, we fine-tuned a separate checkpoint for each participant using the first labeled repetition of every gesture. Subject 8 determined the number of fine-tuning epochs (7 for the ANN, 14 for the SNN). For subjects 9 and 10, we scored both the original and personalized checkpoints on the same windows from later repetitions. Windows crossing gesture or repetition boundaries were excluded.

| Model | Subject | Scored windows | Accuracy before → after | Macro F1 before → after |
| --- | --- | ---: | ---: | ---: |
| Log-envelope ANN | 9 | 9,205 | 20.64% → 42.53% | 17.10% → 41.93% |
| Log-envelope ANN | 10 | 9,214 | 18.29% → 50.05% | 16.17% → 49.11% |
| Log-envelope SNN | 9 | 9,205 | 19.57% → 39.22% | 17.37% → 38.90% |
| Log-envelope SNN | 10 | 9,214 | 15.06% → 45.01% | 13.09% → 43.66% |

The gains describe personalization with labeled data from the intended user. They measure within-session generalization to later repetitions.

The [experiment log](EXPERIMENT_LOG.md) traces the model changes, failed comparisons, and saved run records.

## Reproduce the runs

Run from the repository root using Python 3.12.

```bash
make setup
source .venv/bin/activate
make download-data
make verify
make test
```

Other make targets wrap the experiment scripts so you need not remember their names (`make help` lists them):

- `make proposal`, `make ablations`, `make benchmark`: delta-encoded LIF comparison, width and decay sweep, SNN vs. ANN benchmark
- `make envelope`, `make envelope-jitter`, `make calibrate`: log-envelope training, the gain-jitter variant, one-repetition personalization
- `make ci-smoke`: one-epoch synthetic run on the CPU, no dataset needed
- `make present`: the dashboard

The downloader writes ten CSVs to `data/first_10_subs/` (about 3 GB total). If you already have the Exercise B exports, place them there as `S1_E1_A1_combined.csv` through `S10_E1_A1_combined.csv`.

```bash
python scripts/run_proposal_comparison.py --device cpu
python scripts/run_proposal_ablations.py --device cpu
python scripts/run_snn_vs_ann_benchmark.py --device cpu --epochs 8
```

All three commands use [the subject-split config](configs/proposal_ff_vs_rlif.json). The comparison writes metrics, predictions, figures, and checkpoints under `outputs/proposal_comparison/`. The sweep writes tables and figures under its `ablations/` subdirectory. The benchmark writes a JSON summary and plot under `outputs/snn_vs_ann_benchmark/`. These outputs, the dataset, and checkpoints are local files excluded from Git.

To check a fresh comparison against the recorded one, run `python scripts/compare_reproduction.py outputs/proposal_comparison/comparison_metrics.json`. It diffs the split, window counts, accuracies, macro F1 and spike counts against [`original-comparison.json`](docs/experiment_runs/original-comparison.json) (`--reference rerun` uses the reference rerun) and exits nonzero on any difference. Latency is shown but not compared.

The log-envelope experiments reuse the same subject partition. Training saves checkpoints, training normalization statistics, test predictions, and per-subject scores under `outputs/envelope_models/`. Calibration adds per-subject checkpoints and a separate metrics file.

```bash
python scripts/train_envelope_models.py --device cpu
python scripts/calibrate_envelope_models.py
python scripts/train_envelope_models.py --device cpu --gain-jitter 0.35 --output-dir outputs/envelope_gain_jitter
```

Use `--device auto` to choose CUDA, Apple MPS, or CPU. For a data-free pipeline check, use a separate output directory.

```bash
python scripts/run_proposal_comparison.py --synthetic --epochs 1 --device cpu --output-dir outputs/smoke
python scripts/present_dashboard.py
```

The dashboard displays saved experiment outputs and runs a sample through the models. When `outputs/` has no results yet, it falls back to the frozen records in `docs/experiment_runs/` and labels each table with its source. Check its data and checkpoint status before interpreting demo predictions.

## Documentation

| Document | PDF | Editable |
| --- | --- | --- |
| Final report | [PDF](docs/EMG_SNN_Final_Report.pdf) | [Word](docs/EMG_SNN_Final_Report.docx) |
| Presentation | [PDF](docs/EMG_SNN_Presentation.pdf) | [PowerPoint](docs/EMG_SNN_Presentation.pptx) |
| Dataset and external assets | [PDF](docs/Dataset_and_External_Assets.pdf) | [Word](docs/Dataset_and_External_Assets.docx) |
| Architecture and API | [PDF](docs/Architecture_and_API_Guide.pdf) | [Word](docs/Architecture_and_API_Guide.docx) |
| Original proposal | | [Word](EMG_SNN_Project_Plan_Final.docx) |

Source code lives in [`src/emg_snn/`](src/emg_snn/), entry points in [`scripts/`](scripts/), and automated checks in [`tests/`](tests/).

## Team and contributing

Team 6 is Rishi, Om, and Joy. [CONTRIBUTORS.md](CONTRIBUTORS.md) lists who did what.

To change the code:

1. Work on a branch and keep each commit to one change.
2. Run `make test` before pushing. The tests use synthetic data on the CPU, so they need no dataset or GPU.
3. Leave the files in [`docs/experiment_runs/`](docs/experiment_runs/) as they are. They are the evidence behind the tables above, and `tests/test_experiment_runs_schema.py` checks them against the README. A new experiment gets a new record and an entry in the [experiment log](EXPERIMENT_LOG.md).

Code uses the [MIT license](LICENSE). Dataset access and use are governed by [Ninapro](https://ninapro.hevs.ch/).
