# Experiment log

This retrospective records the runs behind the final results. Subjects 1–7 supplied training data, subject 8 guided model selection, and subjects 9–10 supplied the zero-shot evaluation. The personalization experiment used a separate protocol.

## 1. Establish the recurrent comparison

- **Question.** Would learned feedback improve gesture recognition across participants?
- **Run.** Compared feed-forward and recurrent LIF models with the same delta inputs, hidden width, and training schedule. The recurrent model had 21,905 parameters versus 5,393 for the feed-forward model.
- **Observation.** Feed-forward LIF reached 17.39% accuracy and 16.62% macro F1. Recurrent LIF reached 17.22% and 14.71%, with 25.3% more spikes per window.
- **Decision.** Keep feed-forward LIF as the reference. The comparison measures the effect of adding the recurrent layer and its parameters together.

## 2. Check width, decay, and alternative baselines

- **Width and decay.** Tested widths 64, 128, and 256 with decay 0.7 and 0.9. Feed-forward LIF led in macro F1 in all six pairs. Recurrent LIF led in accuracy by 0.06 percentage points at width 64 and decay 0.9.
- **Selection check.** Feed-forward width 64 and decay 0.7 had the highest observed test accuracy, 18.06%. Subject 8 favored width 128 and decay 0.7, which reached 17.76% on test. Treat the test-set maximum as exploratory because every setting was evaluated on the same participants.
- **Alternative models.** The parameter-matched delta-input ReLU MLP reached 17.46% accuracy. DirectPureSNN reached 18.27%. MediumCNN fell from 16.65% to 14.63% after conversion.
- **Next question.** Could the models benefit from retaining channel amplitude information discarded by binary delta encoding? Differences in architecture and training also contributed to the baseline comparison.

## 3. Rerun the reference and try log envelopes

- **Reproduction.** The full 15-epoch reference rerun reproduced both prediction files byte for byte. Accuracy, macro F1, and spike counts also matched. Timing collected during concurrent training varied, so the checkpoints were retimed serially. Median CPU times over three trials were 0.0615 ms/window for feed-forward LIF and 0.0776 ms/window for recurrent LIF.
- **Input change.** Pooled the 100 ms window into five intervals and retained absolute and relative log amplitudes. Trained both models for 30 epochs and selected by subject 8 macro F1. The ANN selected epoch 1 and reached 19.35% accuracy. The SNN selected epoch 24 and reached 16.96%. Extra epochs did not yield a better validation checkpoint for the ANN.
- **Decision.** Retain the ANN gain as a follow-up result. Keep DirectPureSNN as the strongest observed zero-shot SNN.

## 4. Try labeled calibration and channel-gain jitter

- **Calibration.** Fine-tuned the unaugmented log-envelope checkpoints using repetition 1 for each gesture. Subject 8 selected 7 fine-tuning epochs for the ANN and 14 for the SNN. On the same later-repetition windows, SNN accuracy rose from 19.57% to 39.22% for subject 9 and from 15.06% to 45.01% for subject 10. A repeat run reproduced these scores. These results measure within-session personalization.
- **Gain jitter.** Applied random per-channel gains during training to model changes in amplitude across recordings. The zero-shot ANN improved to 19.47% accuracy and 18.43% macro F1. The SNN improved to 17.32% accuracy, below the 18.27% direct-input benchmark.
- **Decision.** Report the best observed zero-shot ANN and the calibrated SNN as separate results. The large calibration gains depend on access to labeled repetitions from the intended participant.

## Run records

The [run records](docs/experiment_runs/) preserve the saved JSON metrics and training output. The stdout excerpts start at the first experiment message and omit environment startup diagnostics. Predictions and checkpoints remain under the local `outputs/` directory. See the [reproduction commands](README.md#reproduce-the-runs).

| Experiment | Saved evidence |
| --- | --- |
| Original LIF comparison | [Metrics](docs/experiment_runs/original-comparison.json) |
| Original width and decay sweep | [Metrics](docs/experiment_runs/original-ablation.json) |
| Original ANN and SNN benchmark | [Metrics](docs/experiment_runs/original-benchmark.json) |
| Full LIF rerun | [Metrics](docs/experiment_runs/reference-rerun.json), [stdout](docs/experiment_runs/reference-stdout.txt), [serial timing](docs/experiment_runs/reference-serial-timing.json) |
| Log envelopes | [Metrics](docs/experiment_runs/envelope.json), [stdout](docs/experiment_runs/envelope-stdout.txt) |
| Channel-gain jitter | [Metrics](docs/experiment_runs/gain-jitter.json), [stdout](docs/experiment_runs/gain-jitter-stdout.txt) |
| Personalization | [Metrics](docs/experiment_runs/calibration.json), [stdout](docs/experiment_runs/calibration-stdout.txt) |

The follow-up reused previously evaluated participants. More subject folds and seeds would test the zero-shot improvements, and a separate session would test whether calibration transfers across recording days.
