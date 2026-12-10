# Posture classification from hip accelerometry

This repository compares four PyTorch models for sitting detection in the Adult Changes in Thought (ACT) study. Each model reads seven minutes of triaxial hip acceleration sampled at 10 Hz and returns 42 predictions, one per ten seconds. The models use future context within each sequence and are intended for retrospective analysis.

[Example weights](https://github.com/EEugeneS/act-posture-classification/releases/tag/v1.0.0) · [Training guide](training/README.md) · [Data preparation](preprocessing/README.md) · [Per-seed results](results/test/test12-summary.json)

## Test results

We trained each architecture from scratch on 496 development participants with seeds 42, 43 and 44. The test set contains 213 other participants and 7,758,492 windows. Each participant receives equal weight. Scores are percentages, with the sample SD across seeds. CHAP uses a single fixed vote of three released models.

| Model | Balanced accuracy | Macro-F1 | Accuracy | Parameters | GPU seconds |
|---|---:|---:|---:|---:|---:|
| CHAP (A+B+C) | 92.64 | 92.85 | 94.15 | 34,408,707 | 680.92 |
| TCN | 92.86 ± 0.06 | 92.88 ± 0.02 | 94.13 ± 0.02 | 731,522 | **12.41** |
| CNN-Transformer | 92.43 ± 0.18 | 92.43 ± 0.14 | 93.75 ± 0.11 | 753,378 | 74.25 |
| BiMamba-1 | 93.72 ± 0.03 | **93.74 ± 0.04** | **94.86 ± 0.03** | 1,745,922 | 491.39 |
| CNN-BiMamba | **93.76 ± 0.09** | 93.73 ± 0.13 | 94.84 ± 0.10 | 1,767,685 | 504.77 |

Both Mamba models gained about 1.1 percentage points in balanced accuracy over CHAP, mostly by recognizing more non-sitting intervals. The paired difference between them was 0.040 points (95% bootstrap interval −0.014 to 0.089). TCN processed the test set about 55 times as fast as CHAP in this benchmark.

![Participant BA and full-test GPU time. Circle area scales with parameter count.](figures/efficiency.png)

Timing covers one pass on an RTX 2080 Ti with FP32 and batch size 32, after warm-up. It includes GPU classification and CHAP voting and excludes weight loading, input assembly, transfers and disk I/O. Each new model used seed 42 for timing. See [the full comparison](results/test/ACT-test-comparison.json), [participant differences](figures/paired-ba.png) and [pooled confusion matrices](figures/confusion.png).

## Run an example

Use Python 3.12. The default inference path runs on CPU without Ray or a CUDA extension. Run these commands from a terminal with Git installed.

```bash
git clone https://github.com/EEugeneS/act-posture-classification.git
cd act-posture-classification
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m checkpoints.download --model tcn
python -c "import numpy as np; np.save('example.npy', np.zeros((1,42,100,3), dtype=np.float32))"
python -m evaluation.inference --model tcn --input example.npy --output outputs/example.npz
python -c "import numpy as np; print(np.load('outputs/example.npz')['labels'].shape)"
```

The synthetic example checks the interface and should print `(1, 42)`. For real inference, supply a finite floating-point NumPy array shaped **[sequences, 42 windows, 100 samples, 3 axes]**, with the study's axis convention and preprocessing. Each sequence must stay within a participant and contain no time gaps. The output has two arrays, `labels` (0 sitting, 1 non-sitting) and `sitting_probability`. Output files are never overwritten.

Use `python -m checkpoints.download` to fetch and verify all four weights. Model keys are `tcn`, `ct`, `bm` and `cbm`. For Mamba on a CPU, start with `--batch-size 1`. On a compatible GPU use `--device cuda` and optionally `--scan cuda` with the [CUDA extension](training/README.md) installed.

**How to interpret the released weights.** Each file is an example selected after evaluation by highest test participant BA within its model family. This favors the selected file. Use the three-seed estimates above for comparisons. The four files cannot reproduce the twelve-run average by themselves. The [weight manifest](checkpoints/manifest.json) identifies the exact seeds and hashes.

## Check the full workflow

Run a CPU-only training and evaluation check with synthetic recordings. No ACT access or pretrained weights are needed.

```bash
docker build --target cpu -t act-posture:cpu .
docker run --rm --shm-size=1g act-posture:cpu
```

A successful run prints `PASS` after scoring 168 windows from two simulated participants. To preview the twelve final fits, run `docker run --rm act-posture:cpu python -m training.reproduce --dry-run`.

With authorized ACT data and a compatible NVIDIA GPU, follow the [GPU instructions](training/README.md#refit-and-score-all-twelve-runs) to train, test and summarize all four models across three seeds. The runner can resume interrupted runs and writes JSON and CSV reports.

## Reproduce the analysis

- [Training](training/README.md) covers the frozen source, four search templates, twelve final YAML files and held-out evaluation. The [model registry](models/__init__.py) maps short names to the original implementations.
- [Search results](results/validation/search.csv) cover 435 trials across ten architectures, including 298 full-validation evaluations. The sampled validation score selects an epoch and can miss the best full-validation epoch. [Learning curves](figures/validation-curves.png) show the four selected runs.
- [Regularization results](results/validation/regularization.csv) compare nine follow-up BiMamba-1 runs with earlier configurations. In this single-seed check, no variant improved participant macro-F1 over the matched reference. See [learning curves](figures/bm11-curves.png) and [changes from baseline](figures/regularization.png).
- [Evaluation](evaluation/metrics.py) computes metrics per participant and over pooled windows. Run `python -m evaluation.benchmark --model tcn` for a local synthetic timing check. This measures a different workload from the full-test benchmark.
- Run `python -m unittest discover -s tests -v` to check shapes, metrics, configurations and source hashes. The released-weight test runs when all four files are present.

The ACT recordings, roster, detailed prediction files and third-party weights are excluded. Reproduction on ACT requires authorized data access. The [original CHAP implementation](https://github.com/ADALabUCSD/DeepPostures/tree/c3cc2210ece1eb82f72433d640fe4a877abef954/MSSE-2021) provides the comparison models. We kept their nine-, nine- and seven-minute contexts, padded incomplete contexts at gaps and voted only on real windows. Results describe this ACT split. Generalization to other cohorts and the accuracy of bout durations were not assessed.
