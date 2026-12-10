# Training and held-out evaluation

The [training package](../nautilus_training/) is the source snapshot used for the four final fits (original archive SHA256 `1451497a735158ab25812e0a74476b07da306a030f0f06609162562ac5e5a61e`). File hashes are in [source.sha256](source.sha256). Deployment credentials and cluster-specific storage paths are omitted. The project does not require a separate copy of a Ray tools repository.

Use Python 3.12 on Linux. Install the GPU build of PyTorch 2.10.0 appropriate for the machine, then run `python -m pip install -r training/requirements.txt`. The original Mamba runs used the selective scan extension from mamba-ssm 2.3.2.post1 built for PyTorch 2.10 and CUDA 12. Install a compatible build and check `python -c 'import torch, selective_scan_cuda'` before running the two Mamba training configurations. The CNN-Transformer training run uses BF16. Local inference defaults to the portable PyTorch scan.

## Check the pipeline without ACT data

Run from the repository root. The CPU image includes PyTorch and the [locked Linux dependencies](runtime.lock). The Docker build context excludes recordings, weights and run outputs.

```bash
docker build --target cpu -t act-posture:cpu .
docker run --rm --shm-size=1g act-posture:cpu
docker run --rm act-posture:cpu python -m training.reproduce --dry-run
```

The first run generates daily HDF5 files for ten fictitious people, makes the participant split, extracts seven-minute sequences, trains TCN for one epoch with local Ray, reloads the checkpoint and scores two held-out people. Expect `PASS` and 168 windows. All files are temporary. This checks the pipeline only. The dry run validates and lists the twelve final configurations without reading any ACT data or starting Ray.

With training dependencies already installed, run `python -m training.smoke` and `python -m training.reproduce --dry-run` directly.

## Refit and score all twelve runs

Use a Linux x86-64 host with Docker, NVIDIA Container Toolkit, a CUDA 12.8-compatible driver and a GPU with native BF16 support. The [GPU image](../Dockerfile) uses the PyTorch 2.10.0 runtime and extracts the selective scan operator from a checksum-verified Mamba wheel. It does not download ACT data or trained weights. Allow four CPU cores, memory for Ray plus a 12 GiB worker, and persistent storage for checkpoints.

Prepare the [authorized data](../preprocessing/README.md) first. The mounted directory must contain `split-support-v2.json`, `chap2_7min_support_v2/` and `heldout-v2/`. Use an empty, private output directory for the first run.

```bash
docker build --platform linux/amd64 --target gpu -t act-posture:gpu .
export ACT_ROOT=/absolute/path/to/prepared-act
export OUT=/absolute/path/to/private-results
mkdir -p "$OUT"
docker run --rm --gpus '"device=0"' --shm-size=4g \
  -v "$ACT_ROOT:/data:ro" -v "$OUT:/output" act-posture:gpu \
  python -m training.reproduce --data-root /data --output /output
```

The equivalent command outside Docker is `python -m training.reproduce --data-root "$ACT_ROOT" --output "$OUT"`. It runs one fit at a time, in table order, with seeds 42, 43 and 44. Each fit starts from scratch on train plus validation and evaluates the frozen final epoch on all 213 test participants. This reproduces the final protocol only. The historical parameter searches, CHAP benchmark and timing runs are separate.

If interrupted, repeat the same command with unchanged paths, data, environment and configurations. The runner stops on errors, asks Ray to resume incomplete training from available checkpoints, and reuses matching completed evaluations. Keep only one runner per output directory. Append `--summarize-only` to rebuild the reports from all twelve existing runs without invoking training or inference. The same data mount is required for this check.

- `test12-summary.json` contains per-seed participant averages, pooled window scores, confusion matrices, checkpoint hashes and model summaries.
- `test12-summary.csv` contains four rows with the mean and sample SD across seeds for BA, macro-F1, accuracy, sitting sensitivity, specificity and precision. Each participant receives equal weight within a seed.
- `runs/` contains detailed participant metrics and private training records. Keep it private. The two derived summary files are regenerated on each successful invocation.

## Run a single fit

Follow the [preprocessing guide](../preprocessing/README.md) or use the corresponding prepared release. Run from the repository root. Place the output on a shared, writable filesystem for distributed jobs. The local Ray example requires a CUDA GPU and enough CPU and RAM for the configured worker.

```bash
export ACT_ROOT=/path/to/private-directory
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RUN=tcn-43
python -m training.configure "configs/final/$RUN.yaml" "$ACT_ROOT" "outputs/$RUN.yaml"
python -m nautilus_training train --config "outputs/$RUN.yaml" \
  --run-id "$RUN" --storage "$PWD/outputs" --local-cpus 4
python -m nautilus_training.act_final test --run-dir "$PWD/outputs/runs/$RUN" \
  --test-root "$ACT_ROOT/heldout-v2" --device cuda
```

For an existing Ray cluster use `--ray-address auto` in the train command and make the same package and absolute paths available to every worker. Resume a failed run with the same storage and run ID and `--auto-resume`. Scoring verifies hashes, epoch, participant assignment and provenance, and refuses to overwrite an existing test summary. Keep this detailed output private.

| Model | Config prefix | Epochs trained | Cosine period | LR | Weight decay | Batch |
|---|---|---:|---:|---:|---:|---:|
| TCN | tcn | 41 | 45 | 0.0002 | 0.02 | 8 |
| CNN-Transformer | ct | 24 | 30 | 0.001 | 0.02 | 128 |
| BiMamba-1 | bm | 15 | 20 | 0.0003 | 0.03 | 32 |
| CNN-BiMamba | cbm | 24 | 30 | 0.0004 | 0.03 | 32 |

Each prefix has three YAML files for seeds 42, 43 and 44. The final runs preserve the original cosine schedule and stop at the epoch chosen during development. The TCN trials shared one GPU. The other architectures used one GPU per trial. Hardware and parallelism can change numerical results.

## Model selection

The [search templates](../configs/search/) record the source batches for these four fits. TCN used grid index 0, CNN-Transformer 6 and BiMamba-1 2. CNN-BiMamba used the single 30-epoch extension. The templates preserve Ray scheduling labels from the experiments. For a local sweep remove the custom driver resource and autoscaling settings and size concurrency to local capacity. Use `sweep` for a grid and `train` for a single fit. The search log spans more batches than these four templates.

At each epoch a fixed 10% sample from each validation participant was scored. For candidates with a full evaluation, the best sampled macro-F1 checkpoint was scored on the entire validation split. The final configuration choice also considered participant BA. No test labels were used to select these four training configurations.

## Follow-up experiment

The nine regularization runs came later. In a separate clean checkout, run `git apply training/bm11/follow-up.patch` to switch to that code and use [bm11.yaml](bm11/bm11.yaml) as the sweep template. This changes the frozen source hashes. Its validation scores are reported separately and do not replace any final fit.
