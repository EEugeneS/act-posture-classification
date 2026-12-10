# Training and held-out evaluation

The [training package](../nautilus_training/) is the source snapshot used for the four final fits (original archive SHA256 `1451497a735158ab25812e0a74476b07da306a030f0f06609162562ac5e5a61e`). File hashes are in [source.sha256](source.sha256). Deployment credentials and cluster-specific storage paths are omitted. The project does not require a separate copy of a Ray tools repository.

Use Python 3.12 on Linux. Install the GPU build of PyTorch 2.10.0 appropriate for the machine, then run `python -m pip install -r training/requirements.txt`. The original Mamba runs used the selective scan extension from mamba-ssm 2.3.2.post1 built for PyTorch 2.10 and CUDA 12. Install a compatible build and check `python -c 'import selective_scan_cuda'` before running the two Mamba training configurations. The CNN-Transformer training run uses BF16. Local inference defaults to the portable PyTorch scan.

## Final fits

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
