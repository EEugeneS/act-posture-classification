# Example weights

Download any or all four files from [release v1.0.0](https://github.com/EEugeneS/act-posture-classification/releases/tag/v1.0.0) into this directory. The [manifest](manifest.json) records model names, seed, epoch and SHA256 for the release file and its original training checkpoint. The loader verifies each file before deserializing its state dictionary.

| Key | File | Seed | Epoch |
|---|---|---:|---:|
| tcn | tcn-seed43.pt | 43 | 41 |
| ct | ct-seed42.pt | 42 | 24 |
| bm | bm-seed44.pt | 44 | 15 |
| cbm | cbm-seed42.pt | 42 | 24 |

These are examples selected **after** the comparison by highest mean participant test balanced accuracy within each architecture. Their individual scores are selection-biased. All headline results use all three seeds. The files contain only model tensors. Training resumption requires the original training state.

To regenerate the assets with authorized access to the original checkpoints, arrange each as `<source>/<key>/checkpoint_*/state.pt` and run `python -m checkpoints.export <source> --out outputs/export` from the repo root. Use a new output directory. The exporter verifies the original file against the test record and strictly loads the frozen architecture before writing the inference weights.
