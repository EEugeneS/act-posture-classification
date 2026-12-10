# Preparing seven-minute inputs

The starting point is an authorized, already calibrated ACT daily HDF5 release and its official support CSV. The raw sensor conversion, data, participant identifiers and support assignments are not distributed. Keep these paths outside version control. The commands below run from the repository root on Linux with the inference dependencies.

Each participant directory contains daily HDF5 files with `data` shaped [windows, 100, 3], `time` in seconds, `label`, `sleeping`, `non_wear` and `raw_invalid`. The source root also contains `_metadata/manifest.json` and `_metadata/qc-summary.json`. The support CSV has columns `ID` and `Randomization` (train or test). See [indexing and split checks](../nautilus_training/act_index.py). The source must already follow the study's units, coordinate convention, masks and label rules.

```bash
export SOURCE=/path/to/authorized/daily-release
export SUPPORT=/path/to/support.csv
export ACT_ROOT=/path/to/new/private-directory
mkdir -p "$ACT_ROOT"
python -m nautilus_training.act_index --data-root "$SOURCE" --support-file "$SUPPORT" \
  --split "$ACT_ROOT/split-support-v2.json" --index "$ACT_ROOT/index.npz" \
  --seed 42 --validation-fraction 0.15
python -m nautilus_training.act_sequences --source "$SOURCE" \
  --split "$ACT_ROOT/split-support-v2.json" --index "$ACT_ROOT/index.npz" \
  --output "$ACT_ROOT/chap2_7min_support_v2"
python -m nautilus_training.act_heldout --source "$SOURCE" --support "$SUPPORT" \
  --split-path "$ACT_ROOT/split-support-v2.json" --dev "$ACT_ROOT/chap2_7min_support_v2" \
  --output "$ACT_ROOT/heldout-v2"
```

The support file fixes the 213 test participants. A deterministic hash split assigns 74 of 496 development participants to validation. The index removes sleep, non-wear, invalid signals and unsupported labels. The sequence builder groups contiguous ten-second windows within participants, restarts at gaps and drops remainders shorter than 42 windows. It verifies each split before publishing it. The resulting train, validation and test splits have 369,829, 62,605 and 184,726 sequences respectively.

Only the final four training configurations combine the training and validation HDF5 files. Keep the test directory inaccessible during model selection. The inference interface assumes the same preprocessing and does not filter or resample arbitrary recordings.
