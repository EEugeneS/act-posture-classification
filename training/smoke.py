"""Exercise the ACT data, Ray Train and test paths on temporary CPU-only data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from nautilus_training.act_heldout import build
from nautilus_training.act_index import prepare
from nautilus_training.act_sequences import extract
from .configure import resolve
from .workflow import ROOT, run_one


def synthetic(root):
    source, support = root / "source", root / "support.csv"
    meta = source / "_metadata"
    meta.mkdir(parents=True)
    (meta / "manifest.json").write_text('{"synthetic": true}')
    (meta / "qc-summary.json").write_text(json.dumps({"usable_subjects": 10, "processed_subjects": 10}))
    rng = np.random.default_rng(42)
    with support.open("x") as f:
        print("ID,Randomization", file=f)
        for i in range(10):
            name = f"dummy{i}"
            print(name, "train" if i < 8 else "test", sep=",", file=f)
            (source / name).mkdir()
            with h5py.File(source / name / "day.h5", "x") as h:
                h["data"] = rng.normal(size=(84, 100, 3)).astype("float32")
                h["time"] = np.arange(84) * 10.
                h["label"] = np.arange(84) % 2
                for field in ("sleeping", "non_wear", "raw_invalid"):
                    h[field] = np.zeros(84, dtype=bool)
    split, index = root / "split-support-v2.json", root / "index.npz"
    dev = root / "chap2_7min_support_v2"
    prepare(source, split, index, support_file=support)
    extract(source, split, index, dev)
    build(source, split, dev, support, root / "heldout-v2")


def main():
    with TemporaryDirectory(prefix="act-smoke-") as tmp:
        root = Path(tmp).resolve()
        synthetic(root)
        cfg = resolve(ROOT / "configs/final/tcn-43.yaml", root)
        cfg["resources"].update(use_gpu=False, trials_per_gpu=1, worker_memory_gib=1,
                                object_store_memory_mib=100)
        cfg["training"].update(fused_adamw=False, dataloader_workers=0, epochs=1)
        row = run_one("synthetic-tcn", cfg, root, root / "outputs")
        if (row["participants"] != 2 or row["windows"] != 168 or sum(map(sum, row["confusion"])) != 168
                or row["subject_metrics"]["ba"]["n"] != 2):
            raise ValueError("Incomplete synthetic evaluation")
        print("PASS: synthetic TCN, 1 epoch, 2 held-out participants, 168 windows.")


if __name__ == "__main__":
    main()
