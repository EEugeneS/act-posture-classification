"""Portable ACT inference. Run from the repository root with python -m evaluation.inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from models import MODELS

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(key, seed=42, backend="torch"):
    cfg = yaml.safe_load((ROOT / "configs/final" / f"{key}-{seed}.yaml").read_text())["model"]
    if "scan_backend" in cfg:
        cfg["scan_backend"] = backend
    return MODELS[key](cfg, 2)


def load_model(key, device="cpu", backend="torch", directory=None):
    record = json.loads((ROOT / "checkpoints/manifest.json").read_text())["models"][key]
    path = (Path(directory) if directory else ROOT / "checkpoints") / record["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See checkpoints/README.md.")
    if sha(path) != record["sha256"]:
        raise ValueError(f"Weight checksum mismatch: {path}")
    if backend == "cuda" and torch.device(device).type != "cuda":
        raise ValueError("The CUDA scan requires a CUDA device")
    model = build(key, record["seed"], backend)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def tensor(x, device):
    if x.ndim != 4 or x.shape[1:] != (42, 100, 3) or not len(x):
        raise ValueError("Expected nonempty [N, 42, 100, 3] windows, samples, axes")
    if x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected finite floating point acceleration")
    return torch.tensor(x, dtype=torch.float32, device=device).transpose(-1, -2).contiguous()


@torch.inference_mode()
def predict(model, x, device="cpu", batch_size=8):
    if batch_size <= 0 or not len(x):
        raise ValueError("Expected a positive batch size and nonempty input")
    batches = []
    for start in range(0, len(x), batch_size):
        logits = model(tensor(x[start:start + batch_size], device))
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite predictions")
        batches.append(logits.softmax(-1).cpu().numpy())
    return np.concatenate(batches)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--scan", choices=["torch", "cuda"], default="torch")
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    model = load_model(args.model, args.device, args.scan)
    x = np.load(args.input, mmap_mode="r", allow_pickle=False)
    y = predict(model, x, args.device, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez(f, labels=y.argmax(-1), sitting_probability=y[..., 0])
    print(f"{len(y)} sequences, {y.shape[1]} labels each -> {args.output}")


if __name__ == "__main__":
    main()
