"""Freeze a selected ACT configuration or score one finished full-dev run."""
import argparse
import copy
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .act_data import ACTSequences
from .act_heldout import TEST_FILE, digest
from .act_index import write_new
from .config import is_full_dev, load_callable, load_config, validate_config, with_overrides
from .provenance import json_hash


def freeze(base, split, epochs, seed, grid_index=None):
    """Resolve exactly one explicit grid point, or an already resolved, single-run YAML."""
    config = copy.deepcopy(base)
    if "search" in config:
        grid = config["search"].get("configurations", [])
        if (config["search"].get("algorithm") != "grid" or grid_index is None
                or not 0 <= grid_index < len(grid)):
            raise ValueError("Specify the zero-based grid index or supply a resolved single config.")
        config = with_overrides(config, grid[grid_index])
        del config["search"]
    elif grid_index is not None:
        raise ValueError("No explicit grid in this configuration")
    data = config["data"]
    if data["factory"] != "nautilus_training.act_data:act_seven_minute_sequences":
        raise ValueError("Expected a seven-minute ACT development configuration")
    config["data"] = {k: data[k] for k in ("root", "version") if k in data}
    config["data"].update(factory="nautilus_training.act_data:full_dev", split=str(split))
    training = config["training"]
    for key in ("full_validation_at_end", "full_validation_of_best", "full_validation_top_k"):
        training.pop(key, None)
    # Preserve the discovery run's learning-rate curve when stopping at its selected epoch.
    training.setdefault("cosine_t_max", max(epochs, training["epochs"]))
    training.update(epochs=epochs, seed=seed, sampler_factory="nautilus_training.act_data:ACTBlockSampler")
    config["resources"].pop("trials_per_gpu", None)
    config["resources"]["workers"] = 1
    ckpt = config.setdefault("checkpoint", {})
    ckpt.pop("best_metric", None)
    ckpt["keep_recent"] = 1
    validate_config(config, sweep=False)
    return config


def scores(cm):
    tp, fn, fp, tn = map(int, cm.ravel())  # label 0 is sitting
    def div(a, b):
        return a / b if b else None
    sens, spec = div(tp, tp + fn), div(tn, tn + fp)
    return dict(accuracy=div(tp + tn, tp + tn + fp + fn),
                ba=(sens + spec) / 2 if sens is not None and spec is not None else None,
                macro_f1=tp / max(1, 2*tp + fp + fn) + tn / max(1, 2*tn + fp + fn),
                sensitivity=sens, specificity=spec, precision=div(tp, tp + fp))


def aggregate(cms):
    pooled = cms.sum(axis=0)
    rows = [dict(person=i, windows=int(cm.sum()), confusion=cm.tolist(), **scores(cm))
            for i, cm in enumerate(cms, 1)]
    stats = {}
    for key in scores(pooled):
        vals = [r[key] for r in rows if r[key] is not None]
        stats[key] = dict(n=len(vals), mean=float(np.mean(vals)) if vals else None,
                          sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else None)
    return dict(subject_metrics=stats, participant_metrics=rows, pooled=scores(pooled),
                confusion=pooled.tolist(), class_order=["sitting", "not_sitting"],
                rows="actual", columns="predicted", positive_class="sitting")


@torch.inference_mode()
def evaluate(run_dir, test_root, device, batch_size=64):
    record = json.loads((run_dir / "config.json").read_bytes())
    summary = json.loads((run_dir / "summary.json").read_bytes())
    config = record["config"]
    if not is_full_dev(config) or record["command"] != "train" or not summary["ok"]:
        raise ValueError("Only a successful full-dev training run can be evaluated")
    validate_config(config, False)
    path = Path(summary["checkpoint_path"]) / "state.pt"
    if digest(path) != summary["final_checkpoint_sha256"]:
        raise ValueError("Final checkpoint checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    epochs = config["training"]["epochs"]
    frozen = state["act_final"]
    if (frozen["config_sha256"] != json_hash(config) or frozen["epochs"] != epochs
            or state["epoch"] != epochs or summary["metrics"]["epoch"] != epochs):
        raise ValueError("Configuration or final epoch mismatch")
    split = Path(config["data"]["split"])
    if digest(split) != frozen["provenance"]["split_sha256"]:
        raise ValueError("Participant split changed")
    roster = json.loads(split.read_bytes())
    manifest = json.loads((test_root / "summary.json").read_bytes())
    stats = manifest["splits"]["test"]
    source = test_root / TEST_FILE
    if (manifest["pilot"] or manifest["provenance"] != frozen["provenance"]
            or manifest["support_sha256"] != roster["support_sha256"]
            or stats["file"] != TEST_FILE or digest(source) != stats["sha256"]):
        raise ValueError("Incompatible test release or file checksum")
    with h5py.File(source, "r") as f:
        ids, index = np.unique(f["subject_id"].asstr()[:], return_inverse=True)
    index = index.reshape(-1)
    if (set(ids) != set(roster["test"]) or set(ids).intersection(roster["train"] + roster["validation"])
            or len(ids) != stats["participants"] or len(index) != stats["sequences"]):
        raise ValueError("Unexpected or overlapping test participants")
    dataset = ACTSequences(source, len(index))
    model = load_callable(config["model"]["factory"])(config["model"], 2)
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    cms = np.zeros((len(ids), 2, 2), dtype=np.int64)
    offset = 0
    for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        logits = model(x.to(device))
        if logits.shape != (*y.shape, 2) or not torch.isfinite(logits).all() or not ((y == 0) | (y == 1)).all():
            raise ValueError("Invalid test prediction or target")
        bins = 4 * index[offset:offset+len(y), None] + 2 * y.numpy() + logits.argmax(-1).cpu().numpy()
        cms += np.bincount(bins.ravel(), minlength=cms.size).reshape(cms.shape)
        offset += len(y)
    if cms.sum() != stats["windows"] or not np.array_equal(cms.sum((1, 2)), 42 * np.bincount(index)):
        raise ValueError("Incomplete held-out coverage")
    return dict(split="test", participants=len(ids), windows=int(cms.sum()), epoch=epochs,
                seed=config["training"]["seed"], run=run_dir.name, test_sha256=stats["sha256"],
                checkpoint_sha256=summary["final_checkpoint_sha256"], **aggregate(cms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    make = commands.add_parser("freeze")
    make.add_argument("--config", type=Path, required=True)
    make.add_argument("--grid-index", type=int)
    make.add_argument("--split", type=Path, required=True)
    make.add_argument("--epochs", type=int, required=True)
    make.add_argument("--seed", type=int, required=True)
    make.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("test")
    score.add_argument("--run-dir", type=Path, required=True)
    score.add_argument("--test-root", type=Path, required=True)
    score.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    score.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.action == "freeze":
        cfg = freeze(load_config(args.config), args.split, args.epochs, args.seed, args.grid_index)
        text = yaml.safe_dump(cfg, sort_keys=False)
        output = args.output
    else:
        output = args.run_dir / "test-summary.json"
        if output.exists():
            raise FileExistsError(output)
        result = evaluate(args.run_dir, args.test_root, args.device, args.batch_size)
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    write_new(output, lambda f: f.write(text.encode()))
    print(output)


if __name__ == "__main__":
    main()
