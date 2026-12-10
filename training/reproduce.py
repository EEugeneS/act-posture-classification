"""Refit and test the four frozen ACT models for seeds 42–44 on a local GPU."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from .configure import resolve
from .workflow import ROOT, read, run_one

MODELS = {"tcn": "TCN", "ct": "CNN-Transformer", "bm": "BiMamba-1", "cbm": "CNN-BiMamba"}
SEEDS = (42, 43, 44)
METRICS = ("ba", "macro_f1", "accuracy", "sensitivity", "specificity", "precision")
NAMES = [f"{model}-{seed}" for model in MODELS for seed in SEEDS]


def plan(data):
    configs = {}
    for name in NAMES:
        cfg = resolve(ROOT / "configs/final" / (name + ".yaml"), data)
        if cfg["training"]["seed"] != int(name.split("-")[1]):
            raise ValueError(f"Wrong seed in {name}")
        configs[name] = cfg
    return configs


def check_release(data):
    from nautilus_training.act_heldout import TEST_FILE, roster

    split, dev = roster(data / "split-support-v2.json", data / "chap2_7min_support_v2")
    heldout = data / "heldout-v2"
    manifest = read(heldout / "summary.json")
    test = manifest["splits"]["test"]
    if (manifest["pilot"] or manifest["provenance"] != dev["provenance"]
            or manifest["support_sha256"] != split["support_sha256"]
            or [len(split[k]) for k in ("train", "validation", "test")] != [422, 74, 213]
            or [dev["splits"][k]["sequences"] for k in ("train", "validation")] != [369829, 62605]
            or test["file"] != TEST_FILE or test["windows"] != 7758492
            or not (heldout / TEST_FILE).is_file()):
        raise ValueError("Expected the complete ACT support-v2 and heldout-v2 releases")
    return test["sha256"]


def compact(row, expected_hash):
    """Exclude participant rows and paths. Match the published units."""
    stats = row["subject_metrics"]
    if (row["test_sha256"] != expected_hash or row["participants"] != 213
            or row["windows"] != 7758492 or stats["ba"]["n"] != 213
            or row["class_order"] != ["sitting", "not_sitting"]
            or sum(map(sum, row["confusion"])) != row["windows"]):
        raise ValueError(f"Incompatible held-out results for {row['run']}")
    keys = ("run", "epoch", "participants", "windows", "pooled", "confusion",
            "test_sha256", "checkpoint_sha256")
    return {**{key: row[key] for key in keys}, "n_ba": stats["ba"]["n"],
            "subject_pct": {key: 100 * stats[key]["mean"] for key in METRICS}}


def aggregate(runs):
    if sorted(r["run"] for r in runs) != sorted(NAMES):
        raise ValueError("Expected exactly one result for each of the 12 model/seed pairs")
    if len({r["test_sha256"] for r in runs}) != 1:
        raise ValueError("Cannot mix test releases")
    by_id = {r["run"]: r for r in runs}
    models = []
    for key, label in MODELS.items():
        scores = [by_id[f"{key}-{seed}"]["subject_pct"] for seed in SEEDS]
        metrics = {}
        for metric in METRICS:
            values = [s[metric] for s in scores]
            if not all(0 <= v <= 100 for v in values):
                raise ValueError(f"Invalid {metric} for {key}")
            metrics[metric] = [mean(values), stdev(values)]
        models.append(dict(model=key, model_name=label, seeds=list(SEEDS), mean_sd_pct=metrics))
    return models


def write_reports(output, runs):
    models = aggregate(runs)
    report = dict(dataset="ACT heldout-v2", positive_class="sitting",
                  confusion_matrix="rows actual, columns predicted, order sitting then not sitting",
                  units="Participant means in percent, sample SD across seeds. Pooled scores are proportions.",
                  models=models, runs=runs)
    (output / "test12-summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (output / "test12-summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + [f"{k}_{s}_pct" for k in METRICS for s in ("mean", "sd")])
        for model in models:
            writer.writerow([model["model_name"]] + [v for k in METRICS for v in model["mean_sd_pct"][k]])
    print(f"Saved test12-summary.json and test12-summary.csv to {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, help="Prepared ACT release directory")
    p.add_argument("--output", type=Path, default=Path("outputs/final"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate templates only, no data or GPU needed")
    mode.add_argument("--summarize-only", action="store_true", help="Read 12 existing runs without training or scoring")
    args = p.parse_args()
    if not args.dry_run and not args.data_root:
        p.error("Provide --data-root or use --dry-run")
    data = (args.data_root or Path("data")).resolve()
    output = args.output.resolve()
    configs = plan(data)
    for name, cfg in configs.items():
        print(f"{name}: {cfg['training']['epochs']} epochs, batch {cfg['training']['per_worker_batch_size']}")
    if args.dry_run:
        return
    expected_hash = check_release(data)
    if not args.summarize_only:
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            p.error("The full plan requires a CUDA GPU with native BF16 support")
        import selective_scan_cuda  # noqa: F401 - fail before the first fit if the ABI is incompatible

    runs = []
    for i, (name, cfg) in enumerate(configs.items(), 1):
        print(f"[{i}/{len(configs)}] {name}", flush=True)
        row = run_one(name, cfg, data, output, summarize_only=args.summarize_only)
        runs.append(compact(row, expected_hash))
    write_reports(output, runs)


if __name__ == "__main__":
    main()
