"""Run a frozen configuration and score its final checkpoint once."""
import json
import os
from pathlib import Path
import subprocess
import sys

from nautilus_training.config import validate_config

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def invoke(*args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    env.update(RAY_USAGE_STATS_ENABLED="0", RAY_TRAIN_V2_ENABLED="1")
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, env=env, check=True)


def run_one(name, cfg, data, output, *, summarize_only=False):
    validate_config(cfg, sweep=False)
    directory = output / "runs" / name
    template = output / "configs" / (name + ".json")
    result = directory / "test-summary.json"
    if not summarize_only:
        template.parent.mkdir(parents=True, exist_ok=True)
        if template.exists():
            if read(template) != cfg:
                raise ValueError(f"{name}: configuration changed, choose a new output directory")
        else:
            with template.open("x") as f:
                json.dump(cfg, f, indent=2, allow_nan=False)
        if not result.exists():
            invoke("nautilus_training", "train", "--config", template, "--run-id", name,
                   "--storage", output, "--local-cpus", "4", "--auto-resume")

    record = read(directory / "config.json")
    summary = read(directory / "summary.json")
    if (record["command"] != "train" or record["config"] != cfg or not summary["ok"]
            or summary["metrics"]["epoch"] != cfg["training"]["epochs"]):
        raise ValueError(f"{name}: inconsistent training record")
    if not summarize_only and not result.exists():
        device = "cuda" if cfg["resources"]["use_gpu"] else "cpu"
        invoke("nautilus_training.act_final", "test", "--run-dir", directory,
               "--test-root", data / "heldout-v2", "--device", device, "--batch-size", "32")
    row = read(result)
    if (row["run"] != name or row["split"] != "test" or row["seed"] != cfg["training"]["seed"]
            or row["epoch"] != cfg["training"]["epochs"]
            or row["checkpoint_sha256"] != summary["final_checkpoint_sha256"]):
        raise ValueError(f"{name}: test result does not match this fit")
    return row
