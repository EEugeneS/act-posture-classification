import argparse
import fcntl
import json
import logging
import os
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import ray

from .config import is_full_dev, load_config, validate_config, with_overrides
from .provenance import file_hash, run_versions
from .sweep import parameter_space, run_sweep, summarize
from .telemetry import summarize_gpu
from .train import best_checkpoint_summary, run_training


def write_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


@contextmanager
def run_lock(directory):
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"This run is already active: {directory}") from exc
        yield


def validate_best(config, root, run_id, result, best):
    best_path = best["best_checkpoint_path"]
    if best_path == result.checkpoint.path and "full_val_macro_f1" in result.metrics:
        return {key.removeprefix("full_"): value for key, value in result.metrics.items()
                if key.startswith("full_val_")}
    return validate_checkpoint(config, root, run_id, "best-validation", best)


def validate_checkpoint(config, root, run_id, evaluation_id, best):
    evaluation = {
        **config,
        "training": {
            **config["training"],
            "worker": "nautilus_training.supervised:validate_saved_model",
            "validation_checkpoint": str(Path(best["best_checkpoint_path"]) / "state.pt"),
        },
        "tensorboard": {"enabled": False},
    }
    print(f"Evaluating {evaluation_id} checkpoint at epoch {best['best_checkpoint_epoch']}",
          flush=True)
    result = run_training(evaluation, root, run_id, trial_id=evaluation_id)
    if result.error:
        raise RuntimeError(f"Full validation of {evaluation_id} failed: {result.error}")
    if not isinstance(result.return_value, dict) or not result.return_value.get("val_samples"):
        raise RuntimeError(f"Full validation of {evaluation_id} returned no metrics")
    return result.return_value


def validate_sweep_checkpoints(summary, config, root, run_id, directory):
    evaluations = directory / "full-validation"
    evaluations.mkdir(exist_ok=True)
    evaluated = []
    candidates = [trial for trial in summary["trials"] if trial["status"] in {"completed", "stopped_early"}]
    if limit := config["training"].get("full_validation_top_k"):
        candidates = sorted(candidates, key=lambda trial: (-trial["best_checkpoint_score"], trial["trial_id"]))[:limit]
    for trial in candidates:
        try:
            trial_id = trial["trial_id"]
            checkpoint = trial["best_checkpoint_path"]
            path = evaluations / (trial_id + ".json")
            record = json.loads(path.read_text()) if path.is_file() else {}
            if record.get("checkpoint") != checkpoint:
                metrics = validate_checkpoint(with_overrides(config, trial["overrides"]),
                                              root, run_id, trial_id + "-full-val", trial)
                record = {"checkpoint": checkpoint, "epoch": trial["best_checkpoint_epoch"],
                          "metrics": metrics}
                write_json(path, record)
            trial["best_checkpoint_full_validation"] = record["metrics"]
            evaluated.append(trial)
        except Exception as exc:
            trial["full_validation_error"] = str(exc)
            logging.error("Best checkpoint validation failed for %s: %s", trial["trial_id"], exc)
    summary["best_checkpoint_full_validation_trial"] = max(
        evaluated, key=lambda trial: trial["best_checkpoint_full_validation"]["val_macro_f1"],
        default=None,
    )
    summary["ok"] = summary["ok"] and len(evaluated) == len(candidates)


def execute(args):
    root = Path(args.storage).expanduser().resolve()
    profiling = args.command == "profile"
    if profiling:
        root = root / "profiles"
    directory = root / "runs" / args.run_id
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / "config.json"
    summary_path = directory / "summary.json"
    sweep = args.command == "sweep"
    with run_lock(directory):
        resume = args.resume or (args.auto_resume and snapshot.is_file())
        if resume:
            if not snapshot.is_file():
                raise ValueError(f"No saved configuration at {snapshot}.")
            record = json.loads(snapshot.read_text())
            if record["command"] != args.command:
                raise ValueError(f"Resume this run with the {record['command']} command.")
            config = record["config"]
            if args.config and load_config(args.config) != config:
                raise ValueError("The supplied configuration differs from the saved configuration.")
            # A completed run can be inspected without starting another Ray driver.
            if summary_path.exists() and json.loads(summary_path.read_text())["ok"]:
                print(f"Run already completed. Summary: {summary_path}")
                return 0
        else:
            if snapshot.exists():
                raise ValueError("This run ID exists. Use --resume or choose a new ID.")
            if not args.config:
                raise ValueError("--config is required to start a new run.")
            config = load_config(args.config)
        if not profiling and "profile" in config:
            raise ValueError("Use the profile command for a configuration with a profile section.")
        effective = {**config, "profile": config.get("profile", {})} if profiling else config
        validate_config(effective, sweep)
        if sweep:
            parameter_space(config["search"])
        ray_options = {"runtime_env": {"env_vars": {"RAY_TRAIN_V2_ENABLED": "1"}}}
        if args.ray_address == "local":
            resources = config["resources"]
            concurrency = config["search"]["max_concurrent_trials"] if sweep else 1
            enough_cpus = concurrency * (resources["workers"] * resources["cpus_per_worker"] + sweep)
            if args.local_cpus < enough_cpus:
                raise ValueError(f"Use --local-cpus {enough_cpus} or reduce workers or concurrency.")
            ray_options.update(num_cpus=args.local_cpus, dashboard_host="127.0.0.1")
            if "object_store_memory_mib" in resources:
                ray_options["object_store_memory"] = resources["object_store_memory_mib"] * 1024**2
            if sweep and (label := config["search"].get("driver_resource")):
                ray_options["resources"] = {label: concurrency}
            if not resources["use_gpu"]:
                ray_options["num_gpus"] = 0
        if not resume:
            write_json(snapshot, {"command": args.command, "config": config,
                                  "versions": run_versions(config)})
        elif "versions" in record:
            versions = run_versions(config)
            changed = [key for key, value in versions.items() if record["versions"].get(key) != value]
            if changed:
                raise ValueError(f"Run versions changed ({', '.join(changed)}). Use a new run ID.")
        ray.init(address=args.ray_address, **ray_options)
        audit_stop = None
        try:
            if sweep and "autoscaling" in config["search"] and args.ray_address != "local":
                from .act_scaling import start_coordinator, watch
                start_coordinator(config["search"])
                audit_stop = watch(config["search"])
            if sweep:
                search_started = time.monotonic()
                results = run_sweep(config, root, args.run_id, resume,
                                    args.resume_errored or (args.auto_resume and resume))
                budget = config["search"].get("time_budget_seconds")
                budget_elapsed = budget is not None and time.monotonic() - search_started >= budget
                summary = summarize(results, config, root / "tune" / args.run_id, budget_elapsed=budget_elapsed)
                if config["training"].get("full_validation_of_best"):
                    validate_sweep_checkpoints(summary, config, root, args.run_id, directory)
            elif profiling:
                result = run_training(effective, root, args.run_id)
                if result.error:
                    raise RuntimeError(f"Profile failed: {result.error}")
                report = result.return_value
                summary = {"ok": True, "kind": "profile", **report}
                if config.get("tensorboard", {}).get("enabled"):
                    from .epoch_events import publish_metrics, stage_metrics
                    scalars = {}
                    for phase in ("train", "validation"):
                        values = report[phase]
                        scalars[f"{phase}/labels_per_second"] = values["labels_per_second"]
                        for rank, measurements in enumerate(values["by_rank"]):
                            for name, value in measurements.items():
                                scalars[f"{phase}/rank_{rank}/{name}"] = value
                    with tempfile.TemporaryDirectory() as tmp:
                        stage_metrics(Path(tmp), 1, scalars)
                        publish_metrics(root.parent / "tensorboard" / "profiles" / args.run_id / "single",
                                        Path(tmp))
            else:
                result = run_training(config, root, args.run_id)
                best = best_checkpoint_summary(result, config.get("checkpoint", {}).get("best_metric"))
                # A worker that persists its checkpoint directly has no Ray
                # checkpoint metrics. Its rank-zero return carries the final report.
                metrics = result.metrics
                if metrics is None:
                    metrics = result.return_value if isinstance(result.return_value, dict) else {}
                summary = {
                    "ok": result.error is None,
                    "metrics": {key: value for key, value in metrics.items() if
                                key.startswith("full_val_") or key in (
                        "epoch", "world_size", "val_macro_f1", "val_loss", "val_samples",
                        "val_balanced_accuracy", "samples_per_second", "data_wait_seconds_max_rank",
                        "train_seconds", "validation_seconds", "train_peak_allocated_mib_max_rank",
                        "completed_updates", "completed_windows", "train_samples", "train_accuracy",
                        "train_loss", "train_balanced_accuracy", "train_macro_f1",
                    )},
                    "checkpoint_path": result.checkpoint.path if result.checkpoint else metrics.get("final_checkpoint_path"),
                    "error": str(result.error) if result.error else None,
                    **best,
                }
                if is_full_dev(config) and summary["ok"]:
                    if not summary["checkpoint_path"] or metrics.get("epoch") != config["training"]["epochs"]:
                        raise RuntimeError("ACT full-dev training did not produce the fixed final epoch.")
                    summary["final_checkpoint_sha256"] = file_hash(Path(summary["checkpoint_path"]) / "state.pt")
                if config["training"].get("full_validation_of_best"):
                    summary["best_full_validation"] = validate_best(
                        config, root, args.run_id, result, best
                    )
            groups = summary["trials"] if sweep else [summary]
            for group in groups:
                trial_id = group["trial_id"] if sweep else "single"
                group["gpu"] = summarize_gpu(directory / "gpu" / trial_id, config["resources"],
                                             config.get("monitor", {}))
                if config["resources"].get("trials_per_gpu", 1) > 1:
                    group["gpu"]["measurement_scope"] = "shared_physical_device"
            write_json(summary_path, summary)
            print(f"Summary: {summary_path}")
            return 0 if summary["ok"] else 1
        finally:
            if audit_stop is not None:
                audit_stop.set()
            ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Run a PyTorch training job or a Ray Tune sweep.")
    parser.add_argument("command", choices=["train", "sweep", "profile"])
    parser.add_argument("--config", help="Experiment YAML, required for a new run.")
    parser.add_argument("--run-id", required=True, help="Stable identifier for restart.")
    parser.add_argument("--storage", default="./results", help="Persistent absolute path on Nautilus.")
    parser.add_argument("--ray-address", default="local", help="Use auto inside a RayJob.")
    parser.add_argument("--local-cpus", type=int, default=4)
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument("--resume", action="store_true")
    recovery.add_argument("--auto-resume", action="store_true",
                          help="Start a new run or recover the same run (including failed trials).")
    parser.add_argument("--resume-errored", action="store_true",
                        help="Allow failed Tune trials to retry from their checkpoints.")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", args.run_id):
        parser.error("--run-id must be 1–64 characters: letters, digits, underscores or hyphens.")
    if not args.config and not (args.resume or args.auto_resume):
        parser.error("--config is required for a new run.")
    if args.resume_errored and (not args.resume or args.command != "sweep"):
        parser.error("--resume-errored requires sweep --resume.")
    if args.local_cpus < 1:
        parser.error("--local-cpus must be positive.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(execute(args))
