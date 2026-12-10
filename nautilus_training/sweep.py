import math
from pathlib import Path

from ray import train, tune
from ray.tune.integration.ray_train import TuneReportCallback
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.basic_variant import BasicVariantGenerator

from .config import with_overrides
from .train import best_checkpoint_summary, run_training


def parameter_space(settings):
    if "configurations" in settings:
        return {"overrides": tune.grid_search(settings["configurations"])}
    algorithm = settings["algorithm"]
    space = {}
    for name, spec in settings["space"].items():
        if set(spec) == {"choices"} and isinstance(spec["choices"], list) and spec["choices"]:
            sampler = tune.grid_search if algorithm == "grid" else tune.choice
            space[name] = sampler(spec["choices"])
        elif algorithm != "grid" and set(spec) == {"loguniform"}:
            low, high = spec["loguniform"]
            if not 0 < low < high or not math.isfinite(high):
                raise ValueError(f"{name} needs finite positive, increasing loguniform bounds.")
            space[name] = tune.loguniform(low, high)
        else:
            raise ValueError(f"{name} needs choices or, for random/Optuna, loguniform bounds.")
    return {"overrides": space}


def train_trial(sample, *, base_config, root, run_id):
    trial_id = tune.get_context().get_trial_id()
    config = with_overrides(base_config, sample["overrides"])
    run_training(config, root, run_id, trial_id, callbacks=[TuneReportCallback()])


def run_sweep(config, root, run_id, resume=False, resume_errored=False):
    settings = config["search"]
    trainable = tune.with_parameters(train_trial, base_config=config, root=root, run_id=run_id)
    driver_resources = {"CPU": 1}
    if label := settings.get("driver_resource"):
        driver_resources[label] = 1
    trainable = tune.with_resources(trainable, driver_resources)
    directory = root / "tune" / run_id
    if resume and tune.Tuner.can_restore(str(directory)):
        tuner = tune.Tuner.restore(str(directory), trainable=trainable,
                                   resume_unfinished=True, resume_errored=resume_errored)
    else:
        if directory.exists():
            raise RuntimeError(f"Tune state under {directory} cannot be restored.")
        concurrency = settings["max_concurrent_trials"]
        if settings["algorithm"] == "optuna":
            from ray.tune.search.optuna import OptunaSearch

            if settings.get("wait_for_initial_results"):
                from .seeded_optuna import SeededOptunaSearch as search_class
            else:
                search_class = OptunaSearch

            # Optuna sees the flattened parameter names inside Tune's overrides mapping.
            points = [{f"overrides/{key}": value for key, value in point.items()}
                      for point in settings.get("points_to_evaluate", [])]
            if startup := settings.get("optuna_startup_trials"):
                from optuna.samplers import TPESampler

                searcher = search_class(points_to_evaluate=points, sampler=TPESampler(
                    seed=settings["seed"], n_startup_trials=startup))
            else:
                searcher = search_class(seed=settings["seed"], points_to_evaluate=points)
            tune_limit = concurrency
        else:
            searcher = BasicVariantGenerator(
                random_state=settings["seed"], max_concurrent=concurrency
            )
            tune_limit = None
        scheduler = None
        if settings.get("asha") is not None:
            scheduler = ASHAScheduler(
                time_attr="epoch", max_t=config["training"]["epochs"],
                grace_period=settings["asha"]["grace_epochs"],
                reduction_factor=settings["asha"].get("reduction_factor", 3),
            )
        tuner = tune.Tuner(
            trainable,
            param_space=parameter_space(settings),
            tune_config=tune.TuneConfig(
                metric=settings["metric"], mode=settings["mode"], search_alg=searcher,
                num_samples=settings["trials"], scheduler=scheduler,
                max_concurrent_trials=tune_limit, time_budget_s=settings.get("time_budget_seconds"),
            ),
            run_config=tune.RunConfig(
                storage_path=str(root / "tune"), name=run_id,
                failure_config=tune.FailureConfig(max_failures=settings.get("max_trial_retries", 0)),
            ),
        )
    return tuner.fit()


def summarize(results, config, directory, *, budget_elapsed=False):
    settings = config["search"]
    metric = settings["metric"]
    best_metric = config.get("checkpoint", {}).get("best_metric")
    full_epochs = config["training"]["epochs"]
    trials = tune.ExperimentAnalysis(str(directory)).trials
    statuses = {trial.trial_id: trial.status for trial in trials}
    trials_by_path = {trial.path: trial for trial in trials}
    entries = []
    for result in results:
        metrics = result.metrics or {}
        trial_id = metrics.get("trial_id") or trials_by_path[result.path].trial_id
        target_epochs = result.config["overrides"].get("training.epochs", full_epochs)
        epoch = metrics.get("epoch", 0)
        value = metrics.get(metric)
        if statuses[trial_id] == "ERROR":
            status = "failed"
        elif statuses[trial_id] != "TERMINATED":
            status = "unfinished"
        elif epoch >= target_epochs:
            status = "completed"
        else:
            status = "stopped_early"
        wall_seconds = metrics.get("time_total_s")
        gpu_hours = None
        if config["resources"]["use_gpu"] and wall_seconds is not None:
            resources = config["resources"]
            gpu_hours = wall_seconds * resources["workers"] / (3600 * resources.get("trials_per_gpu", 1))
        entries.append({
            "trial_id": trial_id,
            "status": status,
            "overrides": result.config["overrides"],
            "epoch": epoch, "target_epochs": target_epochs,
            "objective": value if value is not None and math.isfinite(value) else None,
            "checkpoint_path": metrics.get("checkpoint_path"),
            "samples_per_second": metrics.get("samples_per_second"),
            "data_wait_seconds_max_rank": metrics.get("data_wait_seconds_max_rank"),
            "train_samples": metrics.get("train_samples"),
            "val_samples": metrics.get("val_samples"),
            "val_balanced_accuracy": metrics.get("val_balanced_accuracy"),
            "world_size": metrics.get("world_size"),
            "validation_seconds_last_epoch": metrics.get("validation_seconds"),
            "train_seconds_last_epoch": metrics.get("train_seconds"),
            "wall_seconds": wall_seconds,
            "estimated_trial_gpu_hours": gpu_hours,
            "error": str(result.error) if result.error else None,
        })
        if "full_val_samples" in metrics:
            entries[-1]["full_validation"] = {
                name: metrics.get(f"full_val_{name}") for name in
                ("samples", "loss", "accuracy", "balanced_accuracy", "macro_f1", "seconds")
            }
        if best_metric and metrics.get("checkpoint_path"):
            # Train owns checkpoint retention, including any checkpoint committed
            # before an interruption but not yet reported to Tune.
            train_result = train.Result.from_path(Path(metrics["checkpoint_path"]).parent)
            if train_result.checkpoint:
                entries[-1]["checkpoint_path"] = train_result.checkpoint.path
            entries[-1].update(best_checkpoint_summary(train_result, best_metric))
    eligible = [row for row in entries if row["status"] == "completed"
                and row["objective"] is not None]
    eligible.sort(key=lambda row: row["objective"], reverse=settings["mode"] == "max")
    expected = settings["trials"]
    if "configurations" in settings:
        expected *= len(settings["configurations"])
    elif settings["algorithm"] == "grid":
        expected *= math.prod(len(spec["choices"]) for spec in settings["space"].values())
    summary = {
        "metric": metric, "mode": settings["mode"], "trials": entries, "expected_trials": expected,
        "best_full_budget_trial": eligible[0] if eligible else None,
        "ok": (bool(eligible) and (len(entries) == expected or budget_elapsed)
               and all(row["status"] in {"completed", "stopped_early"} for row in entries)),
    }
    if settings.get("time_budget_seconds"):
        summary["time_budget_elapsed"] = budget_elapsed
    if config["training"].get("full_validation_at_end"):
        evaluated = [row for row in eligible if "full_validation" in row]
        summary["best_full_validation_trial"] = max(
            evaluated, key=lambda row: row["full_validation"]["macro_f1"], default=None
        )
        summary["ok"] = summary["ok"] and len(evaluated) == expected
    return summary
