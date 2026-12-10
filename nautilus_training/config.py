import copy
import importlib
import json
import math
from importlib.util import find_spec
from pathlib import Path

import yaml

DEFAULT_CONTROLLER_RETRIES = 3
PROFILE_DEFAULTS = {"warmup_steps": 20, "train_steps": 100, "validation_steps": 20}


def load_config(path):
    raw = Path(path).read_text()
    # Ray's content-addressed .yaml snapshots contain JSON. PyYAML treats a
    # JSON number such as 1e-05 as a string, changing the optimizer settings.
    try:
        config = json.loads(raw)
    except json.JSONDecodeError:
        config = yaml.safe_load(raw)
    if not isinstance(config, dict):
        raise ValueError("The configuration must be a YAML mapping.")
    # Round-trip so the config snapshot and Ray actors see the same plain types.
    return json.loads(json.dumps(config, allow_nan=False))


def load_callable(spec):
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError(f"Expected a module:function reference, got {spec!r}.")
    function = getattr(importlib.import_module(module), name)
    if not callable(function):
        raise ValueError(f"{spec!r} is not callable.")
    return function


def with_overrides(base, overrides):
    config = copy.deepcopy(base)
    for dotted, value in overrides.items():
        section, _, key = dotted.partition(".")
        if section not in {"model", "data", "training"} or key not in config.get(section, {}):
            raise ValueError(f"Search parameter {dotted!r} must name an existing config field.")
        if dotted == "training.epochs":
            # Explicit grids may compare complete cosine schedules of different lengths.
            search = base.get("search", {})
            if (search.get("algorithm") != "grid" or "configurations" not in search
                    or search.get("asha") is not None):
                raise ValueError("training.epochs overrides require an explicit grid without ASHA.")
            # A worker revalidates the entire grid after its own shorter schedule
            # has been applied. Keep the original maximum for those sibling trials.
            budget = config["search"].setdefault("epoch_budget", base["training"]["epochs"])
            if type(budget) is not int or type(value) is not int or not 1 <= value <= budget:
                raise ValueError("Each trial needs a positive integer epoch count within the grid budget.")
        elif key in {"factory", "sampler_factory", "worker", "epochs"}:
            raise ValueError(f"{dotted!r} must be fixed within a sweep.")
        config[section][key] = value
    return config


def is_full_dev(config):
    return config.get("data", {}).get("factory") == "nautilus_training.act_data:full_dev"


def validate_config(config, sweep):
    training = config["training"]
    if is_full_dev(config):
        data = config["data"]
        if (not data.get("root") or not data.get("split")
                or set(data) - {"factory", "root", "split", "version"}):
            raise ValueError("ACT full dev requires root and split, without sampling settings.")
        if (sweep or "search" in config or "profile" in config
                or config.get("checkpoint", {}).get("best_metric")
                or any(k.startswith(("validation", "full_validation")) for k in training)
                or "worker" in training or "early_stop" in training):
            raise ValueError("ACT full dev requires fixed epochs without search, validation or best checkpoint selection.")
        if training.get("sampler_factory") != "nautilus_training.act_data:ACTBlockSampler":
            raise ValueError("ACT full dev requires ACTBlockSampler.")
    if "profile" in config:
        profile = config["profile"]
        if not isinstance(profile, dict) or set(profile) - PROFILE_DEFAULTS.keys():
            raise ValueError("profile accepts warmup_steps, train_steps and validation_steps.")
        for key, default in PROFILE_DEFAULTS.items():
            value = profile.get(key, default)
            if type(value) is not int or value < (0 if key == "warmup_steps" else 1):
                raise ValueError(f"Invalid profile.{key}: {value!r}")
        supervised = "nautilus_training.supervised:train_supervised"
        if sweep or "search" in config or training.get("worker", supervised) != supervised:
            raise ValueError("profile requires a single configuration using the supervised training loop.")
    if type(training.get("check_model", False)) is not bool:
        raise ValueError("training.check_model must be true or false.")
    resources = config["resources"]
    if "worker_memory_gib" in resources:
        memory = resources["worker_memory_gib"]
        if type(memory) is not int or memory < 1:
            raise ValueError("worker_memory_gib must be a positive integer.")
    if "object_store_memory_mib" in resources:
        size = resources["object_store_memory_mib"]
        if type(size) is not int or size < 80:
            raise ValueError("object_store_memory_mib must be an integer of at least 80 MiB.")
    if "full_validation_top_k" in training:
        count = training["full_validation_top_k"]
        if type(count) is not int or count < 1 or not sweep or not training.get("full_validation_of_best"):
            raise ValueError("full_validation_top_k requires a positive limit and full_validation_of_best in a sweep.")
    interval = training.get("log_every_steps", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("training.log_every_steps must be a nonnegative integer.")
    if type(training.get("full_validation_at_end", False)) is not bool:
        raise ValueError("training.full_validation_at_end must be true or false.")
    if type(training.get("full_validation_of_best", False)) is not bool:
        raise ValueError("training.full_validation_of_best must be true or false.")
    for parent, key in ((training, "epochs"), (resources, "workers"),
                        (resources, "cpus_per_worker")):
        if type(parent[key]) is not int or parent[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if "cosine_t_max" in training:
        period = training["cosine_t_max"]
        if type(period) is not int or period < training["epochs"]:
            raise ValueError("training.cosine_t_max must be an integer at least as large as epochs.")
    if type(resources["use_gpu"]) is not bool:
        raise ValueError("resources.use_gpu must be true or false.")
    slots = resources.get("trials_per_gpu", 1)
    if type(slots) is not int or not 1 <= slots <= 10000:
        raise ValueError("resources.trials_per_gpu must be an integer in Ray's GPU resource range.")
    if slots > 1 and (("search" not in config and not is_full_dev(config))
                      or not resources["use_gpu"] or resources["workers"] != 1):
        raise ValueError("GPU sharing requires a sweep or fixed full-dev runs with one GPU worker each.")
    if type(training.get("compile", False)) is not bool:
        raise ValueError("training.compile must be true or false.")
    fused = training.get("fused_adamw", False)
    if type(fused) is not bool or (fused and not resources["use_gpu"]):
        raise ValueError("training.fused_adamw must be boolean and requires a GPU.")
    if resources.get("placement", "PACK") not in {"PACK", "STRICT_PACK", "SPREAD"}:
        raise ValueError("resources.placement must be PACK, STRICT_PACK or SPREAD.")
    output = config.get("checkpoint", {})
    if not isinstance(output, dict):
        raise ValueError("checkpoint must be a mapping.")
    if "best_metric" in output:
        metric = output["best_metric"]
        if not isinstance(metric, str) or not metric or metric != metric.strip():
            raise ValueError("checkpoint.best_metric must name a reported metric.")
        if "keep_recent" in output:
            raise ValueError("Choose checkpoint.best_metric or checkpoint.keep_recent.")
    if training.get("full_validation_of_best") and not output.get("best_metric"):
        raise ValueError("training.full_validation_of_best requires checkpoint.best_metric.")
    if type(output.get("keep_recent", 2)) is not int or output.get("keep_recent", 2) < 1:
        raise ValueError("checkpoint.keep_recent must be a positive integer.")
    for key, default in (("max_worker_retries", 0),
                         ("max_controller_retries", DEFAULT_CONTROLLER_RETRIES)):
        retries = output.get(key, default)
        if type(retries) is not int or retries < 0:
            raise ValueError(f"checkpoint.{key} must be a nonnegative integer.")
    monitor = config.get("monitor", {})
    for key, default in (("sample_seconds", 10), ("warning_window_seconds", 900)):
        value = monitor.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"monitor.{key} must be positive.")
    if not 0 <= monitor.get("warning_threshold_pct", 40) <= 100:
        raise ValueError("monitor.warning_threshold_pct must be between 0 and 100.")
    if monitor.get("warning_window_seconds", 900) < monitor.get("sample_seconds", 10):
        raise ValueError("The monitoring window must be at least one sample interval.")
    warmup = monitor.get("warmup_epochs", 1)
    if type(warmup) is not int or warmup < 0:
        raise ValueError("monitor.warmup_epochs must be a nonnegative integer.")
    tensorboard = config.get("tensorboard", {})
    if not isinstance(tensorboard, dict) or set(tensorboard) - {"enabled"}:
        raise ValueError("tensorboard must be a mapping with an optional enabled field.")
    if type(tensorboard.get("enabled", False)) is not bool:
        raise ValueError("tensorboard.enabled must be true or false.")
    if tensorboard.get("enabled") and find_spec("tensorboard") is None:
        raise ValueError("Install nautilus-training[tensorboard] to enable TensorBoard.")
    if not sweep:
        return
    settings = config["search"]
    if settings.get("metric") == "best_val_macro_f1" and (
            settings.get("mode") != "max" or config.get("checkpoint", {}).get("best_metric") != "val_macro_f1"):
        raise ValueError("best_val_macro_f1 requires max mode and checkpoint.best_metric=val_macro_f1.")
    if settings["algorithm"] not in {"grid", "random", "optuna"}:
        raise ValueError("search.algorithm must be grid, random or optuna.")
    if settings["mode"] not in {"min", "max"} or not settings["metric"]:
        raise ValueError("Specify a search metric and min or max mode.")
    for key in ("trials", "max_concurrent_trials"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"search.{key} must be a positive integer.")
    initial = settings.get("initial_worker_groups", 1)
    if type(initial) is not int or not 1 <= initial <= settings["max_concurrent_trials"]:
        raise ValueError("search.initial_worker_groups must be between 1 and max_concurrent_trials.")
    if "driver_resource" in settings:
        label = settings["driver_resource"]
        if (type(label) is not str or not label.strip() or label != label.strip()
                or label in {"CPU", "GPU", "memory", "object_store_memory"}):
            raise ValueError("search.driver_resource must name a custom Ray resource.")
    if "autoscaling" in settings:
        from .act_scaling import validate_scaling
        validate_scaling(config)
    if "optuna_startup_trials" in settings:
        startup = settings["optuna_startup_trials"]
        if settings["algorithm"] != "optuna" or type(startup) is not int or startup < 1:
            raise ValueError("search.optuna_startup_trials requires Optuna and a positive integer.")
    if "time_budget_seconds" in settings:
        seconds = settings["time_budget_seconds"]
        if type(seconds) is not int or seconds < 1:
            raise ValueError("search.time_budget_seconds must be a positive integer.")
    if "wait_for_initial_results" in settings:
        if type(settings["wait_for_initial_results"]) is not bool or (
            settings["wait_for_initial_results"] and (
                settings["algorithm"] != "optuna" or not settings.get("points_to_evaluate")
            )
        ):
            raise ValueError("wait_for_initial_results requires Optuna initial points.")
    trial_retries = settings.get("max_trial_retries", 0)
    if type(trial_retries) is not int or trial_retries < 0:
        raise ValueError("search.max_trial_retries must be a nonnegative integer.")
    if "configurations" in settings:
        candidates = settings["configurations"]
        if (settings["algorithm"] != "grid" or "space" in settings
                or not isinstance(candidates, list) or not candidates
                or not all(isinstance(candidate, dict) and candidate for candidate in candidates)):
            raise ValueError("Use a nonempty list of override mappings in search.configurations "
                             "with grid and no search.space.")
        for candidate in candidates:
            with_overrides(config, candidate)
    else:
        if not settings.get("space"):
            raise ValueError("search.space must contain at least one parameter.")
        with_overrides(config, dict.fromkeys(settings["space"]))
    if "points_to_evaluate" in settings:
        points = settings["points_to_evaluate"]
        if (settings["algorithm"] != "optuna" or not isinstance(points, list)
                or not 1 <= len(points) <= settings["trials"]):
            raise ValueError("Use 1 to search.trials initial points with Optuna.")
        for point in points:
            if not isinstance(point, dict) or point.keys() != settings["space"].keys():
                raise ValueError("Each initial point must specify every search parameter.")
            for key, value in point.items():
                domain = settings["space"][key]
                if "choices" in domain and value not in domain["choices"]:
                    raise ValueError(f"Initial value for {key} must be among its choices.")
                if "loguniform" in domain:
                    low, high = domain["loguniform"]
                    if type(value) not in (int, float) or not low <= value <= high:
                        raise ValueError(f"Initial value for {key} must be in its loguniform range.")
    if settings.get("asha") is not None:
        grace = settings["asha"]["grace_epochs"]
        if type(grace) is not int or not 1 <= grace < training["epochs"]:
            raise ValueError("ASHA grace_epochs must be between 1 and epochs - 1.")
        reduction = settings["asha"].get("reduction_factor", 3)
        if type(reduction) is not int or reduction < 2:
            raise ValueError("ASHA reduction_factor must be an integer of at least 2.")
