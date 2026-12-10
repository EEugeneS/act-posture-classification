import logging
import math
import tempfile
from numbers import Real
from pathlib import Path

import ray.train
import torch
from ray.train.torch import TorchTrainer, get_device

from .config import DEFAULT_CONTROLLER_RETRIES, load_callable
from .epoch_events import EpochEvents, publish_metrics, stage_metrics
from .placement_cleanup import RetryPlacementCleanup
from .telemetry import GpuTelemetry

log = logging.getLogger(__name__)


class WorkerRun:
    """Context for a custom PyTorch loop executed once per Ray Train worker."""

    def __init__(self, payload):
        self.config = payload["config"]
        self.trial_id = payload["trial_id"]
        self.track_peak_f1 = self.config.get("search", {}).get("metric") == "best_val_macro_f1"
        self.peak_f1 = -math.inf
        self.tensorboard_dir = payload.get("tensorboard_dir")
        context = ray.train.get_context()
        self.rank = context.get_world_rank()
        self.world_size = context.get_world_size()
        self.device = get_device()
        if self.config["resources"]["use_gpu"] and self.device.type != "cuda":
            raise RuntimeError(f"Rank {self.rank} requested an NVIDIA GPU but got {self.device}.")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        torch.set_num_threads(self.config["resources"]["cpus_per_worker"])
        self.telemetry = GpuTelemetry(
            Path(payload["telemetry_dir"]), self.trial_id, self.rank, self.device,
            self.config.get("monitor", {}),
        )

    def restore(self):
        checkpoint = ray.train.get_checkpoint()
        if checkpoint is None:
            return None
        with checkpoint.as_directory() as directory:
            saved = torch.load(Path(directory) / "state.pt", map_location="cpu", weights_only=True)
            if saved["world_size"] != self.world_size:
                raise ValueError("Resume requires the original number of training workers.")
            if self.track_peak_f1:
                self.peak_f1 = saved["best_val_macro_f1"]
            if self.rank == 0 and self.tensorboard_dir is not None:
                # Backfill if the previous driver stopped after saving the checkpoint.
                publish_metrics(self.tensorboard_dir, Path(directory))
        log.info("Trial %s rank %s resuming after epoch %s",
                 self.trial_id, self.rank, saved["epoch"])
        return saved

    def report(self, epoch, metrics, state):
        """Call once per completed epoch on every rank. Rank zero saves the state."""
        self.telemetry.phase = "checkpoint"
        metrics = {**metrics, "epoch": epoch, "world_size": self.world_size}
        if self.rank == 0:
            best_metric = self.config.get("checkpoint", {}).get("best_metric")
            if best_metric:
                score = metrics.get(best_metric)
                if (not isinstance(score, Real) or isinstance(score, bool)
                        or not math.isfinite(score)):
                    raise ValueError(f"Epoch {epoch} must report a finite {best_metric!r}.")
            if self.track_peak_f1:
                self.peak_f1 = max(self.peak_f1, metrics["val_macro_f1"])
                metrics["best_val_macro_f1"] = self.peak_f1
                state = {**state, "best_val_macro_f1": self.peak_f1}
            with tempfile.TemporaryDirectory(prefix="nautilus-ckpt-") as directory:
                if self.tensorboard_dir is not None:
                    stage_metrics(Path(directory), epoch, metrics)
                torch.save({**state, "epoch": epoch, "world_size": self.world_size},
                           Path(directory) / "state.pt")
                ray.train.report(metrics, checkpoint=ray.train.Checkpoint.from_directory(directory))
        else:
            ray.train.report(metrics)


def worker_main(payload):
    run = WorkerRun(payload)
    settings = run.config["training"]
    worker = load_callable(settings.get("worker", "nautilus_training.supervised:train_supervised"))
    with run.telemetry:
        if settings.get("check_model") and not settings.get("validation_checkpoint"):
            from .preflight import check
            log.info("Rank %d model check: %s", run.rank, check(run.config, device=run.device))
        return worker(run)


def run_training(config, root, run_id, trial_id="single", callbacks=()):
    resources = config["resources"]
    checkpoint = config.get("checkpoint", {})
    best_metric = checkpoint.get("best_metric")
    use_gpu = resources["use_gpu"]
    gpu_fraction = 1 / resources.get("trials_per_gpu", 1) if use_gpu else 0
    tensorboard_dir = None
    callbacks = [RetryPlacementCleanup(), *callbacks]
    if config.get("tensorboard", {}).get("enabled", False):
        tensorboard_dir = root / "tensorboard" / run_id / trial_id
        callbacks.insert(0, EpochEvents(tensorboard_dir))
    trainer = TorchTrainer(
        worker_main,
        train_loop_config={
            "config": config,
            "trial_id": trial_id,
            "tensorboard_dir": tensorboard_dir,
            "telemetry_dir": str(root / "runs" / run_id / "gpu" / trial_id),
        },
        scaling_config=ray.train.ScalingConfig(
            num_workers=resources["workers"], use_gpu=use_gpu,
            resources_per_worker={"CPU": resources["cpus_per_worker"], "GPU": gpu_fraction},
            placement_strategy=resources.get("placement", "PACK"),
        ),
        run_config=ray.train.RunConfig(
            storage_path=str(root / "train" / run_id), name=trial_id,
            callbacks=callbacks,
            failure_config=ray.train.FailureConfig(
                max_failures=checkpoint.get("max_worker_retries", 0),
                controller_failure_limit=checkpoint.get(
                    "max_controller_retries", DEFAULT_CONTROLLER_RETRIES
                ),
            ),
            checkpoint_config=ray.train.CheckpointConfig(
                # Ray Train also retains the most recent reported checkpoint for recovery.
                num_to_keep=1 if best_metric else checkpoint.get("keep_recent", 2),
                checkpoint_score_attribute=best_metric,
                checkpoint_score_order="max",
            ),
        ),
    )
    return trainer.fit()


def best_checkpoint_summary(result, metric):
    if not metric or not result.best_checkpoints:
        return {}
    checkpoint, metrics = max(result.best_checkpoints, key=lambda item: item[1][metric])
    return {
        "best_checkpoint_path": checkpoint.path,
        "best_checkpoint_epoch": metrics["epoch"],
        "best_checkpoint_metric": metric,
        "best_checkpoint_score": float(metrics[metric]),
    }
