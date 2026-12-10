import logging
import math
import random
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from ray.train.torch import prepare_model
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler, Subset, TensorDataset

from .config import PROFILE_DEFAULTS, load_callable
from .profile import PhaseTiming

log = logging.getLogger(__name__)


def synthetic_sequences(config):
    def split(count, seed):
        generator = torch.Generator().manual_seed(seed)
        x = torch.randn(count, config["channels"], config["timesteps"], generator=generator)
        y = (x[:, 0, -4:].mean(dim=1) > 0).long()
        return TensorDataset(x, y)

    return (split(config["train_examples"], config["seed"]),
            split(config["val_examples"], config["seed"] + 1), 2)


def small_tcn(config, num_classes):
    return nn.Sequential(
        nn.Conv1d(config["channels"], config["width"], kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(4),
        nn.Flatten(),
        nn.Linear(4 * config["width"], num_classes),
    )


def rng_state(device):
    name, values, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, values.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    name, values, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def classification_targets(logits, targets):
    if logits.shape[:-1] != targets.shape:
        raise ValueError(f"Expected logits shaped like targets plus classes, got "
                         f"{logits.shape} and {targets.shape}.")
    return logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)


def update_confusion(matrix, logits, targets):
    indices = targets * matrix.size(1) + logits.detach().argmax(dim=1)
    matrix.view(-1).scatter_add_(0, indices, torch.ones_like(indices))


def classification_metrics(matrix, phase):
    true_positives = matrix.diag()
    support = matrix.sum(dim=1)
    present = support > 0
    count = int(support.sum().item())
    f1 = 2 * true_positives / (matrix.sum(dim=0) + support).clamp(min=1)
    balanced_accuracy = (true_positives[present] / support[present]).mean()
    return {
        f"{phase}_samples": count,
        f"{phase}_accuracy": true_positives.sum().item() / count,
        f"{phase}_balanced_accuracy": balanced_accuracy.item(),
        f"{phase}_macro_f1": f1.mean().item(),
    }


def train_epoch(model, loader, optimizer, scaler, device, precision, *, num_classes,
                log_every_steps=0, epoch=None, timing=None):
    model.train()
    loss_sum = torch.zeros((), device=device)
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    data_wait = 0.0
    start = ready = perf_counter()
    for step, (x, y) in enumerate(timing.batches(loader) if timing else loader, 1):
        data_wait += perf_counter() - ready
        if timing is None:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=precision != "fp32",
                            dtype=torch.bfloat16 if precision == "bf16" else torch.float16):
            logits, y = classification_targets(model(x), y)
            loss = nn.functional.cross_entropy(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.detach() * len(y)
        update_confusion(confusion, logits, y)
        if log_every_steps and step % log_every_steps == 0:
            log.info("Epoch %s train step %d/%d in %.1fs", epoch, step, len(loader),
                     perf_counter() - start)
        ready = perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    loss_sum = loss_sum.double()
    time = torch.tensor([perf_counter() - start, data_wait], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(loss_sum)
        dist.all_reduce(confusion)
        dist.all_reduce(time, op=dist.ReduceOp.MAX)
    metrics = classification_metrics(confusion, "train")
    samples = metrics["train_samples"]
    train_seconds, wait_seconds = time.tolist()
    return {
        **metrics,
        "train_loss": loss_sum.item() / samples,
        "train_seconds": train_seconds,
        "data_wait_seconds_max_rank": wait_seconds,
        "samples_per_second": samples / train_seconds,
    }


@torch.no_grad()
def validate(model, loader, device, num_classes, timing=None):
    # The validation shard lengths may differ, so avoid DDP forward collectives.
    if dist.is_initialized():
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)
    model.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    loss = torch.zeros((), device=device, dtype=torch.float64)
    for x, y in timing.batches(loader) if timing else loader:
        if timing is None:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits, y = classification_targets(model(x), y)
        loss += nn.functional.cross_entropy(logits, y, reduction="sum")
        update_confusion(confusion, logits, y)
    if dist.is_initialized():
        dist.all_reduce(confusion)
        dist.all_reduce(loss)
    metrics = classification_metrics(confusion, "val")
    metrics["val_loss"] = loss.item() / metrics["val_samples"]
    return metrics


def validation_loader(dataset, run, options):
    begin = len(dataset) * run.rank // run.world_size
    end = len(dataset) * (run.rank + 1) // run.world_size
    return DataLoader(Subset(dataset, range(begin, end)), **options)


def full_validation_dataset(dataset):
    if isinstance(dataset, Subset):
        return dataset.dataset
    return getattr(dataset, "full_dataset", dataset)


def validate_saved_model(run):
    settings = run.config["training"]
    _, validation, num_classes = load_callable(run.config["data"]["factory"])(run.config["data"])
    validation = full_validation_dataset(validation)
    model_config = run.config["model"]
    model = load_callable(model_config["factory"])(model_config, num_classes)
    saved = torch.load(settings["validation_checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    loader = validation_loader(validation, run, {
        "batch_size": settings["per_worker_batch_size"],
        "num_workers": settings.get("dataloader_workers", 0),
        "pin_memory": run.device.type == "cuda",
    })
    run.telemetry.phase = "full_validation"
    return validate(model.to(run.device), loader, run.device, num_classes)


def training_model(model, settings):
    # Keep the original module for FP32 validation and portable state_dict keys.
    if settings.get("compile", False):
        return torch.compile(model, backend="inductor", dynamic=False)
    return model


def restore_adamw(optimizer, state):
    # load_state_dict restores the old implementation flags too. Choose the
    # current implementation before PyTorch casts the step counter to its device.
    groups = [{**group, "fused": optimizer.defaults["fused"],
               "foreach": optimizer.defaults["foreach"]} for group in state["param_groups"]]
    optimizer.load_state_dict({**state, "param_groups": groups})


def train_supervised(run):
    settings = run.config["training"]
    data = run.config["data"]
    model_config = run.config["model"]
    precision = settings.get("precision", "fp32")
    if precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError("training.precision must be fp32, bf16 or fp16.")
    if run.device.type != "cuda" and precision != "fp32":
        raise ValueError("The supervised adapter requires CUDA for mixed precision.")
    seed = settings["seed"]
    random.seed(seed + run.rank)
    np.random.seed(seed + run.rank)
    torch.manual_seed(seed + run.rank)
    train_set, val_set, num_classes = load_callable(data["factory"])(data)
    from .config import is_full_dev
    final = is_full_dev(run.config)
    if final and len(train_set) % run.world_size:
        raise ValueError("ACT full-dev workers must evenly divide the dataset for exact coverage.")
    if len(train_set) < run.world_size or (not final and not len(val_set)) or num_classes < 2:
        raise ValueError("Need one training sample per rank, nonempty validation and >=2 classes.")
    model = load_callable(model_config["factory"])(model_config, num_classes)
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 support is required for training.precision=bf16.")
    wrapped = training_model(prepare_model(model), settings)
    log.info("Training precision=%s compile=%s fused_adamw=%s, validation=%s",
             precision, settings.get("compile", False), settings.get("fused_adamw", False),
             "disabled" if final else "fp32")
    optimizer = torch.optim.AdamW(wrapped.parameters(), lr=settings["lr"],
                                  weight_decay=settings["weight_decay"],
                                  fused=True if settings.get("fused_adamw") else None)
    period = settings.get("cosine_t_max", settings["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=period)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    sampler_factory = DistributedSampler
    if "sampler_factory" in settings:
        sampler_factory = load_callable(settings["sampler_factory"])
    sampler = sampler_factory(train_set, num_replicas=run.world_size, rank=run.rank,
                              seed=seed, drop_last=True)
    generator = torch.Generator()
    loader_options = {
        "batch_size": settings["per_worker_batch_size"],
        "num_workers": settings.get("dataloader_workers", 0),
        "pin_memory": run.device.type == "cuda",
    }
    train_loader = DataLoader(train_set, sampler=sampler, generator=generator, **loader_options)
    val_loader = None if final else validation_loader(val_set, run, loader_options)

    if "profile" in run.config:
        profile = {**PROFILE_DEFAULTS, **run.config["profile"]}
        warmup = profile["warmup_steps"]
        steps = profile["train_steps"]
        capacity = torch.tensor(len(train_loader), device=run.device)
        if dist.is_initialized():
            dist.all_reduce(capacity, op=dist.ReduceOp.MIN)
        if capacity.item() < steps + warmup:
            raise ValueError(f"Profile needs {steps + warmup} train batches per rank; "
                             f"smallest shard has {capacity.item()}. Reduce profile steps.")

        def start_measured_train():
            run.telemetry.phase = "train"

        sampler.set_epoch(0)
        generator.manual_seed(seed + run.world_size + run.rank)
        run.telemetry.phase = "warmup"
        train_timing = PhaseTiming(run.device, steps, warmup, start_measured_train)
        training_metrics = train_epoch(wrapped, train_loader, optimizer, scaler, run.device,
                                       precision, num_classes=num_classes, timing=train_timing)
        run.telemetry.phase = "validation"
        val_timing = PhaseTiming(run.device, profile["validation_steps"])
        validation_metrics = validate(model, val_loader, run.device, num_classes, val_timing)
        if not np.isfinite([training_metrics["train_loss"], validation_metrics["val_loss"]]).all():
            raise ValueError("Nonfinite loss during short test.")
        return {"world_size": run.world_size, "warmup_steps": warmup,
                "train": train_timing.summary(), "validation": val_timing.summary(),
                "train_loss_including_warmup": training_metrics["train_loss"],
                "validation_metrics": validation_metrics}

    saved = run.restore()
    completed = 0
    if saved is not None:
        if final and saved.get("act_final") != final_signature(run.config, train_set):
            raise ValueError("Full-dev checkpoint configuration or data changed.")
        model.load_state_dict(saved["model"])
        restore_adamw(optimizer, saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        completed = saved["epoch"]
        restore_rng(saved["rng_by_rank"][run.rank], run.device)

    for epoch in range(completed + 1, settings["epochs"] + 1):
        sampler.set_epoch(epoch - 1)
        generator.manual_seed(seed + epoch * run.world_size + run.rank)
        warmup = run.config.get("monitor", {}).get("warmup_epochs", 1)
        run.telemetry.phase = "warmup" if epoch <= warmup else "train"
        lr_used = optimizer.param_groups[0]["lr"]
        log_every = settings.get("log_every_steps", 0) if run.rank == 0 else 0
        if run.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(run.device)
        metrics = train_epoch(wrapped, train_loader, optimizer, scaler, run.device, precision,
                              num_classes=num_classes, log_every_steps=log_every, epoch=epoch)
        if run.device.type == "cuda":
            peak = torch.tensor(torch.cuda.max_memory_allocated(run.device), device=run.device)
            if dist.is_initialized():
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            metrics["train_peak_allocated_mib_max_rank"] = peak.item() / (1024 ** 2)
        metrics["lr_used"] = lr_used
        scheduler.step()
        if final:
            if not math.isfinite(metrics["train_loss"]) or metrics["train_samples"] != len(train_set) * 42:
                raise ValueError("Invalid ACT full-dev loss or incomplete sequence coverage.")
        else:
            run.telemetry.phase = "validation"
            started = perf_counter()
            metrics.update(validate(model, val_loader, run.device, num_classes))
            metrics["validation_seconds"] = perf_counter() - started
            if epoch == settings["epochs"] and settings.get("full_validation_at_end"):
                full_set = full_validation_dataset(val_set)
                if run.rank == 0:
                    log.info("Epoch %s: validating on all %d validation examples", epoch, len(full_set))
                run.telemetry.phase = "full_validation"
                started = perf_counter()
                full_loader = validation_loader(full_set, run, loader_options)
                full_metrics = validate(model, full_loader, run.device, num_classes)
                metrics.update({f"full_{name}": value for name, value in full_metrics.items()})
                metrics["full_val_seconds"] = perf_counter() - started

            if not all(math.isfinite(metrics[k]) for k in ("train_loss", "val_loss", "val_macro_f1")):
                raise FloatingPointError(f"Non-finite loss or F1 at epoch {epoch}")
        local_rng = rng_state(run.device)
        states = [local_rng] * run.world_size
        if dist.is_initialized():
            dist.all_gather_object(states, local_rng)
        state = {}
        if run.rank == 0:
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                     "rng_by_rank": states}
            if final:
                state["act_final"] = final_signature(run.config, train_set)
        run.report(epoch, metrics, state)


def final_signature(config, dataset):
    from .provenance import json_hash

    return {"config_sha256": json_hash(config), "provenance": dataset.provenance,
            "sequences": len(dataset), "epochs": config["training"]["epochs"]}
