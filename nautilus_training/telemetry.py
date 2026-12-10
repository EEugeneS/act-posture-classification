import csv
import logging
import math
import socket
import threading
import time
from collections import deque
from uuid import UUID, uuid4

import torch

log = logging.getLogger(__name__)


class GpuTelemetry:
    """Sample the physical GPU assigned to this rank for the lifetime of the worker."""

    def __init__(self, directory, trial_id, rank, device, config):
        self.directory = directory
        self.trial_id = trial_id
        self.rank = rank
        self.device = device
        self.interval = config.get("sample_seconds", 10)
        self.window = config.get("warning_window_seconds", 900)
        self.threshold = config.get("warning_threshold_pct", 40)
        self.phase = "startup"
        self.stop = threading.Event()
        self.thread = None

    def __enter__(self):
        if self.device.type == "cuda":
            props = torch.cuda.get_device_properties(self.device)
            if hasattr(props, "uuid") and hasattr(props.uuid, "bytes"):
                gpu_uuid = f"GPU-{UUID(bytes=bytes(props.uuid.bytes))}"
            else:
                # Older PyTorch CUDA builds expose the visible device through NVML.
                import pynvml
                pynvml.nvmlInit()
                try:
                    index = torch.cuda._get_nvml_device_index(self.device)
                    uuid = pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(index))
                    gpu_uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
                finally:
                    pynvml.nvmlShutdown()
            self.thread = threading.Thread(
                target=self._sample, args=(gpu_uuid, props.name), daemon=True
            )
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()

    def _sample(self, gpu_uuid, gpu_name):
        import pynvml

        try:
            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
                self._record(pynvml, handle, gpu_uuid, gpu_name)
            finally:
                pynvml.nvmlShutdown()
        except (pynvml.NVMLError, OSError):
            log.warning("GPU telemetry unavailable for rank %s (%s)", self.rank, gpu_uuid,
                        exc_info=True)

    def _record(self, nvml, handle, gpu_uuid, gpu_name):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"rank-{self.rank}-{uuid4().hex}.csv"
        history = deque(maxlen=math.ceil(self.window / self.interval))
        warned = False
        hostname = socket.gethostname()
        with path.open("x", newline="", buffering=1) as stream:
            writer = csv.writer(stream)
            writer.writerow(["unix_time", "trial_id", "rank", "hostname", "gpu_uuid", "gpu_name",
                             "phase", "utilization_pct", "vram_used_mib", "vram_total_mib"])
            while not self.stop.is_set():
                phase = self.phase
                utilization = nvml.nvmlDeviceGetUtilizationRates(handle).gpu
                memory = nvml.nvmlDeviceGetMemoryInfo(handle)
                writer.writerow([round(time.time(), 3), self.trial_id, self.rank, hostname,
                                 gpu_uuid, gpu_name, phase, utilization,
                                 memory.used // 2**20, memory.total // 2**20])
                if phase == "train":
                    history.append(utilization)
                    if len(history) == history.maxlen:
                        average = sum(history) / len(history)
                        if average < self.threshold and not warned:
                            log.warning("Trial %s rank %s GPU %s averaged %.1f%% across %ss of training samples",
                                        self.trial_id, self.rank, gpu_uuid, average, self.window)
                        warned = average < self.threshold
                self.stop.wait(self.interval)


def summarize_gpu(directory, resources, monitor):
    """Aggregate training samples across attempts, keeping rank and physical card identity."""
    expected = resources["workers"] if resources["use_gpu"] else 0
    interval = monitor.get("sample_seconds", 10)
    window = math.ceil(monitor.get("warning_window_seconds", 900) / interval)
    threshold = monitor.get("warning_threshold_pct", 40)
    devices = {}
    assessed_ranks = set()
    invalid = 0
    for path in sorted(directory.glob("rank-*.csv")):
        # Each attempt has its own sampling thread and warning window.
        history = deque(maxlen=window)
        warned = False
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("phase") != "train":
                    continue
                try:
                    rank = int(row["rank"])
                    uuid = row["gpu_uuid"]
                    util = float(row["utilization_pct"])
                    memory = float(row["vram_used_mib"])
                    if not uuid or not 0 <= util <= 100 or not math.isfinite(memory) or memory < 0:
                        raise ValueError
                except (TypeError, ValueError, KeyError):
                    invalid += 1
                    continue
                stats = devices.setdefault((rank, uuid), {"rank": rank, "gpu_uuid": uuid,
                    "gpu_name": row.get("gpu_name"), "samples": 0, "utilization_sum": 0.0,
                    "peak_sampled_vram_mib": 0.0, "low_utilization_warnings": 0})
                stats["samples"] += 1
                stats["utilization_sum"] += util
                stats["peak_sampled_vram_mib"] = max(stats["peak_sampled_vram_mib"], memory)
                history.append(util)
                if len(history) == window:
                    assessed_ranks.add(rank)
                    low = sum(history) / window < threshold
                    stats["low_utilization_warnings"] += int(low and not warned)
                    warned = low
    count = sum(s["samples"] for s in devices.values())
    total = sum(s["utilization_sum"] for s in devices.values())
    ranks = sorted(set(range(expected)) - {rank for rank, _ in devices})
    for s in devices.values():
        s["mean_utilization_pct"] = s.pop("utilization_sum") / s["samples"]
    status = "ok"
    if not expected:
        status = "cpu"
    elif not count:
        status = "no_train_samples"
    elif ranks or invalid:
        status = "partial"
    return {"status": status, "train_samples": count, "mean_utilization_pct": total / count if count else None,
            "warning_window_coverage": ("not_applicable" if not expected else
                                        "complete" if set(range(expected)) <= assessed_ranks else
                                        "insufficient_samples"),
            "missing_ranks": ranks, "invalid_train_rows": invalid,
            "warning_threshold_pct": threshold, "warning_window_samples": window,
            "low_utilization_warnings": sum(s["low_utilization_warnings"] for s in devices.values()),
            "devices": [devices[key] for key in sorted(devices)]}


def main():
    """Report an active or historical trial without changing its run directory."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--trial-id", default="single", help="Use the Tune trial ID for a sweep")
    args = parser.parse_args()
    if Path(args.trial_id).name != args.trial_id or args.trial_id in ("", "..", "."):
        parser.error("trial ID must be one directory name")
    config = json.loads((args.run_dir / "config.json").read_text())["config"]
    print(json.dumps(summarize_gpu(args.run_dir / "gpu" / args.trial_id, config["resources"],
                                   config.get("monitor", {})), indent=2))


if __name__ == "__main__":
    main()
