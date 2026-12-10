"""Measure a bounded sequence of real batches on the worker's training stream."""

from time import perf_counter

import torch
import torch.distributed as dist


class PhaseTiming:
    def __init__(self, device, steps, warmup=0, on_measure=None):
        self.device = device
        self.steps = steps
        self.warmup = warmup
        self.on_measure = on_measure
        self.local = {}

    def batches(self, loader):
        gpu = self.device.type == "cuda"
        events = []
        wait = compute = first_wait = 0.0
        labels = batches = 0
        # Validation shards can be uneven or empty. Training checks its budget
        # collectively before entering DDP forward/backward.
        limit = min(len(loader), self.warmup + self.steps)
        iterator = None
        start = perf_counter()
        for i in range(limit):
            measured = i >= self.warmup
            if i == self.warmup:
                if gpu:
                    torch.cuda.synchronize(self.device)
                if self.on_measure:
                    self.on_measure()
                start = perf_counter()
            ready = perf_counter()
            if iterator is None:
                iterator = iter(loader)
            x, y = next(iterator)
            waited = perf_counter() - ready
            if i == 0:
                first_wait = waited
            if measured:
                wait += waited
                labels += y.numel()
                batches += 1
            if gpu and measured:
                begin, copied, done = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                begin.record()
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            if gpu and measured:
                copied.record()
            cpu_start = perf_counter()
            yield x, y
            if measured:
                if gpu:
                    done.record()
                    events.append((begin, copied, done))
                else:
                    compute += perf_counter() - cpu_start
        if gpu:
            torch.cuda.synchronize(self.device)
        elapsed = perf_counter() - start if batches else 0.0
        transfer = sum(begin.elapsed_time(copied) for begin, copied, _ in events) / 1000
        compute += sum(copied.elapsed_time(done) for _, copied, done in events) / 1000
        self.local = dict(batches=batches, labels=labels, first_batch_wait_seconds=first_wait,
                          data_wait_seconds=wait, transfer_seconds=transfer,
                          compute_seconds=compute, wall_seconds=elapsed,
                          mean_step_seconds=elapsed / batches if batches else 0.)

    def summary(self):
        ranks = [self.local]
        if dist.is_initialized():
            ranks = [None] * dist.get_world_size()
            dist.all_gather_object(ranks, self.local)
        slowest = max(range(len(ranks)), key=lambda rank: ranks[rank]["wall_seconds"])
        wall = ranks[slowest]["wall_seconds"]
        labels = sum(r["labels"] for r in ranks)
        return dict(by_rank=ranks, slowest_rank=slowest, wall_seconds=wall,
                    labels=labels, labels_per_second=labels / wall if wall else 0.)
