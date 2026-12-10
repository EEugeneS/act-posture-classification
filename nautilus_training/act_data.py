"""Read indexed ACT windows with one HDF5 block cached per loader process."""

import hashlib
import json
import os
from bisect import bisect_right
from itertools import groupby
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, Subset

from .act_index import INDEX_FORMAT, manifest_sha256
from .act_sequences import WINDOWS
from .act_subset import read_subset, subject_sample


class ACTWindows(Dataset):
    def __init__(self, root, arrays, split, windows_per_epoch=None):
        self.root = root
        self.files = arrays[f"{split}_files"]
        self.rows = arrays[f"{split}_rows"]
        self.labels = arrays[f"{split}_labels"]
        self.file_ends = arrays[f"{split}_file_ends"]
        self.block_ends = arrays[f"{split}_block_ends"]
        self.block_sizes = arrays[f"{split}_block_sizes"]
        self.windows_per_epoch = windows_per_epoch
        self._cached_block = None
        self._values = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        file_index = bisect_right(self.file_ends, index)
        row = int(self.rows[index])
        block_size = int(self.block_sizes[file_index])
        start = row // block_size * block_size
        block = (file_index, start)
        if block != self._cached_block:
            with h5py.File(self.root / str(self.files[file_index]), "r") as handle:
                self._values = handle["data"].astype(np.float32)[start:start + block_size]
            self._cached_block = block
        return torch.from_numpy(self._values[row - start].T), int(self.labels[index])


def act_windows(config):
    root = Path(config["root"])
    split_digest = hashlib.sha256(Path(config["split"]).read_bytes()).hexdigest()
    cap = config.get("train_windows_per_epoch")
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("data.train_windows_per_epoch must be a positive integer.")
    val_cap = config.get("validation_windows_per_participant")
    if val_cap is not None and (type(val_cap) is not int or val_cap < 1):
        raise ValueError("data.validation_windows_per_participant must be a positive integer.")
    with np.load(config["index"], allow_pickle=False) as arrays:
        if (arrays["format"].item() != INDEX_FORMAT or arrays["split_sha256"].item() != split_digest
                or arrays["release_manifest_sha256"].item() != manifest_sha256(root)):
            raise ValueError("ACT window index does not match the selected source release and split.")
        train = ACTWindows(root, arrays, "train", cap)
        validation = ACTWindows(root, arrays, "validation")
    if val_cap is not None:
        validation = validation_subset(validation, val_cap, config.get("validation_seed", 42))
    return train, validation, 2


def validation_subset(dataset, max_per_participant, seed):
    """Use one fixed selection of blocks per held-out participant across all trials."""
    generator = torch.Generator().manual_seed(seed)
    indices = []
    by_participant = groupby(enumerate(dataset.files), key=lambda item: item[1].partition("/")[0])
    previous_end = 0
    for _, files in by_participant:
        last_file, _ = list(files)[-1]
        end = int(dataset.file_ends[last_file])
        if end - previous_end <= max_per_participant:
            indices.extend(range(previous_end, end))
        else:
            first_block = bisect_right(dataset.block_ends, previous_end)
            n_blocks = bisect_right(dataset.block_ends, end - 1) - first_block + 1
            remaining = max_per_participant
            for offset in torch.randperm(n_blocks, generator=generator).tolist():
                block = first_block + offset
                begin = int(dataset.block_ends[block - 1]) if block else 0
                length = int(dataset.block_ends[block]) - begin
                count = min(length, remaining)
                if count < length:
                    begin += int(torch.randint(length - count + 1, (), generator=generator))
                indices.extend(range(begin, begin + count))
                remaining -= count
                if remaining == 0:
                    break
        previous_end = end
    return Subset(dataset, sorted(indices))


class _SequenceReader:
    """A process-local read-only HDF5 handle and its last decoded block."""

    def __init__(self, path):
        self.pid = os.getpid()
        self.file = h5py.File(path, "r")
        if self.file.driver == "sec2":
            # A PyTorch shared-memory helper can outlive the workers that launched it.
            os.set_inheritable(self.file.id.get_vfd_handle(), False)
        self.signal = self.file["x"].astype(np.float32)
        self.target = self.file["y"].astype(np.int64)
        self.block_start = None

    def read(self, row, block_size):
        start = row // block_size * block_size
        if start != self.block_start:
            rows = slice(start, start + block_size)
            # Publish the block only after both reads succeed.
            self.values, self.labels = self.signal[rows], self.target[rows]
            self.block_start = start
        offset = row - start
        return (torch.from_numpy(self.values[offset].swapaxes(1, 2)),
                torch.from_numpy(self.labels[offset]))


class ACTSequences(Dataset):
    """Read CHAP2 sequence chunks while keeping window-level labels."""

    def __init__(self, path, sequence_count, sequence_budget=None, subset_rows=None):
        self.path = path
        self.windows_per_epoch = sequence_budget
        self._reader = None
        with h5py.File(path, "r") as handle:
            if (handle["x"].shape != (sequence_count, WINDOWS, 100, 3)
                    or handle["y"].shape != (sequence_count, WINDOWS)
                    or handle["subject_id"].shape != (sequence_count,)):
                raise ValueError(f"Unexpected ACT 7-minute dataset shapes in {path}.")
            self.block_size = min(handle["x"].chunks[0], 128) if handle["x"].chunks else 64
        self.subset_rows = subset_rows
        if subset_rows is None:
            self.length = sequence_count
            self.block_ends = np.minimum(np.arange(self.block_size, sequence_count + self.block_size,
                                                    self.block_size), sequence_count)
        else:
            self.length = len(subset_rows)
            _, counts = np.unique(subset_rows // self.block_size, return_counts=True)
            self.block_ends = counts.cumsum()

    def __len__(self):
        return self.length

    def __getstate__(self):
        # Spawned workers receive only dataset metadata, even after a parent read.
        return {**self.__dict__, "_reader": None}

    def __getitem__(self, index):
        if self.subset_rows is not None:
            index = int(self.subset_rows[index])
        if self._reader is not None and self._reader.pid != os.getpid():
            # Forked workers may inherit a reader opened by the parent.
            self._reader.file.close()
            self._reader = None
        if self._reader is None:
            self._reader = _SequenceReader(self.path)
        return self._reader.read(index, self.block_size)


def act_seven_minute_sequences(config):
    if config.get("compact_subset"):
        from .act_compact import datasets
        return datasets(config)
    if config.get("stage_compact_locally"):
        raise ValueError("stage_compact_locally requires compact_subset")
    root = Path(config["root"])
    summary_path = root / "summary.json"
    if not summary_path.is_file():
        raise ValueError(f"ACT 7-minute extraction is incomplete. Missing {summary_path}.")
    summary_bytes = summary_path.read_bytes()
    summary = json.loads(summary_bytes)
    if summary["provenance"]["windows_per_sequence"] != WINDOWS:
        raise ValueError("Expected ACT sequences of 42 consecutive 10-second windows.")
    budget = config.get("train_sequences_per_epoch")
    limit = config.get("validation_sequences_per_participant")
    fraction = config.get("validation_fraction_per_participant")
    if fraction is not None and (type(fraction) not in (int, float) or not 0 < fraction <= 1 or limit is not None):
        raise ValueError("Use a validation fraction in (0, 1] or a fixed sequence limit, exclusively.")
    for name, value in (("train_sequences_per_epoch", budget),
                        ("validation_sequences_per_participant", limit)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"data.{name} must be a positive integer.")

    train_info = summary["splits"]["train"]
    val_info = summary["splits"]["validation"]
    subset_path = config.get("train_sequence_index")
    subset_rows = None
    if subset_path is not None:
        if budget is not None:
            raise ValueError("A fixed train_sequence_index replaces train_sequences_per_epoch.")
        subset_rows = read_subset(subset_path, summary_bytes, train_info["sequences"])
    train = ACTSequences(root / train_info["file"], train_info["sequences"], budget, subset_rows)
    validation = ACTSequences(root / val_info["file"], val_info["sequences"])
    if fraction is not None:
        with h5py.File(validation.path, "r") as handle:
            subjects = handle["subject_id"].asstr()[:]
        rows, _ = subject_sample(subjects, fraction, config.get("validation_seed", 42))
        validation = Subset(validation, rows.tolist())
    elif limit is not None:
        generator = torch.Generator().manual_seed(config.get("validation_seed", 42))
        with h5py.File(validation.path, "r") as handle:
            subjects = handle["subject_id"].asstr()[:]
        indices = []
        for _, group in groupby(enumerate(subjects), key=lambda item: item[1]):
            rows = [index for index, _ in group]
            offset = int(torch.randint(max(1, len(rows) - limit + 1), (), generator=generator))
            indices.extend(rows[offset:offset + limit])
        validation = Subset(validation, indices)
    return train, validation, 2


class ACTBlockSampler(Sampler):
    """Shuffle blocks between epochs and assign disjoint, equal-length work to ranks."""

    def __init__(self, dataset, *, num_replicas, rank, seed, drop_last):
        if not drop_last:
            raise ValueError("ACTBlockSampler requires drop_last for equal, non-repeated work.")
        self.block_ends = dataset.block_ends
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.length = min(len(dataset), dataset.windows_per_epoch or len(dataset)) // num_replicas
        if not self.length:
            raise ValueError("ACT training budget must include at least one example per worker.")

    def __len__(self):
        return self.length

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(len(self.block_ends), generator=generator).tolist()
        begin, end = self.rank * self.length, (self.rank + 1) * self.length
        seen = 0
        for block in order:
            first = int(self.block_ends[block - 1]) if block else 0
            last = int(self.block_ends[block])
            next_seen = seen + last - first
            if next_seen > begin:
                yield from range(first + max(0, begin - seen), first + min(end, next_seen) - seen)
            if next_seen >= end:
                return
            seen = next_seen


class FullDev(torch.utils.data.ConcatDataset):
    """Logical concatenation, preserving both HDF5 chunk boundaries for ACTBlockSampler."""

    windows_per_epoch = None

    def __init__(self, train, validation, provenance):
        super().__init__([train, validation])
        self.block_ends = np.concatenate([train.block_ends, len(train) + validation.block_ends])
        self.provenance = provenance


def full_dev(config):
    from .act_heldout import roster

    root = Path(config["root"])
    _, info = roster(Path(config["split"]), root)

    def part(name):
        stats = info["splits"][name]
        return ACTSequences(root / stats["file"], stats["sequences"])

    return FullDev(part("train"), part("validation"), info["provenance"]), None, 2
