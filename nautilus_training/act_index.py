"""Prepare a participant split and a compact, mask-only CHAP2 window index."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import h5py
import numpy as np

INDEX_FORMAT = 1


def manifest_sha256(root):
    return hashlib.sha256((root / "_metadata" / "manifest.json").read_bytes()).hexdigest()


def write_new(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as pending:
        write(pending)
        pending.flush()
        os.fsync(pending.fileno())
        os.link(pending.name, path)


def read_support_split(support_file):
    with support_file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        groups = {"train": set(), "test": set()}
        participants = set()
        for row in reader:
            subject = row["ID"].strip()
            group = row["Randomization"].strip().lower()
            if not subject or group not in groups or subject in participants:
                raise ValueError("ACT support file must assign each ID to train or test exactly once.")
            groups[group].add(subject)
            participants.add(subject)
    return groups


def prepare_split(root, split_path, seed, support_file=None, validation_fraction=0.15):
    qc = json.loads((root / "_metadata" / "qc-summary.json").read_text())
    participant_ids = {
        day_dir.name for day_dir in root.iterdir()
        if day_dir.is_dir() and not day_dir.name.startswith(("_", "."))
    }
    if len(participant_ids) != qc["processed_subjects"] or qc["usable_subjects"] != len(participant_ids):
        raise ValueError("Expected a complete ACT release with all participants marked usable.")
    digest = manifest_sha256(root)
    support = None
    provenance = {}
    if support_file is not None:
        support = read_support_split(support_file)
        if (support["train"] | support["test"]) != participant_ids:
            raise ValueError("The ACT support assignment does not match the preprocessed cohort.")
        if not 0 < validation_fraction < 1 or len(support["train"]) < 2 or not support["test"]:
            raise ValueError("ACT requires an official test set and a nonempty train/validation division.")
        provenance = {"support_sha256": hashlib.sha256(support_file.read_bytes()).hexdigest(),
                      "validation_fraction": validation_fraction}
    if not split_path.exists():
        eligible = participant_ids if support is None else support["train"]
        ordered = sorted(eligible, key=lambda p: hashlib.sha256(f"{seed}:{p}".encode()).digest())
        if support is None:
            if len(ordered) < 3:
                raise ValueError("At least three participants are required for the split.")
            train_end = min(len(ordered) - 2, max(1, len(ordered) * 70 // 100))
            val_end = min(len(ordered) - 1, train_end + max(1, len(ordered) * 15 // 100))
            test = ordered[val_end:]
        else:
            val_count = max(1, int(len(ordered) * validation_fraction))
            train_end, val_end = len(ordered) - val_count, len(ordered)
            test = support["test"]
        split = {"format": INDEX_FORMAT, "release_manifest_sha256": digest, "seed": seed,
                 "train": sorted(ordered[:train_end]), "validation": sorted(ordered[train_end:val_end]),
                 "test": sorted(test), **provenance}
        write_new(split_path, lambda stream: stream.write(json.dumps(split, indent=2).encode()))
    split = json.loads(split_path.read_text())
    listed = [p for name in ("train", "validation", "test") for p in split[name]]
    if (split["format"] != INDEX_FORMAT or split["release_manifest_sha256"] != digest
            or set(listed) != participant_ids or len(listed) != len(participant_ids)
            or not all(split[name] for name in ("train", "validation", "test"))):
        raise ValueError("The split must match this release and assign each participant exactly once.")
    if support is not None and (
        set(split["test"]) != support["test"] or split["seed"] != seed
        or any(split.get(key) != value for key, value in provenance.items())
    ):
        raise ValueError("The saved split does not match the requested ACT support assignment.")
    return split


def read_participant(participant, *, root):
    days = []
    for day in sorted((root / participant).glob("*.h5")):
        with h5py.File(day, "r") as handle:
            signal = handle["data"]
            if signal.shape[1:] != (100, 3) or len(signal) > np.iinfo(np.uint16).max:
                raise ValueError(f"Unexpected ACT signal dimensions in {day.name}.")
            target = handle["label"][:]
            masks = [handle[name][:] for name in ("sleeping", "non_wear", "raw_invalid")]
            if any(values.shape != (len(signal),) for values in (target, *masks)):
                raise ValueError(f"ACT signals and masks have different lengths in {day.name}.")
            valid = np.flatnonzero(np.isin(target, (0, 1)) & ~np.logical_or.reduce(masks))
            block_size = signal.chunks[0] if signal.chunks else 540
        if len(valid):
            days.append((day.relative_to(root).as_posix(), valid.astype(np.uint16),
                         target[valid].astype(np.uint8), block_size))
    return days


def collect_days(participants, read, reader_processes):
    if reader_processes == 1:
        yield from map(read, participants)
    else:
        # No HDF5 files are open in the parent. Each process opens its own files.
        with ProcessPoolExecutor(max_workers=reader_processes, mp_context=get_context("fork")) as pool:
            yield from pool.map(read, participants)


def reusable_days(index_path, digest, participants):
    """Load index rows from the same release for participants still eligible for fitting."""
    result = {}
    if index_path is None:
        return result
    with np.load(index_path, allow_pickle=False) as donor:
        if (donor["format"].item() != INDEX_FORMAT
                or donor["release_manifest_sha256"].item() != digest):
            raise ValueError("The reusable index must use the same version and ACT release.")
        for phase in ("train", "validation"):
            paths = donor[f"{phase}_files"]
            ends = donor[f"{phase}_file_ends"]
            rows, labels = donor[f"{phase}_rows"], donor[f"{phase}_labels"]
            sizes = donor[f"{phase}_block_sizes"]
            start = 0
            for path, end, size in zip(paths, ends, sizes):
                subject = path.partition("/")[0]
                if subject in participants:
                    result.setdefault(subject, []).append(
                        (str(path), rows[start:end], labels[start:end], int(size))
                    )
                start = end
    return result


def index_days(root, participants, split_name, reader_processes, reusable):
    files, rows, labels, file_ends, block_ends, block_sizes = [], [], [], [], [], []
    size = 0
    missing = [p for p in participants if p not in reusable]
    if missing:
        print(f"{split_name}: reading {len(missing)} participants from source files", flush=True)
    loaded = dict(zip(missing, collect_days(
        missing, partial(read_participant, root=root), reader_processes
    )))
    for number, participant in enumerate(participants, 1):
        days = reusable[participant] if participant in reusable else loaded[participant]
        if not days:
            raise ValueError(f"A participant marked usable has no labeled, awake wear windows in {split_name}.")
        for path, valid, target, block_size in days:
            cuts = np.flatnonzero(np.diff(valid // block_size)) + 1
            block_ends.extend((size + cuts).tolist())
            size += len(valid)
            block_ends.append(size)
            file_ends.append(size)
            files.append(path)
            block_sizes.append(block_size)
            rows.append(valid)
            labels.append(target)
        if number % 25 == 0 or number == len(participants):
            print(f"{split_name}: indexed {number}/{len(participants)} participants", flush=True)
    result = {
        "files": np.asarray(files), "rows": np.concatenate(rows),
        "labels": np.concatenate(labels), "file_ends": np.asarray(file_ends),
        "block_ends": np.asarray(block_ends), "block_sizes": np.asarray(block_sizes),
    }
    if not np.bincount(result["labels"], minlength=2).all():
        raise ValueError(f"{split_name} must contain both ACT labels.")
    return result


def prepare(root, split_path, index_path, seed=42, reader_processes=1, *,
            support_file=None, validation_fraction=0.15, reuse_index=None):
    if reader_processes < 1:
        raise ValueError("reader_processes must be positive.")
    split = prepare_split(root, split_path, seed, support_file, validation_fraction)
    print("Participant counts:", {name: len(split[name]) for name in ("train", "validation", "test")},
          flush=True)
    if index_path is None:
        return
    fingerprint = hashlib.sha256(split_path.read_bytes()).hexdigest()
    if not index_path.exists():
        arrays = {"format": INDEX_FORMAT,
                  "release_manifest_sha256": split["release_manifest_sha256"],
                  "split_sha256": fingerprint}
        eligible = set(split["train"]) | set(split["validation"])
        reusable = reusable_days(reuse_index, split["release_manifest_sha256"], eligible)
        for name in ("train", "validation"):
            arrays.update({f"{name}_{key}": value
                           for key, value in index_days(
                               root, split[name], name, reader_processes, reusable
                           ).items()})
        write_new(index_path, lambda stream: np.savez(stream, **arrays))
    with np.load(index_path, allow_pickle=False) as index:
        if (index["format"].item() != INDEX_FORMAT or index["split_sha256"].item() != fingerprint
                or index["release_manifest_sha256"].item() != split["release_manifest_sha256"]):
            raise ValueError("The existing index does not match the split and ACT release.")
        for name in ("train", "validation"):
            labels = index[f"{name}_labels"]
            print(f"{name}: {len(index[f'{name}_files'])} files, "
                  f"label counts {np.bincount(labels, minlength=2).tolist()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--index", type=Path, help="Omit to prepare only the participant split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reader-processes", type=int, default=1)
    parser.add_argument("--support-file", type=Path, help="Preserve the original ACT test assignments.")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--reuse-index", type=Path, help="Reuse eligible rows from the same source release.")
    args = parser.parse_args()
    prepare(args.data_root, args.split, args.index, args.seed, args.reader_processes,
            support_file=args.support_file, validation_fraction=args.validation_fraction,
            reuse_index=args.reuse_index)


if __name__ == "__main__":
    main()
