"""Freeze an ACT 7-minute subset by sampling within each training participant."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np


def subject_sample(subjects, fraction, seed):
    if not 0 < fraction <= 1:
        raise ValueError("Sample fraction must be greater than 0 and at most 1.")
    if subjects.ndim != 1 or not len(subjects):
        raise ValueError("Expected a nonempty sequence of participant IDs.")
    cuts = np.flatnonzero(subjects[:-1] != subjects[1:]) + 1
    bounds = np.concatenate(([0], cuts, [len(subjects)]))
    participants = subjects[bounds[:-1]]
    if len(set(participants)) != len(participants):
        raise ValueError("Participant rows must be consecutive.")
    rng = np.random.default_rng(seed)
    groups = []
    for begin, end in zip(bounds[:-1], bounds[1:]):
        count = max(1, math.floor(fraction * (end - begin) + 0.5))
        if count == 1:
            groups.append(np.array([rng.integers(begin, end)]))
            continue
        # Draw one contiguous block in each chronological half to retain
        # coverage of the recording while limiting scattered HDF5 reads.
        middle = begin + (end - begin) // 2
        left = count // 2
        for first, last, size in ((begin, middle, left), (middle, end, count - left)):
            start = rng.integers(first, last - size + 1)
            groups.append(np.arange(start, start + size))
    return np.concatenate(groups).astype(np.int64), participants


def read_subset(path, summary_bytes, sequence_count):
    with np.load(path, allow_pickle=False) as index:
        if (index["format"].item() != "act-seven-minute-subset-v1"
                or index["summary_sha256"].item() != hashlib.sha256(summary_bytes).hexdigest()):
            raise ValueError(f"ACT subset does not match the selected extraction: {path}")
        rows = index["rows"]
    if (rows.dtype != np.int64 or rows.ndim != 1 or not len(rows)
            or rows[0] < 0 or rows[-1] >= sequence_count or np.any(np.diff(rows) <= 0)):
        raise ValueError(f"Invalid ACT train sequence indices: {path}")
    return rows


def create_train_subset(root, split_path, output, fraction, seed):
    summary_bytes = (root / "summary.json").read_bytes()
    summary = json.loads(summary_bytes)
    split_bytes = split_path.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != summary["provenance"]["split_sha256"]:
        raise ValueError("Participant split does not match the ACT extraction.")
    split = json.loads(split_bytes)
    train = summary["splits"]["train"]
    print(f"Reading participant metadata for {train['sequences']} training sequences", flush=True)
    with h5py.File(root / train["file"], "r") as data:
        subjects = data["subject_id"].asstr()[:]
        if len(subjects) != train["sequences"]:
            raise ValueError("Train HDF5 and extraction summary disagree.")
        rows, participants = subject_sample(subjects, fraction, seed)
        if (len(participants) != train["participants_with_sequences"]
                or not set(participants) <= set(split["train"])
                or not set(participants).isdisjoint(set(split["validation"]) | set(split["test"]))):
            raise ValueError("Subset includes participants outside the training split.")
        if not np.array_equal(np.unique(subjects[rows]), np.unique(participants)):
            raise ValueError("Subset did not include every training participant with sequences.")

    digest = hashlib.sha256(summary_bytes).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=".act-sample-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            np.savez_compressed(stream, format="act-seven-minute-subset-v1",
                                summary_sha256=digest, fraction=fraction, seed=seed, rows=rows)
            stream.flush()
            os.fchmod(stream.fileno(), 0o644)
            os.fsync(stream.fileno())
            try:
                os.link(pending, output)
            except FileExistsError:
                if not np.array_equal(read_subset(output, summary_bytes, len(subjects)), rows):
                    raise ValueError(f"A different sample already exists at {output}.")
        finally:
            pending.unlink(missing_ok=True)
    return {"participants": len(participants), "train_sequences": len(subjects),
            "sampled_sequences": len(rows), "requested_fraction": fraction, "seed": seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(create_train_subset(args.root, args.split, args.output, args.fraction, args.seed)),
          flush=True)


if __name__ == "__main__":
    main()
