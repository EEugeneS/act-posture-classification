"""Build CHAP2-compatible seven-minute HDF5 splits from the frozen ACT index."""

import argparse
import fcntl
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from .act_index import INDEX_FORMAT, manifest_sha256


WINDOWS = 42
CHUNK_ROWS = 64
BATCH_ROWS = 512


def indexed_segments(data_root, subject_id, *, train, days):
    """Feed CHAP2 contiguous, eligible ACT runs from one participant."""
    parts = []
    last_time = None
    for path, rows, labels in days[subject_id]:
        with h5py.File(Path(data_root) / path, "r") as source:
            time = source["time"][:]
            signal = source["data"]
            if (time.shape != (len(signal),) or signal.shape[1:] != (100, 3)
                    or not np.all(np.diff(time) > 0) or rows[-1] >= len(signal)):
                raise ValueError("Invalid shape or timestamps in an ACT day.")
            x = signal.astype(np.float32)[:][rows]
            time = time[rows]
        if not np.isfinite(x).all():
            raise ValueError("An indexed ACT window has a nonfinite signal.")
        if last_time is not None and time[0] <= last_time:
            raise ValueError("ACT participant days overlap or are out of order.")

        cuts = np.flatnonzero((np.diff(rows.astype(np.int64)) != 1) | (np.diff(time) != 10)) + 1
        bounds = [0, *cuts, len(rows)]
        for first, end in zip(bounds, bounds[1:]):
            if parts and (first != 0 or time[first] - last_time != 10):
                yield tuple(np.concatenate(column) for column in zip(*parts))
                parts = []
            parts.append((x[first:end], time[first:end], labels[first:end]))
            last_time = time[end - 1]
    if parts:
        yield tuple(np.concatenate(column) for column in zip(*parts))


def indexed_days(index, phase, participants):
    files, rows, labels, ends = (
        index[f"{phase}_{name}"] for name in ("files", "rows", "labels", "file_ends")
    )
    if (len(files) != len(ends) or not len(ends) or ends[-1] != len(rows)
            or rows.shape != labels.shape or not np.isin(labels, (0, 1)).all()):
        raise ValueError(f"Invalid window index for ACT {phase}.")
    days = defaultdict(list)
    previous = 0
    allowed = set(participants)
    for filename, end in zip(files, ends):
        path = Path(str(filename))
        if (path.is_absolute() or len(path.parts) != 2 or path.parts[0] not in allowed
                or path.suffix != ".h5" or end <= previous):
            raise ValueError(f"Unexpected source day in ACT {phase} index.")
        days[path.parts[0]].append((path, rows[previous:end], labels[previous:end]))
        previous = end
    if set(days) != allowed:
        raise ValueError(f"ACT {phase} index and participant split disagree.")
    for sources in days.values():
        sources.sort(key=lambda item: item[0])
    return days, len(rows)


def write_split(source, path, participants, days, phase):
    """Write the same non-overlapping CHAP2 windows using uncompressed chunks."""
    shapes = {
        "x": (WINDOWS, 100, 3), "y": (WINDOWS,), "timestamp": (WINDOWS,),
        "subject_id": (), "std": (WINDOWS,),
    }
    types = {
        "x": np.float32, "y": np.int32, "timestamp": np.float64,
        "subject_id": h5py.string_dtype("utf-8"), "std": np.float32,
    }
    with h5py.File(path, "w") as output:
        datasets = {
            name: output.create_dataset(name, shape=(0, *shape), maxshape=(None, *shape),
                                        chunks=(CHUNK_ROWS, *shape), dtype=types[name])
            for name, shape in shapes.items()
        }
        signal = np.empty((BATCH_ROWS, *shapes["x"]), dtype=types["x"])
        labels = np.empty((BATCH_ROWS, WINDOWS), dtype=types["y"])
        times = np.empty((BATCH_ROWS, WINDOWS), dtype=types["timestamp"])
        subjects = np.empty(BATCH_ROWS, dtype=types["subject_id"])
        written = pending = 0

        def flush(size):
            end = written + size
            values = {"x": signal[:size], "y": labels[:size], "timestamp": times[:size],
                      "subject_id": subjects[:size], "std": signal[:size].std(axis=2).mean(axis=2)}
            for name, dataset in datasets.items():
                dataset.resize(end, axis=0)
                dataset[written:end] = values[name]
            return end

        for position, participant in enumerate(participants, 1):
            for x, t, y in indexed_segments(source, participant, train=True, days=days):
                # Each contiguous segment starts a new sequence grid. Drop its short tail.
                count = len(y) // WINDOWS
                offset = 0
                while offset < count:
                    take = min(count - offset, BATCH_ROWS - pending)
                    start, stop = offset * WINDOWS, (offset + take) * WINDOWS
                    target = slice(pending, pending + take)
                    signal[target] = x[start:stop].reshape(take, WINDOWS, *shapes["x"][1:])
                    labels[target] = y[start:stop].reshape(take, WINDOWS)
                    times[target] = t[start:stop].reshape(take, WINDOWS)
                    subjects[target] = participant
                    offset += take
                    pending += take
                    if pending == BATCH_ROWS:
                        written = flush(pending)
                        pending = 0
            if position % 10 == 0 or position == len(participants):
                print(f"{phase}: processed {position}/{len(participants)} participants; "
                      f"{written + pending} sequences", flush=True)
        if pending:
            flush(pending)


def verify_split(path, participants, input_windows):
    with h5py.File(path, "r") as data:
        count = len(data["y"])
        if not count or any(data[key].shape != (count, *shape) for key, shape in {
            "x": (WINDOWS, 100, 3), "y": (WINDOWS,), "timestamp": (WINDOWS,),
            "std": (WINDOWS,), "subject_id": (),
        }.items()):
            raise ValueError(f"Unexpected CHAP2 HDF5 shapes in {path.name}.")
        subjects = set(data["subject_id"].asstr()[:])
        if not subjects <= set(participants):
            raise ValueError(f"Unexpected participant in {path.name}.")
        labels = np.zeros(2, dtype=np.int64)
        for start in range(0, count, BATCH_ROWS):
            rows = slice(start, start + BATCH_ROWS)
            times = data["timestamp"][rows]
            y = data["y"][rows]
            if not np.all(np.diff(times, axis=1) == 10) or not np.isin(y, (0, 1)).all():
                raise ValueError(f"Invalid stored timestamps or labels in {path.name} at {start}.")
            if not np.isfinite(data["x"][rows]).all() or not np.isfinite(data["std"][rows]).all():
                raise ValueError(f"Invalid stored signal or standard deviations in {path.name} at {start}.")
            labels += np.bincount(y.ravel(), minlength=2)
        windows = count * WINDOWS
        if windows > input_windows or not labels.all():
            raise ValueError(f"Invalid sequence coverage in {path.name}.")
        return {"file": path.name, "participants": len(participants),
                "participants_with_sequences": len(subjects), "sequences": count,
                "windows": windows, "eligible_windows": input_windows,
                "dropped_windows": input_windows - windows, "labels_0_1": labels.tolist()}


def extract(source, split_path, index_path, destination):
    split_text = split_path.read_bytes()
    split = json.loads(split_text)
    provenance = {"split_sha256": hashlib.sha256(split_text).hexdigest(),
                  "source_manifest_sha256": manifest_sha256(source),
                  "windows_per_sequence": WINDOWS}
    assigned = [subject for phase in ("train", "validation", "test") for subject in split[phase]]
    if len(assigned) != len(set(assigned)):
        raise ValueError("ACT participant assignments overlap.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / f".{destination.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists():
            existing = json.loads((destination / "summary.json").read_text())
            if existing["provenance"] != provenance or any(
                not (destination / split_stats["file"]).is_file()
                for split_stats in existing["splits"].values()
            ):
                raise ValueError("The target directory already holds a different ACT extraction.")
            return existing

        with np.load(index_path, allow_pickle=False) as index:
            if (index["format"].item() != INDEX_FORMAT
                    or index["split_sha256"].item() != provenance["split_sha256"]
                    or index["release_manifest_sha256"].item() != provenance["source_manifest_sha256"]):
                raise ValueError("ACT window index does not match the source release or split.")
            with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
                stage = Path(temp)
                summary = {"provenance": provenance, "splits": {}, "heldout_participants": len(split["test"])}
                for phase, filename in (("train", "10s_train.h5"), ("validation", "10s_val.h5")):
                    subjects = split[phase]
                    days, size = indexed_days(index, phase, subjects)
                    print(f"Extracting {phase}: {len(subjects)} participants, {size} indexed windows", flush=True)
                    write_split(source, stage / filename, subjects, days, phase)
                    print(f"Verifying {phase}: reopening {filename} and reading all fields", flush=True)
                    summary["splits"][phase] = verify_split(stage / filename, subjects, size)
                    print(json.dumps(summary["splits"][phase]), flush=True)
                (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                stage.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "split", "index", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    summary = extract(args.source, args.split, args.index, args.output)
    print("ACT_7MIN_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
