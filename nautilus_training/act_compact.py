"""Pack a fixed ACT screening cohort once and stage verified copies per worker Pod."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import h5py
import numpy as np

from .act_data import ACTSequences, act_seven_minute_sequences
from .config import load_config
from .provenance import file_hash, json_hash


def selection(config):
    if (not config.get("train_sequence_index") or not config.get("validation_fraction_per_participant")
            or config.get("train_sequences_per_epoch") or config.get("validation_sequences_per_participant")):
        raise ValueError("Packing requires a fixed train index and a validation fraction.")
    return {"format": "act-compact-v1",
            "extraction_sha256": file_hash(Path(config["root"]) / "summary.json"),
            "index_sha256": file_hash(config["train_sequence_index"]),
            "validation_fraction": config["validation_fraction_per_participant"],
            "validation_seed": config.get("validation_seed", 42)}


@contextmanager
def locked(path):
    with path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def write_split(src_dataset, rows, output):
    # Read chronological runs sequentially; store the original sampler boundaries separately.
    rows = np.asarray(rows, dtype=np.int64)
    with h5py.File(src_dataset.path, "r") as src, h5py.File(output, "x") as dst:
        dst["original_row"] = rows
        _, counts = np.unique(rows // src_dataset.block_size, return_counts=True)
        dst["original_block_ends"] = counts.cumsum()
        subjects = src["subject_id"][:]
        dst.create_dataset("subject_id", data=subjects[rows], dtype=src["subject_id"].dtype)
        for key in ("x", "y"):
            field = src[key]
            target = dst.create_dataset(key, shape=(len(rows), *field.shape[1:]), dtype=field.dtype)
            expected = hashlib.sha256()
            offset = 0
            for run in np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1):
                for i in range(0, len(run), 256):
                    batch = run[i:i+256]
                    values = field[int(batch[0]):int(batch[-1])+1]
                    expected.update(values.tobytes())
                    target[offset:offset+len(batch)] = values
                    offset += len(batch)
            actual = hashlib.sha256()
            for i in range(0, len(rows), 256):
                actual.update(target[i:i+256].tobytes())
            if actual.digest() != expected.digest() or offset != len(rows):
                raise ValueError(f"Packed {key} differs from selected source rows")
        if not np.array_equal(dst["subject_id"][:], subjects[rows]) or not np.array_equal(dst["original_row"][:], rows):
            raise ValueError("Packed participant identifiers or original rows differ")
    return {"rows": len(rows), "bytes": output.stat().st_size, "sha256": file_hash(output)}


def prepare(config, destination):
    identity = selection(config)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with locked(destination.parent / (destination.name + ".lock")):
        if destination.exists():
            manifest = read_manifest(destination, identity)
            for split, info in manifest["files"].items():
                if file_hash(destination / (split + ".h5")) != info["sha256"]:
                    raise ValueError(f"Existing packed {split} checksum mismatch")
            return manifest
        started = monotonic()
        source_cfg = {k:v for k,v in config.items() if k not in ("compact_subset", "stage_compact_locally")}
        train, valid, _ = act_seven_minute_sequences(source_cfg)
        with TemporaryDirectory(dir=destination.parent, prefix=".pack-") as staging:
            folder = Path(staging) / "release"
            folder.mkdir()
            files = {"train": write_split(train, train.subset_rows, folder / "train.h5"),
                     "validation": write_split(valid.dataset, valid.indices, folder / "validation.h5")}
            manifest = {"selection": identity, "files": files, "prepare_seconds": monotonic()-started}
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            folder.rename(destination)
    return manifest


def read_manifest(directory, identity):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["selection"] != identity or set(manifest["files"]) != {"train", "validation"}:
        raise ValueError("Packed ACT selection differs from the requested cohort")
    return manifest


def stage(source, manifest):
    cache = Path(os.environ.get("ACT_LOCAL_CACHE", "/tmp/act-compact"))
    cache.mkdir(parents=True, exist_ok=True)
    key = json_hash(manifest["files"])
    destination = cache / key
    with locked(cache / (key + ".lock")):
        if destination.is_dir():
            return destination
        started = monotonic()
        with TemporaryDirectory(dir=cache, prefix=".copy-") as tmp:
            folder = Path(tmp) / "release"
            folder.mkdir()
            for split, info in manifest["files"].items():
                name = split + ".h5"
                digest = hashlib.sha256()
                with (source / name).open("rb") as reader, (folder / name).open("xb") as writer:
                    for buf in iter(lambda: reader.read(4*1024*1024), b""):
                        digest.update(buf)
                        writer.write(buf)
                if digest.hexdigest() != info["sha256"]:
                    raise ValueError(f"Staging checksum mismatch for {name}")
            (folder / "stage.json").write_text(json.dumps({"seconds": monotonic()-started,
                  "bytes": sum(f["bytes"] for f in manifest["files"].values())}))
            folder.rename(destination)
        print("ACT local staging", (destination / "stage.json").read_text(), flush=True)
    return destination


def datasets(config):
    source = Path(config["compact_subset"])
    manifest = read_manifest(source, selection(config))
    folder = stage(source, manifest) if config.get("stage_compact_locally") else source
    train, valid = [ACTSequences(folder / (split + ".h5"), manifest["files"][split]["rows"])
                    for split in ("train", "validation")]
    with h5py.File(train.path, "r") as data:
        train.block_ends = data["original_block_ends"][:]
    original = Path(config["root"])
    detail = json.loads((original / "summary.json").read_text())["splits"]["validation"]
    valid.full_dataset = ACTSequences(original / detail["file"], detail["sequences"])
    return train, valid, 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(load_config(args.config)["data"], args.output), indent=2))
