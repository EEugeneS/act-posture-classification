"""Build a separate test-only ACT release without mutating the development data."""
import argparse
import hashlib
import json
import resource
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

from .act_index import index_days, manifest_sha256, read_support_split
from .act_sequences import WINDOWS, indexed_days, verify_split, write_split

TEST_FILE = "10s_test_complete.h5"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def roster(split_path, dev):
    split = json.loads(split_path.read_bytes())
    info = json.loads((dev / "summary.json").read_bytes())
    expected = dict(split_sha256=digest(split_path),
                    source_manifest_sha256=split["release_manifest_sha256"],
                    windows_per_sequence=WINDOWS)
    if info["provenance"] != expected:
        raise ValueError("Development data and participant split do not match")
    seen = set()
    for phase in ("train", "validation", "test"):
        ids = split[phase]
        if (not ids or len(ids) != len(set(ids)) or seen.intersection(ids)
                or not all(i and Path(i).name == i and i != ".." for i in ids)):
            raise ValueError("Invalid or overlapping ACT participant assignments")
        seen.update(ids)
        if phase == "test":
            if len(ids) != info["heldout_participants"]:
                raise ValueError("Held-out count mismatch")
            continue
        part = info["splits"][phase]
        name = {"train": "10s_train.h5", "validation": "10s_val.h5"}[phase]
        if part["file"] != name:
            raise ValueError("Unexpected development filename")
        with h5py.File(dev / name, "r") as f:
            if (len(f["subject_id"]) != part["sequences"]
                    or set(f["subject_id"].asstr()[:]) != set(ids)):
                raise ValueError("Development HDF5 roster mismatch")
    return split, info


def build(source, split_path, dev, support, output, pilot=False):
    start = time.monotonic()
    split, info = roster(split_path, dev)
    official = read_support_split(support)
    if (manifest_sha256(source) != split["release_manifest_sha256"]
            or digest(support) != split["support_sha256"]
            or set(split["test"]) != official["test"]
            or set(split["train"] + split["validation"]) != official["train"]):
        raise ValueError("Source or official support assignment mismatch")
    if output.exists():
        raise FileExistsError(output)
    ids = split["test"][:2] if pilot else split["test"]
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".extract-") as tmp:
        stage = Path(tmp)
        idx = index_days(source, ids, "test", 1, {})
        days, size = indexed_days({"test_" + k: v for k, v in idx.items()}, "test", ids)
        path = stage / TEST_FILE
        write_split(source, path, ids, days, "test")
        print("Reopening all stored fields for verification", flush=True)
        stats = verify_split(path, ids, size)
        if stats["participants_with_sequences"] != len(ids):
            raise ValueError("Incomplete test roster")
        with h5py.File(path, "r") as f:
            names = f["subject_id"].asstr()[:]
            times = f["timestamp"][:]
            if (not np.isfinite(times).all()
                    or np.any((names[:-1] == names[1:]) & (times[:-1, -1] >= times[1:, 0]))):
                raise ValueError("Invalid or overlapping test timestamps")
        stats.pop("labels_0_1")
        stats.update(bytes=path.stat().st_size, sha256=digest(path))
        result = {"provenance": info["provenance"], "splits": {"test": stats},
                  "support_sha256": split["support_sha256"], "pilot": pilot}
        (stage / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        if not pilot:
            stage.rename(output)
    print("verified", len(ids), "participants,", stats["sequences"], "sequences,",
          round(time.monotonic() - start, 1), "seconds, peak RSS KiB",
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "split-path", "dev", "support", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    build(**vars(parser.parse_args()))
