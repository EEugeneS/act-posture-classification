"""Fingerprint the code, configuration and data manifests that launched a run."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
from pathlib import Path

import torch


def file_hash(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_versions(config):
    package = Path(__file__).parent
    sources = {p.relative_to(package).as_posix(): file_hash(p) for p in sorted(package.rglob("*.py"))}
    data = config.get("data", {})
    files = {}
    if data.get("factory") == "nautilus_training.act_data:act_seven_minute_sequences":
        files["extraction_summary"] = str(Path(data["root"]) / "summary.json")
        if data.get("compact_subset"):
            files["compact_manifest"] = str(Path(data["compact_subset"]) / "manifest.json")
        if data.get("train_sequence_index"):
            files["train_sequence_index"] = data["train_sequence_index"]
    elif data.get("factory") == "nautilus_training.act_data:full_dev":
        files.update(extraction_summary=str(Path(data["root"]) / "summary.json"), split=data["split"])
    elif data.get("factory") == "nautilus_training.ausdiab_data:datasets":
        root = Path(data["root"])
        files.update(extraction_summary=str(root / "completed.json"),
                     subject_flow=str(root / "subject-flow.csv"))
    elif data.get("factory") in {"nautilus_training.act_data:act_windows",
                                "nautilus_training.act_ssl_data:WearWindows"}:
        files.update({key: data[key] for key in ("split", "index") if key in data})
    # An external factory can reside outside the bundled source package.
    external = {}
    for section, key in (("data", "factory"), ("model", "factory"), ("training", "worker"),
                         ("training", "sampler_factory")):
        module = config.get(section, {}).get(key, "").partition(":")[0]
        if module and not module.startswith("nautilus_training."):
            spec = importlib.util.find_spec(module)
            if spec and spec.origin and Path(spec.origin).is_file():
                external[module] = file_hash(spec.origin)
    runtime_file = os.environ.get("NAUTILUS_RUNTIME_HASHES")
    archives = {}
    if runtime_file:
        for line in Path(runtime_file).read_text().splitlines():
            digest, filename = line.split(maxsplit=1)
            archives[Path(filename).name] = digest
    versions = {}
    for name in ("ray", "torch", "numpy", "h5py", "timm", "tensorboard", "mamba-ssm"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    revision = os.environ.get("NAUTILUS_GIT_COMMIT")
    return {**({"git_commit": revision} if revision else {}), "source_sha256": json_hash(sources), "external_factory_sha256": external,
            "config_sha256": json_hash(config), "image": os.environ.get("NAUTILUS_IMAGE"),
            "bundle_sha256": os.environ.get("NAUTILUS_BUNDLE_SHA256"),
            "runtime_archives_sha256": archives, "packages": versions, "python": platform.python_version(),
            "cuda": torch.version.cuda, "data_version": data.get("version"),
            "data_files": {key: {"path": path, "sha256": file_hash(path)} for key, path in files.items()}}
