"""Publish a small, content-addressed settings snapshot to the shared experiment volume."""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from .config import validate_config


def publish(path, settings):
    raw = settings.encode()
    if len(raw) > 16384 or path.name != hashlib.sha256(raw).hexdigest() + ".yaml":
        raise ValueError("Experiment settings size or SHA-256 mismatch")
    config = json.loads(raw)
    validate_config(config, sweep="search" in config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.chmod(tmp.name, 0o444)
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.read_bytes() != raw:
                raise ValueError(f"Conflicting settings snapshot at {path}")
    return config


if __name__ == "__main__":
    from .preflight import check
    cfg = publish(Path(sys.argv[1]), os.environ["NAUTILUS_SETTINGS"])
    check(cfg, imports_only=True)
