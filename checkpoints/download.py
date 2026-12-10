"""Download v1.0.0 model weights, verifying SHA256 before use."""
import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path
from shutil import copyfileobj

HERE = Path(__file__).resolve().parent
BASE = "https://github.com/EEugeneS/act-posture-classification/releases/download/v1.0.0/"


def main():
    models = json.loads((HERE / "manifest.json").read_text())["models"]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=[*models, "all"], default="all")
    args = p.parse_args()
    for name, entry in models.items():
        if args.model not in ("all", name):
            continue
        dest = HERE / entry["file"]
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            file = dest if dest.exists() else Path(tmp) / dest.name
            if not dest.exists():
                with urllib.request.urlopen(BASE + dest.name, timeout=90) as src, file.open("xb") as f:
                    copyfileobj(src, f)
            with file.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != entry["sha256"]:
                    raise ValueError(f"Checksum mismatch for {dest.name}")
            if file != dest:
                file.replace(dest)
            print("Verified", dest.name)


if __name__ == "__main__":
    main()
