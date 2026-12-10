"""Resolve a checked-in data template into a private, machine-local configuration."""
import argparse
from pathlib import Path
import yaml
from nautilus_training.config import validate_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("template", type=Path)
    p.add_argument("root", type=Path, help="Directory with the prepared ACT release")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cfg = yaml.safe_load(args.template.read_text())
    for k in ["root", "split"]:
        if k in cfg["data"]:
            cfg["data"][k] = str(args.root.resolve() / Path(cfg["data"][k]).name)
    validate_config(cfg, sweep="search" in cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


if __name__ == "__main__":
    main()
