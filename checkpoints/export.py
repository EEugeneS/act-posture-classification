"""Export model tensors only from the four trusted final training files."""
import argparse
import json
from pathlib import Path
import torch
from evaluation.inference import ROOT, MODELS, build, sha

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Directory with {tcn,ct,bm,cbm}/checkpoint_*/state.pt")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = json.loads((ROOT / "results/test/test12-summary.json").read_text())["runs"]
    manifest = {"selection": "One example per architecture, chosen after evaluation by highest test participant BA. Do not use these examples to estimate generalization.", "models": {}}
    args.out.mkdir(exist_ok=True, parents=True)
    for key in MODELS:
        runs = [r for r in rows if r["run"].startswith("act7-dev-" + key + "-")]
        if len(runs) != 3:
            raise ValueError(key)
        best = max(runs, key=lambda r: r["subject_pct"]["ba"])
        seed = int(best["run"].split("-")[-2])
        matches = [f for f in (args.source/key).glob("checkpoint_*/state.pt") if sha(f) == best["checkpoint_sha256"]]
        if len(matches) != 1:
            raise ValueError(f"Expected one matching original checkpoint for {key}")
        state = torch.load(matches[0], map_location="cpu", weights_only=True)
        if state["epoch"] != best["epoch"]:
            raise ValueError("Epoch mismatch")
        model = build(key, seed)
        model.load_state_dict(state["model"], strict=True)
        weights = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
        if not all(torch.isfinite(x).all() for x in weights.values()):
            raise ValueError("Non-finite model weights")
        path = args.out / f"{key}-seed{seed}.pt"
        with path.open("xb") as f:
            torch.save(weights, f)
        manifest["models"][key] = dict(file=path.name, seed=seed, epoch=best["epoch"],
            config=f"configs/final/{key}-{seed}.yaml", sha256=sha(path),
            training_checkpoint_sha256=best["checkpoint_sha256"], parameters=sum(p.numel() for p in model.parameters()))
        print(key, seed, best["epoch"], path.stat().st_size, sha(path))
    (args.out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")

if __name__ == "__main__":
    main()
