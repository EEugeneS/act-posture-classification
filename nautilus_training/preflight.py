"""Check a supervised model using the configured factories and actual dataset shapes."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .config import is_full_dev, load_callable, load_config, validate_config
from .supervised import classification_targets


def check(config, *, imports_only=False, device="cpu"):
    validate_config(config, sweep="search" in config)
    build = load_callable(config["model"]["factory"])
    datasets = load_callable(config["data"]["factory"])
    if sampler := config["training"].get("sampler_factory"):
        load_callable(sampler)
    if imports_only:
        if config.get("tensorboard", {}).get("enabled"):
            from .epoch_events import publish_metrics, stage_metrics
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                stage_metrics(root, 1, {"val_macro_f1": 0.5})
                publish_metrics(root / "events", root)
                if not any((root / "events").glob("events.out.tfevents.*")):
                    raise RuntimeError("TensorBoard event publication failed.")
        return {"checked": "configuration and imports"}
    train, valid, classes = datasets(config["data"])
    if is_full_dev(config):
        # Reload equivalence is a smoke test on training data, never held-out scoring.
        valid = train
    if not len(train) or not len(valid):
        raise ValueError("The configured training and validation sets must both contain samples.")
    model = build(config["model"], classes).to(device)
    size = min(2, len(train), config["training"].get("per_worker_batch_size", 2))
    inputs, targets = next(iter(DataLoader(train, batch_size=size)))
    inputs, targets = inputs.to(device), targets.to(device)
    logits = model(inputs)
    if logits.shape != (*targets.shape, classes):
        raise ValueError(f"Unexpected model output {logits.shape} for {targets.shape} and {classes} classes")
    loss = F.cross_entropy(*classification_targets(logits, targets))
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not torch.isfinite(loss) or not gradients or not all(g.isfinite().all() for g in gradients):
        raise ValueError("Preflight found missing gradients or nonfinite loss/gradients.")
    with TemporaryDirectory() as tmp, torch.no_grad():
        path = Path(tmp) / "model.pt"
        torch.save(model.state_dict(), path)
        x, y = next(iter(DataLoader(valid, batch_size=1)))
        # Compare identical state and inference on CPU. Distinct allocations on CUDA
        # can select different convolution kernels, even for the same input.
        original = model.cpu().eval()
        expected = original(x)
        restored = build(config["model"], classes).eval()
        restored.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        restored_state = restored.state_dict()
        for name, tensor in original.state_dict().items():
            torch.testing.assert_close(restored_state[name], tensor, atol=0, rtol=0)
        torch.testing.assert_close(restored(x), expected)
        if torch.device(device).type == "cuda":
            x_gpu = x.to(device)
            with torch.backends.cudnn.flags(enabled=True, benchmark=False,
                                            deterministic=True, allow_tf32=False):
                gpu_expected = original.to(device)(x_gpu)
                prediction = restored.to(device)(x_gpu)
                torch.testing.assert_close(prediction, gpu_expected)
        else:
            prediction = restored(x)
        if prediction.shape != (*y.shape, classes) or not prediction.isfinite().all():
            raise ValueError("Invalid validation predictions after model reload.")
    return {"input": list(inputs.shape), "logits": list(logits.shape), "loss": loss.item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--imports-only", action="store_true")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    print(check(load_config(args.config), imports_only=args.imports_only, device=args.device))


if __name__ == "__main__":
    main()
