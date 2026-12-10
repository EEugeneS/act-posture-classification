"""Local forward-pass benchmark on synthetic, device-resident inputs."""
import argparse
from time import perf_counter
import statistics
import torch
from evaluation.inference import MODELS, load_model


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--repeat", type=int, default=10)
    args = p.parse_args()
    if min(args.batch, args.repeat) < 1:
        p.error("batch and repeat must be positive")
    cuda = args.device == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_model(args.model, args.device, "cuda" if cuda else "torch")
    x = torch.randn(args.batch, 42, 3, 100, device=args.device)
    times = []
    for _ in range(5 + args.repeat):
        if cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        model(x).argmax(-1)
        if cuda:
            torch.cuda.synchronize()
        times.append(perf_counter() - start)
    print(f"Median {1000*statistics.median(times[5:]):.2f} ms/batch, {args.batch} sequences/batch")


if __name__ == "__main__":
    main()
