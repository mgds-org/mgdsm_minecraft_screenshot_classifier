import argparse
from pathlib import Path
from time import perf_counter

import torch

from common import CLASSES, ROOT, build_model


def latest_checkpoint():
    for run in sorted((ROOT / "models").glob("resnet18_????-??-??"), reverse=True):
        for path in (run / "best.pth", run / f"{run.name}.pth"):
            if path.is_file():
                return path
    return None


@torch.inference_mode()
def measure(model, size, batch):
    frames = torch.randn(batch, 3, size, size, device="cpu")
    for _ in range(5):
        model(frames).softmax(1)

    # CPU inference is synchronous. Time complete batches for at least two seconds.
    start = perf_counter()
    iterations = 0
    while True:
        model(frames).softmax(1)
        iterations += 1
        elapsed = perf_counter() - start
        if elapsed >= 2 and iterations >= 5:
            return batch * iterations / elapsed, 1000 * elapsed / iterations


def main():
    parser = argparse.ArgumentParser(description="Benchmark ResNet18 on synthetic CPU inputs.")
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--threads", type=int, help="PyTorch intra-op threads (default: PyTorch setting)")
    args = parser.parse_args()
    if min(args.batches) < 1:
        parser.error("Batch sizes must be positive.")
    if args.threads is not None:
        if args.threads < 1:
            parser.error("Thread count must be positive.")
        torch.set_num_threads(args.threads)

    checkpoint = args.checkpoint or latest_checkpoint()
    if checkpoint is None or not checkpoint.is_file():
        parser.error("No checkpoint found. Specify a .pth file.")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if data["architecture"] != "resnet18" or data["classes"] != CLASSES:
        parser.error("Incompatible checkpoint")
    model = build_model()
    model.load_state_dict(data["model_state_dict"])
    model.cpu().eval()
    size = data["image_size"]
    print(f"CPU | {torch.get_num_threads()} threads | {checkpoint} | {size}x{size} | FP32")
    print("Model + softmax\n  Batch        FPS    ms/batch", flush=True)
    results = {}
    for batch in args.batches:
        fps, ms = measure(model, size, batch)
        results[batch] = fps
        print(f"{batch:7} {fps:10.1f} {ms:11.3f}", flush=True)
    best = max(results, key=results.get)
    print(f"Best tested: {results[best]:.1f} FPS (batch {best})")


if __name__ == "__main__":
    main()
