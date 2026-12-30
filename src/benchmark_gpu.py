import argparse
from pathlib import Path
from time import perf_counter

import torch

from common import CLASSES, ROOT, build_model


@torch.inference_mode()
def measure(model, size, batch, dtype):
    # Reuse GPU inputs to exclude image decoding and host-to-device transfers from timing.
    frames = torch.randn(batch, 3, size, size, device="cuda", dtype=dtype)
    # Warm up CUDA and wait for queued work to finish before starting the timer.
    for _ in range(5):
        model(frames).softmax(1)
    torch.cuda.synchronize()

    # Estimate how many batches will keep the GPU busy for about two seconds.
    start = perf_counter()
    for _ in range(3):
        model(frames).softmax(1)
    torch.cuda.synchronize()
    iterations = max(5, round(6 / (perf_counter() - start)))
    # Exclude temporary allocations from warm-up and calibration from the peak measurement.
    torch.cuda.reset_peak_memory_stats()

    start = perf_counter()
    # Synchronize once after the loop to time completed GPU work without pausing between batches.
    for _ in range(iterations):
        model(frames).softmax(1)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak_mib = torch.cuda.max_memory_allocated() / 1024**2
    return batch * iterations / elapsed, 1000 * elapsed / iterations, peak_mib


def main():
    parser = argparse.ArgumentParser(description="Benchmark ResNet18 on synthetic GPU inputs.")
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--batches", type=int, nargs="+", default=[2**i for i in range(10)])
    parser.add_argument("--fp16", action="store_true", help="Use half precision")
    args = parser.parse_args()
    if min(args.batches) < 1:
        parser.error("Batch sizes must be positive.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check GPU access and PyTorch installation.")
    checkpoint = args.checkpoint or max(
        (ROOT / "models").glob("resnet18_????-??-??/best.pth"), default=None)
    if checkpoint is None:
        parser.error("No checkpoint found. Specify a .pth file.")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if data["architecture"] != "resnet18" or data["classes"] != CLASSES:
        parser.error("Incompatible checkpoint")
    model = build_model()
    model.load_state_dict(data["model_state_dict"])
    dtype = torch.float16 if args.fp16 else torch.float32
    model.to(device="cuda", dtype=dtype).eval()
    size = data["image_size"]
    print(f"{torch.cuda.get_device_name()} | {checkpoint} | {size}x{size} | {dtype}")
    print("GPU only (model + softmax)\n  Batch        FPS    ms/batch   Peak VRAM (MiB)", flush=True)
    results = {}
    for batch in args.batches:
        try:
            fps, ms, peak_mib = measure(model, size, batch, dtype)
        except torch.cuda.OutOfMemoryError:
            print(f"{batch:7}   Out of GPU memory", flush=True)
            continue
        results[batch] = fps
        print(f"{batch:7} {fps:10.1f} {ms:11.3f} {peak_mib:17.1f}", flush=True)
    if not results:
        raise SystemExit("No batch fit in GPU memory.")
    # Rank batches by images per second, since a slower batch may process more images.
    best = max(results, key=results.get)
    print(f"Best tested: {results[best]:.1f} FPS (batch {best})")


if __name__ == "__main__":
    main()
